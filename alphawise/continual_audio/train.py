"""Sequential fine-tuning of the audio encoder against the frozen text encoder, with or without EWC.

Initialization. Every method starts from the weights ``init_checkpoint`` names, read
through :func:`alphawise.eval.runner.load_checkpoint`. The shipped benchmark config points
it at the paper's phase-0 bootstrap, ``<bootstrap root>/forward/phase_0/
model_weights_epoch_30.pth``, the checkpoint every trajectory of the paper starts from,
which ``python -m alphawise.train --method bootstrap --class-order forward`` trains.
That, rather than the bare factory output, is the pretrained AudioCLIP of this benchmark.
``build_audioclip()`` with no checkpoint composes CLIP with the AudioSet-pretrained
ESResNeXt whose classifier head is dropped, so its 512-d audio projection is freshly
initialized and audio and text share no space until something trains them, whereas the
bootstrap is that model after the paper's phase-0 training. ``init_checkpoint: null``
selects the bare factory output, which the smoke run uses.

What trains. The audio encoder and the audio-text temperature are trained. The text encoder
is the frozen zero-shot classifier, as in the class-incremental recipe of MagMax and PACE.
Training it on the prompts of one session alone would shift the prompt embeddings of every
earlier session and erase those classes. The image encoder and the two temperatures paired
with it are frozen and never called. Frozen tensors are identical in every checkpoint. The
objective is the backbone's own symmetric audio-text InfoNCE, the two directed cross
entropies over the in-batch diagonal plus the audio encoder's time-frequency term, which is
also the loss the paper's trainers and its coefficient fitter minimize. Class prompts repeat
inside a batch, so same-class clips act as negatives of one another. The paper's objective
has the same property, and it is kept here so that training, the Fisher estimate, and the
coefficient fit share one loss.

EWC. The diagonal empirical Fisher of the contrastive loss is estimated at the end of
each session, on that session's training loader, and accumulated across sessions. The
accumulated penalty ``sum_j sum_i F_ji (theta_i - theta*_ji)^2`` is a quadratic in theta,
so it is kept as one Fisher and one anchor per parameter, ``F = sum_j F_j`` and
``theta* = sum_j F_j theta*_j / F``, which equals the sum of every past session's term up
to a constant and keeps memory flat in the number of sessions. Session 1 has no penalty,
so ``ft`` and ``ewc`` train the same objective there. The EWC of
:mod:`alphawise.train.methods.ewc` is bound to the tri-modal training loop and is not reused
here.

Checkpoints go to ``<output_root>/<method>/task_<k>/model_weights.pth`` as the plain
state dict of the AudioCLIP module, the key format of the paper's checkpoints. Training
runs in fp32 on one device (``amp`` is off by default, keeping the GroupNorm audio encoder
in fp32 as the paper trains it) and in a single process, since the contrastive batch size
sets the negative count.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from ..continual_clip.stages import EWC_STATE, class_order_file
from ..eval.runner import load_checkpoint
from ..models.audioclip import AudioCLIP
from ..models.factory import branch_of, build_audioclip
from ..utils.checkpoint import load_blob, model_state_of, strip_prefixes
from ..utils.checks import ValueStop, check_one_batch
from ..utils.seed import seed_everything
from .datasets import ClipDataset, SessionPlan, make_loader

#: The floor keeps a parameter that the loss never reaches from a 0/0 anchor. The ceiling,
#: as in the paper's EWC, stops a few huge entries from dominating the penalty.
FISHER_EPS = 1e-8
FISHER_CLAMP_MAX = 1e4

_OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}


def checkpoint_path(output_root: str | Path, method: str, task: int) -> Path:
    return Path(output_root) / method / f"task_{task}" / "model_weights.pth"


def init_state_dict(cfg: dict) -> dict:
    """Return the shared initialization as a CPU state dict, for the data-free merge."""
    if cfg["init_checkpoint"]:
        return strip_prefixes(model_state_of(load_blob(cfg["init_checkpoint"])))
    return build_audioclip().state_dict()


def load_init_model(cfg: dict, device: torch.device) -> AudioCLIP:
    if cfg["init_checkpoint"]:
        return load_checkpoint(Path(cfg["init_checkpoint"]), device)
    return build_audioclip().to(device)


def set_trainable(model: torch.nn.Module) -> None:
    """Make only the audio encoder and the audio-text temperature trainable. The text encoder is
    the frozen classifier."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(branch_of(name) == "audio" or name == "logit_scale_at")


def contrastive_loss(model: torch.nn.Module, batch: Sequence, device: torch.device) -> torch.Tensor:
    """Return the backbone's audio-text loss on one collated ``(audio, None, text)`` batch."""
    audio, _, text = batch
    audio = torch.stack(audio).to(device)
    _, loss = model(audio, None, text, torch.arange(len(text), device=device))
    return loss


def estimate_fisher(
    model: torch.nn.Module, loader: DataLoader, device: torch.device, max_batches: int
) -> Dict[str, torch.Tensor]:
    """Return the mean squared gradient of the contrastive loss over up to ``max_batches``
    batches."""
    fisher = {name: torch.zeros_like(p) for name, p in model.named_parameters() if p.requires_grad}
    seen = 0
    for batch in loader:
        if seen >= max_batches:
            break
        model.zero_grad(set_to_none=True)
        contrastive_loss(model, batch, device).backward()
        for name, parameter in model.named_parameters():
            if name in fisher and parameter.grad is not None:
                fisher[name] += parameter.grad.detach().square()
        seen += 1
    model.zero_grad(set_to_none=True)
    for value in fisher.values():
        value.div_(max(1, seen)).add_(FISHER_EPS).clamp_(max=FISHER_CLAMP_MAX)
    return fisher


class EWC:
    """The accumulated quadratic penalty: one Fisher and one anchor per trainable parameter."""

    def __init__(self, scaling: float, fisher_batches: int):
        self.scaling = scaling
        self.fisher_batches = fisher_batches
        self.fisher: Dict[str, torch.Tensor] = {}
        self.anchor: Dict[str, torch.Tensor] = {}

    def penalty(self, model: torch.nn.Module) -> float | torch.Tensor:
        total: float | torch.Tensor = 0.0
        for name, parameter in model.named_parameters():
            if name in self.fisher:
                total = total + (self.fisher[name] * (parameter - self.anchor[name]).pow(2)).sum()
        return self.scaling * total

    def consolidate(self, model: torch.nn.Module, loader: DataLoader, device: torch.device) -> None:
        """Merge the finished session's Fisher and weights into the accumulated quadratic."""
        fisher = estimate_fisher(model, loader, device, self.fisher_batches)
        for name, parameter in model.named_parameters():
            if name not in fisher:
                continue
            theta = parameter.detach().clone()
            if name in self.fisher:
                total = self.fisher[name] + fisher[name]
                self.anchor[name] = (
                    self.fisher[name] * self.anchor[name] + fisher[name] * theta
                ) / total
                self.fisher[name] = total
            else:
                self.fisher[name], self.anchor[name] = fisher[name], theta

    def state_dict(self) -> dict:
        return {
            "fisher": {k: v.cpu() for k, v in self.fisher.items()},
            "anchor": {k: v.cpu() for k, v in self.anchor.items()},
        }

    def load_state_dict(self, state: dict, device: torch.device) -> None:
        self.fisher = {k: v.to(device) for k, v in state["fisher"].items()}
        self.anchor = {k: v.to(device) for k, v in state["anchor"].items()}


def train_session(
    cfg: dict, model: torch.nn.Module, loader: DataLoader, ewc: Optional[EWC], device: torch.device
) -> None:
    """Train the model in place on one session's loader."""
    if cfg["optimizer"] not in _OPTIMIZERS:
        names = sorted(_OPTIMIZERS)
        raise ValueStop(
            f"optimizer is {cfg['optimizer']!r}. It must be one of {', '.join(names)}, "
            f"for example --set optimizer={names[0]}."
        )
    # torch does not declare a length for a Dataset.
    check_one_batch(
        len(loader.dataset),  # type: ignore[arg-type]
        cfg["batch_size"],
        "the session",
        "batch_size",
        "the session would take no step",
        "lower batch_size or train on more clips",
    )
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = _OPTIMIZERS[cfg["optimizer"]](
        parameters, lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    for epoch in range(cfg["epochs"]):
        running, batches = 0.0, 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = contrastive_loss(model, batch, device)
            # The penalty reads the fp32 weights directly, so it stays outside autocast.
            total = loss + ewc.penalty(model) if ewc is not None else loss
            scaler.scale(total).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            batches += 1
        print(f"  epoch {epoch + 1}/{cfg['epochs']}  loss {running / batches:.4f}", flush=True)


def run_trajectory(cfg: dict, method: str, tasks: List[int], device: torch.device) -> List[Path]:
    """Train the sessions in order, chaining each checkpoint into the next.

    Starting above task 1 resumes from the previous task's checkpoint and, for EWC, its
    accumulated state, so a trajectory can be continued or repaired one task at a time.
    """
    seed_everything(cfg["seed"])
    plan = SessionPlan(cfg["benchmark"], cfg["data_root"], cfg["seed"])
    plan.record(class_order_file(cfg["output_root"]))
    first = tasks[0]
    if first == 1:
        model = load_init_model(cfg, device)
    else:
        model = load_checkpoint(checkpoint_path(cfg["output_root"], method, first - 1), device)
    set_trainable(model)
    ewc = EWC(cfg["ewc_lambda"], cfg["fisher_batches"]) if method == "ewc" else None
    if ewc is not None and first > 1:
        previous = checkpoint_path(cfg["output_root"], method, first - 1).with_name(EWC_STATE)
        ewc.load_state_dict(load_blob(previous), device)

    written = []
    for task in tasks:
        dataset = ClipDataset(plan.train_triples(task), plan.prompts_seen(task), augment=True)
        loader = make_loader(
            dataset,
            cfg["batch_size"],
            shuffle=True,
            drop_last=True,
            num_workers=cfg["num_workers"],
            seed=cfg["seed"],
        )
        print(
            f"[{method}] task {task}/{plan.num_sessions}: {len(dataset)} clips of "
            f"{plan.sessions[task - 1]}",
            flush=True,
        )
        train_session(cfg, model, loader, ewc, device)
        if ewc is not None:
            ewc.consolidate(model, loader, device)
        out = checkpoint_path(cfg["output_root"], method, task)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out)
        if ewc is not None:
            torch.save(ewc.state_dict(), out.with_name(EWC_STATE))
        print(f"[{method}] task {task}: wrote {out}", flush=True)
        written.append(out)
    return written
