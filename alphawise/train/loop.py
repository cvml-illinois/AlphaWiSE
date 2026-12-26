"""The one per-phase training loop.

A continual-learning method differs from plain fine-tuning in three places: the extra loss
terms it adds, the modules it owns besides the backbone, and what it does at the phase
boundary. All three are :class:`~alphawise.train.methods.base.ContinualMethod` callbacks.
Everything else, DDP setup, parameter groups, optimizer and schedule, the epoch loop, and
checkpointing, is implemented here once.

:func:`run_phase` trains one phase: the phase-0 bootstrap from the pretrained backbone, or
an incremental phase 1..7 from the checkpoint it is given. Data is injected, not imported.
The caller passes a built ``train_loader``, which keeps the loop testable without a
dataset and keeps the dataset layer free to change independently.
"""

import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import torch
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader, DistributedSampler

from ..config import Config
from ..utils import dist
from ..utils.checkpoint import load_model_state, save_phase_checkpoint
from ..utils.checks import ValueStop, check_file
from ..utils.seed import seed_everything
from .methods.base import Batch, ContinualMethod, PhaseContext, StepOutput


@dataclass
class LoopConfig:
    """Everything the loop needs that a method does not decide.

    Defaults match ``configs/base.yaml`` (SGD 5e-5 with an exponential decay of 0.96 over
    30 epochs). EWC and DER change the optimizer in their method configs, and C-CLIP
    freezes the backbone in its own ``before_phase``, which runs after :func:`apply_freeze`.
    """

    epochs: int = 30
    #: "full" trains everything, "partial" trains only the audio path, "text" freezes the
    #: transformer blocks of the text encoder.
    freeze: str = "full"
    optimizer: str = "sgd"
    lr: float = 5e-5
    momentum: float = 0.9
    weight_decay: float = 5e-4
    nesterov: bool = True
    betas: Tuple[float, float] = (0.9, 0.999)
    #: When set, the temperature scalars get their own group at this learning rate
    #: and no weight decay.
    scale_group_lr: Optional[float] = None
    scheduler_gamma: float = 0.96
    find_unused_parameters: bool = True
    broadcast_buffers: bool = False
    static_graph: bool = False
    ddp_backend: str = "nccl"
    ddp_timeout_s: int = 7200
    cudnn_benchmark: bool = True
    checkpoint_filename: str = "model_weights_epoch_{epoch}.pth"
    resume_strict: bool = True
    #: None leaves every RNG unseeded (see alphawise.utils.seed).
    seed: Optional[int] = None

    @classmethod
    def from_config(cls, cfg: Config, *, seed: Optional[int] = None) -> "LoopConfig":
        """Flatten a resolved config document into loop settings.

        The config groups these by concern (optimizer, scheduler, freeze, ddp) because
        that is how a reader thinks about them, while the loop wants them flat. This is
        the single place the two shapes meet, so no call site hand-picks keys.
        """
        freeze = "full"
        if cfg["train.freeze.partial_training"]:
            freeze = "partial"
        elif cfg["train.freeze.text_freeze"]:
            freeze = "text"
        scale_group = cfg["train.optimizer.scale_group"]
        return cls(
            epochs=cfg["train.epochs"],
            freeze=freeze,
            optimizer=cfg["train.optimizer.name"],
            lr=cfg["train.optimizer.lr"],
            momentum=cfg["train.optimizer.momentum"],
            weight_decay=cfg["train.optimizer.weight_decay"],
            nesterov=cfg["train.optimizer.nesterov"],
            betas=tuple(cfg["train.optimizer.betas"]),
            scale_group_lr=scale_group["lr"] if scale_group["enabled"] else None,
            scheduler_gamma=cfg["train.scheduler.gamma"],
            find_unused_parameters=cfg["train.ddp.find_unused_parameters"],
            broadcast_buffers=cfg["train.ddp.broadcast_buffers"],
            static_graph=cfg["train.ddp.static_graph"],
            ddp_backend=cfg["train.ddp.backend"],
            ddp_timeout_s=cfg["train.ddp.timeout_s"],
            seed=seed,
        )

    def checkpoint_path(self, checkpoint_dir: str | os.PathLike[str]) -> str:
        """Return the file :func:`run_phase` writes under ``checkpoint_dir`` when a phase ends."""
        return os.path.join(checkpoint_dir, self.checkpoint_filename.format(epoch=self.epochs))


def apply_freeze(model: torch.nn.Module, config: LoopConfig) -> None:
    """Set ``requires_grad`` according to the freeze policy."""
    if config.freeze not in ("full", "partial", "text"):
        raise ValueError(f"unknown freeze policy {config.freeze!r}")

    for parameter in model.parameters():
        parameter.requires_grad = config.freeze != "partial"
    if config.freeze == "text":
        # torch types an attribute that a Module does not declare as Tensor | Module, here and below.
        for parameter in model.transformer.parameters():  # type: ignore[union-attr]
            parameter.requires_grad = False
    elif config.freeze == "partial":
        for parameter in model.audio.parameters():  # type: ignore[union-attr]
            parameter.requires_grad = True
        # The image-text temperature stays frozen. Only the two audio ones adapt.
        model.logit_scale_ai.requires_grad = True
        model.logit_scale_at.requires_grad = True


def _temperature_group(model: torch.nn.Module, config: LoopConfig) -> list[dict[str, Any]]:
    """Split the trainable parameters into a body group and a group of the temperature scalars."""
    scales: list[torch.nn.Parameter]
    body: list[torch.nn.Parameter]
    scales, body = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (scales if "logit_scale" in name else body).append(parameter)
    return [
        {"params": body, "lr": config.lr},
        {"params": scales, "lr": config.scale_group_lr, "weight_decay": 0.0},
    ]


def _partial_group(model: torch.nn.Module, config: LoopConfig) -> list[dict[str, Any]]:
    """Return two parameter groups: the audio path, and the filter bank with the two audio
    temperatures, which gets no weight decay."""
    # torch types an attribute that a Module does not declare as Tensor | Module.
    undecayed = list(model.audio.fbsp.parameters()) + [model.logit_scale_ai, model.logit_scale_at]  # type: ignore[union-attr]
    undecayed_ids = {id(p) for p in undecayed}
    body = [p for p in model.parameters() if p.requires_grad and id(p) not in undecayed_ids]
    return [{"params": body}, {"params": undecayed, "weight_decay": 0.0}]


def build_param_groups(model: torch.nn.Module, config: LoopConfig) -> list[dict[str, Any]]:
    """Return the optimizer's parameter groups for this freeze policy.

    A partial-training phase always uses its own two-group split, so ``scale_group_lr`` has
    no effect there. The temperatures are already in the undecayed group.
    """
    if config.freeze == "partial":
        return _partial_group(model, config)
    if config.scale_group_lr is not None:
        return _temperature_group(model, config)
    return [{"params": [p for p in model.parameters() if p.requires_grad]}]


def build_optimizer(
    param_groups: list[dict[str, Any]], config: LoopConfig
) -> torch.optim.Optimizer:
    """Return the optimizer the config names. SGD and AdamW are the only two the paper uses.

    The values here are group defaults. A parameter group that carries its own ``lr`` or
    ``weight_decay`` keeps that value.
    """
    builders = {
        "sgd": lambda: torch.optim.SGD(
            param_groups,
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
            nesterov=config.nesterov,
        ),
        "adamw": lambda: torch.optim.AdamW(
            param_groups,
            lr=config.lr,
            betas=config.betas,
            weight_decay=config.weight_decay,
        ),
    }
    if config.optimizer not in builders:
        names = sorted(builders)
        raise ValueStop(
            f"train.optimizer.name is {config.optimizer!r}. It must be one of "
            f"{', '.join(names)}, for example --set train.optimizer.name={names[0]}."
        )
    return builders[config.optimizer]()


def print_epoch(epoch: int, phase: int, metrics: dict[str, float]) -> None:
    """Print one line per epoch with the epoch mean of every loss term (the default logger)."""
    parts = [f"Epoch Num: {epoch}", f"Epoch Loss: {metrics['epoch_loss']:.6f}"]
    parts += [f"{key}: {value:.6f}" for key, value in metrics.items() if key != "epoch_loss"]
    print(" | ".join(parts), flush=True)


def _train_batch(
    ctx: PhaseContext,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    method: ContinualMethod,
    raw_batch: Sequence[Any],
) -> dict[str, float]:
    """Take one optimization step and return the per-term scalars for logging."""
    optimizer.zero_grad()
    batch = Batch.collate(raw_batch, ctx.device)
    (features, logits), base_loss = model(**batch.as_kwargs())
    if base_loss.ndim > 0:
        base_loss = base_loss.mean()
    out = StepOutput(features=features, logits=logits, loss=base_loss)

    terms = method.loss_terms(ctx, batch, out)
    total = base_loss if method.uses_base_loss else torch.zeros((), device=base_loss.device)
    for value in terms.values():
        total = total + value

    total.backward()
    optimizer.step()

    scalars = {"epoch_loss": float(total.detach()), "base_loss": float(base_loss.detach())}
    # A term is a tensor, or a plain number when nothing entered it.
    scalars.update(
        {
            name: float(value.detach() if torch.is_tensor(value) else value)
            for name, value in terms.items()
        }
    )
    return scalars


def run_phase(
    model: torch.nn.Module,
    train_loader: DataLoader,
    checkpoint_dir: str | os.PathLike[str],
    config: Optional[LoopConfig] = None,
    method: Optional[ContinualMethod] = None,
    sampler: Optional[DistributedSampler] = None,
    *,
    phase: int,
    class_order: str = "forward",
    resume_ckpt: Optional[str | os.PathLike[str]] = None,
    log: Optional[Callable[[int, int, dict[str, float]], None]] = None,
    device: Optional[Union[torch.device, str]] = None,
) -> dict[str, Any]:
    """Train one continual-learning phase and write its checkpoint.

    Args:
        model: an unwrapped backbone on any device. The loop moves and wraps it.
        train_loader: this phase's DataLoader.
        checkpoint_dir: existing directory for this phase's checkpoint.
        config: :class:`LoopConfig`.
        method: the method. Defaults to plain sequential fine-tuning.
        sampler: the loader's DistributedSampler, so each epoch can be reshuffled.
        phase: 0 for the shared bootstrap, 1..7 for an incremental phase.
        resume_ckpt: the checkpoint to start from, normally the previous phase's (the
            bootstrap for phase 1), or None to start from the pretrained backbone. A path
            that is not a file raises a ``FileNotFoundStop``.
        log: ``(epoch, phase, metrics) -> None``, called on the master rank only.

    The function returns the last epoch's metrics plus the path of the checkpoint that was
    written.
    """
    config = config or LoopConfig()
    method = method or ContinualMethod()
    log = log or print_epoch
    seed_everything(config.seed)
    torch.backends.cudnn.benchmark = config.cudnn_benchmark
    device = device or dist.setup(backend=config.ddp_backend, timeout_s=config.ddp_timeout_s)
    if resume_ckpt:
        # A start that is named and missing must not fall back to the weights the model has.
        check_file(
            resume_ckpt,
            f"the start checkpoint of phase {phase}",
            "Name a file that exists, or pass no start to train from the model as given.",
        )

    if dist.is_master():
        # torch does not declare a length for a Dataset.
        print(
            f"=== {method.name} | {class_order} | phase {phase} | "
            f"{len(train_loader.dataset)} training samples | "  # type: ignore[arg-type]
            f"start = {resume_ckpt or 'pretrained backbone'} ===",
            flush=True,
        )

    model = model.to(device)
    blob = None
    if resume_ckpt:
        blob = load_model_state(
            model, resume_ckpt, strict=config.resume_strict, map_location=device
        )

    apply_freeze(model, config)
    ctx = PhaseContext(
        config=config,
        model=model,
        train_loader=train_loader,
        device=device,
        checkpoint_dir=checkpoint_dir,
        phase=phase,
        class_order=class_order,
        resume_blob=blob,
    )
    method.before_phase(ctx)

    owned = {name: module.to(device) for name, module in method.modules().items()}
    param_groups = build_param_groups(model, config)
    param_groups += [
        {"params": list(module.parameters()), "lr": config.lr} for module in owned.values()
    ]
    # Every phase starts a fresh optimizer and schedule. Only the weights, and whatever a
    # method reads from the resume blob, cross a phase boundary.
    optimizer = build_optimizer(param_groups, config)
    scheduler = ExponentialLR(optimizer, gamma=config.scheduler_gamma)

    model = dist.wrap(
        model,
        find_unused_parameters=config.find_unused_parameters,
        broadcast_buffers=config.broadcast_buffers,
        static_graph=config.static_graph,
    )
    for name, module in owned.items():
        setattr(method, name, dist.wrap(module))

    metrics = {}
    for epoch in range(config.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()

        totals: defaultdict[str, float] = defaultdict(float)
        batches = 0
        for raw_batch in train_loader:
            for name, value in _train_batch(ctx, model, optimizer, method, raw_batch).items():
                totals[name] += value
            batches += 1
        scheduler.step()

        metrics = {name: value / max(1, batches) for name, value in totals.items()}
        if dist.is_master():
            log(epoch + 1, phase, metrics)

    method.before_save(ctx)
    checkpoint_path = config.checkpoint_path(checkpoint_dir)
    if dist.is_master():
        extras = dict(method.checkpoint_extras(ctx))
        extras.update(
            {
                f"{name}_state_dict": dist.unwrap(getattr(method, name)).state_dict()
                for name in owned
            }
        )
        save_phase_checkpoint(
            model,
            optimizer,
            scheduler,
            checkpoint_path,
            epoch=config.epochs,
            avg_loss=metrics.get("epoch_loss"),
            extras=extras,
        )
    dist.barrier()
    method.after_phase(ctx)

    return {"metrics": metrics, "checkpoint": checkpoint_path}
