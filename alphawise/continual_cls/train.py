"""Sequential fine-tuning of the image encoder over the task sequence, with or without EWC.

Training follows the MagMax class-incremental recipe. At task k the classifier is the frozen
zero-shot head of the task's classes
(:class:`alphawise.continual_cls.model.ZeroShotClassifier`), only the image encoder is
trained, and the loss is cross-entropy over the task's classes. The optimizer is AdamW with
cosine decay, and training uses mixed precision on CUDA. The two trajectories differ in
nothing but the penalty and Fisher bookkeeping of :class:`alphawise.continual_clip.ewc.EWC`,
whose Fisher is the diagonal empirical Fisher of that cross-entropy on the task just finished,
accumulated over tasks.

Weights carry over from task to task and are never reset. Task 1 starts from the pretrained
backbone. Each task writes ``<output_root>/<method>/task_<k>/model_weights.pth`` holding the
raw CLIP state dict (so :func:`alphawise.continual_clip.model.build_clip` reloads it), whose
text encoder and temperature are the pretrained ones, plus the EWC snapshots the next task
resumes from.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import torch
from torch.utils.data import DataLoader

from ..continual_clip.ewc import EWC
from ..continual_clip.model import build_clip
from ..continual_clip.stages import EWC_STATE
from ..continual_clip.train import build_optimizer
from ..utils.checks import FileNotFoundStop, check_file, check_one_batch
from ..utils.seed import seed_everything, worker_init_fn
from .datasets import Benchmark, ImageSet
from .model import ZeroShotClassifier, prompt


def task_checkpoint(output_root: str | Path, method: str, task: int) -> Path:
    return Path(output_root) / method / f"task_{task}" / "model_weights.pth"


def _to_device(
    batch: Sequence[torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    image, target = batch
    return image.to(device, non_blocking=True), target.to(device, non_blocking=True)


def train_task(
    cfg: dict,
    bench: Benchmark,
    tasks: Sequence[Sequence[int]],
    task: int,
    *,
    resume_ckpt: Optional[str],
    ewc: Optional[EWC],
    device: torch.device,
) -> Path:
    """Train one task from ``resume_ckpt`` (the pretrained backbone if None) and write its
    checkpoint. The EWC object, when given, contributes its penalty during training and
    estimates a fresh snapshot on this task at the end."""
    method, seed = cfg["method"], cfg["seed"]
    seed_everything(seed)

    classes = tasks[task - 1]
    model = ZeroShotClassifier(
        build_clip(resume_ckpt).to(device), [prompt(bench.classes[c]) for c in classes]
    )
    model.freeze_text_tower()
    # The snapshots are stored next to the previous task's checkpoint, and the pretrained backbone
    # carries none.
    if ewc is not None and task > 1:
        # run_trajectory passes a checkpoint to every task after the first.
        state_path = check_file(
            Path(resume_ckpt).with_name(EWC_STATE),  # type: ignore[arg-type]
            f"the EWC state of task {task - 1}",
            f"Task {task} of the ewc trajectory takes the penalty of every earlier task from "
            f"this file, and without it the task would train as plain fine-tuning under the "
            f"name ewc. Put the file back beside the checkpoint of task {task - 1}, or train "
            f"the trajectory again from task 1.",
        )
        ewc.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=True))

    dataset = ImageSet(
        bench.train,
        bench.train.indices_of(classes),
        classes,
        train=True,
        resolution=cfg["resolution"],
    )
    check_one_batch(
        len(dataset),
        cfg["batch_size"],
        f"task {task}: the training set",
        "batch_size",
        "the task would take no step and its checkpoint would be the weights it started from",
        "lower batch_size or train on more images",
    )
    workers = cfg["num_workers"]
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        worker_init_fn=worker_init_fn(seed),
    )
    print(
        f"[task {task}] {len(dataset)} train images over {len(classes)} classes, method={method}",
        flush=True,
    )

    optimizer = build_optimizer(
        model, name=cfg["optimizer"], lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg["epochs"] * len(loader))
    )
    use_amp = device.type == "cuda" and cfg["amp"]
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    for epoch in range(cfg["epochs"]):
        running, nb = 0.0, 0
        for batch in loader:
            image, target = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = model(image, target)
            penalty = ewc.penalty(model, device) if ewc is not None else 0.0
            scaler.scale(loss + penalty).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += float(loss.detach())
            nb += 1
        # The penalty is a tensor whenever ewc is set, which is the condition of this clause.
        print(
            f"  epoch {epoch + 1}/{cfg['epochs']} loss {running / max(1, nb):.4f}"
            + (f" penalty {float(penalty.detach()):.4f}" if ewc is not None else ""),  # type: ignore[union-attr]
            flush=True,
        )

    if ewc is not None:
        fisher_loader = DataLoader(
            dataset,
            batch_size=cfg["batch_size"],
            shuffle=True,
            drop_last=True,
            num_workers=workers,
            worker_init_fn=worker_init_fn(seed),
        )
        ewc.estimate_and_snapshot(model, fisher_loader, device, _to_device)

    out = task_checkpoint(cfg["output_root"], method, task)
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "model_state_dict": model.clip.state_dict(),
        "task": task,
        "classes": classes,
        "method": method,
        "seed": seed,
    }
    torch.save(blob, out)
    # The snapshots grow with the task count, so they are kept out of the weights file that
    # every later stage reloads.
    if ewc is not None:
        torch.save(ewc.state_dict(), out.with_name(EWC_STATE))
    print(f"[task {task}] wrote {out}", flush=True)
    return out


def run_trajectory(
    cfg: dict,
    bench: Benchmark,
    tasks: Sequence[Sequence[int]],
    task_ids: Sequence[int],
    device: torch.device,
) -> list[Path]:
    """Train ``task_ids`` (consecutive) in order, chaining each checkpoint into the next.

    The EWC object persists across tasks, so that its snapshots accumulate. The sequential
    fine-tuning trajectory passes ``ewc=None`` throughout. Task 1 starts from the pretrained
    backbone, a later first task from the same method's previous checkpoint.
    """
    method = cfg["method"]
    ewc = (
        EWC(scaling=cfg["ewc_lambda"], fisher_batches=cfg["fisher_batches"])
        if method == "ewc"
        else None
    )
    first = task_ids[0]
    if first == 1:
        resume = cfg["backbone_checkpoint"]
    else:
        resume = task_checkpoint(cfg["output_root"], method, first - 1)
        if not resume.is_file():
            raise FileNotFoundStop(
                f"task {first} resumes from the checkpoint of task {first - 1}, which was not "
                f"found at {resume}. Task numbers run from 1 to {cfg['num_tasks']}. Name the "
                f"earlier tasks in --tasks as well, or read another run with --set "
                f"output_root=<folder>."
            )
    written = []
    for task in task_ids:
        resume = train_task(
            cfg,
            bench,
            tasks,
            task,
            resume_ckpt=str(resume) if resume else None,
            ewc=ewc,
            device=device,
        )
        written.append(resume)
    return written
