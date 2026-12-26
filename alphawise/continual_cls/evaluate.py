"""Class-incremental zero-shot evaluation, identical code for every method.

After task t a checkpoint is scored on the test images of every class seen so far with the
zero-shot head of those classes and no task identity. An image is assigned the seen class
whose prompt embedding is nearest, and accuracy is top-1 over that head. The predictions are
recorded per task, one row for each task's own test subset, all scored against the same
head, so the accuracy over the union of the seen classes is their n_test-weighted mean and
is derived at summary time rather than stored twice. The head and the logits are those of
:class:`alphawise.continual_cls.model.ZeroShotClassifier`, exactly as in training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader

from ..continual_clip.model import build_clip
from .datasets import Benchmark, ImageSet, seen_classes
from .model import ZeroShotClassifier, prompt


def _row(method: str, train_task: int, eval_task: int, correct: torch.Tensor) -> dict:
    return {
        "method": method,
        "train_task": train_task,
        "eval_task": eval_task,
        "n_test": int(correct.numel()),
        "acc": round(float(correct.float().mean()), 6),
    }


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint: str | Path,
    cfg: dict,
    bench: Benchmark,
    tasks: Sequence[Sequence[int]],
    train_task: int,
    device: torch.device,
    method: str,
) -> list[dict]:
    """Score one task-``train_task`` checkpoint over the seen classes, one row per eval_task."""
    seen = seen_classes(tasks, train_task)
    model = ZeroShotClassifier(
        build_clip(checkpoint).to(device), [prompt(bench.classes[c]) for c in seen]
    ).eval()
    indices = bench.test.indices_of(seen)
    loader = DataLoader(
        ImageSet(bench.test, indices, seen, train=False, resolution=cfg["resolution"]),
        batch_size=cfg["eval_batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
    )
    correct = torch.cat(
        [model.logits(image.to(device)).argmax(dim=1).cpu() == target for image, target in loader]
    )
    labels = torch.as_tensor(bench.test.labels[indices])

    rows = []
    for eval_task in range(1, train_task + 1):
        mask = torch.isin(labels, torch.as_tensor(tasks[eval_task - 1]))
        rows.append(_row(method, train_task, eval_task, correct[mask]))
    print(
        f"  [{method}] task {train_task}: acc {float(correct.float().mean()):.4f} over "
        f"{len(seen)} seen classes ({correct.numel()} images)",
        flush=True,
    )
    return rows
