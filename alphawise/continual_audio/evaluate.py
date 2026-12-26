"""Zero-shot audio-to-text classification over the classes seen so far.

After session ``t`` a checkpoint is scored on the test clips of every session ``k <= t``
against the prompts of all classes of sessions ``1..t``, with the paper's ranking code,
:func:`alphawise.eval.retrieval.audio_to_text`. Every class prompt is encoded once by the
text encoder, every clip by the audio encoder, and a clip's prediction is the prompt with the
highest similarity under the audio-text temperature ``logit_scale_at``. R@1 on
single-label clips is top-1 accuracy. One CSV row per (method, train_task, eval_task)
carries ``n_test`` and ``acc``. The seen-class accuracy after session ``t`` is the
``n_test``-weighted mean of its rows, the accuracy over the union of the test clips of
sessions ``1..t``.

The rows are written and summarized by :mod:`alphawise.continual_cls.metrics`, the results
format of every class-incremental benchmark: per method, ``last``, the seen-class accuracy
after the final session, which covers all classes, and ``avg``, the mean over ``t`` of the
seen-class accuracy after session ``t``.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence

import torch

from ..continual_clip.stages import class_order_file
from ..eval import retrieval
from ..eval.runner import load_checkpoint
from ..models.audioclip import AudioCLIP
from .datasets import ClipDataset, SessionPlan, make_loader
from .train import checkpoint_path


def evaluate_checkpoint(
    model: AudioCLIP,
    plan: SessionPlan,
    task: int,
    cfg: dict,
    device: str | torch.device,
    method: str,
) -> List[dict]:
    """Return the rows of one checkpoint trained through ``task``, which score every session's
    test clips so far against the prompts of every class seen so far."""
    prompts = plan.prompts_seen(task)
    rows = []
    for eval_task in range(1, task + 1):
        dataset = ClipDataset(plan.test_triples(eval_task), prompts, augment=False)
        loader = make_loader(
            dataset,
            cfg["eval_batch_size"],
            shuffle=False,
            drop_last=False,
            num_workers=cfg["num_workers"],
            seed=cfg["seed"],
        )
        score = retrieval.audio_to_text(model, loader, dataset, device)
        rows.append(
            {
                "method": method,
                "train_task": task,
                "eval_task": eval_task,
                "n_test": len(dataset),
                "acc": score.r_at_1,
            }
        )
        print(
            f"  [{method}] task {task} on session {eval_task}: acc {score.r_at_1:.4f} "
            f"({len(dataset)} clips, {len(prompts)} classes)",
            flush=True,
        )
    return rows


def evaluate_methods(
    cfg: dict, methods: Iterable[str], tasks: Sequence[int], device: str | torch.device
) -> List[dict]:
    plan = SessionPlan(cfg["benchmark"], cfg["data_root"], cfg["seed"])
    plan.record(class_order_file(cfg["output_root"]))
    rows = []
    for method in methods:
        for task in tasks:
            model = load_checkpoint(checkpoint_path(cfg["output_root"], method, task), device)
            rows.extend(evaluate_checkpoint(model, plan, task, cfg, device, method))
    return rows
