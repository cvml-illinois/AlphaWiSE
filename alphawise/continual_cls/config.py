"""Flat configuration for the class-incremental CLIP benchmark.

The scheme is that of :mod:`alphawise.continual_clip.config`. One flat dict of defaults is
overlaid by YAML files and then by ``--set key=value`` overrides that may only name a declared
key, and the result serializes as-is into the run's ``config.json``. The defaults are the
MagMax (ECCV 2024) class-incremental CLIP recipe, so a row produced here is comparable with
that paper's. The shipped ``configs/continual_cls_*.yaml`` state every key and differ from the
defaults only in the benchmark and the output root.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..continual_clip.config import load_flat_config, parse_overrides

DEFAULTS: dict[str, Any] = {
    # benchmark / reproducibility
    "benchmark": "cifar100",  # cifar100 | imagenet_r
    "num_tasks": 10,
    "data_root": "data/continual_cls",
    "output_root": "results/continual_cls_cifar100",
    "seed": 42,
    "resolution": 224,
    "backbone_checkpoint": None,  # None -> the ViT-B/16 asset; a path -> that checkpoint
    # training (image encoder only, frozen zero-shot head, cross-entropy)
    "optimizer": "adamw",
    "lr": 1.0e-5,
    "weight_decay": 0.1,
    "batch_size": 128,
    "epochs": 10,
    "amp": True,
    "num_workers": 8,
    # EWC
    "ewc_lambda": 1.0e6,
    "fisher_batches": 100,
    # fitting set / coefficient fit
    "memory_size": 1000,
    "current_draw": 500,
    "alpha_batch_size": 64,
    "alpha_lr": 1.0e-3,
    "alpha_epochs": 50,
    "init_alpha": 0.5,
    # evaluation
    "eval_batch_size": 256,
}


def load_config(*yaml_paths: str | Path | None, overrides: dict | None = None) -> dict:
    """Return ``DEFAULTS`` overlaid with each YAML file and then with the overrides. Raise a
    ``KeyStop`` for an undeclared key."""
    return load_flat_config(DEFAULTS, *yaml_paths, overrides=overrides)


__all__ = ["DEFAULTS", "load_config", "parse_overrides"]
