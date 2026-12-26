"""Flat configuration for the class-incremental audio benchmark.

The scheme is that of :mod:`alphawise.continual_clip.config`. A flat dict of defaults is
overlaid by YAML files and then by ``--set key=value`` overrides, each of which may only name
a declared key, so a misspelled key raises an error.
``configs/continual_audio_urbansound8k.yaml`` sets every value of the benchmark and holds the
paper's settings (Appendix J), which the built-in defaults below do not. The defaults differ
from it in ``init_checkpoint``, ``epochs``, ``memory_size``, and ``current_draw``, so a run of
the paper passes that file with ``--config``. A run is one process on one device with no
registry, so a flat document keeps the whole run visible at once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from ..continual_clip.config import load_flat_config, parse_overrides

DEFAULTS: dict[str, Any] = {
    "benchmark": "urbansound8k",  # urbansound8k, or smoke for the generated corpus
    "data_root": "data/continual_audio",
    "output_root": "results/continual_audio_urbansound8k",
    # null: the backbone the factory composes from the assets. A path: that state dict,
    # the paper's phase-0 bootstrap in the shipped config (see continual_audio/train.py).
    "init_checkpoint": None,
    "seed": 42,
    "num_workers": 8,
    # training, per session
    "batch_size": 32,
    "epochs": 10,
    "optimizer": "adam",  # adam | adamw
    "lr": 1.0e-5,
    "weight_decay": 0.0,
    "amp": False,
    # EWC
    "ewc_lambda": 1000.0,
    "fisher_batches": 50,
    # coefficient fit
    "memory_size": 200,
    "current_draw": 100,
    "alpha_batch_size": 32,
    "alpha_lr": 1.0e-3,
    "alpha_epochs": 50,
    "init_alpha": 0.5,
    # evaluation
    "eval_batch_size": 64,
}


def load_config(*yaml_paths: str | Path | None, overrides: Mapping[str, Any] | None = None) -> dict:
    """Return ``DEFAULTS`` overlaid with each YAML file and then with the overrides. Raise a
    ``KeyStop`` for an undeclared key."""
    return load_flat_config(DEFAULTS, *yaml_paths, overrides=overrides)


__all__ = ["DEFAULTS", "load_config", "parse_overrides"]
