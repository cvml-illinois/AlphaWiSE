"""The optimizer of the class-incremental image benchmark and the writer of its run config."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from ..utils.checks import ValueStop


def build_optimizer(
    model: nn.Module,
    *,
    name: str = "adamw",
    lr: float = 1e-6,
    weight_decay: float = 0.1,
    momentum: float = 0.9,
) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    builders = {
        "adamw": lambda: torch.optim.AdamW(
            params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98), eps=1e-6
        ),
        "sgd": lambda: torch.optim.SGD(
            params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True
        ),
    }
    if name not in builders:
        names = sorted(builders)
        raise ValueStop(
            f"optimizer is {name!r}. It must be one of {', '.join(names)}, "
            f"for example --set optimizer={names[0]}."
        )
    return builders[name]()


def write_run_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cfg, indent=2, sort_keys=True, default=str))
