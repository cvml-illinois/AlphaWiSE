"""Reading and writing the per-phase checkpoint blob.

One blob shape is used by every method: model, optimizer, and scheduler state plus the
epoch and the epoch's mean loss, with an open ``extras`` slot for whatever a method needs
to carry across a phase boundary (EWC's Fisher, DER's projection head, and so on).

A DDP save prefixes every key with ``module.``, and an EWC checkpoint written through a
wrapper module prefixes every key with ``base.``. Loading strips one such prefix, so a
checkpoint with either prefix loads into a plain backbone.
"""

import os
from collections.abc import Mapping
from typing import Any

import torch
from torch.optim.lr_scheduler import LRScheduler

from .checks import check_file
from .dist import unwrap

_PREFIXES = ("module.", "base.")


def strip_prefixes(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Drop one leading ``module.`` or ``base.`` when every key carries it.

    A wrapper puts its prefix on every key. Where only some keys start with one, it is part
    of the backbone's own names, a submodule called ``base`` for example, and stays.
    """
    for prefix in _PREFIXES:
        if state_dict and all(key.startswith(prefix) for key in state_dict):
            return {key[len(prefix) :]: value for key, value in state_dict.items()}
    return dict(state_dict)


def load_blob(
    path: str | os.PathLike[str], map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    """Load a checkpoint file. A blob holds only tensors and Python primitives (state dicts,
    the EWC Fisher, the epoch and its loss), so it loads under ``weights_only=True``."""
    check_file(
        path,
        "the checkpoint",
        "Run the command that writes it first, or correct the setting that names it.",
    )
    return torch.load(path, map_location=map_location, weights_only=True)


def model_state_of(blob: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    """Return the model weights inside a blob, or the blob itself when it is a bare state dict.

    This package writes them as a bare state dict or under ``model_state_dict``. Checkpoints of
    other code often hold them under ``state_dict``, which is read as well.
    """
    for entry in ("model_state_dict", "state_dict"):
        if isinstance(blob, Mapping) and isinstance(blob.get(entry), Mapping):
            return blob[entry]
    return blob


def load_model_state(
    model: torch.nn.Module,
    path: str | os.PathLike[str],
    strict: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load weights from ``path`` into ``model`` and return the full blob for the caller, which
    may still want the optimizer state out of it."""
    blob = load_blob(path, map_location)
    unwrap(model).load_state_dict(strip_prefixes(model_state_of(blob)), strict=strict)
    return blob


def save_phase_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    path: str | os.PathLike[str],
    epoch: int,
    avg_loss: float | None,
    extras: Mapping[str, Any] | None = None,
) -> str | os.PathLike[str]:
    """Write the canonical blob. The caller guards for rank 0, and this function writes
    unconditionally."""
    blob = {
        "epoch": epoch,
        "model_state_dict": unwrap(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "avg_epoch_loss": avg_loss,
    }
    if extras:
        blob.update(extras)
    torch.save(blob, path)
    return path
