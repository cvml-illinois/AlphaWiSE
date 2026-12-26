"""Checkpoint reading shared by the data-free merges and the model soups.

These merges and soups read their inputs as plain state dicts, and the task-vector merges
(MagMax, task arithmetic, TIES-Merging) measure each endpoint from the shared phase-0
bootstrap of the class order, the checkpoint every trajectory starts from.
"""

from __future__ import annotations

from alphawise.eval.runner import registry_entry, resolve_checkpoint
from alphawise.naming import BOOTSTRAP_METHOD, BOOTSTRAP_PHASE
from alphawise.utils.checkpoint import load_blob, model_state_of, strip_prefixes
from alphawise.utils.checks import FileNotFoundStop


def load_state_dict(path) -> dict:
    """Return the model weights of one checkpoint, whatever wrapper the file holds them in."""
    return strip_prefixes(model_state_of(load_blob(path)))


def load_bootstrap(cfg) -> dict:
    """Return the phase-0 bootstrap of the configured class order.

    The checkpoint is read as the evaluation reads its registry entry. With a null filename,
    the entry resolves to a plain ``model_weights.pth`` when the folder holds one and to the
    checkpoint of the highest epoch otherwise.
    """
    entry = registry_entry(cfg, BOOTSTRAP_METHOD, cfg["continual.class_order"])
    path = resolve_checkpoint(entry, BOOTSTRAP_PHASE)
    if path is None:
        raise FileNotFoundStop(
            f"no phase-{BOOTSTRAP_PHASE} bootstrap under "
            f"{entry.path or entry.root}, the registry's bootstrap entry. Train one with "
            f"python -m alphawise.train --method {BOOTSTRAP_METHOD}, or point that entry at the "
            f"folder that holds it."
        )
    return load_state_dict(path)
