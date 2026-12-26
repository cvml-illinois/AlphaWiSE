"""Reader of the coefficient file a tensor-wise fit writes, one alpha per parameter tensor.

``python -m alphawise.fusion.fit`` and the tensor-wise fits of ``experiments/`` write
``learned_alphas.pth`` with the coefficient logits under ``"beta"``, one per backbone
parameter tensor, keyed by the parameter name with ``#`` in place of ``.``. The figure of
the coefficient profile, the variance decomposition, and the agreement of two fits all read
it through :func:`read_alphas`, so the sigmoid is applied once and in one place.

Importing this module costs the standard library only. The module imports torch when a file
is read, and the path helpers, which load PyYAML, when a file is located.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from ..naming import ALPHAS_FILE
from ..utils.checks import FileNotFoundStop, ValueStop, check_file

if TYPE_CHECKING:
    from ..config import Config

#: One coefficient per parameter tensor of the shipped backbone, the count the coefficient
#: profile expects. It mirrors ``alphawise.models.factory.NUM_COEFFICIENTS``, which cannot be
#: imported here without pulling the torchvision-backed model stack into the analysis modules.
NUM_COEFFICIENTS = 499


def _sigmoid(logit: float) -> float:
    """Return the numerically stable sigmoid of ``logit``, in plain floats."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    scaled = math.exp(logit)
    return scaled / (1.0 + scaled)


def alphas_files(cfg: Config, method: str, class_order: str, phases: Iterable[int]) -> list[Path]:
    """Return the coefficient file of each of ``phases`` of the fused run a registry entry names.

    The fit writes it beside the phase's fused checkpoint, so it is :data:`ALPHAS_FILE` in
    the folder of that checkpoint: ``<root>/phase_<phase>/``, or the folder of the entry's
    ``path`` template when the entry declares one. The function raises an error when the
    registry does not hold the entry, when the entry names no location, when its template gives
    several phases one file or one folder, and when a coefficient file is not found.
    """
    from ..utils.checks import ValueStop
    from ..utils.paths import check_phase_template, checkpoint_dir, registry_row

    phases = list(phases)
    key, entry = registry_row(cfg, method, class_order)
    root, path = entry.get("root"), entry.get("path")
    check_phase_template(path, phases, f"{key}.path")
    files = [checkpoint_dir(root, phase, path) / ALPHAS_FILE for phase in phases]
    if len(set(files)) < len(set(phases)):
        raise ValueStop(
            f"{key}.path is {str(path)!r}, which keeps the checkpoints of the phases "
            f"{sorted(set(phases))} in one folder, and a folder holds one {ALPHAS_FILE}; give "
            f"each phase a folder of its own, or read one phase at a time"
        )
    for phase, file in zip(phases, files):
        if not file.is_file():
            raise FileNotFoundStop(
                f"{key}: no coefficient file at {file}, beside the entry's phase-{phase} "
                f"checkpoint, where the fit writes it; {key}.root or {key}.path names another "
                f"location"
            )
    return files


def read_alphas(path: str | Path, expected_count: int | None = None) -> dict[str, float]:
    """Return one coefficient file as ``{"#"-encoded parameter name: alpha}``.

    The logits under ``"beta"`` go through the sigmoid once. The file's ``"alphas"`` entry
    holds the same coefficients after the sigmoid, and only its length is used, so no
    coefficient is squashed twice. Every value the fitters write is a tensor or a Python
    primitive, so the file loads under ``weights_only=True``.
    :func:`alphawise.fusion.blend.decode_name` turns a key into the parameter name.

    Only a tensor-wise fit is read, one scalar logit per parameter tensor. A fit with tied
    coefficients is refused. The granularity ablation writes its ``granularity``, and its
    ``"alphas"`` name every tensor while ``"beta"`` holds one logit per group. An element-wise
    fit, whose logits are not scalars, is refused as well, and so is a file with another number
    of coefficients when ``expected_count`` is given.
    """
    import torch

    path = check_file(
        path,
        "the coefficient file",
        "Run the command that writes it first, or correct the path.",
    )
    stored = torch.load(path, map_location="cpu", weights_only=True)
    if "beta" not in stored:
        raise ValueError(f"{path}: no 'beta' logits; file holds {sorted(stored)}")
    betas = stored["beta"]
    granularity = stored.get("granularity", "tensor")
    tensors = len(stored.get("alphas", betas))
    scalars = all(getattr(value, "numel", lambda: 1)() == 1 for value in betas.values())
    if granularity != "tensor" or len(betas) != tensors or not scalars:
        raise ValueError(
            f"{path}: not a tensor-wise fit (granularity {granularity!r}, {tensors} tensors and "
            f"{len(betas)} logits, which are {'' if scalars else 'not '}scalars); a fit with tied "
            "or element-wise coefficients has no coefficient per tensor to read"
        )
    if expected_count is not None and len(betas) != expected_count:
        raise ValueStop(
            f"{path}: {len(betas)} coefficients, expected {expected_count}, one "
            "per parameter tensor, so the file is the fit of another model. Read the "
            "coefficient file of a fit of this model."
        )
    return {key: _sigmoid(float(value)) for key, value in betas.items()}
