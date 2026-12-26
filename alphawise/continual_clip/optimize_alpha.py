"""Fused CLIP checkpoints with their coefficient files.

``fixed_blend`` materializes a constant-alpha blend of the two endpoints with no fitting (the
fixed blend of the paper at alpha 0.5 in :mod:`alphawise.continual_cls`), and
``_write_fusion_outputs`` writes the fused weights of any blend together with alpha.npy,
alpha_stats.json, and learned_alphas.pth.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..naming import ALPHAS_FILE
from .interpolate import CLIPTensorWiseInterpolation


def fixed_blend(
    endpoint_un: str,
    endpoint_reg: str,
    alpha: float,
    out_dir: str,
    cfg: dict,
    device: str | torch.device,
) -> Path:
    """Materialize a constant blend at ``alpha`` with no fitting.

    ``alpha`` may be exactly 0 or 1 (the pure endpoints). The module is built at 0.5 and
    every beta is then set directly, using a saturating +/-40 logit at the endpoints, whose
    sigmoid is 1.0 exactly and 0.0 to within 1e-17, rather than passing 0/1 through the logit.
    """
    import math

    model = CLIPTensorWiseInterpolation(endpoint_un, endpoint_reg, init_alpha=0.5, device=device)
    if alpha >= 1.0:
        logit = 40.0
    elif alpha <= 0.0:
        logit = -40.0
    else:
        logit = math.log(alpha / (1.0 - alpha))
    for name in model.beta:
        model.beta[name].data.fill_(logit)
    return _write_fusion_outputs(
        model,
        cfg,
        endpoint_un,
        endpoint_reg,
        out_dir,
        kind=f"wiseft_alpha_{alpha}",
        extra={"fixed_alpha": alpha},
    )


def _write_fusion_outputs(
    model: CLIPTensorWiseInterpolation,
    cfg: dict,
    endpoint_un: str,
    endpoint_reg: str,
    out_dir: str | Path,
    *,
    kind: str,
    extra: dict[str, float] | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.save(
        {"model_state_dict": model.materialize(), "kind": kind}, out_dir / "model_weights.pth"
    )

    alphas = {name: alpha.detach() for name, alpha in model.alphas().items()}
    order = [n for n, _ in model.theta_reg.named_parameters()]
    np.save(out_dir / "alpha.npy", np.array([float(alphas[n]) for n in order], dtype=np.float32))
    report = model.alpha_report()
    (out_dir / "alpha_stats.json").write_text(json.dumps(report, indent=2))
    torch.save(
        {
            "beta": model.beta.state_dict(),
            "alphas": {k: float(v) for k, v in alphas.items()},
            "report": report,
            "endpoints": {"plastic_un": str(endpoint_un), "stable_reg": str(endpoint_reg)},
            "kind": kind,
            **(extra or {}),
        },
        out_dir / ALPHAS_FILE,
    )
    print(
        f"wrote fusion outputs to {out_dir} (kind={kind}, {model.num_coefficients()} coeffs)",
        flush=True,
    )
    return out_dir / "model_weights.pth"
