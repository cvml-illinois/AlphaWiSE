"""Tensor-wise interpolation of two frozen CLIP checkpoints (Eq. 1 for the CLIP backbone).

This is the CLIP counterpart of :class:`alphawise.fusion.core.TensorWiseInterpolation`. Both
build on :class:`alphawise.fusion.blend.TensorWiseBlend` unchanged and add only what is
backbone-specific: building the two endpoints, and a report over CLIP's encoders. The
coefficient count is that of the checkpoint, since each CLIP architecture has its own tensor
set. For each named parameter tensor,

    theta_p = alpha_p * theta_un_p + (1 - alpha_p) * theta_reg_p,   alpha_p = sigmoid(beta_p)

with ``theta_un`` the plastic endpoint (sequential fine-tuning, weighted by alpha) and
``theta_reg`` the stability endpoint (EWC, weighted by 1 - alpha). alpha_p = 1 recovers
sequential fine-tuning exactly, and alpha_p = 0 recovers EWC exactly. Only the betas are
trainable, and both endpoints stay frozen.
"""

from __future__ import annotations

from pathlib import Path

import torch

from ..fusion.blend import TensorWiseBlend, coefficient_report
from .model import branch_of, build_clip


class CLIPTensorWiseInterpolation(TensorWiseBlend):
    """A differentiable blend of two frozen CLIP checkpoints, one coefficient per tensor.

    ``theta_un`` and ``theta_reg`` hold the two endpoints as frozen modules.
    """

    def __init__(
        self,
        endpoint_un: str | Path,
        endpoint_reg: str | Path,
        *,
        init_alpha: float = 0.5,
        device: str | torch.device | None = None,
    ):
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        theta_un = build_clip(endpoint_un).to(device)
        theta_reg = build_clip(endpoint_reg).to(device)
        super().__init__(
            theta_reg,
            theta_un.state_dict(),
            theta_reg.state_dict(),
            init_alpha=init_alpha,
            device=device,
        )
        self.theta_un = theta_un.requires_grad_(False)
        self.theta_reg = theta_reg.requires_grad_(False)

    def forward(self, image: torch.Tensor, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the blended CLIP logits for a batch, differentiable in beta.

        The result is ``(logits_per_image, logits_per_text)``. The caller computes the loss, so
        the objective is defined in one place.
        """
        return super().forward(image, text)

    @torch.no_grad()
    def alpha_report(self) -> dict:
        """Return the coefficient statistics per branch (image, text, temperature) and over every
        tensor."""
        return coefficient_report(self.alphas(), branch_of, ("image", "text", "temperature"))
