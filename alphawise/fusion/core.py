"""Tensor-wise interpolation of two frozen AudioCLIP checkpoints.

Implements Eq. 1 of the paper: for each corresponding parameter tensor, 499 of them in the
shipped backbone,

    theta_p = alpha_p * theta_un_p + (1 - alpha_p) * theta_reg_p,   alpha_p = sigmoid(beta_p)

The invariant every caller relies on: alpha multiplies ``theta_un``, the plastic
endpoint, and ``1 - alpha`` multiplies ``theta_reg``, the stability endpoint. The two
slots are roles, not methods: sequential fine-tuning usually occupies the un slot, but
LwF occupies it when it is paired with EWC. Only the ``beta`` logits, one per tensor, are
trainable; both endpoints stay frozen and are never written back.

The arithmetic and the fittable logits live in :mod:`alphawise.fusion.blend`
(:class:`~alphawise.fusion.blend.TensorWiseBlend`), which knows nothing about AudioCLIP;
this module adds what is AudioCLIP-specific, the endpoint construction and the per-branch
report. The count of 499 is checked when the caller passes ``expected_count``, which every
command that reads ``configs/fusion/_base.yaml`` does through
``fusion.expected_coefficients``. Fitting the coefficients lives in
:mod:`alphawise.fusion.fit`; fixing them at a constant (the WiSE-FT baseline) is the
``fusion.alpha`` path of the same driver, with :mod:`alphawise.fusion.wiseft` as its
one-call form. All of them route through here, so there is exactly one implementation
of the blend.
"""

from pathlib import Path
from typing import Optional, Sequence

import torch

from ..models.factory import COEFFICIENTS_PER_BRANCH, branch_of, build_audioclip

from .blend import TensorWiseBlend, coefficient_report


class TensorWiseInterpolation(TensorWiseBlend):
    """A differentiable blend of two frozen AudioCLIP checkpoints, one coefficient per tensor.

    ``endpoint_un`` is the plastic endpoint, the one alpha multiplies; ``endpoint_reg``
    is the stability endpoint, weighted by ``1 - alpha``. The slots are roles, not
    methods; which trained model sits in which slot is the caller's statement about
    which one should pull the blend toward new behavior. ``theta_un`` and ``theta_reg``
    hold the two endpoints as frozen modules. The only buffer of this architecture is the
    audio window function, a constant identical in both endpoints, so passing it through
    from ``theta_reg`` is exact.
    """

    def __init__(
        self,
        endpoint_un: str | Path,
        endpoint_reg: str | Path,
        *,
        init_alpha: float = 0.5,
        expected_count: Optional[int] = None,
        device: Optional[str | torch.device] = None,
    ):
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        theta_un = build_audioclip(endpoint_un).to(device)
        theta_reg = build_audioclip(endpoint_reg).to(device)
        super().__init__(
            theta_reg,
            theta_un.state_dict(),
            theta_reg.state_dict(),
            init_alpha=init_alpha,
            expected_count=expected_count,
            device=device,
        )
        self.theta_un = theta_un.requires_grad_(False)
        self.theta_reg = theta_reg.requires_grad_(False)

    def forward(
        self,
        audio: Optional[torch.Tensor],
        image: Optional[torch.Tensor],
        text: Optional[Sequence],
        batch_indices: torch.Tensor,
    ) -> tuple:
        """Run the blend without ever materializing it into a module.

        Passing ``None`` for a modality drops the pairs that involve it, which is how the
        objective is restricted to a subset of the retrieval directions.
        """
        return super().forward(audio, image, text, batch_indices)

    @torch.no_grad()
    def alpha_report(self) -> dict:
        """Return coefficient statistics for each encoder, for the temperature scalars, and over
        every tensor."""
        return coefficient_report(self.alphas(), branch_of, COEFFICIENTS_PER_BRANCH)
