"""Post-hoc interpolation of two frozen checkpoints, the method this repository ships.

:mod:`~alphawise.fusion.blend` is the portable part: a pure tensor blend over state
dicts that imports only torch and applies to any architecture, with
:class:`~alphawise.fusion.blend.TensorWiseBlend` as its fittable form for any module.
Everything else is the AudioCLIP-specific machinery around it:
:mod:`~alphawise.fusion.core` builds the blend of two AudioCLIP checkpoints,
:mod:`~alphawise.fusion.fit` fits its logits on the fitting set, and
:mod:`~alphawise.fusion.wiseft` is the fixed-coefficient baseline.

Importing this package pulls in torch and nothing heavier, so ``from alphawise.fusion
import TensorWiseBlend`` works on a machine with no AudioCLIP assets and no AudioSet.
"""

from .blend import TensorWiseBlend, blend, sigmoid_alphas

__all__ = ["TensorWiseBlend", "blend", "sigmoid_alphas"]
