"""The single supported way to construct the backbone.

AudioCLIP's constructor takes roughly twenty arguments, and getting the vision
arguments wrong silently yields a ModifiedResNet backbone with a different
parameter set instead of the ViT-B/32 one the paper uses. Every call site in this
repository therefore goes through :func:`build_audioclip`.

The audio encoder always uses GroupNorm (``layernorm_audio=True``). BatchNorm is not
an option, because its running statistics have no meaningful semantics across continual
phases, and interpolating affine parameters whose paired statistics differ between
two checkpoints is not well defined.
"""

import os

from .audioclip import AudioCLIP
from ..utils.paths import asset

EMBED_DIM = 512
VISION_PATCH_SIZE = 32
VISION_WIDTH = 768
VISION_LAYERS = 12

#: The number of interpolation coefficients, one per parameter tensor of this backbone. It
#: equals ``fusion.expected_coefficients`` of ``configs/fusion/_base.yaml``, the count that a
#: fit checks, and ``tests/paper/test_backbone.py`` checks it together with the split below.
NUM_COEFFICIENTS = 499
COEFFICIENTS_PER_BRANCH = {"image": 152, "text": 149, "audio": 195, "temperature": 3}


def build_audioclip(checkpoint: str | os.PathLike[str] | None = None) -> AudioCLIP:
    """Build the backbone: ViT-B/32 image and text encoders and an ESResNeXt-FBSP audio encoder
    with GroupNorm.

    ``checkpoint`` is loaded strictly, and only after the audio encoder has been
    converted to GroupNorm, so a mismatch surfaces as an error rather than as
    silently untouched weights.
    """
    return AudioCLIP(
        embed_dim=EMBED_DIM,
        vision_patch_size=VISION_PATCH_SIZE,
        vision_width=VISION_WIDTH,
        vision_layers=VISION_LAYERS,
        multilabel=False,
        pretrained=str(checkpoint) if checkpoint is not None else False,
        clip_model_pth=str(asset("ViT_CLIP.pt")),
        layernorm_audio=True,
    )


#: The top-level names of the text encoder, which CLIP keeps beside ``visual``, not under a
#: name of its own.
TEXT_NAMES = (
    "token_embedding",
    "positional_embedding",
    "transformer",
    "ln_final",
    "text_projection",
)


def branch_of(key: str) -> str:
    """Return the branch of a checkpoint key, for coefficient bookkeeping.

    A branch is the encoder that the key belongs to (``image``, ``text``, or ``audio``), or
    ``temperature`` for a temperature scalar. Any other key, which only a backbone of another
    layout would hold, returns ``other``.
    """
    if key.startswith("visual"):
        return "image"
    if key.startswith("audio"):
        return "audio"
    if key.startswith("logit_scale"):
        return "temperature"
    if key.startswith(TEXT_NAMES):
        return "text"
    return "other"
