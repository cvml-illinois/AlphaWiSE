"""Coefficient-tying partitions used by the granularity ablation and the coefficient analysis.

The paper fits one coefficient per parameter tensor (499). The ablation ties coefficients
into coarser groups (one for the whole network; one per block, stage, or module: the 40
groups of Appendix F.5; one per parameter type: the 6 types of Table 7) or splits them into
one per scalar parameter.
"""

import re

from alphawise.models.factory import branch_of

_VIT_BLOCK = re.compile(r"^visual\.transformer\.resblocks\.(\d+)\.")
_TXT_BLOCK = re.compile(r"^transformer\.resblocks\.(\d+)\.")
_AUDIO_STAGE = re.compile(r"^audio\.(layer\d|att\d)\.")

GRANULARITIES = ("global", "layer", "type", "tensor", "element")


def layer_group(name: str) -> str:
    """Return the block, stage, or module a parameter tensor belongs to (40 groups in total)."""
    m = _VIT_BLOCK.match(name)
    if m:
        return f"visual.block{int(m.group(1)):02d}"
    m = _TXT_BLOCK.match(name)
    if m:
        return f"text.block{int(m.group(1)):02d}"
    m = _AUDIO_STAGE.match(name)
    if m:
        return f"audio.{m.group(1)}"
    if name.startswith(("audio.conv1", "audio.bn1", "audio.fbsp")):
        return "audio.stem"
    if name.startswith("audio.fc"):
        return "audio.head"
    if name.startswith(
        ("visual.class_embedding", "visual.conv1", "visual.positional_embedding", "visual.ln_pre")
    ):
        return "visual.embed"
    if name.startswith(("visual.ln_post", "visual.proj")):
        return "visual.head"
    if name in ("token_embedding.weight", "positional_embedding"):
        return "text.embed"
    if name.startswith(("ln_final", "text_projection")):
        return "text.head"
    if name.startswith("logit_scale"):
        return "temperature"
    raise KeyError(
        f"no layer group for parameter {name!r}; the groups follow the parameter "
        "names of the shipped AudioCLIP backbone"
    )


def param_type(name: str) -> str:
    """Return the type of a parameter tensor, one of the six types of Table 7 of the paper."""
    if "attn" in name or name.endswith(("in_proj_weight", "out_proj.weight")):
        return "attn_bias" if name.endswith("bias") else "attn_weight"
    if any(
        t in name for t in ("ln_", ".ln", "bn", "ln_final", "ln_pre", "ln_post")
    ) and name.endswith(("weight", "bias")):
        return "norm"
    if name.endswith("bias"):
        return "bias"
    if name.startswith("logit_scale"):
        return "temperature"
    return "weight"


def group_of(names, granularity: str) -> dict:
    """Map each parameter name to the coefficient group it shares under ``granularity``."""
    if granularity == "global":
        return {n: "global" for n in names}
    if granularity == "layer":
        return {n: layer_group(n) for n in names}
    if granularity == "type":
        return {n: param_type(n) for n in names}
    if granularity in ("tensor", "element"):
        return {n: n for n in names}
    raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")


__all__ = ["GRANULARITIES", "branch_of", "group_of", "layer_group", "param_type"]
