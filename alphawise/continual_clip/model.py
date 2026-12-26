"""OpenAI CLIP backbone of the class-incremental image benchmarks.

This is the image-text counterpart of :mod:`alphawise.models.factory`. The AudioCLIP factory
builds a tri-modal backbone of 499 parameter tensors, a count that the fit checks through
``fusion.expected_coefficients``. This module builds the two-modality OpenAI CLIP instead
(ViT-B/16 by default, ViT-L/14 through a checkpoint path), and the interpolation module
derives the coefficient count from the checkpoint, because each CLIP architecture has its
own tensor set.

Two decisions are load-bearing:

* **fp32, always.** OpenAI ships CLIP weights in fp16 and the vendored ``build_model``
  converts to fp16 before loading. Continual fine-tuning, EWC's Fisher, and weight-space
  interpolation all need fp32, because fp16 blending loses precision and many fp16 ops
  have no CPU kernel. The model is therefore upcast to fp32 immediately after construction.
* **the same architecture for every trajectory.** Every continual trajectory and both
  fusion endpoints are built here from the same pretrained checkpoint, so their parameter
  names and shapes correspond and direct weight-space interpolation is valid.

The vendored OpenAI CLIP (``alphawise.models.clip``) is reused for the module definition
and the BPE tokenizer, and nothing about CLIP is reimplemented here.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn

from ..models.clip.clip import tokenize as clip_tokenize
from ..models.clip.model import build_model
from ..models.factory import TEXT_NAMES
from ..utils.checkpoint import load_blob, model_state_of, strip_prefixes
from ..utils.paths import asset

#: Default asset basename for the pretrained backbone, OpenAI's ViT-B/16 checkpoint, fetched
#: by ``python scripts/fetch_assets.py ViT-B-16.pt`` and resolved through ``ALPHAWISE_ASSETS``
#: like every other asset.
CLIP_ASSET = "ViT-B-16.pt"

#: The token context length every OpenAI CLIP uses.
CONTEXT_LENGTH = 77


def _load_raw_state_dict(path: str | Path) -> dict:
    """Return the state dict of a checkpoint, whether it is a TorchScript archive or a plain dict.

    OpenAI distributes its CLIP checkpoints as JIT ScriptModules, while the checkpoints this
    package writes are plain tensor state dicts, wrapped under ``model_state_dict`` next to
    primitive metadata. Both are accepted so the same loader reads the pretrained backbone
    and every trajectory or fused checkpoint.
    """
    path = str(path)
    try:
        scripted = torch.jit.load(path, map_location="cpu")
        return scripted.state_dict()
    except (RuntimeError, ValueError):
        return strip_prefixes(model_state_of(load_blob(path)))


def build_clip(checkpoint: str | Path | None = None) -> nn.Module:
    """Build an fp32 OpenAI CLIP whose architecture is inferred from ``checkpoint``.

    ``checkpoint`` defaults to the pretrained ViT-B/16 asset, so ``build_clip()`` with no
    argument is the shared initialization every continual trajectory starts from. Passing a
    trajectory or fused checkpoint rebuilds the same architecture and loads those weights.
    The state dict is deep-copied before ``build_model`` because that function pops keys
    from the dict it is given, and the dict is loaded a second time into the fp32 module.
    """
    source = Path(checkpoint) if checkpoint is not None else asset(CLIP_ASSET)
    state_dict = _load_raw_state_dict(source)
    # build_model constructs the network in fp16, so the weights it loads are rounded. Loading
    # them again into the fp32 module makes a checkpoint round-trip exactly.
    model = build_model(copy.deepcopy(state_dict)).float()
    model.load_state_dict(
        {
            k: v
            for k, v in state_dict.items()
            if k not in ("input_resolution", "context_length", "vocab_size")
        }
    )
    return model


def branch_of(key: str) -> str:
    """Return the branch of a checkpoint key, for coefficient bookkeeping.

    The function mirrors :func:`alphawise.models.factory.branch_of` over CLIP's two encoders
    and the single shared temperature. There is no audio encoder here. Any other key, which
    only a backbone of another layout would hold, returns ``other``.
    """
    if key.startswith("visual"):
        return "image"
    if key.startswith("logit_scale"):
        return "temperature"
    if key.startswith(TEXT_NAMES):
        return "text"
    return "other"


def tokenize(texts: str | list[str], context_length: int = CONTEXT_LENGTH) -> torch.Tensor:
    """Tokenize with CLIP's BPE tokenizer, truncating over-long text rather than raising.

    The vendored ``tokenize`` raises on any text longer than the context length. This
    function truncates instead and keeps the end-of-text token in place.
    """
    if isinstance(texts, str):
        texts = [texts]
    try:
        return clip_tokenize(texts, context_length=context_length)
    except RuntimeError:
        from ..models.clip.clip import _get_tokenizer

        tokenizer = _get_tokenizer()
        sot, eot = tokenizer.encoder["<|startoftext|>"], tokenizer.encoder["<|endoftext|>"]
        result = torch.zeros(len(texts), context_length, dtype=torch.long)
        for i, text in enumerate(texts):
            tokens = [sot] + tokenizer.encode(text) + [eot]
            if len(tokens) > context_length:
                tokens = tokens[: context_length - 1] + [eot]
            result[i, : len(tokens)] = torch.tensor(tokens)
        return result
