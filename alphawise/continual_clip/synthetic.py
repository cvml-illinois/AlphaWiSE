"""A tiny randomly initialized CLIP, so the class-incremental smoke run needs no download.

The checkpoint has the architecture :func:`alphawise.continual_clip.model.build_clip` loads,
with small dimensions, so the smoke run takes the same code path as a ViT-B/16 run. A random
tiny CLIP classifies at chance. The smoke run shows that the stages connect, not results.
"""

from __future__ import annotations

from pathlib import Path

import torch

from ..models.clip.model import CLIP


def make_tiny_clip_checkpoint(
    path: str | Path,
    *,
    resolution: int = 32,
    patch: int = 16,
    width: int = 64,
    layers: int = 2,
    embed_dim: int = 64,
    vocab_size: int = 49408,
    context_length: int = 77,
    seed: int = 0,
) -> Path:
    """Write a tiny randomly initialized ViT CLIP state dict loadable by ``build_clip``.

    ``vocab_size`` must be CLIP's 49408 so the real BPE tokenizer's ids index the embedding.
    Every other dimension is shrunk. The checkpoint is saved as a plain state dict, which
    ``_load_raw_state_dict`` reads directly.
    """
    torch.manual_seed(seed)
    model = CLIP(
        embed_dim=embed_dim,
        image_resolution=resolution,
        vision_layers=layers,
        vision_width=width,
        vision_patch_size=patch,
        context_length=context_length,
        vocab_size=vocab_size,
        transformer_width=width,
        transformer_heads=max(1, width // 64),
        transformer_layers=layers,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path
