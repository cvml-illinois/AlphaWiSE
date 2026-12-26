"""CLIP's image encoder against a frozen zero-shot head, the model every stage trains or scores.

This is the class-incremental recipe of MagMax (ECCV 2024) and the patching recipe of Ilharco
et al. it inherits. The classifier is the pretrained text encoder's embeddings of
``"a photo of a {class name}."`` for one class list, kept frozen, and only the image encoder
is trained, with cross-entropy over that list. The logits are CLIP's scaled cosine
similarities, so the cross-entropy is the image-to-text InfoNCE over the class prompts (the
paper's I->T objective), and the text encoder and the temperature keep their pretrained
values in every checkpoint. Which classes the head holds is the only thing that changes
between stages: the current task's classes in training, the classes present in the fitting
set when the coefficients are fitted, and every class seen so far at evaluation.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn

from ..continual_clip.model import tokenize

#: CLIP's ImageNet zero-shot template, the only text the benchmark uses.
TEMPLATE = "a photo of a {}."


def prompt(class_name: str) -> str:
    return TEMPLATE.format(class_name)


class ZeroShotClassifier(nn.Module):
    """A CLIP and the normalized embeddings of ``prompts`` as its frozen head.

    ``forward(image, target)`` returns the cross-entropy loss, and its signature is the one that
    the training loop, the EWC Fisher estimate, and the coefficient fit share. ``logits`` is what
    evaluation ranks. The head is encoded once, on the CLIP's device, by the text encoder as
    loaded.
    """

    def __init__(self, clip: nn.Module, prompts: Iterable[str]):
        super().__init__()
        self.clip = clip
        self.register_buffer("head", self._encode_head(clip, prompts), persistent=False)

    @staticmethod
    @torch.no_grad()
    def _encode_head(clip: nn.Module, prompts: Iterable[str]) -> torch.Tensor:
        tokens = tokenize(list(prompts)).to(next(clip.parameters()).device)
        # encode_text reads as a tensor too, as logits explains below.
        feats = clip.encode_text(tokens).float()  # type: ignore[operator]
        return feats / feats.norm(dim=-1, keepdim=True)

    def freeze_text_tower(self) -> None:
        """Leave only the image encoder trainable. The text encoder and the temperature keep their
        values."""
        for name, param in self.clip.named_parameters():
            param.requires_grad_(name.startswith("visual."))

    def logits(self, image: torch.Tensor) -> torch.Tensor:
        # torch types an attribute that a Module does not declare as Tensor | Module, so a method of
        # the wrapped CLIP reads as a tensor.
        feats = self.clip.encode_image(image)  # type: ignore[operator]
        feats = feats / feats.norm(dim=-1, keepdim=True)
        # The same typing applies to logit_scale and to the head buffer.
        return self.clip.logit_scale.exp() * feats @ self.head.t()  # type: ignore[operator]

    def forward(self, image: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(self.logits(image), target)
