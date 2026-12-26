"""C-CLIP: LoRA adapters plus contrastive knowledge consolidation.

The method has two ingredients. LoRA wraps the transformer MLP projections and the audio
encoder's final linear layer. The backbone itself stays frozen for the duration of the
phase, apart from the audio filter bank and the three temperatures, and the low-rank
updates carry the adaptation. At the phase boundary they are merged into the base weights
with coefficient ``merge_alpha`` and the wrappers are stripped, leaving a plain backbone
checkpoint that loads like any other method's.

CKC replaces an L2 or KL pull with a contrastive one. The per-sample embeddings of the new
model, each passed through a small projector and then concatenated, are aligned to the
frozen old model's concatenated embeddings by a bidirectional InfoNCE. That is an
objective of the same kind as the training loss rather than one that fights it.

This method does its own freezing in :meth:`CCLIPMethod.before_phase`, which the loop calls
after its freeze policy, so the policy has no effect on what C-CLIP trains.
"""

import copy
import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Batch, ContinualMethod, PhaseContext, StepOutput, freeze

#: Attributes that name a wrappable Linear: the two transformer MLP projections and the
#: audio encoder's output layer. `out_proj` inside nn.MultiheadAttention is deliberately
#: excluded, because MHA reads `out_proj.weight` directly instead of calling the submodule,
#: so a wrapper there raises AttributeError at the first forward.
LORA_TARGETS = ("c_fc", "c_proj", "fc")


class LoRALinear(nn.Module):
    """A frozen Linear plus a trainable rank-``rank`` update."""

    def __init__(
        self, base: nn.Linear, rank: int = 16, lora_alpha: float = 32, dropout: float = 0.1
    ):
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.scaling = lora_alpha / rank
        # The loop moves the backbone to its device before the method wraps it, so the adapters
        # are created on the device of the base weight. DDP rejects a module split across devices.
        like: dict[str, Any] = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(torch.zeros(rank, base.in_features, **like))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, **like))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B stays zero so the wrapped layer starts out exactly equal to the base layer.
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = (self.dropout(x) @ self.lora_A.t()) @ self.lora_B.t()
        return self.base(x) + update * self.scaling

    @torch.no_grad()
    def merge(self, alpha: float) -> None:
        """Add ``alpha`` times the adapter into the base weight and reset the adapter.

        Zeroing A and B afterwards keeps merging idempotent, so a second call adds nothing.
        """
        delta = (self.lora_B @ self.lora_A) * (self.scaling * alpha)
        self.base.weight.add_(delta.to(self.base.weight.dtype))
        self.lora_A.zero_()
        self.lora_B.zero_()


def apply_lora(
    model: nn.Module, rank: int = 16, lora_alpha: float = 32, dropout: float = 0.1
) -> int:
    """Freeze the model, wrap every targetable Linear, and return the number wrapped."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    wrapped = 0
    for parent in list(model.modules()):
        if isinstance(parent, nn.MultiheadAttention):
            continue
        for attribute in LORA_TARGETS:
            child = getattr(parent, attribute, None)
            if isinstance(child, nn.Linear):
                setattr(
                    parent,
                    attribute,
                    LoRALinear(child, rank=rank, lora_alpha=lora_alpha, dropout=dropout),
                )
                wrapped += 1
    return wrapped


def merge_lora(model: nn.Module, alpha: float) -> int:
    """Merge every adapter into its base layer and remove the wrappers, in place."""
    merged = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge(alpha)
            merged += 1
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, name, child.base)
    return merged


class CKCProjector(nn.Module):
    """A projector that links the new and old feature spaces without forcing them to coincide."""

    def __init__(self, dim: int = 512, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def ckc_loss(
    new_features: Sequence[torch.Tensor],
    old_features: Sequence[torch.Tensor],
    projector: nn.Module,
    tau: float,
) -> torch.Tensor:
    """Return the bidirectional InfoNCE between projected new and raw old concatenated embeddings.

    The projector runs once on the three modalities stacked along the batch, which is the same
    row-wise map as three calls, because a DDP-wrapped module should see one forward per
    iteration.
    """
    projected = projector(torch.cat(list(new_features), dim=0)).split(
        new_features[0].size(0), dim=0
    )
    new = F.normalize(torch.cat(projected, dim=-1), dim=-1)
    old = F.normalize(torch.cat(list(old_features), dim=-1), dim=-1)
    targets = torch.arange(new.size(0), device=new.device)
    return 0.5 * (
        F.cross_entropy(new @ old.t() / tau, targets)
        + F.cross_entropy(old @ new.t() / tau, targets)
    )


class CCLIPMethod(ContinualMethod):
    """C-CLIP: LoRA adaptation plus a ``ckc_lambda``-weighted contrastive consolidation.

    The added term is the bidirectional InfoNCE of :func:`ckc_loss` between the projected new
    embeddings and the frozen old model's, at temperature ``ckc_tau``. What crosses a phase
    boundary is only the merged backbone. The adapters are merged in at ``merge_alpha`` in
    :meth:`before_save`, and the CKC projector, like the adapters, is reinitialized in the
    next phase. The method does its own freezing, after the loop's freeze policy has run.
    """

    name = "cclip"

    #: The temperatures, which train on top of the adapters. ``before_phase`` also unfreezes
    #: the audio filter bank.
    UNFROZEN = ("logit_scale", "logit_scale_ai", "logit_scale_at")

    def __init__(
        self,
        lora_rank: int = 16,
        lora_alpha: float = 32,
        lora_dropout: float = 0.1,
        merge_alpha: float = 0.5,
        ckc_lambda: float = 1.0,
        ckc_tau: float = 0.07,
        projector_hidden: int | None = None,
    ):
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.merge_alpha = merge_alpha
        self.ckc_lambda = ckc_lambda
        self.ckc_tau = ckc_tau
        self.projector_hidden = projector_hidden
        self.teacher: nn.Module | None = None
        self.ckc_projector: nn.Module | None = None

    def before_phase(self, ctx: PhaseContext) -> None:
        """Snapshot the teacher, inject the adapters, then unfreeze the temperatures and FBSP.

        The loop applies its freeze policy before this call, so what C-CLIP trains is
        decided here.
        """
        # The teacher must be copied before LoRA injection, so it stays a plain backbone.
        self.teacher = freeze(copy.deepcopy(ctx.model)).to(ctx.device)
        apply_lora(
            ctx.model, rank=self.lora_rank, lora_alpha=self.lora_alpha, dropout=self.lora_dropout
        )
        for name in self.UNFROZEN:
            getattr(ctx.model, name).requires_grad = True
        # torch types an attribute that a Module does not declare as Tensor | Module, here and below.
        for parameter in ctx.model.audio.fbsp.parameters():  # type: ignore[union-attr]
            parameter.requires_grad = True
        dim = ctx.model.embed_dim
        self.ckc_projector = CKCProjector(dim, self.projector_hidden or dim)  # type: ignore[arg-type]

    def modules(self) -> dict[str, nn.Module]:
        # The training loop calls before_phase, which sets the projector, before it asks for the
        # modules.
        return {"ckc_projector": self.ckc_projector}  # type: ignore[dict-item]

    def loss_terms(
        self, ctx: PhaseContext, batch: Batch, out: StepOutput
    ) -> dict[str, torch.Tensor]:
        """Return the CKC term, applied to every batch of every phase, the first one included.

        At phase 1 the teacher is the shared bootstrap, so the term is a pull toward the
        bootstrap model rather than toward a model that C-CLIP has adapted.
        """
        with torch.no_grad():
            # The training loop calls before_phase, which sets the teacher, before the first step.
            (old_features, _), _ = self.teacher(**batch.as_kwargs())  # type: ignore[misc]
        # before_phase sets the projector together with the teacher.
        loss = ckc_loss(out.features, old_features, self.ckc_projector, self.ckc_tau)  # type: ignore[arg-type]
        return {"ckc_loss": self.ckc_lambda * loss}

    def before_save(self, ctx: PhaseContext) -> None:
        """Merge the LoRA adapters into the weights before the checkpoint is saved, so that the
        checkpoint contains a plain model."""
        merged = merge_lora(ctx.model, self.merge_alpha)
        print(f"merged {merged} LoRA adapters at alpha={self.merge_alpha}", flush=True)
