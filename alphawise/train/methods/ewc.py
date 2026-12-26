"""Elastic Weight Consolidation: a diagonal-Fisher quadratic pull toward the previous phase.

The anchor is the previous phase's weights, snapshotted from the model after the resume
checkpoint is loaded and before any training step. The Fisher diagonal is estimated at those
weights from squared gradients of the contrastive loss on the training loader of the phase
being trained, on each rank from its own shard, as in the paper's Appendix E.

The penalty is added to the loss as a term rather than computed inside a wrapper module
around the backbone, so the checkpoint keys are the backbone's own and every loader reads
an EWC checkpoint like any other method's.
"""

import torch

from .base import Batch, ContinualMethod, PhaseContext, StepOutput


class EWCMethod(ContinualMethod):
    """EWC: the contrastive loss plus ``scaling * sum_i F_i (theta_i - theta*_i)^2``.

    Two pieces of state are fixed when a phase starts: the anchor ``theta*``, which is the
    previous phase's trainable weights, and the Fisher diagonal ``F``, estimated at the anchor
    on the current phase's loader. Both are written into the phase checkpoint. The sum runs
    over the parameters that were trainable when the phase began, so a frozen encoder
    contributes nothing to the penalty. There is no factor 1/2, so ``scaling`` is the whole
    strength.
    """

    name = "ewc"

    def __init__(
        self,
        scaling: float = 0.8,
        fisher_batches: int = 64,
        fisher_eps: float = 1e-3,
        fisher_clamp_max: float = 1e4,
    ):
        self.scaling = scaling
        self.fisher_batches = fisher_batches
        self.fisher_eps = fisher_eps
        self.fisher_clamp_max = fisher_clamp_max
        self.fisher: dict[str, torch.Tensor] = {}
        self.anchor: dict[str, torch.Tensor] = {}

    def before_phase(self, ctx: PhaseContext) -> None:
        """Snapshot the anchor, then estimate the Fisher diagonal for this phase.

        It runs before the loop wraps the model for DDP, so every rank estimates from its own
        shard with no reduction across ranks, and a rerun of the phase estimates again rather
        than reading a file one rank wrote.
        """
        self.anchor = {
            name: parameter.detach().clone()
            for name, parameter in ctx.model.named_parameters()
            if parameter.requires_grad
        }
        self.fisher = self._estimate(ctx)

        # A floor keeps parameters the estimate never touched from being free to move, and
        # the ceiling stops a handful of huge entries from dominating the whole penalty.
        for value in self.fisher.values():
            value.add_(self.fisher_eps).clamp_(max=self.fisher_clamp_max)

    def _estimate(self, ctx: PhaseContext) -> dict[str, torch.Tensor]:
        """Return the squared gradients of the batch-mean loss, summed over at most
        ``fisher_batches`` batches of this rank's loader (fewer when the loader is shorter) and
        divided by the batch size.
        """
        model = ctx.model
        fisher = {name: torch.zeros_like(value) for name, value in self.anchor.items()}
        was_training = model.training
        model.eval()

        batches = iter(ctx.train_loader)
        for _ in range(self.fisher_batches):
            raw = next(batches, None)
            if raw is None:
                break
            batch = Batch.collate(raw, ctx.device)
            _, loss = model(**batch.as_kwargs())
            model.zero_grad(set_to_none=True)
            loss.mean().backward()
            for name, parameter in model.named_parameters():
                if name in fisher and parameter.grad is not None:
                    fisher[name] += parameter.grad.detach().square()

        # The divisor is the loader's per-rank batch size, not the batch count. That is the
        # normalization of the paper's EWC endpoint, and scaling, fisher_eps, and
        # fisher_clamp_max are set on its scale.
        for value in fisher.values():
            value /= ctx.train_loader.batch_size
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        return fisher

    def loss_terms(
        self, ctx: PhaseContext, batch: Batch, out: StepOutput
    ) -> dict[str, float | torch.Tensor]:
        """Return the quadratic penalty for the current weights.

        The batch is ignored. The term is a function of the weights alone and is recomputed every
        step because they move. Parameters the Fisher does not cover, anything added or
        unfrozen since :meth:`before_phase`, are left unpenalized rather than anchored.
        """
        penalty: float | torch.Tensor = 0.0
        for name, parameter in ctx.model.named_parameters():
            if name in self.fisher:
                penalty = (
                    penalty + (self.fisher[name] * (parameter - self.anchor[name]).pow(2)).sum()
                )
        return {"ewc_penalty": self.scaling * penalty}

    def checkpoint_extras(self, ctx: PhaseContext) -> dict[str, dict[str, torch.Tensor]]:
        """Return the Fisher and the anchor, saved with the phase checkpoint for inspection.

        Nothing reads them back. A rerun of the phase estimates the Fisher again.
        """
        return {"ewc_fisher_matrix": self.fisher, "ewc_params": self.anchor}
