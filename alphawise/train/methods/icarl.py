"""iCaRL: replay of the exemplar memory, with an optional distillation term.

The exemplars are those of the memory the phase loader appends to every incremental phase
(``continual.memory``), so with the default settings the method trains with the backbone's
contrastive loss alone on the replay-augmented phase data, under the optimizer and schedule
of N. ``distillation`` adds iCaRL's binary cross-entropy distillation toward the previous
phase's model.
"""

import copy

import torch
import torch.nn.functional as F

from .base import Batch, ContinualMethod, PhaseContext, StepOutput, freeze


class ICaRLMethod(ContinualMethod):
    """iCaRL: the contrastive loss on the replay-augmented data, plus optional distillation.

    With ``distillation`` on, a frozen copy of the phase k-1 model is taken from
    ``distill_start_phase`` onward, and the added term is ``distill_lambda`` times the binary
    cross-entropy between the student's similarity logits and the teacher's sigmoid scores.
    With it off, nothing crosses a phase boundary beyond the weights.
    """

    name = "icarl"

    def __init__(
        self, distillation: bool = False, distill_lambda: float = 1.0, distill_start_phase: int = 2
    ):
        self.distillation = distillation
        self.distill_lambda = distill_lambda
        self.distill_start_phase = distill_start_phase
        self.teacher: torch.nn.Module | None = None

    def before_phase(self, ctx: PhaseContext) -> None:
        """Freeze a copy of the weights just loaded, the phase k-1 model, when this phase
        distills."""
        # The training loop always gives the phase.
        if self.distillation and ctx.phase >= self.distill_start_phase:  # type: ignore[operator]
            self.teacher = freeze(copy.deepcopy(ctx.model)).to(ctx.device)

    def loss_terms(
        self, ctx: PhaseContext, batch: Batch, out: StepOutput
    ) -> dict[str, float | torch.Tensor]:
        """Return the distillation term, or no term at all when this phase has no teacher."""
        if self.teacher is None:
            return {}
        with torch.no_grad():
            (_, teacher_logits), _ = self.teacher(**batch.as_kwargs())
        # The term is the binary cross-entropy against the teacher's sigmoid scores, as in the
        # multi-label formulation of iCaRL. AudioSet labels overlap, so a softmax target would
        # not fit here even though the training objective itself is contrastive.
        distillation: float | torch.Tensor = 0.0
        for teacher_logit, student_logit in zip(teacher_logits, out.logits):
            if teacher_logit is None or student_logit is None:
                continue
            target = torch.sigmoid(teacher_logit.detach())
            distillation = distillation + F.binary_cross_entropy_with_logits(student_logit, target)
        return {"distill_loss": self.distill_lambda * distillation}
