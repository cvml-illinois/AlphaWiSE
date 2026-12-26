"""Elastic Weight Consolidation for the CLIP image encoder of :mod:`alphawise.continual_cls`.

The penalty is a diagonal-Fisher quadratic pull toward earlier optima, added to the training
loss as a term rather than through a wrapper module. The protocol:

* **When the Fisher is estimated:** at the *end* of each task, on that task's own training
  loader, at the weights the task converged to. Those weights are the optimum being
  protected, so the estimate is taken there and not at the start of the next task.
* **How many samples:** ``fisher_batches`` minibatches of the task's loader, or the whole
  task if it is smaller. The Fisher is the mean squared gradient over the batches seen.
* **Accumulation across tasks:** after task j the pair (anchor_j, Fisher_j) is appended to a
  list, and at task k the penalty sums every earlier pair,
  ``sum_{j<k} sum_i F_{j,i} (theta_i - theta*_{j,i})^2``. Set ``accumulate=False`` to keep
  only the most recent pair instead.
* **How earlier optima are stored:** each anchor is a full copy of the trainable weights at
  the end of its task. :meth:`EWC.state_dict` holds every pair, and the training loop saves it
  next to the task checkpoint, so a later task resumes it instead of re-estimating.

A floor keeps parameters the estimate never touched from being pinned to zero importance,
and a ceiling stops a few huge Fisher entries from dominating the whole penalty.
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils.checks import ValueStop


class EWC:
    """Accumulated diagonal-Fisher EWC penalty over a CLIP backbone.

    The object holds a list of (anchor, fisher) snapshots and computes the quadratic penalty
    for the current weights. Estimation and snapshotting are explicit calls the training loop
    makes at task boundaries, so this class carries no loop or optimizer knowledge.
    """

    def __init__(
        self,
        *,
        scaling: float | str = 1000.0,
        fisher_batches: int = 200,
        fisher_eps: float = 1e-8,
        fisher_clamp_max: float = 1e4,
        accumulate: bool = True,
    ):
        # A strength handed over as text or as an integer is held as the float it means.
        self.scaling = float(scaling)
        self.fisher_batches = fisher_batches
        self.fisher_eps = fisher_eps
        self.fisher_clamp_max = fisher_clamp_max
        self.accumulate = accumulate
        self.snapshots: list[dict] = []

    @torch.no_grad()
    def _trainable(self, model: nn.Module) -> dict[str, torch.Tensor]:
        return {n: p for n, p in model.named_parameters() if p.requires_grad}

    def estimate_and_snapshot(
        self,
        model: nn.Module,
        loader: DataLoader,
        device: torch.device,
        collate_to_inputs: Callable[
            [Sequence[torch.Tensor], torch.device], tuple[torch.Tensor, torch.Tensor]
        ],
    ) -> None:
        """Estimate the Fisher diagonal on ``loader`` and append an (anchor, Fisher) snapshot.

        ``collate_to_inputs(batch, device)`` turns a raw loader batch into the ``(image,
        target)`` the model's forward takes. It is injected so that this file never imports the
        dataset layer. The method is called once, at the end of a task.
        """
        anchor = {n: p.detach().clone() for n, p in self._trainable(model).items()}
        fisher = {n: torch.zeros_like(p) for n, p in anchor.items()}

        was_training = model.training
        model.eval()
        seen = 0
        for batch in loader:
            if seen >= self.fisher_batches:
                break
            image, target = collate_to_inputs(batch, device)
            model.zero_grad(set_to_none=True)
            loss = model(image, target)
            loss.backward()
            for name, param in model.named_parameters():
                if name in fisher and param.grad is not None:
                    fisher[name] += param.grad.detach().square()
            seen += 1
        for value in fisher.values():
            value /= max(1, seen)
            value.add_(self.fisher_eps).clamp_(max=self.fisher_clamp_max)
        model.zero_grad(set_to_none=True)
        model.train(was_training)

        snapshot = {
            "anchor": {k: v.cpu() for k, v in anchor.items()},
            "fisher": {k: v.cpu() for k, v in fisher.items()},
        }
        if self.accumulate:
            self.snapshots.append(snapshot)
        else:
            self.snapshots = [snapshot]

    def penalty(self, model: nn.Module, device: torch.device) -> torch.Tensor:
        """Return the accumulated quadratic penalty for the model's current weights.

        The penalty is zero when no snapshot exists yet (task 1), so the first task is plain
        fine-tuning in both trajectories.
        """
        if not self.snapshots:
            return torch.zeros((), device=device)
        named = dict(model.named_parameters())
        total = torch.zeros((), device=device)
        for snapshot in self.snapshots:
            anchor, fisher = snapshot["anchor"], snapshot["fisher"]
            for name, param in named.items():
                if name in fisher:
                    f = fisher[name].to(device)
                    a = anchor[name].to(device)
                    total = total + (f * (param - a).pow(2)).sum()
        return self.scaling * total

    def state_dict(self) -> dict:
        return {"scaling": self.scaling, "accumulate": self.accumulate, "snapshots": self.snapshots}

    def load_state_dict(self, state: dict) -> None:
        """Take over the snapshots of ``state``, the state a run saved after an earlier task.

        The strength stays the one this object was built with. A state saved under another
        strength raises a ``ValueStop``, because its snapshots were trained against under the
        stored strength, and a trajectory holds one strength from its first task on. The strength
        is the only entry of ``state`` that is compared, and ``snapshots`` is taken over as it is.
        """
        stored = state.get("scaling", self.scaling)
        if stored != self.scaling:
            raise ValueStop(
                f"the EWC state was saved with the strength ewc_lambda at {stored!r}, and this "
                f"run is configured with {self.scaling!r}. The earlier tasks of the trajectory "
                f"were trained under the stored value, so continue with it, or train the "
                f"trajectory from task 1 under the new value in another output folder."
            )
        self.snapshots = state.get("snapshots", [])
