"""The three ways two session checkpoints become one: two data-free, one fitted.

Every variant takes the ``ft`` checkpoint of a session as the plastic endpoint, weighted
by alpha, and the ``ewc`` checkpoint of the same session as the stability endpoint,
weighted by ``1 - alpha``, the paper's orientation.

* ``wiseft``: every tensor at alpha = 0.5, through :func:`alphawise.fusion.blend.blend`,
  the "Fixed blend" row of Table 5 of the paper.
* ``magmax``: MagMax selection on the two task vectors, the "MagMax selection on the N
  and EWC task vectors" row. The task vectors from the shared initialization are compared
  entry by entry, and the larger-magnitude entry is added back to the initialization. The
  merge raises a ``ValueStop`` for an initialization that lacks a tensor of the endpoints.
* ``alphawise``: the paper's tensor-wise coefficients.

The fit reuses the paper's machinery unchanged. :class:`TensorWiseInterpolation`
holds the two frozen endpoints and the trainable logits, and :class:`CoefficientFitter`
with the ``a2t`` objective runs Adam on the logits alone, so the fitting loss is the same
symmetric audio-text InfoNCE the trajectories were trained with (the backbone's summed
directed cross entropies, the ``legacy_audioclip`` normalization). The fitting set is the
class-balanced exemplar memory of the sessions before ``task`` plus a class-balanced draw
of the current session's training clips, read with the deterministic transforms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Mapping

import torch
from torch import Tensor

from ..continual_clip.stages import report_equal_endpoints
from ..fusion.blend import blend
from ..fusion.core import TensorWiseInterpolation
from ..fusion.fit import CoefficientFitter
from ..naming import ALPHAS_FILE, listed
from ..utils.checkpoint import load_blob, model_state_of, strip_prefixes
from ..utils.checks import ValueStop, check_one_batch
from ..utils.seed import seed_everything
from .datasets import ClipDataset, SessionPlan, make_loader
from .train import checkpoint_path, init_state_dict

WISEFT_ALPHA = 0.5


def _state_dict(path: str | Path) -> dict:
    return strip_prefixes(model_state_of(load_blob(path)))


def magmax_merge(
    init: Mapping[str, Tensor], un: Mapping[str, Tensor], reg: Mapping[str, Tensor]
) -> dict:
    """Return, per entry, the larger-magnitude update of the two task vectors added to ``init``.

    ``init`` has to hold every floating-point tensor of the endpoints. For a tensor it lacks
    there is no task vector, and returning the stability endpoint in its place would silently
    turn the merge into that endpoint.
    """
    absent = [
        name for name, stable in reg.items() if stable.is_floating_point() and name not in init
    ]
    if absent:
        raise ValueStop(
            f"the initialization lacks {len(absent)} of the {len(reg)} tensors of the "
            f"endpoints ({listed(absent)}). MagMax compares the two task vectors from the "
            f"initialization both trajectories started from, and has none for a tensor that "
            f"is missing there. Name that checkpoint in init_checkpoint, as a whole state "
            f"dict of the backbone under the names the endpoints use."
        )
    merged = {}
    for name, stable in reg.items():
        base = init.get(name)
        if base is None or not stable.is_floating_point():
            merged[name] = stable.clone()
            continue
        d_un, d_reg = un[name].float() - base.float(), stable.float() - base.float()
        merged[name] = (base.float() + torch.where(d_un.abs() >= d_reg.abs(), d_un, d_reg)).to(
            stable.dtype
        )
    return merged


def merge_tasks(cfg: dict, tasks: Iterable[int], methods: Iterable[str]) -> List[Path]:
    """Write the data-free merges of every requested session."""
    methods = list(methods)
    root = cfg["output_root"]
    init = init_state_dict(cfg) if "magmax" in methods else None
    written = []
    for task in tasks:
        un = _state_dict(checkpoint_path(root, "ft", task))
        reg = _state_dict(checkpoint_path(root, "ewc", task))
        for method in methods:
            if method == "wiseft":
                merged = blend(
                    un,
                    reg,
                    {
                        name: WISEFT_ALPHA
                        for name, value in reg.items()
                        if value.is_floating_point()
                    },
                )
            elif method == "magmax":
                # init is loaded above whenever magmax is among the methods.
                merged = magmax_merge(init, un, reg)  # type: ignore[arg-type]
            else:
                raise ValueStop(
                    f"{method!r} is not a merge method. The merge methods are wiseft and magmax."
                )
            out = checkpoint_path(root, method, task)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(merged, out)
            print(f"[{method}] task {task}: wrote {out}", flush=True)
            written.append(out)
    return written


def fit_task(cfg: dict, task: int, method: str, device: str | torch.device) -> Path:
    """Fit one session's coefficients and write the fused checkpoint and the coefficient file."""
    if method != "alphawise":
        raise ValueStop(f"{method!r} is not a fit method. The fit method is alphawise.")
    seed_everything(cfg["seed"])
    plan = SessionPlan(cfg["benchmark"], cfg["data_root"], cfg["seed"])
    memory, current = plan.fitting_triples(task, cfg["memory_size"], cfg["current_draw"])
    dataset = ClipDataset(memory + current, plan.prompts_seen(task), augment=False)
    check_one_batch(
        len(dataset),
        cfg["alpha_batch_size"],
        f"task {task}: the fitting set",
        "alpha_batch_size",
        "no coefficient would move",
        "lower alpha_batch_size or raise memory_size and current_draw",
    )
    loader = make_loader(
        dataset,
        cfg["alpha_batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=cfg["num_workers"],
        seed=cfg["seed"],
    )
    print(
        f"[{method}] task {task}: {len(memory)} exemplars + {len(current)} current = "
        f"{len(dataset)} clips",
        flush=True,
    )

    root = cfg["output_root"]
    model = TensorWiseInterpolation(
        checkpoint_path(root, "ft", task),
        checkpoint_path(root, "ewc", task),
        init_alpha=cfg["init_alpha"],
        device=device,
    )
    report_equal_endpoints(model, task)
    CoefficientFitter(model, directions="a2t", lr=cfg["alpha_lr"]).run(loader, cfg["alpha_epochs"])

    model.eval()
    out = checkpoint_path(root, method, task)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.materialize(), out)
    report = model.alpha_report()
    torch.save(
        {
            "beta": model.beta.state_dict(),
            "alphas": {name: float(alpha.detach()) for name, alpha in model.alphas().items()},
            "report": report,
            "endpoints": {"plastic": "ft", "stable": "ewc"},
            "task": task,
        },
        out.with_name(ALPHAS_FILE),
    )
    print(
        f"[{method}] task {task}: mean alpha {report['all']['mean']:.3f}, wrote {out}", flush=True
    )
    return out
