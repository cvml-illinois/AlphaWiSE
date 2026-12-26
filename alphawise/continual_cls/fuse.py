"""The three fused models of each task: the fixed blend, MagMax selection, and AlphaWiSE.

These are the "Fixed blend", "MagMax selection on the N and EWC task vectors", and "AlphaWiSE
(N+EWC)" rows of Table 5 of the paper, each built from the ``ft`` and ``ewc`` checkpoints of
the same task. The fixed blend is :func:`alphawise.continual_clip.optimize_alpha.fixed_blend`
at alpha 0.5 (WiSE-FT). MagMax selection keeps, entry by entry, the larger-magnitude update of
the two task vectors taken from the pretrained CLIP, with no data and no fitting. AlphaWiSE
fits one coefficient per tensor with Adam on the coefficient logits only, both endpoints
frozen, initialized at ``init_alpha``. Its fitting set is a torch Dataset of (image, target)
pairs, and its objective is the cross-entropy of the frozen zero-shot head over the classes
present in that set (the image-to-text InfoNCE over class prompts), computed by running the
head's CLIP functionally over the blended tensors. Every tensor carries a coefficient,
including those of the text encoder. The tensors of the text encoder are identical in both
endpoints, so their coefficients receive no gradient, stay at ``init_alpha``, and blend to the
tensor itself. A fit of two endpoints that differ outside the image encoder raises a
``ValueStop``, because the head would be that of one of them only. All three write
``model_weights.pth`` in the format :func:`build_clip` reads.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
from torch.func import functional_call
from torch.utils.data import DataLoader

from ..continual_clip.interpolate import CLIPTensorWiseInterpolation
from ..continual_clip.model import branch_of, build_clip

# One writer for the fixed blend and the AlphaWiSE model of this benchmark: the weights plus
# alpha.npy, alpha_stats.json, and learned_alphas.pth.
from ..continual_clip.optimize_alpha import _write_fusion_outputs, fixed_blend
from ..continual_clip.stages import report_equal_endpoints
from ..naming import listed
from ..utils.checks import ValueStop, check_one_batch
from ..utils.seed import seed_everything, worker_init_fn
from .model import ZeroShotClassifier

if TYPE_CHECKING:
    from .datasets import ImageSet

#: The fixed WiSE-FT coefficient: the midpoint of the two endpoints.
WISEFT_ALPHA = 0.5


def check_shared_text_tower(
    model: CLIPTensorWiseInterpolation, endpoint_un: str, endpoint_reg: str, task: int
) -> None:
    """Raise a ``ValueStop`` before a fit of two endpoints that differ outside the image encoder.

    The fit scores every blend against one head, which the text encoder of the stability
    endpoint encodes before the first step. With another text encoder in the plastic endpoint
    no text coefficient would get a gradient, and the fused text encoder, a blend of the two,
    would not be the one the image coefficients were fitted against.
    """
    differing = [
        name
        for name, _ in model.base.named_parameters()
        if branch_of(name) != "image"
        and not torch.equal(model.state_dict_un[name], model.state_dict_reg[name])
    ]
    if differing:
        raise ValueStop(
            f"task {task}: the two endpoints differ in {len(differing)} tensor(s) outside the "
            f"image tower ({listed(differing)}): {endpoint_un} and {endpoint_reg}. The fit "
            f"scores every blend against one head, which the text tower of the second "
            f"checkpoint encodes before the first step, so no coefficient of the text tower "
            f"would get a gradient and the fused text tower would not be the one the fit "
            f"scored. The trajectories of this benchmark train the image tower only; fit two "
            f"checkpoints that hold the same text tower and temperature."
        )


def fit_alpha(
    cfg: dict,
    endpoint_un: str,
    endpoint_reg: str,
    dataset: ImageSet,
    prompts: Sequence[str],
    out_dir: str,
    device: str | torch.device,
    *,
    task: int,
) -> Path:
    """Fit the coefficients of ``task`` on ``dataset`` and write the fused checkpoint plus
    alpha artifacts.

    ``prompts`` are the head's class prompts, in the order the dataset's targets index.
    """
    check_one_batch(
        len(dataset),
        cfg["alpha_batch_size"],
        f"task {task}: the fitting set",
        "alpha_batch_size",
        "no coefficient would move and the fused model would be the fixed blend at init_alpha",
        "lower alpha_batch_size or raise memory_size and current_draw",
    )
    seed_everything(cfg["seed"])
    model = CLIPTensorWiseInterpolation(
        endpoint_un, endpoint_reg, init_alpha=cfg["init_alpha"], device=device
    )
    check_shared_text_tower(model, endpoint_un, endpoint_reg, task)
    report_equal_endpoints(model, task)
    # The head is encoded by model.base's text encoder, which both endpoints left pretrained.
    classifier = ZeroShotClassifier(model.base, prompts)
    loader = DataLoader(
        dataset,
        batch_size=cfg["alpha_batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=cfg["num_workers"],
        worker_init_fn=worker_init_fn(cfg["seed"]),
    )

    def loss_under(
        blended: dict[str, torch.Tensor], image: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        params = {f"clip.{name}": value for name, value in blended.items()}
        return functional_call(classifier, params, (image, target))

    def forward(image: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return loss_under(model.blended(), image, target)

    params = list(model.beta.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg["alpha_lr"])

    for epoch in range(cfg["alpha_epochs"]):
        losses = []
        for image, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = forward(image.to(device), target.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if epoch % 10 == 0 or epoch == cfg["alpha_epochs"] - 1:
            print(
                f"  alpha epoch {epoch + 1}/{cfg['alpha_epochs']} loss {np.mean(losses):.4f}",
                flush=True,
            )

    return _write_fusion_outputs(
        model, cfg, endpoint_un, endpoint_reg, out_dir, kind="alphawise", extra=None
    )


def wiseft_blend(
    cfg: dict, endpoint_un: str, endpoint_reg: str, out_dir: str | Path, device: torch.device
) -> Path:
    return fixed_blend(endpoint_un, endpoint_reg, WISEFT_ALPHA, str(out_dir), cfg, device)


def magmax_merge(cfg: dict, endpoint_un: str, endpoint_reg: str, out_dir: str | Path) -> Path:
    """Keep, per parameter, whichever endpoint moved farther from the pretrained CLIP.

    The result is ``theta = theta_0 + select(theta_un - theta_0, theta_reg - theta_0)``, where
    ``select`` takes the entry of larger magnitude, elementwise. No data and no fitting are
    involved. The text encoder's task vectors are zero on both sides, so it comes back pretrained.
    """
    base = build_clip(cfg["backbone_checkpoint"]).state_dict()
    un, reg = build_clip(endpoint_un).state_dict(), build_clip(endpoint_reg).state_dict()
    merged = {}
    for key, theta_0 in base.items():
        if not theta_0.is_floating_point():
            merged[key] = reg[key].clone()
            continue
        d_un, d_reg = un[key] - theta_0, reg[key] - theta_0
        merged[key] = theta_0 + torch.where(d_un.abs() >= d_reg.abs(), d_un, d_reg)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": merged, "kind": "magmax"}, out_dir / "model_weights.pth")
    print(f"wrote magmax merge to {out_dir}", flush=True)
    return out_dir / "model_weights.pth"
