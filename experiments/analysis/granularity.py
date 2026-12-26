"""Coefficient granularity ablation: the same fit at five tying patterns (Tables 1, 4, 8 and 9).

The script fits the blend of a fusion config with one coefficient for the whole network
(``global``, the learned WiSE-FT rows), one per block, stage, or module (``layer``, 40
groups), one per parameter type (``type``, 6 groups), one per parameter tensor (``tensor``,
the paper's 499), or one per scalar parameter (``element``). Everything else is the
protocol of :mod:`alphawise.fusion.fit` (the same fitting set, objective, optimizer,
schedule, and initialization), so rows differ only in how coefficients are tied.

    python experiments/analysis/granularity.py --config configs/fusion/normal_ewc.yaml \\
        --granularity layer --out-dir checkpoints/granularity_layer_forward
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from groups import GRANULARITIES, group_of  # noqa: E402

from alphawise.config import load, overrides_from_cli  # noqa: E402
from alphawise.data.audioset import collate_batch  # noqa: E402
from alphawise.data.fusion_memory import FusionMemoryAudioSet  # noqa: E402
from alphawise.data.roots import DataRoots  # noqa: E402
from alphawise.fusion.blend import encode_name  # noqa: E402
from alphawise.fusion.core import TensorWiseInterpolation  # noqa: E402
from alphawise.fusion.fit import (  # noqa: E402
    CoefficientFitter,
    check_distinct_endpoints,
    check_endpoints,
    check_fitting_set,
    check_fused_targets,
    check_fusion_config,
    endpoint_path,
)
from alphawise.naming import SET_HELP  # noqa: E402
from alphawise.utils.checks import (  # noqa: E402
    add_overwrite_option,
    check_whole_numbers,
    run_command,
)
from alphawise.utils.paths import phase_dir  # noqa: E402
from alphawise.utils.seed import seed_everything, worker_init_fn  # noqa: E402


class TiedInterpolation(TensorWiseInterpolation):
    """The paper's blend with the coefficients tied at a chosen granularity.

    ``tensor`` leaves the parent's 499 logits untouched. ``global``, ``layer``, and ``type``
    keep one logit per group and read it for every tensor of the group. ``element`` holds
    one logit per scalar parameter, shaped like the tensor it scales.
    """

    def __init__(
        self,
        endpoint_un,
        endpoint_reg,
        granularity: str,
        *,
        init_alpha=0.5,
        expected_count=None,
        device=None,
    ):
        super().__init__(
            endpoint_un,
            endpoint_reg,
            init_alpha=init_alpha,
            expected_count=expected_count,
            device=device,
        )
        self.granularity = granularity
        names = [name for name, _ in self.theta_reg.named_parameters()]
        self.group_of = group_of(names, granularity)
        logit = math.log(init_alpha / (1.0 - init_alpha))
        if granularity == "element":
            self.beta = nn.ParameterDict(
                {
                    encode_name(name): nn.Parameter(torch.full_like(param, logit))
                    for name, param in self.theta_reg.named_parameters()
                }
            )
        elif granularity != "tensor":
            self.beta = nn.ParameterDict(
                {
                    encode_name(group): nn.Parameter(torch.tensor(logit, device=self.device))
                    for group in sorted(set(self.group_of.values()))
                }
            )

    def alphas(self):
        return {
            name: torch.sigmoid(self.beta[encode_name(group)])
            for name, group in self.group_of.items()
        }

    @torch.no_grad()
    def per_tensor_alpha(self) -> dict:
        """Return the effective coefficient of each tensor that has one.

        For an element-wise fit, it is the mean over the entries of the tensor.
        """
        return {name: float(alpha.mean()) for name, alpha in self.alphas().items() if alpha.numel()}

    @torch.no_grad()
    def alpha_report(self) -> dict:
        values = self.per_tensor_alpha()
        tensor = torch.tensor(list(values.values()))
        coefficients = sum(p.numel() for p in self.beta.parameters())
        return {
            "granularity": self.granularity,
            "coefficients": coefficients,
            "mean": float(tensor.mean()),
            "std": float(tensor.std(unbiased=False)),
            "min": float(tensor.min()),
            "max": float(tensor.max()),
        }


def fit_phase(cfg, phase: int, granularity: str, out_dir: Path, *, device=None) -> Path:
    source, fit = cfg["fusion.source"], cfg["fusion.fit"]
    un, reg = endpoint_path(source, "un", phase), endpoint_path(source, "reg", phase)
    model = TiedInterpolation(
        un,
        reg,
        granularity,
        init_alpha=cfg["fusion.init_alpha"],
        expected_count=cfg.get("fusion.expected_coefficients"),
        device=device,
    )
    check_distinct_endpoints(model, un, reg)
    print(
        f"phase {phase}: {model.alpha_report()['coefficients']} coefficients ({granularity})",
        flush=True,
    )

    seed = seed_everything(cfg["fusion.data.seed"])
    dataset = FusionMemoryAudioSet(
        DataRoots.from_config(cfg, "train"),
        phase,
        class_order=cfg["continual.class_order"],
        memory_size=cfg["fusion.data.memory_size"],
        balancing=cfg["fusion.data.balance_current"],
        classes_per_phase=cfg["continual.classes_per_phase"],
    )
    check_fitting_set(dataset, phase, fit["batch_size"])
    workers = cfg["train.dataloader.num_workers"]
    loader = DataLoader(
        dataset,
        batch_size=fit["batch_size"],
        shuffle=True,
        drop_last=True,
        collate_fn=collate_batch,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        worker_init_fn=worker_init_fn(seed),
    )
    fitter = CoefficientFitter(
        model,
        directions=fit["directions"],
        lr=fit["optimizer"]["lr"],
        loss_normalization=fit["loss_normalization"],
        audio_ttf_term=fit["audio_ttf_term"],
    )
    history = fitter.run(loader, fit["epochs"])

    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    fused = out_dir / cfg["fusion.output.model_filename"]
    torch.save(model.materialize(), fused)
    torch.save(
        {
            "granularity": granularity,
            "beta": {k: v.detach().cpu() for k, v in model.beta.state_dict().items()},
            "group_of": model.group_of,
            "alphas": model.per_tensor_alpha(),
            "report": model.alpha_report(),
            "loss_history": history,
            "endpoints": {"plastic": source["un"]["method"], "stable": source["reg"]["method"]},
            "class_order": cfg["continual.class_order"],
            "objective": fit["directions"],
            "memory_size": cfg["fusion.data.memory_size"],
        },
        out_dir / cfg["fusion.output.alphas_filename"],
    )
    print(f"phase {phase}: wrote {fused} (final loss {history[-1]:.4f})", flush=True)
    return fused


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        required=True,
        help="fusion overlay naming the two endpoints; repeatable",
    )
    parser.add_argument("--granularity", required=True, choices=GRANULARITIES)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--phases", help="comma-separated phases to fit (default: the list in the config)"
    )
    add_overwrite_option(parser, "fused checkpoints and coefficient files")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)

    cfg = load(*args.config, cli_overrides=overrides_from_cli(args.set))
    check_fusion_config(cfg)
    phases = check_whole_numbers(args.phases, "--phases") if args.phases else cfg["fusion.phases"]
    check_endpoints(cfg, phases)
    check_fused_targets(cfg, args.out_dir, phases, args.overwrite)
    for phase in phases:
        fit_phase(cfg, phase, args.granularity, phase_dir(args.out_dir, phase))
    return 0


if __name__ == "__main__":
    run_command(main)
