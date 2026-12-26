"""Data-free per-parameter merges in the manner of MagMax.

Two-endpoint form (default; Tables 1 and 13): for every parameter, the merge takes whichever
endpoint moved farther from the shared phase-0 bootstrap, ``theta = theta_0 + select(theta_un -
theta_0, theta_reg - theta_0)`` by larger magnitude. No data and no fitting are involved,
which makes it the data-free counterpart of the learned coefficients.

Sequential form (``--trajectory``; Table 13): MagMax's own protocol. At phase p the task
vectors ``theta_q - theta_0`` of the plastic trajectory for q = 1..p are merged by keeping,
per parameter, the one of largest magnitude. The stability endpoint is not used.

The output has the layout the evaluation registry expects for a fused run.

    python experiments/analysis/magmax.py --config configs/fusion/normal_ewc.yaml \\
        --out-dir checkpoints/magmax_n_ewc_forward
    python experiments/analysis/magmax.py --config configs/fusion/normal_ewc.yaml \\
        --trajectory --out-dir checkpoints/magmax_seq_n_forward
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from state_dicts import load_bootstrap, load_state_dict  # noqa: E402

from alphawise.config import load, overrides_from_cli  # noqa: E402
from alphawise.fusion.fit import (  # noqa: E402
    check_endpoints,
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


def merge(bootstrap: dict, un: dict, reg: dict) -> dict:
    out = {}
    for key, base in bootstrap.items():
        if not base.dtype.is_floating_point or key not in un or key not in reg:
            out[key] = reg.get(key, base).clone()
            continue
        d_un, d_reg = un[key].float() - base.float(), reg[key].float() - base.float()
        out[key] = (base.float() + torch.where(d_un.abs() >= d_reg.abs(), d_un, d_reg)).to(
            base.dtype
        )
    return out


def merge_trajectory(bootstrap: dict, checkpoints: list[dict]) -> dict:
    """Per parameter, keep the largest-magnitude task vector among the phases seen so far."""
    out = {}
    for key, base in bootstrap.items():
        if not base.dtype.is_floating_point or any(key not in c for c in checkpoints):
            out[key] = checkpoints[-1].get(key, base).clone()
            continue
        deltas = torch.stack([c[key].float() - base.float() for c in checkpoints])
        pick = deltas.abs().argmax(dim=0, keepdim=True)
        out[key] = (base.float() + deltas.gather(0, pick).squeeze(0)).to(base.dtype)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", default=[], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--phases", help="comma-separated phases to merge (default: the list in the config)"
    )
    parser.add_argument(
        "--trajectory",
        action="store_true",
        help="merge the plastic trajectory's task vectors of phases 1 to p, "
        "MagMax's own protocol, in place of the two endpoints of phase p",
    )
    add_overwrite_option(parser, "fused checkpoints")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)

    cfg = load(*args.config, cli_overrides=overrides_from_cli(args.set))
    check_fusion_config(cfg)
    source = cfg["fusion.source"]
    bootstrap = load_bootstrap(cfg)
    phases = check_whole_numbers(args.phases, "--phases") if args.phases else cfg["fusion.phases"]
    if args.trajectory:
        # The sequential form reads the plastic endpoint alone, at every phase up to the last one
        # asked for.
        check_endpoints(cfg, range(1, max(phases) + 1), ("un",))
    else:
        check_endpoints(cfg, phases)
    check_fused_targets(cfg, args.out_dir, phases, args.overwrite, coefficients=False)
    trajectory: dict[int, dict] = {}
    for phase in phases:
        if args.trajectory:
            for q in range(1, phase + 1):
                if q not in trajectory:
                    trajectory[q] = load_state_dict(endpoint_path(source, "un", q))
            merged = merge_trajectory(bootstrap, [trajectory[q] for q in range(1, phase + 1)])
        else:
            un = load_state_dict(endpoint_path(source, "un", phase))
            reg = load_state_dict(endpoint_path(source, "reg", phase))
            merged = merge(bootstrap, un, reg)
        out = phase_dir(args.out_dir, phase)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(merged, out / cfg["fusion.output.model_filename"])
        print(f"phase {phase}: wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    run_command(main)
