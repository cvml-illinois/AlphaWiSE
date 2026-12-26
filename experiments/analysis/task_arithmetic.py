"""Task arithmetic on the two endpoints: ``theta_0 + lambda * (tau_un + tau_reg)`` (Tables 1 and 14).

``tau_un = theta_un - theta_0`` and ``tau_reg = theta_reg - theta_0`` are the task vectors
of the two trajectories at a phase, both measured from the shared phase-0 bootstrap, and
one scaling ``lambda`` is applied to their sum (Ilharco et al., 2023). ``lambda = 0.5`` is
the midpoint of the two endpoints, the fixed blend of the paper, and ``lambda = 1`` is task
addition. No data are used to build a blend. A scaling is chosen by scoring each blend on
the fitting set with ``barrier.py --fused-dir``, which selects 0.75 in Table 14.

    python experiments/analysis/task_arithmetic.py --config configs/fusion/normal_ewc.yaml \\
        --lambdas 0.25,0.75,1 --out-dir checkpoints/taskarith_n_ewc_forward

The command writes ``<out-dir>/lambda_<value>/phase_<p>/<model_filename>`` in the layout the
evaluation registry expects for a fused run.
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


def task_arithmetic(bootstrap: dict, un: dict, reg: dict, scaling: float) -> dict:
    out = {}
    for key, base in bootstrap.items():
        if not base.dtype.is_floating_point or key not in un or key not in reg:
            out[key] = reg.get(key, base).clone()
            continue
        base_f = base.float()
        task_sum = (un[key].float() - base_f) + (reg[key].float() - base_f)
        out[key] = (base_f + scaling * task_sum).to(base.dtype)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", default=[], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--lambdas",
        default="0.25,0.75,1",
        help="comma-separated scalings of the summed task vectors (default: %(default)s)",
    )
    parser.add_argument(
        "--phases", help="comma-separated phases to merge (default: the list in the config)"
    )
    add_overwrite_option(parser, "fused checkpoints")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)

    cfg = load(*args.config, cli_overrides=overrides_from_cli(args.set))
    check_fusion_config(cfg)
    source = cfg["fusion.source"]
    bootstrap = load_bootstrap(cfg)
    phases = check_whole_numbers(args.phases, "--phases") if args.phases else cfg["fusion.phases"]
    check_endpoints(cfg, phases)
    runs = {
        scaling: args.out_dir / f"lambda_{scaling:g}"
        for scaling in (float(s) for s in args.lambdas.split(","))
    }
    for run in runs.values():
        check_fused_targets(cfg, run, phases, args.overwrite, coefficients=False)
    for phase in phases:
        un = load_state_dict(endpoint_path(source, "un", phase))
        reg = load_state_dict(endpoint_path(source, "reg", phase))
        for scaling, run in runs.items():
            out = phase_dir(run, phase)
            out.mkdir(parents=True, exist_ok=True)
            torch.save(
                task_arithmetic(bootstrap, un, reg, scaling),
                out / cfg["fusion.output.model_filename"],
            )
            print(f"phase {phase}: lambda {scaling:g} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    run_command(main)
