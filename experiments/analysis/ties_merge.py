"""TIES-Merging of the two endpoints' task vectors (Yadav et al., 2023; Tables 1 and 14).

Both task vectors are measured from the shared phase-0 bootstrap. Each is trimmed to its ``density``
fraction of largest-magnitude entries, one sign per parameter is elected from the summed trimmed
vectors, the entries that agree with it are averaged, and ``scaling`` times the result is added to
the bootstrap. No data are involved. The defaults are the method's own (density 0.2, scaling 1), and
the fitting loss also selects this scaling among the seven of Appendix H.

    python experiments/analysis/ties_merge.py --config configs/fusion/normal_ewc.yaml \\
        --out-dir checkpoints/ties_n_ewc_forward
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


def trim(task_vector: torch.Tensor, density: float) -> torch.Tensor:
    """Keep the ``density`` fraction of entries with the largest magnitude and zero the rest."""
    dropped = int(task_vector.numel() * (1.0 - density))
    if dropped == 0:
        return task_vector
    threshold = task_vector.abs().kthvalue(dropped).values
    return torch.where(task_vector.abs() > threshold, task_vector, torch.zeros_like(task_vector))


def ties(bootstrap: dict, endpoints: list[dict], density: float, scaling: float, device) -> dict:
    keys = [
        k
        for k, base in bootstrap.items()
        if base.dtype.is_floating_point and all(k in e for e in endpoints)
    ]
    flat_base = torch.cat([bootstrap[k].float().flatten() for k in keys]).to(device)
    trimmed = torch.stack(
        [
            trim(torch.cat([e[k].float().flatten() for k in keys]).to(device) - flat_base, density)
            for e in endpoints
        ]
    )
    elected = torch.sign(trimmed.sum(dim=0))
    agrees = (torch.sign(trimmed) == elected) & (trimmed != 0)
    merged = (trimmed * agrees).sum(dim=0) / agrees.sum(dim=0).clamp(min=1)
    flat = (flat_base + scaling * merged).cpu()

    out, offset = {}, 0
    for key in keys:
        base = bootstrap[key]
        out[key] = flat[offset : offset + base.numel()].view_as(base).to(base.dtype)
        offset += base.numel()
    for key, base in bootstrap.items():
        if key not in out:
            out[key] = endpoints[-1].get(key, base).clone()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", default=[], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--density", type=float, default=0.2)
    parser.add_argument("--scaling", type=float, default=1.0)
    parser.add_argument(
        "--phases", help="comma-separated phases to merge (default: the list in the config)"
    )
    add_overwrite_option(parser, "fused checkpoints")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)

    cfg = load(*args.config, cli_overrides=overrides_from_cli(args.set))
    check_fusion_config(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = cfg["fusion.source"]
    bootstrap = load_bootstrap(cfg)
    phases = check_whole_numbers(args.phases, "--phases") if args.phases else cfg["fusion.phases"]
    check_endpoints(cfg, phases)
    check_fused_targets(cfg, args.out_dir, phases, args.overwrite, coefficients=False)
    for phase in phases:
        un = load_state_dict(endpoint_path(source, "un", phase))
        reg = load_state_dict(endpoint_path(source, "reg", phase))
        out = phase_dir(args.out_dir, phase)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(
            ties(bootstrap, [un, reg], args.density, args.scaling, device),
            out / cfg["fusion.output.model_filename"],
        )
        print(f"phase {phase}: wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    run_command(main)
