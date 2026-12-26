"""Variance decomposition of learned coefficients under coarser tying patterns (Table 6).

For a fused run, the script splits the variance of its tensor-wise coefficients into a
between-group and a within-group part for three partitions: layer (40 blocks, stages, and
modules), parameter type (6), and encoder (4 groups, the three encoders and the temperature
scalars). The between-group fraction is the share of the learned variation that a
coefficient tied at that granularity could reproduce at best. The last line printed is the
mean over phases, the row of Table 6.

    python experiments/analysis/alpha_decomposition.py --method alphawise_n_ewc
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from groups import branch_of, layer_group, param_type  # noqa: E402

from alphawise.analysis.coefficients import NUM_COEFFICIENTS, alphas_files, read_alphas  # noqa: E402
from alphawise.config import load, overrides_from_cli  # noqa: E402
from alphawise.fusion.blend import decode_name  # noqa: E402
from alphawise.naming import SET_HELP  # noqa: E402
from alphawise.utils.checks import ValueStop, check_whole_numbers, run_command  # noqa: E402

PARTITIONS = {"layer": layer_group, "type": param_type, "branch": branch_of}
#: The registry of this folder, which also loads configs/checkpoints/registry_840.yaml.
DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "registry.yaml"


def learned_alphas(path: Path) -> dict:
    """Return the alphas of one coefficient file of the shipped backbone.

    The result maps each dotted parameter name to its alpha.
    """
    return {decode_name(key): alpha for key, alpha in read_alphas(path, NUM_COEFFICIENTS).items()}


def check_varied(alpha: dict, source: Path | str) -> None:
    """Raise a ``ValueStop`` if every coefficient of ``source`` is the same, as in a fixed blend.

    Their variance is then zero, so neither a share of it nor a correlation with another run is
    defined.
    """
    lowest, highest = min(alpha.values()), max(alpha.values())
    if lowest == highest:
        raise ValueStop(
            f"{source} holds the same coefficient, {lowest:.4g}, for all {len(alpha)} tensors, as a "
            f"fixed blend does. The coefficients have zero variance, so there is nothing to "
            f"decompose or to correlate. Name a run with fitted coefficients."
        )


def decompose(alpha: dict, partition) -> dict:
    check_varied(alpha, "the run that --method names")
    values = np.array(list(alpha.values()))
    groups: dict = {}
    for name, value in alpha.items():
        groups.setdefault(partition(name), []).append(value)
    total = values.var()
    between = sum(len(g) * (np.mean(g) - values.mean()) ** 2 for g in groups.values()) / len(values)
    within = sum(len(g) * np.var(g) for g in groups.values()) / len(values)
    return {
        "groups": len(groups),
        "between_fraction": float(between / total),
        "within_std": float(np.sqrt(within)),
        "median_within_range": float(
            np.median([max(g) - min(g) for g in groups.values() if len(g) > 1])
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        action="append",
        default=None,
        help="config overlay naming the registry, repeatable (default: "
        f"configs/{DEFAULT_CONFIG.name} of this folder)",
    )
    parser.add_argument("--method", required=True, help="registry key of a fused run")
    parser.add_argument("--class-order", default="forward")
    parser.add_argument("--phases", default="1,2,3,4,5,6,7")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)

    cfg = load(*(args.config or [DEFAULT_CONFIG]), cli_overrides=overrides_from_cli(args.set))
    phases = check_whole_numbers(args.phases, "--phases")
    rows = []
    for phase, file in zip(phases, alphas_files(cfg, args.method, args.class_order, phases)):
        alpha = learned_alphas(file)
        row = {"phase": phase, "std": float(np.std(list(alpha.values())))}
        row.update({name: decompose(alpha, fn) for name, fn in PARTITIONS.items()})
        rows.append(row)
        print(
            f"phase {phase}: std {row['std']:.3f} | between-fraction layer {row['layer']['between_fraction']:.2f} "
            f"type {row['type']['between_fraction']:.2f} branch {row['branch']['between_fraction']:.2f} | "
            f"within-layer std {row['layer']['within_std']:.3f} range {row['layer']['median_within_range']:.2f}"
        )
    mean = lambda key, sub=None: float(np.mean([r[key][sub] if sub else r[key] for r in rows]))  # noqa: E731
    print(
        f"mean over phases: std {mean('std'):.3f}, between-fraction layer {mean('layer', 'between_fraction'):.2f}, "
        f"type {mean('type', 'between_fraction'):.2f}, branch {mean('branch', 'between_fraction'):.2f}, "
        f"within-layer std {mean('layer', 'within_std'):.3f} range {mean('layer', 'median_within_range'):.2f}"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"method": args.method, "phases": rows}, indent=1))
    return 0


if __name__ == "__main__":
    run_command(main)
