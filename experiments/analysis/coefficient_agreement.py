"""How much two fits of the same pairing agree, tensor by tensor (Tables 7 and 15, Appendix I.1).

For a reference run and any number of other runs (repeated seeds, or fits on other memory
budgets), the script reports per phase the Pearson correlation of the 499 coefficients, their
mean and maximum absolute difference, the mean coefficient of every tensor type of Table 7,
and the mean over the weight tensors and over the normalization and bias tensors (the two
alpha-bar columns of Table 15). A change of seed or of memory budget can therefore be read
both as an overall agreement and as a change of assignment by type. The first line of the
output gives the number of tensors of each type in the reference run.

    python experiments/analysis/coefficient_agreement.py \\
        --ref checkpoints/alphawise_n_ewc_forward \\
        checkpoints/alphawise_n_ewc_s0_forward checkpoints/alphawise_n_ewc_s1_forward ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from alpha_decomposition import check_varied, learned_alphas  # noqa: E402
from groups import param_type  # noqa: E402

from alphawise.analysis.coefficients import ALPHAS_FILE  # noqa: E402
from alphawise.utils.checks import check_whole_numbers, run_command  # noqa: E402
from alphawise.utils.paths import phase_dir  # noqa: E402

TYPES = ("attn_weight", "weight", "norm", "bias", "attn_bias", "temperature")
#: The two pooled groups of Table 15: the attention and other weight matrices, and the
#: normalization and bias tensors. The temperatures belong to neither.
GROUPS = {"weights": ("attn_weight", "weight"), "norm_bias": ("norm", "bias", "attn_bias")}


def canonical(name: str) -> str:
    return name.replace("/", ".").split("module.", 1)[-1]


def read(run: Path, phase: int) -> dict[str, float]:
    file = phase_dir(run, phase) / ALPHAS_FILE
    alphas = learned_alphas(file)
    check_varied(alphas, file)
    return {canonical(k): v for k, v in alphas.items()}


def by_type(alpha: dict[str, float]) -> dict[str, float]:
    """Return the mean coefficient of every tensor type and of the two pooled groups of Table 15."""
    buckets: dict[str, list] = {t: [] for t in TYPES}
    for name, value in alpha.items():
        buckets[param_type(name)].append(value)
    means = {t: float(np.mean(v)) for t, v in buckets.items() if v}
    for group, types in GROUPS.items():
        means[group] = float(np.mean([value for t in types for value in buckets[t]]))
    return means


def type_counts(alpha: dict[str, float]) -> dict[str, int]:
    """Return the number of tensors of every tensor type."""
    counts = {t: 0 for t in TYPES}
    for name in alpha:
        counts[param_type(name)] += 1
    return counts


def compare(ref: dict[str, float], other: dict[str, float]) -> dict[str, float]:
    keys = sorted(set(ref) & set(other))
    x, y = np.array([ref[k] for k in keys]), np.array([other[k] for k in keys])
    return {
        "n": len(keys),
        "pearson": float(np.corrcoef(x, y)[0, 1]),
        "mean_abs_diff": float(np.abs(x - y).mean()),
        "max_abs_diff": float(np.abs(x - y).max()),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--ref", type=Path, required=True, help="run directory of the reference run"
    )
    parser.add_argument(
        "runs", nargs="+", type=Path, help="run directories to compare with the reference"
    )
    parser.add_argument("--phases", default="1,2,3,4,5,6,7")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    phases = check_whole_numbers(args.phases, "--phases")
    report = {"ref": str(args.ref), "runs": {}}
    columns = (*TYPES, *GROUPS)
    ref_types = {p: by_type(read(args.ref, p)) for p in phases}
    print(
        f"reference {args.ref.name}: tensors by type: "
        + ", ".join(f"{t} {n}" for t, n in type_counts(read(args.ref, phases[0])).items())
    )
    print(
        f"reference {args.ref.name}: mean coefficient by type, averaged over phases: "
        + ", ".join(
            f"{t} {np.mean([ref_types[p][t] for p in phases]):.3f}"
            for t in columns
            if t in ref_types[phases[0]]
        )
    )
    for run in args.runs:
        rows = []
        for phase in phases:
            ref, other = read(args.ref, phase), read(run, phase)
            row = {"phase": phase, **compare(ref, other), "by_type": by_type(other)}
            rows.append(row)
            print(
                f"{run.name} phase {phase}: n={row['n']} pearson={row['pearson']:.4f} "
                f"mean|diff|={row['mean_abs_diff']:.4f} max|diff|={row['max_abs_diff']:.4f} | "
                + " ".join(f"{t} {row['by_type'][t]:.3f}" for t in columns if t in row["by_type"])
            )
        mean = lambda key: float(np.mean([r[key] for r in rows]))  # noqa: E731
        print(
            f"{run.name} mean over phases: pearson={mean('pearson'):.4f} mean|diff|={mean('mean_abs_diff'):.4f} "
            f"max|diff|={max(r['max_abs_diff'] for r in rows):.4f} | "
            + " ".join(
                f"{t} {np.mean([r['by_type'][t] for r in rows]):.3f}"
                for t in columns
                if t in rows[0]["by_type"]
            )
        )
        report["runs"][str(run)] = rows
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    run_command(main)
