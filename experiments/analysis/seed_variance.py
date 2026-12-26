"""The numbers of Tables 1 and 3 for single runs, and their mean and spread over repeated fits.

Each group names one configuration and lists the curves CSVs of its runs, one
method per CSV. For every CSV the script derives the Table 1 numbers (Average over phases 1
to 7 and Last Phase of every retrieval column, collapsed exactly as the results table is)
and the Table 3 measures (BWT and FWT on R@1, with the shared phase-0 bootstrap as the FWT
baseline), then reports the mean and the sample standard deviation over the group. The
last-phase R@1 and the backward transfer of the memory-budget fits of Appendix I.2 are read
from a group of one.

    python experiments/analysis/seed_variance.py \\
        --bootstrap results/analysis/bootstrap_forward.csv \\
        --group m1680 results/analysis/memory_n_ewc_m1680.csv \\
        --group m840 results/analysis/alphawise_n_ewc.csv

``--tex`` prints every cell as ``mean $\\pm$ std`` for pasting into a table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphawise.analysis.tables import aggregate_phase_curves  # noqa: E402
from alphawise.eval.transfer import (  # noqa: E402
    baseline_row,
    cl_metrics,
    matrices_by_method,
    read_curves,
)
from alphawise.naming import DIRECTIONS, METRICS  # noqa: E402
from alphawise.utils.checks import ValueStop, run_command  # noqa: E402

PHASES = (1, 2, 3, 4, 5, 6, 7)
TABLE1 = [f"{d}_{agg}_{m}" for d in DIRECTIONS for agg in ("avg", "last") for m in METRICS]
TABLE3 = [f"{d}_{measure}" for d in DIRECTIONS for measure in ("bwt", "fwt")]


def numbers(curves: Path, baseline) -> dict[str, float]:
    """Return the Table 1 and Table 3 numbers of the single method in one curves CSV."""
    per_phase = aggregate_phase_curves(curves)
    if len(per_phase) != 1:
        raise ValueError(f"{curves}: expected one method, found {sorted(per_phase)}")
    (method, _order), phases = next(iter(per_phase.items()))
    absent = [phase for phase in PHASES if phase not in phases]
    if absent:
        raise ValueStop(
            f"{curves}: {method} has no row of train phase {', '.join(map(str, absent))}; this "
            f"script averages the task phases {PHASES[0]} to {PHASES[-1]} of the paper's "
            f"protocol, so evaluate each of them into the file first"
        )
    out = {}
    for d in DIRECTIONS:
        for m in METRICS:
            col = f"{d}_avg_{m}"
            out[f"{d}_avg_{m}"] = float(np.mean([phases[p][col] for p in PHASES]))
            out[f"{d}_last_{m}"] = float(phases[PHASES[-1]][col])
    matrix = matrices_by_method(read_curves(curves))[method]
    for d in DIRECTIONS:
        measures = cl_metrics(matrix, f"{d}_r1", baseline)
        out[f"{d}_bwt"], out[f"{d}_fwt"] = measures["bwt"], measures["fwt"]
    return out


def fmt(values: np.ndarray, tex: bool) -> str:
    mean, std = float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return f"{mean:.4f} $\\pm$ {std:.4f}" if tex else f"{mean:.4f}±{std:.4f}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--bootstrap",
        type=Path,
        required=True,
        help="curves CSV holding the bootstrap's train_phase 0 rows (FWT baseline)",
    )
    parser.add_argument(
        "--group",
        nargs="+",
        action="append",
        required=True,
        metavar="NAME CSV",
        help="a configuration name followed by the curves CSVs of its repeated fits; repeatable",
    )
    parser.add_argument("--tex", action="store_true")
    args = parser.parse_args(argv)

    boot_rows = read_curves(args.bootstrap)
    boot_method = boot_rows[0]["method"]
    baseline = baseline_row(matrices_by_method(boot_rows)[boot_method])

    columns = TABLE1 + TABLE3
    print("group".ljust(18) + "n  " + " ".join(f"{c:>16s}" for c in columns))
    for name, *paths in args.group:
        rows = [numbers(Path(p), baseline) for p in paths]
        for path, row in zip(paths, rows):
            print(f"  {Path(path).stem:16s}    " + " ".join(f"{row[c]:16.4f}" for c in columns))
        stacked = {c: np.array([row[c] for row in rows]) for c in columns}
        print(
            f"{name:18s}{len(rows):<3d}"
            + " ".join(f"{fmt(stacked[c], args.tex):>16s}" for c in columns)
        )
    return 0


if __name__ == "__main__":
    run_command(main)
