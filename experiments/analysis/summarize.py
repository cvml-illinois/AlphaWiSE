"""Collapse the outputs of this folder's scripts into the numbers of the paper's tables.

    python experiments/analysis/summarize.py evals results/analysis/*.csv
    python experiments/analysis/summarize.py barrier results/analysis/barrier_*.json

``evals`` reads curves CSVs written by ``alphawise.eval.runner`` and prints,
per method and class order, the Average and the Last Phase of every retrieval column, the
R@1 / mAP cells of Tables 4, 8, 9, and 12 to 15. The Average is the mean over the train
phases that the file holds for the method (in the paper, the incremental phases 1 to 7), and
their count is printed as ``n``. The Last Phase is phase 7. ``barrier`` reads the JSON files
written by ``barrier.py`` and prints, per file and phase, the endpoint losses, the midpoint
loss, the barrier of Eq. 8 with its grid maximizer, the best global coefficient on the grid,
and the loss of the checkpoint passed as ``--fused-dir`` (Tables 10 and 11 and the loss
columns of Tables 4, 8, and 14). It then prints the mean of that loss over the file's phases
(the scaling scan of TIES-Merging in Appendix H).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphawise.analysis.tables import aggregate_phase_curves  # noqa: E402
from alphawise.naming import DIRECTIONS, METRICS  # noqa: E402
from alphawise.utils.checks import check_file, run_command  # noqa: E402

COLUMNS = [f"{d}_avg_{m}" for d in DIRECTIONS for m in METRICS]
LAST_PHASE = 7


def evals(paths) -> None:
    print(
        f"{'method':26s} {'order':8s} n  "
        + " ".join(f"{c:>11s}" for c in COLUMNS)
        + "  | last phase"
    )
    for path in paths:
        for (method, order), phases in sorted(aggregate_phase_curves(path).items()):
            keys = sorted(phases)
            avg = {c: float(np.mean([phases[p][c] for p in keys])) for c in COLUMNS}
            last = phases.get(LAST_PHASE)
            print(
                f"{method:26s} {order:8s} {len(keys)}  "
                + " ".join(f"{avg[c]:11.4f}" for c in COLUMNS)
                + "  | "
                + (" ".join(f"{last[c]:.4f}" for c in COLUMNS) if last else "no phase 7")
            )


def barrier(paths) -> None:
    print(
        "file                      pair            phase  L(reg)  L(0.5)  L(un)   barrier (at a)   best a, L      fused"
    )
    for path in paths:
        record = check_file(
            path,
            "the scan record",
            "Write it with experiments/analysis/barrier.py, or correct the path.",
        )
        doc = json.loads(record.read_text())
        pair = f"{doc['pair']['un']}+{doc['pair']['reg']}"
        fused_losses = []
        for entry in doc["phases"]:
            a = np.array([g["alpha"] for g in entry["grid"]])
            loss = np.array([g["eq3_joint"] for g in entry["grid"]])
            chord = (1 - a) * loss[0] + a * loss[-1]
            i, j = int(np.argmax(loss - chord)), int(np.argmin(loss))
            mid = loss[int(np.argmin(np.abs(a - 0.5)))]
            fused = entry["fused"]["eq3_joint"] if entry.get("fused") else float("nan")
            fused_losses.append(fused)
            print(
                f"{Path(path).stem:25s} {pair:15s} {entry['phase']:5d}  {loss[0]:6.2f}  {mid:6.2f}  {loss[-1]:6.2f}  "
                f"{loss[i] - chord[i]:5.2f} ({a[i]:.1f})     {a[j]:.1f}, {loss[j]:5.2f}   {fused:5.2f}"
            )
        print(
            f"{Path(path).stem:25s} mean fused loss over phases {[e['phase'] for e in doc['phases']]}: "
            f"{np.mean(fused_losses):.2f}"
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "evals",
        help="print the Average and Last Phase cells of curves CSVs written "
        "by alphawise.eval.runner",
    ).add_argument("paths", nargs="+", type=Path)
    sub.add_parser(
        "barrier", help="print the losses and the barrier of segment scans written by barrier.py"
    ).add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)
    {"evals": evals, "barrier": barrier}[args.command](args.paths)
    return 0


if __name__ == "__main__":
    run_command(main)
