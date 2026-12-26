"""The long-form results CSV and the two summary numbers of the class-incremental literature.

The CSV holds one row per (method, train_task, eval_task), ``eval_task <= train_task``, each
the accuracy of the task-``train_task`` checkpoint on the test subset of task ``eval_task``
under the head of every class seen through ``train_task``. ``acc`` is a fraction and
``n_test`` the subset size. The seen-class accuracy after task t is the n_test-weighted mean
of the rows with ``train_task = t``, which equals the accuracy over the union of those test
subsets because every row is scored against the same head. The summary reports, per method,
``last`` (that accuracy after the final task) and ``avg`` (its mean over t), the Last and Avg
of Table 5 of the paper. :mod:`alphawise.continual_audio` writes and summarizes its results
through this module, so the image and audio tables share one format.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

from ..continual_clip.stages import WAYS_ON
from ..utils.checks import check_file, check_not_replacing

CSV_FIELDS = ("method", "train_task", "eval_task", "n_test", "acc")

#: Every method of the benchmark, in the order the summary lists them.
METHODS = ("ft", "ewc", "wiseft", "magmax", "alphawise")


def _order(row: dict) -> tuple:
    method = row["method"]
    rank = METHODS.index(method) if method in METHODS else len(METHODS)
    return rank, method, int(row["train_task"]), int(row["eval_task"])


def results_file(output_root: str | Path) -> Path:
    return Path(output_root) / "results.csv"


def read_results(path: str | Path) -> list[dict]:
    path = check_file(
        path,
        "the results file",
        "Run the evaluate stage first, which writes it, "
        "or read another run with --set output_root=<folder>.",
    )
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_results(rows: Sequence[dict], path: str | Path) -> Path:
    """Merge ``rows`` into the CSV at ``path``.

    A re-evaluated (method, train_task) replaces its earlier rows and every other row is kept,
    so methods and tasks can be evaluated in separate runs without losing results.
    """
    path = Path(path)
    replaced = {(r["method"], int(r["train_task"])) for r in rows}
    kept = (
        [r for r in read_results(path) if (r["method"], int(r["train_task"])) not in replaced]
        if path.is_file()
        else []
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in sorted(kept + list(rows), key=_order):
            writer.writerow({**{k: row[k] for k in CSV_FIELDS}, "acc": f"{float(row['acc']):.6f}"})
    return path


def check_rows(
    path: str | Path, methods: Iterable[str], tasks: Sequence[int], overwrite: bool
) -> None:
    """Raise a ``FileExistsStop`` before an evaluation scores its first checkpoint if it would
    replace rows of a (method, train_task) in the CSV at ``path`` without the overwrite option.

    Rows of other methods and tasks are no obstacle, since :func:`write_results` keeps them.
    Methods and tasks are evaluated in separate calls by naming those that have no row.
    """
    path = Path(path)
    if not path.is_file():
        return
    held = {(row["method"], int(row["train_task"])) for row in read_results(path)}
    for method in methods:
        for task in tasks:
            if (method, task) in held:
                check_not_replacing(
                    path, overwrite, f"the evaluation of {method} after task {task}", WAYS_ON
                )


def seen_accuracy(rows: Iterable[dict]) -> dict[tuple[str, int], float]:
    """Return ``{(method, train_task): accuracy over the union of the seen test subsets}``."""
    hits: defaultdict[tuple[str, int], float]
    counts: defaultdict[tuple[str, int], int]
    hits, counts = defaultdict(float), defaultdict(int)
    for row in rows:
        n = int(row["n_test"])
        if not n:
            continue
        key = (row["method"], int(row["train_task"]))
        hits[key] += float(row["acc"]) * n
        counts[key] += n
    return {key: hits[key] / counts[key] for key in counts}


def summary_table(rows: Iterable[dict], num_tasks: int) -> str:
    """Return the Markdown table of ``last`` and ``avg`` per method. A method that lacks the rows
    of a task shows nan rather than an average over fewer tasks."""
    seen = seen_accuracy(rows)
    present = {method for method, _ in seen}
    methods = [m for m in METHODS if m in present] + sorted(present - set(METHODS))
    lines = ["| method | last | avg |", "| --- | ---: | ---: |"]
    for method in methods:
        history = [seen.get((method, t), float("nan")) for t in range(1, num_tasks + 1)]
        lines.append(f"| {method} | {history[-1]:.4f} | {sum(history) / len(history):.4f} |")
    return "\n".join(lines)


def write_summary(rows: Iterable[dict], out_dir: str | Path, num_tasks: int) -> str:
    table = summary_table(rows, num_tasks)
    out = Path(out_dir) / "summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table + "\n")
    print(table, flush=True)
    return table
