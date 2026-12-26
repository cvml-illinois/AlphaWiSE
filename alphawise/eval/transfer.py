"""Continual-learning transfer measures (Table 3), derived from one curves CSV.

The evaluation runner scores every train-phase checkpoint on every phase of the
protocol, so its curves CSV already holds the full transfer matrix R[k][j]: the phase-k
checkpoint's score on phase j, over the same candidate pool as every other published
number. This module only rearranges those cells and never loads a model.

With T the last incremental phase, the measures are

    Avg    = (1/T)     sum_{j=1..T}   R[T][j]
    MFT    = (1/T)     sum_{j=1..T}   R[j][j]
    BWT    = (1/(T-1)) sum_{j=1..T-1} (R[T][j] - R[j][j])
    Forget = (1/(T-1)) sum_{j=1..T-1} (max_{k in [j, T-1]} R[k][j] - R[T][j])
    FWT    = (1/(T-1)) sum_{j=2..T}   (R[j-1][j] - b_j)

b_j is the shared phase-0 bootstrap's score on phase j, not a random-init baseline.
Every model here starts from a pretrained CLIP, so chance level would make FWT
meaningless. Because every trajectory starts from the same phase-0 weights, the
baseline is read once, from the bootstrap method's ``train_phase == 0`` rows, and
applied to every method. A per-method baseline would be the same numbers where a
method carries a phase 0 of its own and a hard failure where it does not, which is
most of Table 3's rows. Forgetting takes the maximum over k <= T-1, excluding the final
model, which is the Chaudhry et al. convention. Including it would force the metric to
be non-negative.

The module has two subcommands. ``matrix`` enforces the protocol (every mapped method
complete over the incremental phases 1 to ``continual.num_phases - 1`` and the eval
phases 0 to ``continual.num_phases - 1``, 1..7 and 0..7 for the paper, bootstrap baseline
present) and writes the measures CSV the table renderer reads. ``validate`` checks any
curves file for internal consistency (rectangular grid, no duplicate cells, one pool, a
phase-0 row of the bootstrap method) without demanding the full protocol, so a
smoke-scale file can be validated too.

A Table 3 row the artifact config lists under ``artifact.seed_runs`` is measured on
every run it names and reported as the mean, with the sample standard deviation in a
``<measure>_std`` column and the number of runs in ``seeds``. Pass the config with
``--config`` so that ``matrix`` sees the grouping.

    python -m alphawise.eval.transfer matrix --curves <csv> --out <csv>
    python -m alphawise.eval.transfer validate --curves <csv>
"""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from ..naming import BOOTSTRAP_METHOD, METHOD_OPTION, TRANSFER_DISPLAY, listed, metric_cols
from ..utils.checks import ValueStop, check_file, run_command

#: The phases of the paper's protocol, the defaults of the functions below. ``matrix`` takes
#: them from ``continual.num_phases`` of its ``--config``.
TASK_PHASES = (1, 2, 3, 4, 5, 6, 7)
BOOTSTRAP_PHASE = 0
# Columns of a complete matrix row, bootstrap included: continual.num_phases of them.
EVAL_PHASES = (0, 1, 2, 3, 4, 5, 6, 7)
MEASURES = ("avg", "mft", "bwt", "forget", "fwt")

Matrix = Dict[Tuple[int, int], Dict[str, float]]


def check_curves_file(path: str | Path) -> Path:
    """Raise a ``FileNotFoundStop`` if ``path``, a curves CSV that a command was told to read, is
    not a file."""
    return check_file(
        path,
        "the curves CSV",
        "Write it with python -m alphawise.eval.runner, or correct the path.",
    )


def read_curves(path: Path) -> List[dict]:
    """Return the rows of one curves CSV, in file order, with every field left as a string."""
    with open(check_curves_file(path), newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def matrix_from_rows(rows: Iterable[Mapping[str, str | float]]) -> Matrix:
    """Convert long-form evaluation rows to {(train_phase, eval_phase): {metric: value}}."""
    matrix: Matrix = {}
    for row in rows:
        cell = (int(row["train_phase"]), int(row["eval_phase"]))
        if cell in matrix:
            raise ValueError(f"duplicate matrix cell {cell}")
        matrix[cell] = {m: float(row[m]) for m in metric_cols()}
    return matrix


def matrices_by_method(rows: Iterable[Mapping[str, str | float]]) -> Dict[str, Matrix]:
    """Return one transfer matrix per method, in the curves file's first-seen order."""
    grouped: Dict[str, List[Mapping[str, str | float]]] = {}
    for row in rows:
        grouped.setdefault(str(row["method"]), []).append(row)
    return {method: matrix_from_rows(method_rows) for method, method_rows in grouped.items()}


def curves_pool(rows: Iterable[Mapping[str, str | float]]) -> str:
    """Return the one candidate pool of all rows, or raise a ``ValueError`` if the rows mix pools.

    The pool changes the numbers, so measures derived across two pools would compare
    scores that are not comparable.
    """
    pools = {str(row["pool"]) for row in rows}
    if len(pools) != 1:
        raise ValueError(
            f"curves file mixes candidate pools {sorted(pools)}; "
            f"evaluate every method under one pool"
        )
    return pools.pop()


def baseline_row(matrix: Matrix, phase: int = BOOTSTRAP_PHASE) -> Dict[int, Dict[str, float]]:
    """Return the FWT baseline b, {eval_phase: {metric: value}} taken from one train phase."""
    return {j: scores for (k, j), scores in matrix.items() if k == phase}


def validate(
    matrix: Matrix,
    task_phases: Iterable[int] = TASK_PHASES,
    eval_phases: Iterable[int] = EVAL_PHASES,
) -> None:
    """Raise a ``ValueError`` unless every (incremental phase, eval phase) cell was evaluated."""
    missing = sorted({(k, j) for k in task_phases for j in eval_phases} - set(matrix))
    if missing:
        raise ValueError(f"missing matrix cells {missing}")


def cl_metrics(
    matrix: Matrix,
    metric: str,
    baseline: Mapping[int, Mapping[str, float]],
    task_phases: Iterable[int] = TASK_PHASES,
) -> Dict[str, float]:
    """Return the five continual-learning measures of one retrieval metric."""
    task_phases = tuple(task_phases)
    final = task_phases[-1]
    r = lambda k, j: matrix[(k, j)][metric]

    avg = sum(r(final, j) for j in task_phases) / len(task_phases)
    mft = sum(r(j, j) for j in task_phases) / len(task_phases)
    earlier = task_phases[:-1]
    bwt = sum(r(final, j) - r(j, j) for j in earlier) / len(earlier)
    forget = sum(
        max(r(k, j) for k in task_phases if j <= k <= final - 1) - r(final, j) for j in earlier
    ) / len(earlier)
    later = task_phases[1:]
    fwt = sum(r(j - 1, j) - baseline[j][metric] for j in later) / len(later)
    return {"avg": avg, "mft": mft, "bwt": bwt, "forget": forget, "fwt": fwt}


def shared_baseline(
    matrices: Mapping[str, Matrix],
    bootstrap_method: str,
    curves_path: Path,
    task_phases: Sequence[int] = TASK_PHASES,
) -> Dict[int, Dict[str, float]]:
    """Return the one FWT baseline that every method is measured against.

    A curves file without the bootstrap method, or without its phase-0 row for one of the
    later eval phases, raises a ``ValueError`` that names what is missing.
    """
    if bootstrap_method not in matrices:
        raise ValueError(
            f"missing FWT baseline: no {bootstrap_method!r} rows in {curves_path}. "
            f"Evaluate the bootstrap method (its registry entry declares phase 0) into "
            f"the same curves file."
        )
    baseline = baseline_row(matrices[bootstrap_method])
    absent = [j for j in task_phases[1:] if j not in baseline]
    if absent:
        raise ValueError(
            f"missing FWT baseline: {bootstrap_method!r} has no train_phase="
            f"{BOOTSTRAP_PHASE} row for eval phases {absent} in {curves_path}"
        )
    return baseline


def summarize_curves(
    curves_path: Path,
    out_path: Path,
    *,
    bootstrap_method: str = BOOTSTRAP_METHOD,
    seed_runs: Mapping[str, Sequence[str]] | None = None,
    num_phases: int = len(EVAL_PHASES),
    methods: Sequence[str] = (),
) -> Path:
    """Write the Table 3 measures CSV, one row per (display method, variant, metric), and return
    its path.

    The function is strict about the protocol of ``num_phases`` phases, bootstrap included.
    Every Table 3 method present in the curves file must cover the full grid of incremental
    phases 1 to ``num_phases - 1`` by eval phases 0 to ``num_phases - 1``, and the shared
    bootstrap baseline must exist.
    Methods outside the Table 3 mapping are announced and skipped, so the same curves
    file can carry the whole results table. ``seed_runs`` maps a Table 3 key to the
    runs averaged into it. A row it does not name is the single run of the same key,
    and a named run missing from the file is an error (ValueError) and does not shrink the
    mean.

    ``methods`` adds methods of the file to those rows, each measured in the same way and
    written after them under its own key with an empty variant, so the user's own method is
    measured without a place in the mapping. The renderer of Table 3 reads its own rows by
    name and leaves the added ones out.
    """
    if num_phases < 3:
        raise ValueError(
            f"continual.num_phases is {num_phases}; backward transfer, forgetting and forward "
            f"transfer compare one task phase with another, so the transfer measures need at "
            f"least two task phases after phase 0, a continual.num_phases of 3 or more"
        )
    rows = read_curves(curves_path)
    if not rows:
        raise ValueError(f"{curves_path} holds no evaluation rows")
    curves_pool(rows)
    matrices = matrices_by_method(rows)
    task_phases, eval_phases = tuple(range(1, num_phases)), tuple(range(num_phases))
    baseline = shared_baseline(matrices, bootstrap_method, curves_path, task_phases)
    display = {
        **TRANSFER_DISPLAY,
        **{key: (key, "") for key in methods if key not in TRANSFER_DISPLAY},
    }
    groups = {key: tuple((seed_runs or {}).get(key, (key,))) for key in display}

    members = {run for runs in groups.values() for run in runs}
    skipped = [m for m in matrices if m not in members and m != bootstrap_method]
    if skipped:
        print(
            f"skipping methods outside the transfer table: {skipped}; {METHOD_OPTION} KEY "
            f"adds one of them to the measures",
            flush=True,
        )

    out_rows = []
    for key, (display_method, variant) in display.items():
        runs = groups[key]
        if not any(run in matrices for run in runs):
            if key in methods:
                raise ValueStop(
                    f"{METHOD_OPTION} names {key!r}, and {curves_path} holds no row of it; "
                    f"the methods of the file are {listed(sorted(matrices))}"
                )
            continue
        missing = [run for run in runs if run not in matrices]
        if missing:
            raise ValueError(f"{key}: seed runs {missing} are not in {curves_path}")
        for run in runs:
            try:
                validate(matrices[run], task_phases, eval_phases)
            except ValueError as error:
                raise ValueError(f"{run}: {error}") from None
        for metric in metric_cols():
            per_run = [cl_metrics(matrices[run], metric, baseline, task_phases) for run in runs]
            record = {
                "method": display_method,
                "variant": variant,
                "metric": metric,
                "seeds": len(runs),
            }
            for measure in MEASURES:
                values = [measures[measure] for measures in per_run]
                record[measure] = f"{mean(values):.6f}"
                record[f"{measure}_std"] = f"{stdev(values) if len(values) > 1 else 0.0:.6f}"
            out_rows.append(record)
    if not out_rows:
        raise ValueStop(
            f"{curves_path} holds no transfer-table method (known: {sorted(TRANSFER_DISPLAY)}); "
            f"{METHOD_OPTION} KEY adds a method of the file to the measures, and the file "
            f"holds {listed(sorted(m for m in matrices if m != bootstrap_method))}"
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "variant", "metric", "seeds", *MEASURES, *(f"{m}_std" for m in MEASURES)]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    return out_path


def validate_curves(curves_path: Path, *, bootstrap_method: str = BOOTSTRAP_METHOD) -> List[str]:
    """Return the internal-consistency problems of one curves file, an empty list when it is sound.

    The function checks what any curves file must satisfy whatever its scale: one candidate
    pool, no duplicate cells, a rectangular grid (every method's every train phase scored on
    the same eval phases), and a phase-0 row of the bootstrap method, the FWT baseline.
    Protocol coverage is deliberately not checked here. A smoke-scale file is consistent
    without spanning phases 1..7, and ``matrix`` is the strict gate for the published
    protocol.
    """
    rows = read_curves(curves_path)
    if not rows:
        return [f"{curves_path} holds no evaluation rows"]

    problems: List[str] = []
    try:
        curves_pool(rows)
    except ValueError as error:
        problems.append(str(error))

    grouped: Dict[str, List[Mapping[str, str | float]]] = {}
    for row in rows:
        grouped.setdefault(str(row["method"]), []).append(row)

    matrices: Dict[str, Matrix] = {}
    for method, method_rows in grouped.items():
        try:
            matrices[method] = matrix_from_rows(method_rows)
        except ValueError as error:
            problems.append(f"{method}: {error}")

    eval_phase_sets = {method: {j for (_, j) in matrix} for method, matrix in matrices.items()}
    if len(set(map(frozenset, eval_phase_sets.values()))) > 1:
        problems.append(
            f"methods disagree on eval phases: "
            f"{ {m: sorted(js) for m, js in eval_phase_sets.items()} }"
        )
    for method, matrix in matrices.items():
        train_phases = sorted({k for (k, _) in matrix})
        expected = {(k, j) for k in train_phases for j in eval_phase_sets[method]}
        missing = sorted(expected - set(matrix))
        if missing:
            problems.append(f"{method}: incomplete grid, missing cells {missing}")

    if bootstrap_method not in matrices or not baseline_row(matrices[bootstrap_method]):
        problems.append(
            f"{bootstrap_method}: no train_phase={BOOTSTRAP_PHASE} row, so FWT has no baseline"
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    """Run one of the two subcommands and return the process exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    matrix = sub.add_parser(
        "matrix", help="derive Avg, MFT, BWT, Forgetting, and FWT from a curves CSV"
    )
    matrix.add_argument(
        "--curves", required=True, type=Path, help="curves CSV written by alphawise.eval.runner"
    )
    matrix.add_argument(
        "--out",
        required=True,
        type=Path,
        help="the measures CSV this call writes, which alphawise.analysis.tables transfer reads",
    )
    matrix.add_argument(
        "--bootstrap-method",
        default=BOOTSTRAP_METHOD,
        help="method whose train_phase=0 rows are the shared FWT baseline (default: %(default)s)",
    )
    matrix.add_argument(
        "--config",
        action="append",
        default=[],
        help="artifact config declaring artifact.seed_runs and continual.num_phases; repeatable",
    )
    matrix.add_argument(
        METHOD_OPTION,
        action="append",
        default=[],
        metavar="KEY",
        help="adds a method of the curves file to the rows of the transfer "
        "table, measured in the same way and written under its key; "
        "repeatable",
    )

    check = sub.add_parser("validate", help="check a curves CSV for internal consistency")
    check.add_argument(
        "--curves", required=True, type=Path, help="curves CSV written by alphawise.eval.runner"
    )
    check.add_argument(
        "--bootstrap-method",
        default=BOOTSTRAP_METHOD,
        help="method whose train_phase=0 rows are the shared FWT baseline (default: %(default)s)",
    )

    args = parser.parse_args(argv)
    if args.command == "matrix":
        seed_runs, num_phases = None, len(EVAL_PHASES)
        if args.config:
            from ..config import load as load_config

            cfg = load_config(*args.config)
            seed_runs, num_phases = cfg.get("artifact.seed_runs"), cfg["continual.num_phases"]
        out = summarize_curves(
            args.curves,
            args.out,
            bootstrap_method=args.bootstrap_method,
            seed_runs=seed_runs,
            num_phases=num_phases,
            methods=args.method,
        )
        print(f"wrote {out}")
        return 0

    problems = validate_curves(args.curves, bootstrap_method=args.bootstrap_method)
    for problem in problems:
        print(f"INVALID: {problem}", flush=True)
    if problems:
        return 1
    print(f"{args.curves} is internally consistent", flush=True)
    return 0


if __name__ == "__main__":
    run_command(main)
