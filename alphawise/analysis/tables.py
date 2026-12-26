"""LaTeX, Markdown and CSV renderers for the two result tables.

**Results table** (from the evaluation curves CSV, one row per evaluated
(train phase, eval phase) cell): a phase-k checkpoint's score is its mean over the
phases it has seen, eval phases 0..k, and the table collapses those per-phase
scores once more:

* *Average* is average-incremental accuracy, the mean of the per-phase scores over
  the declared phase window. The published protocol averages the trained phases
  1..7 and never the phase-0 bootstrap, so a window that names the bootstrap is
  refused rather than silently folded in;
* *Last Phase* is the final checkpoint of that window.

A row the artifact config lists under ``artifact.seed_runs`` is the mean over the
runs it names (the same fit repeated under different ``fusion.data.seed`` values),
printed with the sample standard deviation on a second line. A fused row whose two
endpoints are rows of the same table gets a further line, its gain over the better
endpoint in every column, so a fused row is read against its own endpoints and not only
against the column's best entry.

Row set, row order, class orders, column-group order, the aggregations shown, and the
phase window come from the artifact config where it declares them and from
:mod:`alphawise.naming` otherwise. The renderer raises an error for a method that the
config declares and the curves CSV does not carry, instead of rendering an empty row.
A silent dash would drop rows and their bold cells from Table 1 without warning.

**Transfer table** (from the continual-learning measures CSV): backward and forward
transfer for all three retrieval directions. The table has no column for average accuracy
and none for forgetting, which is BWT's negative whenever a method's score on a phase
decreases monotonically after that phase is learned. Row identity comes from
:data:`alphawise.naming.TRANSFER_DISPLAY`, the same mapping the summarize stage writes with.

Every number is read from a CSV, so none is transcribed by hand.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import TYPE_CHECKING, Mapping, Sequence

from ..naming import (
    AGGREGATIONS,
    AGGREGATION_LABELS,
    BOOTSTRAP_METHOD,
    BOOTSTRAP_PHASE,
    CLASS_ORDERS,
    DIRECTIONS,
    DIRECTION_LABELS,
    DIRECTION_LABELS_TEX,
    METHOD_LABELS,
    METHOD_ORDER,
    METRIC_LABELS,
    METRICS,
    TRANSFER_METHODS,
    TRANSFER_VARIANTS,
    fusion_endpoints,
    metric_cols,
    table_cols,
)
from ..eval.transfer import check_curves_file
from ..utils.checks import check_file, run_command

if TYPE_CHECKING:
    from ..config import Config

#: measure key -> (column header, +1 when higher is better).
MEASURES = {"bwt": (r"BWT $\uparrow$", +1), "fwt": (r"FWT $\uparrow$", +1)}

DEFAULT_BASENAME = "continual_results"
TRANSFER_BASENAME = "cl_transfer_table.tex"
#: Regenerating from the pipeline instead of the paper transcription must not move a
#: cell by more than this, unless the artifact config declares its own band.
DEFAULT_REFERENCE_TOLERANCE = 5.0e-4

TRANSFER_CAPTION = (
    "Backward and forward transfer on all three retrieval directions, with 840 "
    "exemplars. BWT measures how much performance on earlier phases changes by "
    "the end of training; FWT measures how well a model does on a phase it has "
    "not yet seen, relative to the shared phase-0 bootstrap. Both use R@1 under "
    "the same per-phase 79-class protocol as Table~1, over phases 1 to 7 (phase~0 "
    "is the shared bootstrap). Higher is better for both. Bold marks the better "
    "value in each base/AlphaWiSE pair; $\\Delta$ is AlphaWiSE minus its base. "
    "A row with a std line is the mean over its fitting seeds, with the sample "
    "standard deviation beneath."
)


def _fmt(value: float) -> str:
    return f"{float(value):.4f}"


def _tex_label(label: str) -> str:
    """Return a display label as LaTeX text. The underscores of a method key shown as its own
    label are escaped, and the arrows of the Table 2 rows and the alpha of the learned WiSE-FT
    rows become math."""
    return label.replace("_", r"\_").replace("→", r"$\rightarrow$").replace("α", r"$\alpha$")


#: Per-row keys beside the value columns: the number of runs averaged, and one
#: ``<column>_std`` per value column when that number exceeds one.
SEEDS_KEY = "seeds"
GAIN_LABEL = "gain over the better endpoint"


# --- curves CSV: load and aggregate ------------------------------------------------


def _check_curves_header(fieldnames: Sequence[str] | None, path: Path) -> None:
    """Raise a ``ValueError`` naming the missing columns if a file lacks the evaluator's schema."""
    have = set(fieldnames or ())
    required = ("method", "class_order", "train_phase", "eval_phase", *metric_cols())
    missing = [field for field in required if field not in have]
    if missing:
        raise ValueError(
            f"{path}: curves CSV is missing column(s) {missing}; "
            "alphawise.eval.runner writes this schema"
        )


def aggregate_phase_curves(
    path: str | Path,
) -> dict[tuple[str, str], dict[int, dict[str, float]]]:
    """Return (method, class order) -> train phase -> {``a2t_avg_r1``: value, ...}.

    The evaluator writes one row per (train phase, eval phase) cell. A checkpoint's
    per-phase score is its mean over the eval phases it has seen, so cells above the
    diagonal, present when the same CSV doubles as the transfer matrix, are excluded
    here. This function is the one collapse of the evaluator schema. The curves figure
    plots its output directly, and the results table collapses it once more.
    """
    path = check_curves_file(path)
    per_key: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _check_curves_header(reader.fieldnames, path)
        pools = set()
        for row in reader:
            pools.add(row.get("pool"))
            train_phase, eval_phase = int(row["train_phase"]), int(row["eval_phase"])
            if eval_phase > train_phase:
                continue
            per_key[(row["method"], row["class_order"], train_phase)].append(row)
    if len(pools - {None}) > 1:
        # Removing None leaves only strings, but mypy keeps the element type of the set through the
        # difference.
        raise ValueError(
            f"{path} mixes candidate pools {sorted(pools - {None})}; scores from "  # type: ignore[type-var]
            "different pools cannot share one table"
        )

    aggregated: dict[tuple[str, str], dict[int, dict[str, float]]] = defaultdict(dict)
    for (method, class_order, train_phase), cells in per_key.items():
        aggregated[(method, class_order)][train_phase] = {
            f"{metric.partition('_')[0]}_avg_{metric.partition('_')[2]}": mean(
                float(cell[metric]) for cell in cells
            )
            for metric in metric_cols()
        }
    return dict(aggregated)


def collapse_run(
    by_phase: Mapping[int, Mapping[str, float]],
    phases: Sequence[int],
    *,
    where: str,
) -> dict[str, float]:
    """Collapse one run's per-phase scores to the Average and Last Phase columns."""
    missing = [phase for phase in phases if phase not in by_phase]
    if missing:
        raise ValueError(
            f"{where}: curves CSV has no train phase(s) {missing}; the declared "
            f"window is {list(phases)} and averaging a shorter one would be silent"
        )
    last = phases[-1]
    row = {}
    for direction in DIRECTIONS:
        for metric in METRICS:
            per_phase = f"{direction}_avg_{metric}"
            row[f"{direction}_avg_{metric}"] = mean(by_phase[p][per_phase] for p in phases)
            row[f"{direction}_last_{metric}"] = by_phase[last][per_phase]
    return row


# --- the table specification, config first, module defaults second ------------------


@dataclass(frozen=True)
class TableSpec:
    """Everything the results renderers need beyond the numbers themselves."""

    methods: tuple[str, ...]
    methods_declared: bool  # declared rows are a contract, and a missing one is an error
    class_orders: tuple[str, ...]
    directions: tuple[str, ...]
    phases: tuple[int, ...]
    aggregations: tuple[str, ...]  # which of Average / Last Phase the table shows
    seed_runs: dict[str, tuple[str, ...]]  # row key -> the run keys averaged into it
    memory: str
    pool_classes: str  # classes per per-phase candidate pool, a caption label from config
    row_header: str  # heading of the label column
    basename: str
    reference_tolerance: float


def _validated(values: Sequence[str], allowed: Sequence[str], what: str) -> tuple[str, ...]:
    unknown = [value for value in values if value not in allowed]
    if unknown:
        raise ValueError(f"unknown {what} {unknown}; expected members of {list(allowed)}")
    return tuple(values)


def table_spec(
    cfg: Config | None, curves: Mapping[tuple[str, str], Mapping[int, object]]
) -> TableSpec:
    """Resolve the row/column contract from the artifact config, or from what exists.

    ``cfg`` is a resolved :class:`alphawise.config.Config` or None. Without a declared
    ``artifact.methods`` list the rows are the :data:`naming.METHOD_ORDER` keys the curves
    carry, in that order, then every other method of the curves in file order, except the
    bootstrap and the runs ``artifact.seed_runs`` averages into another row. A method
    outside METHOD_ORDER is labeled by its key. Without declared phases the window is every
    trained phase present, bootstrap excluded. ``artifact.seed_runs`` maps a row to the run
    keys averaged into it. A row it does not name is the single run of the same key.
    """
    get = cfg.get if cfg is not None else (lambda dotted, default=None: default)

    seed_runs = {row: tuple(runs) for row, runs in (get("artifact.seed_runs") or {}).items()}
    declared = get("artifact.methods")
    if declared:
        methods = tuple(declared)
    else:
        present = list(dict.fromkeys(method for method, _ in curves))
        # The bootstrap's only train phase is 0, so it has no trained window to average.
        averaged = {run for runs in seed_runs.values() for run in runs} - set(seed_runs)
        others = [
            key
            for key in present
            if key not in METHOD_LABELS and key != BOOTSTRAP_METHOD and key not in averaged
        ]
        methods = tuple([key for key, _ in METHOD_ORDER if key in present] + others)

    orders = get("artifact.table.class_orders")
    if orders:
        class_orders = _validated(orders, CLASS_ORDERS, "class order")
    else:
        present_orders = {order for _, order in curves}
        _validated(sorted(present_orders), CLASS_ORDERS, "class order")
        class_orders = tuple(order for order in CLASS_ORDERS if order in present_orders)

    directions = _validated(get("artifact.table.directions") or DIRECTIONS, DIRECTIONS, "direction")

    phases = get("artifact.table.phases")
    if phases:
        phases = tuple(sorted(int(phase) for phase in phases))
        if BOOTSTRAP_PHASE in phases:
            raise ValueError(
                "artifact.table.phases includes the phase-0 bootstrap; the published "
                "Average is over trained phases only, so name phases 1.. instead"
            )
    else:
        seen = {phase for by_phase in curves.values() for phase in by_phase}
        phases = tuple(sorted(seen - {BOOTSTRAP_PHASE}))
    if not phases:
        raise ValueError("no trained phases to average over")

    aggregations = _validated(
        get("artifact.table.aggregations") or AGGREGATIONS, AGGREGATIONS, "aggregation"
    )
    for row, runs in seed_runs.items():
        if row not in methods:
            raise ValueError(f"artifact.seed_runs names {row!r}, which is not a table row")
        if not runs:
            raise ValueError(f"artifact.seed_runs lists no runs for {row!r}")

    return TableSpec(
        methods=methods,
        methods_declared=bool(declared),
        class_orders=class_orders,
        directions=directions,
        phases=phases,
        aggregations=aggregations,
        seed_runs=seed_runs,
        memory=str(get("continual.memory.size", "840")),
        pool_classes=str(get("continual.classes_per_phase", "79")),
        row_header=get("artifact.table.row_header") or "Method",
        basename=get("artifact.table.basename") or DEFAULT_BASENAME,
        reference_tolerance=float(
            get("artifact.table.reference_tolerance") or DEFAULT_REFERENCE_TOLERANCE
        ),
    )


def _mean_row(runs: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Return the cells of one run as they are, or the mean of several runs plus ``<col>_std``."""
    row: dict[str, float] = {SEEDS_KEY: len(runs)}
    for col in runs[0]:
        values = [run[col] for run in runs]
        row[col] = mean(values)
        if len(values) > 1:
            row[f"{col}_std"] = stdev(values)
    return row


def collapse_table_rows(
    curves: Mapping[tuple[str, str], Mapping[int, Mapping[str, float]]],
    spec: TableSpec,
) -> dict[tuple[str, str], dict[str, float]]:
    """Return the table cells for every (method, class order) the spec selects.

    Declared methods must exist for every declared class order, while default-derived
    methods are rendered only where they exist. Either way no row is ever a dash. A
    row with seed runs is the mean over all of them, and a missing seed run is an error for
    the same reason a missing row is. An average over fewer seeds than declared
    would go unnoticed.
    """
    rows = {}
    for method in spec.methods:
        for class_order in spec.class_orders:
            runs = spec.seed_runs.get(method, (method,))
            collapsed = []
            for run in runs:
                by_phase = curves.get((run, class_order))
                if by_phase is None:
                    if spec.methods_declared or run != method:
                        raise ValueError(
                            f"method {run!r} is declared by the artifact config but the "
                            f"curves CSV has no {class_order!r} rows for it; the table "
                            "would silently print an empty row"
                        )
                    break
                collapsed.append(
                    collapse_run(by_phase, spec.phases, where=f"{run} ({class_order})")
                )
            if collapsed:
                rows[(method, class_order)] = _mean_row(collapsed)
    return rows


def gain_over_endpoints(
    rows: Mapping[tuple[str, str], Mapping[str, float]],
    method: str,
    class_order: str,
    cols: Sequence[str],
) -> dict[str, float] | None:
    """Return a fused row's cells minus the better of its two endpoints, when both are rows."""
    endpoints = fusion_endpoints(method)
    if not endpoints or any((endpoint, class_order) not in rows for endpoint in endpoints):
        return None
    row = rows[(method, class_order)]
    return {
        col: row[col] - max(rows[(endpoint, class_order)][col] for endpoint in endpoints)
        for col in cols
    }


# --- results table renderers --------------------------------------------------------


def _column_best(
    rows: Mapping[tuple[str, str], Mapping[str, float]], class_order: str, cols: Sequence[str]
) -> dict[str, float]:
    best = {}
    for col in cols:
        values = [row[col] for (method, row_order), row in rows.items() if row_order == class_order]
        if values:
            best[col] = max(values)
    return best


def _cell(row: Mapping[str, float], col: str, best: dict[str, float], markup: str) -> str:
    text = _fmt(row[col])
    is_best = abs(row[col] - best.get(col, float("inf"))) < 1e-9
    if not is_best or not markup:
        return text
    return f"**{text}**" if markup == "md" else r"\textbf{" + text + "}"


def _order_rows(
    rows: Mapping[tuple[str, str], Mapping[str, float]], spec: TableSpec, class_order: str
) -> list[tuple[str, str]]:
    return [
        (key, METHOD_LABELS.get(key, key)) for key in spec.methods if (key, class_order) in rows
    ]


def _seed_note(rows: Mapping[tuple[str, str], Mapping[str, float]], spec: TableSpec) -> str:
    """Return one sentence on the averaged rows, empty when no row is a seed mean."""
    counts = sorted({row[SEEDS_KEY] for row in rows.values() if row[SEEDS_KEY] > 1})
    if not counts:
        return ""
    n = str(counts[0]) if len(counts) == 1 else f"{counts[0]} to {counts[-1]}"
    return (
        f" Rows with a second line are means over {n} fitting seeds, with the sample "
        "standard deviation beneath; a gain line is the row minus the better of its "
        "two endpoints."
    )


def render_results_md(rows: Mapping[tuple[str, str], Mapping[str, float]], spec: TableSpec) -> str:
    """Return the results table as Markdown, one section per class order.

    ``rows`` is what :func:`collapse_table_rows` returns. The exemplar budget in the
    heading is a caption label from the config, never read back from the data.
    """
    cols = table_cols(spec.directions, spec.aggregations)
    lines = [
        f"# Cross-modal continual-learning retrieval ({spec.memory} exemplars)\n",
        f"Per-phase evaluation against a {spec.pool_classes}-class candidate pool. **Average** is "
        "average-incremental over trained phases "
        f"{spec.phases[0]}..{spec.phases[-1]} (each phase-k model scored as its mean "
        "over phases 0..k); **Last Phase** is the final model averaged over all "
        "phases. I→A is image→audio retrieval." + _seed_note(rows, spec) + "\n",
    ]
    header = f"| {spec.row_header} |" + "".join(
        f" {DIRECTION_LABELS[direction]} {AGGREGATION_LABELS[agg]} {METRIC_LABELS[metric]} |"
        for direction in spec.directions
        for agg in spec.aggregations
        for metric in METRICS
    )
    for class_order in spec.class_orders:
        best = _column_best(rows, class_order, cols)
        lines.append(
            f"\n## {class_order.capitalize()}  (best competing method per column in **bold**)\n"
        )
        lines.append(header)
        lines.append("|" + "---|" * (len(cols) + 1))
        for key, label in _order_rows(rows, spec, class_order):
            row = rows[(key, class_order)]
            cells = [_cell(row, col, best, "md") for col in cols]
            if row[SEEDS_KEY] > 1:
                cells = [f"{cell} ± {_fmt(row[f'{col}_std'])}" for cell, col in zip(cells, cols)]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
            gain = gain_over_endpoints(rows, key, class_order, cols)
            if gain:
                lines.append(
                    f"| ↳ {GAIN_LABEL} | " + " | ".join(f"{gain[col]:+.4f}" for col in cols) + " |"
                )
    return "\n".join(lines) + "\n"


def render_results_tex(rows: Mapping[tuple[str, str], Mapping[str, float]], spec: TableSpec) -> str:
    """Return the same table as a LaTeX ``table`` float, same numbers and same bolding.

    The float is self-contained rather than a bare tabular, so it can be included as is.
    It uses booktabs rules and ``\\resizebox``, which the surrounding document has to
    provide. Column groups follow ``spec.directions``, the published Table 1 order,
    so a regenerated float drops into the paper's source without transposing anything.
    """
    cols = table_cols(spec.directions, spec.aggregations)
    n_agg = len(spec.aggregations)
    group_width = n_agg * len(METRICS)
    spans, rules, start = [], [], 2
    for direction in spec.directions:
        spans.append(rf"\multicolumn{{{group_width}}}{{c}}{{{DIRECTION_LABELS_TEX[direction]}}}")
        rules.append(rf"\cmidrule(lr){{{start}-{start + group_width - 1}}}")
        start += group_width
    agg_header = " & ".join(
        rf"\multicolumn{{{len(METRICS)}}}{{c}}{{{AGGREGATION_LABELS[agg]}}}"
        for _ in spec.directions
        for agg in spec.aggregations
    )
    metric_header = " & ".join(
        METRIC_LABELS[m] for _ in range(len(spec.directions) * n_agg) for m in METRICS
    )
    shown = " and ".join(AGGREGATION_LABELS[agg] for agg in spec.aggregations)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-modal continual learning (" + spec.memory + r" exemplars). "
        r"Per-phase " + spec.pool_classes + r"-class retrieval, " + shown + r". Average = "
        r"average-incremental (mean over phases "
        + f"{spec.phases[0]} to {spec.phases[-1]}"
        + r"); Last Phase = final model over "
        r"all phases. Bold marks the best competing method per column."
        + _seed_note(rows, spec)
        + "}",
        r"\label{tab:continual_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(cols) + "}",
        r"\toprule",
        " & " + " & ".join(spans) + r" \\",
        "".join(rules),
    ]
    # A single aggregation is named in the caption instead of in a header line of its own.
    if n_agg > 1:
        lines.append(" & " + agg_header + r" \\")
    lines += [spec.row_header + " & " + metric_header + r" \\", r"\midrule"]
    for class_order in spec.class_orders:
        best = _column_best(rows, class_order, cols)
        # The paper's table is one forward-only block, so the italic class-order
        # sub-header appears only when there is more than one block.
        if len(spec.class_orders) > 1:
            lines.append(
                rf"\multicolumn{{{len(cols) + 1}}}{{l}}{{\textit{{"
                + class_order.capitalize()
                + r"}} \\"
            )
        for key, label in _order_rows(rows, spec, class_order):
            row = rows[(key, class_order)]
            cells = [_cell(row, col, best, "tex") for col in cols]
            lines.append(f"{_tex_label(label)} & " + " & ".join(cells) + r" \\")
            if row[SEEDS_KEY] > 1:
                lines.append(
                    " & "
                    + " & ".join(rf"{{\scriptsize$\pm${_fmt(row[f'{col}_std'])}}}" for col in cols)
                    + r" \\"
                )
            gain = gain_over_endpoints(rows, key, class_order, cols)
            if gain:
                lines.append(
                    rf"\quad {GAIN_LABEL} & "
                    + " & ".join(rf"{{\scriptsize${gain[col]:+.4f}$}}" for col in cols)
                    + r" \\"
                )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def write_results_csv(
    rows: Mapping[tuple[str, str], Mapping[str, float]], spec: TableSpec, path: str | Path
) -> None:
    """Write the same table as machine-readable rows, in spec order.

    The schema is also the one ``--reference`` expects of a transcription CSV, so the
    rendered numbers and the transcription can be compared cell by cell with no reshaping.
    """
    cols = table_cols(spec.directions, spec.aggregations)
    std_cols = [f"{col}_std" for col in cols] if spec.seed_runs else []
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "method",
                "class_order",
                *cols,
                *([SEEDS_KEY] if std_cols else []),
                *std_cols,
            ],
        )
        writer.writeheader()
        for class_order in spec.class_orders:
            for key, _label in _order_rows(rows, spec, class_order):
                row = rows[(key, class_order)]
                record: dict[str, str | float] = {
                    "method": key,
                    "class_order": class_order,
                    **{col: _fmt(row[col]) for col in cols},
                }
                if std_cols:
                    record[SEEDS_KEY] = row[SEEDS_KEY]
                    record.update({std: _fmt(row.get(std, 0.0)) for std in std_cols})
                writer.writerow(record)


def compare_reference(
    rows: Mapping[tuple[str, str], Mapping[str, float]], spec: TableSpec, reference_csv: str | Path
) -> list[str]:
    """Compare the cells with the transcription of the paper's table, and return the failures.

    Table 1's provenance notes expect third-decimal disagreements between the pipeline
    and the hand transcription. The function therefore prints the number of cells compared
    and the largest difference, and only the differences beyond
    ``spec.reference_tolerance`` are listed and count as failures.
    """
    cols = table_cols(spec.directions, spec.aggregations)
    reference_csv = check_file(
        reference_csv, "the reference CSV", "Correct the path, or leave out --reference."
    )
    failures: list[str] = []
    compared, max_diff = 0, 0.0
    with open(reference_csv, newline="", encoding="utf-8") as handle:
        for ref in csv.DictReader(handle):
            key = (ref["method"], ref["class_order"])
            row = rows.get(key)
            if row is None:
                failures.append(f"{key}: reference row has no measured counterpart")
                continue
            for col in cols:
                if not ref.get(col):
                    continue
                diff = abs(float(ref[col]) - row[col])
                compared += 1
                max_diff = max(max_diff, diff)
                if diff > spec.reference_tolerance:
                    failures.append(
                        f"{key} {col}: measured {row[col]:.4f}, reference "
                        f"{float(ref[col]):.4f} (diff {diff:.4f})"
                    )
    print(
        f"reference: {compared} cells compared, max abs diff {max_diff:.4f}, "
        f"tolerance {spec.reference_tolerance:g}, {len(failures)} beyond it"
    )
    for failure in failures:
        print(f"  MISMATCH {failure}")
    return failures


def render_results_table(
    curves_csv: str | Path, out_dir: str | Path, cfg: Config | None = None
) -> tuple[Path, ...]:
    """Write ``<basename>.csv``, ``.md``, and ``.tex`` under ``out_dir`` from one curves CSV."""
    curves = aggregate_phase_curves(curves_csv)
    spec = table_spec(cfg, curves)
    rows = collapse_table_rows(curves, spec)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{spec.basename}.csv"
    write_results_csv(rows, spec, csv_path)
    md_path = out_dir / f"{spec.basename}.md"
    md_path.write_text(render_results_md(rows, spec), encoding="utf-8")
    tex_path = out_dir / f"{spec.basename}.tex"
    tex_path.write_text(render_results_tex(rows, spec), encoding="utf-8")
    return (csv_path, md_path, tex_path)


# --- transfer table -----------------------------------------------------------------


def _report_metrics(cfg: Config | None) -> tuple[str, ...]:
    declared = cfg.get("artifact.metrics.report_directions") if cfg is not None else None
    metrics = tuple(declared or (f"{direction}_r1" for direction in DIRECTIONS))
    for metric in metrics:
        direction = metric.rsplit("_", 1)[0]
        if direction not in DIRECTION_LABELS_TEX:
            raise ValueError(
                f"report metric {metric!r} names no known retrieval "
                f"direction; expected one of {list(DIRECTIONS)}"
            )
    return metrics


def load_transfer_metrics(
    path: str | Path, metrics: Sequence[str]
) -> dict[tuple[str, str, str], dict[str, float]]:
    """Return (method, variant, metric) -> {measure: value}, raising a ``KeyError`` on a gap.

    ``method`` and ``variant`` are the display strings of
    :data:`alphawise.naming.TRANSFER_DISPLAY`, which the summarize stage stamps into
    the CSV, so both stages resolve row identity through the same mapping.
    """
    path = check_file(
        path,
        "the measures CSV",
        "Write it with python -m alphawise.eval.transfer matrix, or correct the path.",
    )
    table = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cells = {measure: float(row[measure]) for measure in MEASURES}
            # A seed-averaged row carries its spread, and a single run carries none.
            cells[SEEDS_KEY] = int(row.get(SEEDS_KEY) or 1)
            if cells[SEEDS_KEY] > 1:
                cells.update(
                    {f"{measure}_std": float(row[f"{measure}_std"]) for measure in MEASURES}
                )
            table[(row["method"], row["variant"], row["metric"])] = cells
    for method in TRANSFER_METHODS:
        for metric in metrics:
            for variant in TRANSFER_VARIANTS:
                if (method, variant, metric) not in table:
                    raise KeyError(f"missing row: {(method, variant, metric)}")
    return table


def _transfer_cells(base: float, alphawise: float, higher_is_better: int) -> tuple[str, str, str]:
    base_wins = (base >= alphawise) if higher_is_better > 0 else (base <= alphawise)

    # \mathbf is used inside math mode rather than \textbf around it, because \textbf cannot
    # reach digits that are already in math mode, so the bold would silently not render.
    def fmt(value: float, bold: bool) -> str:
        return rf"$\mathbf{{{value:+.4f}}}$" if bold else f"${value:+.4f}$"

    return fmt(base, base_wins), fmt(alphawise, not base_wins), f"${alphawise - base:+.4f}$"


def render_transfer_tex(
    table: Mapping[tuple[str, str, str], Mapping[str, float]], metrics: Sequence[str]
) -> str:
    """Return the transfer table as a LaTeX ``table*`` float, three rows per base method.

    The rows are Base, + AlphaWiSE, and their difference, one column block per
    retrieval direction, plus a std line under any variant averaged over several
    seeds. ``table`` is :func:`load_transfer_metrics` output, which has already
    refused to return unless every (method, variant, metric) cell exists, so nothing
    is guarded here. The float needs booktabs and ``multirow``.
    """
    columns = [(metric, measure) for metric in metrics for measure in MEASURES]
    spans, rules, start = [], [], 3
    for metric in metrics:
        label = DIRECTION_LABELS_TEX[metric.rsplit("_", 1)[0]]
        spans.append(rf"\multicolumn{{{len(MEASURES)}}}{{c}}{{{label}}}")
        rules.append(rf"\cmidrule(lr){{{start}-{start + len(MEASURES) - 1}}}")
        start += len(MEASURES)

    lines = [
        r"\begin{table*}[t]",
        r"  \centering",
        f"  \\caption{{{TRANSFER_CAPTION}}}",
        r"  \label{tab:cl-transfer}",
        f"  \\begin{{tabular}}{{ll{'c' * len(columns)}}}",
        r"    \toprule",
        "    & & " + " & ".join(spans) + r" \\",
        "    " + " ".join(rules),
        "    Base method & Variant & "
        + " & ".join(MEASURES[measure][0] for _, measure in columns)
        + r" \\",
        r"    \midrule",
    ]
    for index, method in enumerate(TRANSFER_METHODS):
        base_row: list[str]
        alpha_row: list[str]
        delta_row: list[str]
        base_row, alpha_row, delta_row = [], [], []
        std_rows: dict[str, list[str]] = {variant: [] for variant in TRANSFER_VARIANTS}
        for metric, measure in columns:
            base = table[(method, "Base", metric)][measure]
            alphawise = table[(method, "+ AlphaWiSE", metric)][measure]
            cells = _transfer_cells(base, alphawise, MEASURES[measure][1])
            for row, cell in zip((base_row, alpha_row, delta_row), cells):
                row.append(cell)
            for variant in TRANSFER_VARIANTS:
                spread = table[(method, variant, metric)].get(f"{measure}_std")
                if spread is not None:
                    std_rows[variant].append(rf"{{\scriptsize$\pm${spread:.4f}}}")
        block = ["      & Base        & " + " & ".join(base_row) + r" \\"]
        if std_rows["Base"]:
            block.append(
                r"      & \quad{\scriptsize std} & " + " & ".join(std_rows["Base"]) + r" \\"
            )
        block.append("      & + AlphaWiSE & " + " & ".join(alpha_row) + r" \\")
        if std_rows["+ AlphaWiSE"]:
            block.append(
                r"      & \quad{\scriptsize std} & " + " & ".join(std_rows["+ AlphaWiSE"]) + r" \\"
            )
        block.append(r"      & $\Delta$    & " + " & ".join(delta_row) + r" \\")
        lines.append(f"    \\multirow{{{len(block)}}}{{*}}{{{method}}}")
        lines.extend(block)
        if index != len(TRANSFER_METHODS) - 1:
            lines.append(r"    \midrule")
    lines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def render_transfer_table(
    matrix_csv: str | Path, out_dir: str | Path, cfg: Config | None = None
) -> Path:
    """Write the transfer table's ``.tex`` under ``out_dir`` from one measures CSV."""
    metrics = _report_metrics(cfg)
    out_path = Path(out_dir) / TRANSFER_BASENAME
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        render_transfer_tex(load_transfer_metrics(matrix_csv, metrics), metrics), encoding="utf-8"
    )
    return out_path


# --- command line -------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Render one of the two tables from a CSV, one subcommand each.

    ``results`` reads the evaluator's curves CSV (``method``, ``class_order``,
    ``train_phase``, ``eval_phase``, and the six ``a2t_r1`` .. ``i2t_map`` cells) and
    the artifact config that declares the rows. ``--reference`` additionally compares the
    rendered cells with a transcription CSV in the same schema as the written one.
    ``transfer`` reads the summarize stage's measures CSV (``method``, ``variant``,
    ``metric`` plus one column per measure).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="table", required=True)

    results = sub.add_parser(
        "results", help="render the per-class-order retrieval table from a curves CSV"
    )
    results.add_argument(
        "--curves", type=Path, required=True, help="curves CSV written by alphawise.eval.runner"
    )
    results.add_argument(
        "--config",
        action="append",
        default=[],
        required=True,
        help="artifact config declaring the rows, the phase window, and the layout; repeatable",
    )
    results.add_argument(
        "--reference",
        type=Path,
        help="CSV transcription of the paper's table to compare the rendered cells with",
    )
    results.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="output directory for the table, written as CSV, Markdown, and LaTeX",
    )

    transfer = sub.add_parser(
        "transfer", help="render the backward and forward transfer table from a measures CSV"
    )
    transfer.add_argument(
        "--matrix",
        type=Path,
        required=True,
        help="measures CSV written by alphawise.eval.transfer matrix",
    )
    transfer.add_argument(
        "--config",
        action="append",
        default=[],
        required=True,
        help="artifact config, repeatable; may declare artifact.metrics.report_directions, the "
        "metrics of the table, which default to R@1 in each direction",
    )
    transfer.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="output directory for the table, written as LaTeX",
    )

    args = parser.parse_args(argv)
    from ..config import load as load_config

    cfg = load_config(*args.config)

    if args.table == "results":
        written = render_results_table(args.curves, args.out_dir, cfg)
        for path in written:
            print(f"wrote {path}")
        if args.reference:
            curves = aggregate_phase_curves(args.curves)
            spec = table_spec(cfg, curves)
            if compare_reference(collapse_table_rows(curves, spec), spec, args.reference):
                return 1
        return 0

    print(f"wrote {render_transfer_table(args.matrix, args.out_dir, cfg)}")
    return 0


if __name__ == "__main__":
    run_command(main)
