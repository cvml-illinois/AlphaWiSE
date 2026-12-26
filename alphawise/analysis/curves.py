"""Figure 3: retention curves over the continual-learning phases.

The figure has one panel per retrieval direction and one line per method. It is drawn on a
canvas as wide as the paper's text, in serif type with titles and axis labels at the paper's
body size. One figure covers a single class order, the curves CSV's ``class_order`` column,
which is chosen by the caller since a curves file may carry both.

The line styles carry the argument. Each fixed blend, a WiSE-FT row of Table 1, is
color-paired with the AlphaWiSE curve built from the same two endpoints, dotted with an
open marker against dashed with a filled one, so a pair reads as "one global alpha" versus
"one learned alpha per tensor". The five continual-learning baselines stay thin, solid, and
muted behind both. N and the other rows of Table 1 are not drawn, as in Figure 3 of the
paper.

A method the artifact config lists under ``artifact.seed_runs`` is drawn as the mean
of its runs, with a band of one sample standard deviation on either side. At the
paper's spreads the band is narrower than the line, which is the point of drawing it.

The eleven series of the paper have their styles here. Any other method of the curves file
is left out unless ``--method KEY`` names it. Such a method is added as a solid line in a
color of matplotlib's default cycle, with its key as its label, and one printed line lists
the methods left out that are no method of the paper, no seed run of one
(``<key>_s<number>``), and not the bootstrap. The axes span phases 1 to 7 and a fixed range
per metric (for R@1, those of Figure 3 of the paper), and grow only when a drawn point lies
outside them.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from statistics import mean, stdev
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from . import style
from ..naming import (
    BOOTSTRAP_METHOD,
    CLASS_ORDERS,
    DIRECTIONS,
    DIRECTION_LABELS_TEX,
    METHOD_LABELS,
    METHOD_OPTION,
    METRIC_LABELS,
    listed,
)
from ..utils.checks import ValueStop, run_command

#: (direction, panel label) in the panel order of Figure 3. Both come from
#: :mod:`alphawise.naming`, so the panels cannot drift from the Table 1 column groups.
TASKS = tuple((direction, DIRECTION_LABELS_TEX[direction]) for direction in DIRECTIONS)
PANEL_LETTERS = ("(a)", "(b)", "(c)")
YLIM = {"map": (0.05, 0.62), "r1": (0.00, 0.68)}
DASHES = (4.4, 1.6)
GAP_COLOR = "#A50F15"
FIRST_PHASE, LAST_PHASE = 1, 7
#: The suffix of a run that a curves file keeps beside its method, ``<key>_s<number>``.
SEED_RUN = re.compile(r"_s\d+$")

#: (method key, legend label, color, linestyle, linewidth, marker, markersize, family).
#: Keys and labels come from :mod:`alphawise.naming`, so the legend cannot drift from
#: Table 1's rows. Family drives z-order, emphasis, and the legend row of a method.
CURVE_STYLES = tuple(
    (key, METHOD_LABELS[key], *styling)
    for key, styling in (
        ("lwf", ("#332288", "-", 1.2, "v", 3.0, "base")),
        ("ewc", ("#88CCEE", "-", 1.2, "^", 3.0, "base")),
        ("der", ("#44AA99", "-", 1.2, "x", 3.5, "base")),
        ("icarl", ("#117733", "-", 1.2, "+", 3.5, "base")),
        ("cclip", ("#AA4499", "-", 1.2, "*", 4.0, "base")),
        ("wiseft_n_ewc", ("#A50F15", ":", 1.5, "D", 3.2, "wiseft")),
        ("wiseft_n_lwf", ("#D55E00", ":", 1.5, "o", 3.2, "wiseft")),
        ("wiseft_n_icarl", ("#E69F00", ":", 1.5, "s", 3.2, "wiseft")),
        ("alphawise_n_ewc", ("#A50F15", "--", 2.2, "D", 4.5, "ours")),
        ("alphawise_n_lwf", ("#D55E00", "--", 2.2, "o", 4.5, "ours")),
        ("alphawise_n_icarl", ("#E69F00", "--", 2.2, "s", 4.5, "ours")),
    )
)
_FAMILY_ZORDER = {"ours": 6, "wiseft": 4, "added": 3, "base": 2}


def series_styles(added: Sequence[str] = ()) -> tuple:
    """Return :data:`CURVE_STYLES`, followed by a style for each method of ``added`` that has none:
    its key as the label and a color of matplotlib's default cycle. The added methods form a
    family of their own, so they enter neither the gap annotation nor a legend row of the
    paper's series."""
    styled = {style[0] for style in CURVE_STYLES}
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    extra = [key for key in dict.fromkeys(added) if key not in styled]
    return CURVE_STYLES + tuple(
        (key, key, cycle[index % len(cycle)], "-", 1.4, "o", 3.0, "added")
        for index, key in enumerate(extra)
    )


def phase_range(curves: dict, styles: tuple) -> tuple[int, int]:
    """Return the first and last phase of the x axis: those of the paper, widened to the phases of
    the series in ``styles`` when one of them lies outside."""
    drawn = [phase for key, *_ in styles for phase in curves.get(key, ())]
    return min([FIRST_PHASE, *drawn]), max([LAST_PHASE, *drawn])


def value_range(metric: str, values: Sequence[float]) -> tuple[float, float]:
    """Return the y-axis limits of one metric: its fixed range (for R@1, that of Figure 3 of the
    paper), widened by a margin when a drawn value lies outside it."""
    low, high = YLIM[metric]
    if values and (min(values) < low or max(values) > high):
        margin = 0.05 * (max(high, *values) - min(low, *values))
        low = min(low, min(values) - margin)
        high = max(high, max(values) + margin)
    return low, high


def load_phase_curves(path: str | Path) -> dict[str, dict[str, dict[int, dict[str, float | None]]]]:
    """Return class order -> method -> phase -> ``a2t_avg_r1``-style column -> value.

    The function reads the evaluator's raw curves CSV and collapses it through the same
    :func:`alphawise.analysis.tables.aggregate_phase_curves` the results table uses, so
    the figure and the table can never disagree about what a phase's score is. Class
    order stays part of a row's identity, because keying on (method, phase) alone would let
    the forward and reverse rows for one phase overwrite each other.
    """
    from .tables import aggregate_phase_curves

    curves: dict[str, dict[str, dict[int, dict[str, float | None]]]] = {}
    for (method, class_order), phases in aggregate_phase_curves(path).items():
        methods = curves.setdefault(class_order, {})
        methods[method] = {phase: dict(columns) for phase, columns in phases.items()}
    return curves


def group_seed_runs(curves: dict, seed_runs: dict[str, Sequence[str]]) -> tuple[dict, dict]:
    """Store the mean curve of every seed group under its method, and return (curves, spread).

    ``seed_runs`` maps a drawn method to the run keys averaged into it, as the artifact
    config declares. ``spread`` has the shape of ``curves`` and holds the sample
    standard deviation of every point. The function raises a ``KeyError`` for a run absent
    from a class order, since a band over fewer seeds than declared would go unnoticed.
    """
    spread: dict = {order: {} for order in curves}
    for order, methods in curves.items():
        for method, runs in seed_runs.items():
            missing = [run for run in runs if run not in methods]
            if missing:
                raise KeyError(f"seed runs {missing} of {method!r} have no {order!r} rows")
            phases = sorted(set.intersection(*(set(methods[run]) for run in runs)))
            means, stds = {}, {}
            for phase in phases:
                columns = methods[runs[0]][phase]
                values = {col: [methods[run][phase][col] for run in runs] for col in columns}
                means[phase] = {col: mean(v) for col, v in values.items()}
                stds[phase] = {col: stdev(v) if len(v) > 1 else 0.0 for col, v in values.items()}
            methods[method] = means
            spread[order][method] = stds
    return curves, spread


def _line_kwargs(
    color: str | tuple[float, ...],
    linestyle: str,
    linewidth: float,
    marker: str,
    markersize: float,
    family: str,
) -> dict:
    kwargs = dict(color=color, linewidth=linewidth, marker=marker, markersize=markersize)
    if family == "ours":
        kwargs.update(
            dashes=DASHES, markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.6
        )
    elif family == "wiseft":
        kwargs.update(
            linestyle=linestyle, markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.0
        )
    else:
        kwargs.update(linestyle=linestyle)
        if marker in ("x", "+"):
            kwargs.update(markeredgewidth=1.0)
    return kwargs


def _draw_panel(
    ax: Axes, curves: dict, column: str, spread: dict | None = None, styles: tuple = CURVE_STYLES
) -> list:
    """Draw one direction and annotate the final-phase gap between the best AlphaWiSE curve and
    the best baseline. Return every value drawn, for the range of the y axis."""
    finals: dict[str, dict[int, float]] = {}
    drawn: list = []
    for key, label, color, linestyle, linewidth, marker, markersize, family in styles:
        points = curves.get(key)
        if not points:
            continue
        phases = sorted(p for p in points if points[p].get(column) is not None)
        if not phases:
            continue
        values = [points[p][column] for p in phases]
        drawn += values
        ax.plot(
            phases,
            values,
            label=label,
            zorder=_FAMILY_ZORDER[family],
            alpha=1.0 if family != "base" else 0.9,
            **_line_kwargs(color, linestyle, linewidth, marker, markersize, family),
        )
        band = (spread or {}).get(key)
        if band:
            widths = [band.get(p, {}).get(column, 0.0) for p in phases]
            ax.fill_between(
                phases,
                [v - w for v, w in zip(values, widths)],
                [v + w for v, w in zip(values, widths)],
                color=color,
                alpha=0.22,
                linewidth=0,
                zorder=_FAMILY_ZORDER[family] - 1,
            )
        if family in ("ours", "base"):
            best = finals.setdefault(family, {})
            for phase, value in zip(phases, values):
                best[phase] = max(best.get(phase, value), value)

    reached = finals.get("ours", {}).keys() & finals.get("base", {}).keys()
    if reached:
        last = max(reached)
        gap = finals["ours"][last] - finals["base"][last]
        ax.annotate(
            f"{gap:+.3f}",
            xy=(last + 0.15, (finals["ours"][last] + finals["base"][last]) / 2),
            fontsize=8,
            color=GAP_COLOR,
            ha="left",
            va="center",
        )
    return drawn


def _legend_rows(curves: dict, styles: tuple = CURVE_STYLES) -> tuple[list, list, int]:
    """Return proxy handles in column-major order, so each method family renders as its own row."""
    families: dict[str, list] = {"base": [], "wiseft": [], "ours": [], "added": []}
    for key, label, color, linestyle, linewidth, marker, markersize, family in styles:
        if key in curves:
            handle = Line2D(
                [], [], **_line_kwargs(color, linestyle, linewidth, marker, markersize, family)
            )
            families[family].append((handle, label))
    rows = [row for row in families.values() if row]
    ncol = max((len(row) for row in rows), default=1)
    spacer = (Line2D([], [], linestyle="none", marker="none"), "")
    for row in rows:
        row.extend([spacer] * (ncol - len(row)))

    handles, labels = [], []
    for index in range(ncol):
        for row in rows:
            handle, label = row[index]
            handles.append(handle)
            labels.append(label)
    return handles, labels, ncol


def plot_retention_curves(
    curves: dict,
    metric: str,
    out_paths: Sequence[str | Path],
    *,
    class_order: str,
    spread: dict | None = None,
    dpi: int = 300,
    methods: Sequence[str] = (),
) -> tuple[Path, ...]:
    """Plot one row of direction panels for a single metric ("map" or "r1") and one class order.

    ``curves`` is the nested mapping ``load_phase_curves`` returns, ``spread`` the
    matching standard deviations from :func:`group_seed_runs` when seed groups were
    drawn. ``class_order`` is required rather than defaulted so a caller cannot render
    one class order while believing it drew the other. ``methods`` adds methods of
    ``curves`` to the series of the paper (:func:`series_styles`).
    """
    if metric not in METRIC_LABELS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {sorted(METRIC_LABELS)}")
    if class_order not in curves:
        raise KeyError(f"no rows for class order {class_order!r}; file has {sorted(curves)}")
    curves = curves[class_order]
    spread = (spread or {}).get(class_order)
    # matplotlib types the keys of rc as the literal names of its settings, a type that its oldest
    # supported release does not define.
    with plt.rc_context(style.PAPER_RC):  # type: ignore[arg-type]
        styles = series_styles(methods)
        first_phase, last_phase = phase_range(curves, styles)
        fig, axes = plt.subplots(
            1, len(TASKS), figsize=(6.5, 2.4), sharey=True, constrained_layout=True, squeeze=False
        )
        axes = axes[0]
        drawn: list = []
        for ax, letter, (task, task_label) in zip(axes, PANEL_LETTERS, TASKS):
            drawn += _draw_panel(ax, curves, f"{task}_avg_{metric}", spread, styles)
            ax.set_title(f"{letter} {task_label}", pad=4)
            ax.set_xlabel("Phase")
            ax.set_xticks(range(first_phase, last_phase + 1))
            ax.set_xlim(0.8 + (first_phase - FIRST_PHASE), last_phase + 0.6)
        axes[0].set_ylabel(METRIC_LABELS[metric])
        axes[0].set_ylim(*value_range(metric, drawn))

        handles, labels, ncol = _legend_rows(curves, styles)
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=ncol,
            bbox_to_anchor=(0.5, -0.30 if len(handles) > 2 * ncol else -0.20),
        )
        return style.save_figure(fig, out_paths, dpi=dpi)


def undrawn_methods(
    methods: Sequence[str], drawn: Sequence[str], seed_runs: dict[str, Sequence[str]]
) -> list:
    """Return the user's own methods that the figure leaves out: those of a curves file that are
    neither drawn, nor a run of a drawn seed group, whose mean stands for them, nor a method
    of the paper (:data:`METHOD_LABELS`) or a seed run of one, nor the bootstrap, which
    Figure 3 leaves out on purpose."""
    averaged = {run for method, runs in seed_runs.items() if method in drawn for run in runs}
    return [
        method
        for method in methods
        if method not in drawn
        and method not in averaged
        and method != BOOTSTRAP_METHOD
        and SEED_RUN.sub("", method) not in METHOD_LABELS
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Render the retention-curve figure, one file per metric and output format.

    The curves CSV is the evaluator's, as written by ``alphawise.eval.runner``: one row
    per (method, class order, train phase, eval phase) with the six ``a2t_r1`` ..
    ``i2t_map`` cells, which :func:`load_phase_curves` collapses per train phase.
    Methods outside :data:`CURVE_STYLES` are read and then not drawn, which is how the Table 1
    rows of N, the merging rules, and the learned global coefficient stay out of the figure.
    One line lists the methods left out that are no method of the paper, no seed run of one,
    and not the bootstrap, and ``--method KEY`` adds any method of the file to the figure.
    ``--config`` names the artifact config whose ``artifact.seed_runs`` groups repeated
    fits into one mean curve with a band.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--curves", type=Path, required=True, help="curves CSV written by alphawise.eval.runner"
    )
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="artifact config declaring artifact.seed_runs; repeatable",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="output directory for the figures, written as <basename>_<metric>.<format>",
    )
    parser.add_argument(
        "--basename",
        default="retention_curves",
        help="stem of the figure file names (default: %(default)s)",
    )
    parser.add_argument(
        "--metric",
        choices=["map", "r1", "both"],
        default="both",
        help="metric to draw: map for mAP, r1 for R@1, or both for one figure of each "
        "(default: %(default)s)",
    )
    # Figure 3 is drawn from the forward class order, so forward is the default. A file
    # carrying both class orders needs the choice made, not guessed.
    parser.add_argument(
        "--class-order",
        default="forward",
        choices=CLASS_ORDERS,
        help="class order to draw (default: %(default)s)",
    )
    parser.add_argument(
        "--format",
        action="append",
        dest="formats",
        help="output format; repeat for several (default: pdf and png)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="figure resolution in dots per inch (default: %(default)s)",
    )
    parser.add_argument(
        METHOD_OPTION,
        action="append",
        default=[],
        metavar="KEY",
        help="adds a method of the curves file to the series of the paper, "
        "as a solid line in a color of the default cycle with its key "
        "as its label; repeatable",
    )
    args = parser.parse_args(argv)

    curves = load_phase_curves(args.curves)
    seed_runs: dict[str, Sequence[str]]
    spread, seed_runs = None, {}
    if args.config:
        from ..config import load as load_config

        seed_runs = load_config(*args.config).get("artifact.seed_runs") or {}
        curves, spread = group_seed_runs(curves, seed_runs)
    present = list(curves.get(args.class_order, ()))
    absent = [key for key in args.method if key not in present]
    if absent:
        raise ValueStop(
            f"{METHOD_OPTION} names {', '.join(absent)}, and {args.curves} holds no "
            f"{args.class_order} row of it; the methods of the file are {listed(present)}"
        )
    left_out = undrawn_methods(
        present, [style[0] for style in series_styles(args.method)], seed_runs
    )
    if left_out:
        print(
            f"note: {len(left_out)} method(s) of {args.curves} are not drawn: "
            f"{listed(left_out)}; {METHOD_OPTION} KEY adds one of them to the figure, under "
            f"its key",
            flush=True,
        )
    metrics = ["map", "r1"] if args.metric == "both" else [args.metric]
    for metric in metrics:
        out_paths = style.output_paths(
            args.out_dir, f"{args.basename}_{metric}", args.formats or ("pdf", "png")
        )
        for path in plot_retention_curves(
            curves,
            metric,
            out_paths,
            class_order=args.class_order,
            spread=spread,
            dpi=args.dpi,
            methods=args.method,
        ):
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    run_command(main)
