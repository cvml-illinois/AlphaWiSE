"""The results table renders every method of a curves file, including one the paper does not
name, when the artifact config declares no method list.

    python tests/library/test_tables.py      (or: python -m pytest tests)
"""

import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import alphawise.eval.transfer as transfer  # noqa: E402
from alphawise.analysis.coefficients import read_alphas  # noqa: E402
from alphawise.analysis.tables import (  # noqa: E402
    aggregate_phase_curves,
    compare_reference,
    load_transfer_metrics,
    render_results_table,
    table_spec,
)
from alphawise.eval.runner import CSV_FIELDS  # noqa: E402
from alphawise.naming import metric_cols  # noqa: E402
from alphawise.utils.checks import FileNotFoundStop  # noqa: E402
from support import SCRIPTS, load_module, raises  # noqa: E402


def curves_file(path: Path, methods) -> None:
    """A curves CSV with every cell up to the diagonal, phases 0 to 2, one score per method."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for index, (method, phases) in enumerate(methods):
            for train_phase in phases:
                for eval_phase in range(train_phase + 1):
                    writer.writerow(
                        {
                            "method": method,
                            "class_order": "forward",
                            "pool": "per_phase",
                            "train_phase": train_phase,
                            "eval_phase": eval_phase,
                            **{col: f"{0.1 * (index + 1):.6f}" for col in metric_cols()},
                        }
                    )


class _Config(dict):
    def get(self, dotted, default=None):
        return super().get(dotted, default)


def test_rows_outside_the_paper():
    with tempfile.TemporaryDirectory() as scratch:
        curves = Path(scratch) / "curves.csv"
        curves_file(
            curves,
            [
                ("my_fusion", (1, 2)),
                ("bootstrap", (0,)),
                ("ewc", (1, 2)),
                ("my_fusion_s1", (1, 2)),
                ("other_method", (1, 2)),
            ],
        )
        cfg = _Config({"artifact.seed_runs": {"my_fusion": ["my_fusion", "my_fusion_s1"]}})
        csv_path, md_path, tex_path = render_results_table(curves, Path(scratch) / "out", cfg)
        rows = [row["method"] for row in csv.DictReader(csv_path.open())]
        # The paper's rows first, in their order, then the others in file order; the bootstrap
        # and a run averaged into another row are not rows of their own.
        assert rows == ["ewc", "my_fusion", "other_method"], rows
        assert "| my_fusion" in md_path.read_text()
        assert r"my\_fusion &" in tex_path.read_text()


def test_missing_results_stop():
    """A command that reads a results file stops when the file is not there, and its message names
    the file and the way on."""
    summarize = load_module(SCRIPTS / "summarize.py")
    with tempfile.TemporaryDirectory() as scratch:
        curves, absent = Path(scratch) / "curves.csv", Path(scratch) / "typo"
        curves_file(curves, [("ewc", (1, 2))])
        spec = table_spec(None, aggregate_phase_curves(curves))
        for call, what, way_on in (
            (lambda: aggregate_phase_curves(absent), "the curves CSV", "alphawise.eval.runner"),
            (
                lambda: transfer.main(["validate", "--curves", str(absent)]),
                "the curves CSV",
                "alphawise.eval.runner",
            ),
            (lambda: compare_reference({}, spec, absent), "the reference CSV", "--reference"),
            (
                lambda: load_transfer_metrics(absent, ()),
                "the measures CSV",
                "alphawise.eval.transfer matrix",
            ),
            (lambda: summarize.main(["barrier", str(absent)]), "the scan record", "barrier.py"),
            (lambda: read_alphas(absent), "the coefficient file", "Run the command that writes"),
        ):
            raises(FileNotFoundStop, call, f"{what} is not there: {absent}. ", way_on)


if __name__ == "__main__":
    test_rows_outside_the_paper()
    test_missing_results_stop()
    print(
        "tables OK: a method outside the paper's list renders under its key, after the paper's "
        "rows and in file order, without the bootstrap and the averaged seed runs; a results "
        "file that is not there stops the command that reads it"
    )
