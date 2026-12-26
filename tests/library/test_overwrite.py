"""A command that trains, fits, merges, evaluates or scans a model never replaces its result
without being told to.

Every such command of the repository is run up to its first piece of work, with that work
replaced: on a result that exists it has to stop before it, name the file, and say how to go
on. The option that allows replacing is ``--overwrite``, and ``ALPHAWISE_OVERWRITE=1`` in the
environment turns it on for a command that another command started.

    python tests/library/test_overwrite.py
"""

import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import alphawise.eval.runner as runner  # noqa: E402
import alphawise.fusion.fit as fit  # noqa: E402
from alphawise.utils.checks import (  # noqa: E402
    OVERWRITE_OPTION,
    OVERWRITE_VARIABLE,
    add_overwrite_option,
)
from support import (  # noqa: E402
    ENDPOINT_SCRIPTS,
    FIT_CONFIG,
    REGISTRY,
    SCRIPTS,
    Resolved,
    endpoint_script_main,
    load_module,
    patched,
    raises,
    repository_stand_in,
    train,
)

MODEL, COEFFICIENTS = "learnable_wiseft_model.pth", "learned_alphas.pth"
#: The scripts that fit coefficients write both files of a phase, the merges the model alone.
FITS = ("granularity", "matched_updates")
WAYS_ON = ("Pass --overwrite to replace it", "--phases", "--out-dir")


def stopped_at_the_work(*args, **kwargs):
    raise Resolved


def fit_main(run, phases, *flags):
    """The fit's main up to its first phase."""
    with patched(fit, fit_phase=stopped_at_the_work), contextlib.redirect_stdout(io.StringIO()):
        fit.main(
            [
                "--config",
                str(FIT_CONFIG),
                "--out-dir",
                str(run),
                "--phases",
                ",".join(str(phase) for phase in phases),
                *flags,
            ]
        )


def run_directories(name: str) -> list:
    """The run directories one call of a writer of ``ENDPOINT_SCRIPTS`` fills."""
    run = Path(ENDPOINT_SCRIPTS[name][-1])
    if name == "task_arithmetic":
        return [run / f"lambda_{scaling}" for scaling in ("0.25", "0.75", "1")]
    return [run]


def check_run_directory(call, run: Path, writes_coefficients: bool) -> None:
    """``call(phases, *flags)`` runs a writer of the run directory ``run`` up to its work."""
    run.mkdir(parents=True)  # a folder that exists and holds no result is no obstacle
    raises(Resolved, lambda: call((1, 2)))
    result = run / "phase_2" / MODEL
    result.parent.mkdir()
    result.touch()
    # The stop names phase 2 although phase 1 is the first of the list: nothing was worked on.
    raises(
        FileExistsError,
        lambda: call((1, 2)),
        f"the phase-2 fused checkpoint of this run exists already: {result}",
        *WAYS_ON,
    )
    raises(Resolved, lambda: call((1,)))  # the phase that has no result
    raises(Resolved, lambda: call((1, 2), OVERWRITE_OPTION))
    coefficients = run / "phase_1" / COEFFICIENTS
    coefficients.parent.mkdir()
    coefficients.touch()
    if writes_coefficients:
        raises(
            FileExistsError,
            lambda: call((1,)),
            f"the phase-1 coefficient file of this run exists already: {coefficients}",
        )
    else:
        raises(Resolved, lambda: call((1,)))


def test_run_directory_writers_stop_before_they_replace_a_result():
    """The fit, the two scripts that repeat its protocol, and the four merges."""
    with repository_stand_in():
        check_run_directory(
            lambda phases, *flags: fit_main(Path("fits/fit"), phases, *flags),
            Path("fits/fit"),
            writes_coefficients=True,
        )
        for name, arguments in ENDPOINT_SCRIPTS.items():
            if "--out-dir" not in arguments:
                continue
            for run in run_directories(name):
                check_run_directory(
                    lambda phases, *flags: endpoint_script_main(name, FIT_CONFIG, phases, *flags),
                    run,
                    writes_coefficients=name in FITS,
                )
                # The next run directory of the same call is checked on a fresh start.
                for phase in (1, 2):
                    for held in (run / f"phase_{phase}").iterdir():
                        held.unlink()


def test_single_file_writers_stop_before_they_replace_a_result():
    """The scans, scores and searches that write one record, the evaluation, and the soups."""
    with repository_stand_in():
        cases = []
        for name, what in (
            ("barrier", "the record of this scan"),
            ("compute_cost", "the record of this measurement"),
        ):
            phases = (2,) if name == "compute_cost" else (1, 2)
            cases.append(
                (
                    Path(ENDPOINT_SCRIPTS[name][-1]),
                    what,
                    lambda *flags, name=name, phases=phases: endpoint_script_main(
                        name, FIT_CONFIG, phases, *flags
                    ),
                )
            )

        heldout = load_module(SCRIPTS / "heldout_loss.py")

        def heldout_main(*flags):
            with patched(heldout, load=stopped_at_the_work):
                heldout.main(
                    [
                        "--config",
                        str(FIT_CONFIG),
                        "--method",
                        "ewc",
                        "--out",
                        "heldout.json",
                        *flags,
                    ]
                )

        def runner_main(*flags):
            with patched(runner, load_config=stopped_at_the_work):
                runner.main(
                    [
                        "--config",
                        str(REGISTRY),
                        "--method",
                        "ewc",
                        "--class-order",
                        "forward",
                        "--out",
                        "curves.csv",
                        *flags,
                    ]
                )

        example = load_module(SCRIPTS / "retrieval_example.py")

        def example_main(*flags):
            with patched(example, load=stopped_at_the_work):
                example.main(
                    [
                        "--config",
                        str(REGISTRY),
                        "--method",
                        "ewc",
                        "--yt=clip",
                        "--out",
                        "examples.json",
                        *flags,
                    ]
                )

        soup = load_module(SCRIPTS / "soup.py")

        def soup_main(*flags):
            with patched(soup, resolve_checkpoint=stopped_at_the_work):
                soup.main(
                    ["--config", str(FIT_CONFIG), "--out-dir", "soups", "--phases", "1,2", *flags]
                )

        cases += [
            (Path("heldout.json"), "the record of these losses", heldout_main),
            (Path("examples.json"), "the record of these examples", example_main),
            (Path("curves.csv"), "the curves file of this evaluation", runner_main),
            (Path("soups/soups.json"), "the record of the soups", soup_main),
        ]
        for target, what, call in cases:
            raises(Resolved, call)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
            raises(
                FileExistsError,
                call,
                f"{what} exists already: {target}",
                "Pass --overwrite to replace it",
            )
            raises(Resolved, lambda: call(OVERWRITE_OPTION))
            # No option replaces a folder, and the command stops before its work.
            target.unlink()
            target.mkdir()
            raises(
                FileExistsError,
                lambda: call(OVERWRITE_OPTION),
                f"{what} cannot replace a folder: {target}",
            )
            target.rmdir()
            target.touch()
        # One call of the evaluation writes one file, and its help says so.
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.suppress(SystemExit):
            runner.parse_args(["--help"])
        assert "one call writes one file" in " ".join(printed.getvalue().split())
        # A soup of a phase that exists stops too, in either of its two run directories.
        Path("soups/soups.json").unlink()
        soup_file = Path("soups/greedy/phase_2") / MODEL
        soup_file.parent.mkdir(parents=True)
        soup_file.touch()
        raises(
            FileExistsError,
            soup_main,
            f"the phase-2 fused checkpoint of this run exists already: {soup_file}",
        )


def test_variable_turns_the_option_on():
    """ALPHAWISE_OVERWRITE=1 is the option for a command that another command started; no
    other value is, and the bootstrap keeps an option of its own that the variable leaves off."""

    def default(value):
        saved = os.environ.pop(OVERWRITE_VARIABLE, None)
        if value is not None:
            os.environ[OVERWRITE_VARIABLE] = value
        try:
            parser = argparse.ArgumentParser()
            add_overwrite_option(parser, "results")
            return parser.parse_args([]).overwrite, parser.format_help()
        finally:
            os.environ.pop(OVERWRITE_VARIABLE, None)
            if saved is not None:
                os.environ[OVERWRITE_VARIABLE] = saved

    assert OVERWRITE_VARIABLE == "ALPHAWISE_OVERWRITE"
    assert [default(value)[0] for value in (None, "1", "0", "", "true")] == [
        False,
        True,
        False,
        False,
        False,
    ]
    assert "ALPHAWISE_OVERWRITE=1" in " ".join(default(None)[1].split())
    with repository_stand_in():
        Path("fits/fit/phase_1").mkdir(parents=True)
        (Path("fits/fit/phase_1") / MODEL).touch()
        raises(FileExistsError, lambda: fit_main(Path("fits/fit"), (1,)))
        os.environ[OVERWRITE_VARIABLE] = "1"
        raises(Resolved, lambda: fit_main(Path("fits/fit"), (1,)))
        # A task phase of the trainer follows the variable, the bootstrap does not.
        forward = ("--class-order", "forward")
        _, stop = train("--method", "bootstrap", *forward)
        assert stop is None, stop
        _, stop = train("--method", "bootstrap", *forward)
        assert "--overwrite-bootstrap" in str(stop), stop
        for _ in range(2):
            records, stop = train("--method", "normal", *forward, "--phases", "1")
            assert stop is None and len(records) == 1, stop


if __name__ == "__main__":
    test_run_directory_writers_stop_before_they_replace_a_result()
    test_single_file_writers_stop_before_they_replace_a_result()
    test_variable_turns_the_option_on()
    print(
        "overwrite OK: the fit, the merges, the scans, the evaluation and the soups stop "
        "before they replace a result, and --overwrite or ALPHAWISE_OVERWRITE=1 lets them"
    )
