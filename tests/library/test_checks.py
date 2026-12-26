"""The stops that several commands share: a file that is not there, output that exists and the
option that allows replacing it, a set smaller than one batch, and a list that does not rise by
one, and a comma list that holds a piece that is no whole number. Each message names the
values and the way on, and a command line prints it alone. Every entry block of the code runs
its command through run_command, which does that.

    python tests/library/test_checks.py      (or: python -m pytest tests)
"""

import argparse
import ast
import itertools
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphawise.config import ConfigError, ConfigStop, load, overrides_from_cli  # noqa: E402
from alphawise.utils.checks import (  # noqa: E402
    OVERWRITE_OPTION,
    FileExistsStop,
    FileNotFoundStop,
    KeyStop,
    RuntimeStop,
    ValueStop,
    add_overwrite_option,
    check_consecutive,
    check_file,
    check_not_replacing,
    check_one_batch,
    check_whole_numbers,
    run_command,
)
from support import REPO, raises  # noqa: E402


def test_missing_file_stops():
    with tempfile.TemporaryDirectory() as scratch:
        there = Path(scratch) / "start.pth"
        there.touch()
        assert check_file(str(there), "the start", "Name a file.") == there
        os.mkfifo(Path(scratch) / "pipe")  # what a shell hands over for <(command)
        assert check_file(Path(scratch) / "pipe", "the start", "Name a file.").is_fifo()
        for absent in (Path(scratch) / "typo.pth", Path(scratch)):  # a folder is no file
            raises(
                FileNotFoundError,
                lambda: check_file(absent, "the start", "Name a file."),
                f"the start is not there: {absent}. Name a file.",
            )


def test_existing_output_stops_unless_replacing_is_allowed():
    with tempfile.TemporaryDirectory() as scratch:
        output = Path(scratch) / "model.pth"
        check_not_replacing(output, False, "the checkpoint", "write elsewhere")
        output.touch()
        message = raises(
            FileExistsError,
            lambda: check_not_replacing(output, False, "the checkpoint", "write elsewhere"),
        )
        assert message == (
            f"the checkpoint exists already: {output}. Pass --overwrite to "
            f"replace it, or write elsewhere."
        )
        check_not_replacing(output, True, "the checkpoint", "write elsewhere")
        message = raises(
            FileExistsStop,
            lambda: check_not_replacing(scratch, True, "the checkpoint", "write elsewhere"),
        )
        assert message == (
            f"the checkpoint cannot replace a folder: {scratch}. Move the folder away, or write "
            f"elsewhere."
        ), "no option replaces a folder"
    parser = argparse.ArgumentParser()
    add_overwrite_option(parser, "checkpoints")
    assert OVERWRITE_OPTION == "--overwrite"
    assert parser.parse_args([]).overwrite is False
    assert parser.parse_args(["--overwrite"]).overwrite is True
    assert "replace checkpoints that exist already" in parser.format_help()


def test_set_below_one_batch_stops():
    arguments = ("the fitting set", "fit.batch_size", "no step would be taken", "lower it")
    check_one_batch(4, 4, *arguments)
    raises(
        ValueError,
        lambda: check_one_batch(3, 4, *arguments),
        "the fitting set holds 3 samples, fewer than fit.batch_size (4), so no step would be "
        "taken; lower it",
    )


def test_list_that_does_not_rise_by_one_stops():
    for run in ([1], [2, 3, 4], range(1, 8)):
        check_consecutive(run, "--phases", "each starts from the one before")
    for listed, complete in (
        ([2, 4], "2,3,4"),
        ([3, 1], "1,2,3"),
        ([2, 2], "2"),
        ([1, 2, 4], "1,2,3,4"),
        ([3, 2], "2,3"),
        ([3, 2, 1], "1,2,3"),
    ):
        asked = ",".join(str(number) for number in listed)
        message = raises(
            ValueError,
            lambda: check_consecutive(listed, "--phases", "each starts from the one before"),
            f"--phases asks for {asked}; each starts from the one before, so the list must "
            f"rise by one from entry to entry, for example --phases {complete}",
        )
        assert message.endswith(f"--phases {complete}"), "the example ends at the largest number"


def test_comma_list_reads_as_whole_numbers_or_stops():
    """Every text of up to five characters over an alphabet of digits, signs, blanks, commas, a
    letter, an underscore, a decimal point and a double quote reads as int reads each piece, or
    stops with the option, the text and an example. The one reading that changes is a digit
    group with an underscore, which int accepts in a program and a command line has no use
    for."""
    reads, stops = 0, 0
    for length in range(1, 6):
        for text in map("".join, itertools.product('1-+ ,a_."', repeat=length)):
            try:
                expected = [int(piece) for piece in text.split(",")]
            except ValueError:
                expected = None
            if expected is None or "_" in text:
                raises(
                    ValueStop,
                    lambda: check_whole_numbers(text, "--phases"),
                    f"--phases got {text!r}, but it takes whole numbers separated by commas, "
                    "for example --phases 1,2,3.",
                )
                stops += 1
            else:
                assert check_whole_numbers(text, "--phases") == expected, text
                reads += 1
    assert reads and stops and reads + stops == sum(9**n for n in range(1, 6)), (reads, stops)
    raises(
        ValueStop,
        lambda: check_whole_numbers("1_0", "--phase"),
        "--phase got '1_0'",
        "for example --phase 1,2,3.",
    )
    assert check_whole_numbers(" 4 , -1,+2 ", "--phases") == [4, -1, 2]
    for text in ("2.0", '"3"'):  # the nearest misreadings of a whole number
        raises(ValueStop, lambda: check_whole_numbers(text, "--phases"), f"--phases got {text!r}")


def ending(main):
    """How a command line whose entry function is ``main`` ends: the exit code or the printed
    message of its SystemExit, or the exception that reaches the interpreter."""
    try:
        run_command(main)
    except SystemExit as end:
        return end.code
    except Exception as error:
        return error


def test_command_prints_a_stop_as_its_message_alone():
    assert [ending(lambda code=code: code) for code in (0, 3, None)] == [0, 3, None]
    message = "what is wrong, with the values, and the way on"
    for kind, built_in in (
        (FileNotFoundStop, FileNotFoundError),
        (FileExistsStop, FileExistsError),
        (ValueStop, ValueError),
        (RuntimeStop, RuntimeError),
        (KeyStop, KeyError),
        (ConfigStop, ConfigError),
    ):

        def stopped(kind=kind):
            raise kind(message)

        assert ending(stopped) == message, "a string as the code of SystemExit is printed, exit 1"
        raises(built_in, stopped, message)  # a caller that catches the built-in type still does
    # The shared stops and the stops of the configuration end a command in this form.
    with tempfile.TemporaryDirectory() as scratch:
        assert (
            ending(lambda: check_file(Path(scratch) / "typo.pth", "the start", "Name a file."))
            == f"the start is not there: {Path(scratch) / 'typo.pth'}. Name a file."
        )
        assert (
            ending(lambda: check_not_replacing(scratch, False, "the folder", "go on"))
            == f"the folder exists already: {scratch}. Pass --overwrite to replace it, or go on."
        )
    assert (
        ending(lambda: check_one_batch(3, 4, "the set", "batch", "no step", "lower it"))
        == "the set holds 3 samples, fewer than batch (4), so no step; lower it"
    )
    assert ending(
        lambda: check_consecutive([2, 4], "--phases", "each follows the last")
    ).startswith("--phases asks for 2,4; each follows the last")
    assert (
        ending(lambda: overrides_from_cli(["train.epochs"]))
        == "expected dotted.key=value, got 'train.epochs'"
    )
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        (scratch / "cycle.yaml").write_text('paths: {data_root: "${paths.data_root}x"}\n')
        (scratch / "needs.yaml").write_text('paths: {data_root: "${env:REQUIRED_ROOT}"}\n')
        (scratch / "refers.yaml").write_text('paths: {data_root: "${no.such.key}"}\n')
        (scratch / "folder.yaml").write_text("includes: [method]\n")
        # The stop of a file that is not there and the stops of a key that is not declared end in
        # the sentence that gives the way on, and in nothing after it.
        for call, tail, *needles in (
            (
                lambda: load("nosuch.yaml", env={}),
                "Name a file that exists.",
                "no such config file: nosuch.yaml",
                "the configs folder that ALPHAWISE_CONFIG_DIR overrides. The files in",
                "base.yaml",
            ),
            (
                lambda: load("method/nosuch.yaml", env={}),
                "Name a file that exists.",
                "normal.yaml",
                "ewc.yaml",
            ),
            (
                lambda: load("configs/nosuch.yaml", env={}),
                "Drop the leading configs/, since a name is read under the configs folder.",
                "no such config file: configs/nosuch.yaml",
            ),
            # A folder is no config file, whether the caller or an includes line names it.
            (
                lambda: load(REPO / "configs/method", env={}),
                "Name a file that exists.",
                f"no such config file: {REPO / 'configs/method'}, looked for at",
            ),
            (
                lambda: load(scratch / "folder.yaml", env={}),
                "Name a file that exists.",
                "no such config file: method, looked for at",
            ),
            (
                lambda: load(env={}, cli_overrides={"trian.epochs": 5}),
                "Start the key with one of them.",
                "'trian' is not a section",
                "train",
            ),
            (
                lambda: load(env={}, cli_overrides={"train.epoch": 5}),
                "Use one of them.",
                "unknown config key 'train.epoch'. The keys under train are",
                "batch_size, dataloader",
            ),
        ):
            assert raises(ConfigStop, call, *needles).endswith(tail)
        for call, *needles in (
            (lambda: load(scratch / "cycle.yaml", env={}), "did not settle"),
            (lambda: load(scratch / "needs.yaml", env={}), "REQUIRED_ROOT is required"),
            (
                lambda: load(scratch / "refers.yaml", env={}),
                "${no.such.key}",
                "Correct it in the config file",
            ),
        ):
            raises(ConfigStop, call, *needles)
    # A key that the program reads and no config file declares is a defect of the program.
    error = ending(lambda: load(env={})["train.no_such_key"])
    assert type(error) is ConfigError and "'train.no_such_key'" in str(error), error
    assert error.__traceback__ is not None
    # An error that is no stop reaches the interpreter as it was raised, traceback included.
    for built_in in (ValueError, FileNotFoundError, FileExistsError, RuntimeError, KeyError):

        def failed(built_in=built_in):
            raise built_in("a defect of the program")

        error = ending(failed)
        assert type(error) is built_in and error.args == ("a defect of the program",), error


def test_command_names_what_its_account_may_not_access():
    """A file or folder that the account may not read, write, or enter ends a command in one line,
    whose wording holds for all three. The error of a loader's worker carries no file name and
    passes through with the worker's traceback in its text."""

    def refused(*arguments):
        raise PermissionError(*arguments)

    assert ending(lambda: refused(13, "Permission denied", "shared/ontology.json")) == (
        "permission denied: shared/ontology.json. Give this account access to it and to the "
        "folders above it, or name another path."
    )
    error = ending(lambda: refused("Caught PermissionError in DataLoader worker process 0."))
    assert type(error) is PermissionError and error.__traceback__ is not None, error


def test_no_code_raises_the_plain_error_of_a_missing_file():
    """A missing file is the user's to supply, so the code raises it as a FileNotFoundStop, whose
    message ends the command without a traceback. Every raise is found by parsing the files."""
    plain = [
        f"{path.relative_to(REPO)}:{node.lineno}"
        for folder in ("alphawise", "experiments", "scripts")
        for path in sorted((REPO / folder).rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Raise)
        and node.exc is not None
        and ast.unparse(node.exc).startswith("FileNotFoundError")
    ]
    assert not plain, f"raise a FileNotFoundStop in place of the plain FileNotFoundError: {plain}"


def test_every_entry_block_runs_through_run_command():
    """A command line prints a stop as its message alone only when its entry block calls
    run_command. Every `if __name__ == "__main__":` block of the code is found by parsing the
    files."""
    blocks = []
    for folder in ("alphawise", "experiments", "scripts"):
        for path in sorted((REPO / folder).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if (
                    isinstance(node, ast.If)
                    and isinstance(node.test, ast.Compare)
                    and getattr(node.test.left, "id", "") == "__name__"
                    and [getattr(c, "value", None) for c in node.test.comparators] == ["__main__"]
                ):
                    blocks.append((path, node))
    assert blocks, "no entry block found"
    for path, node in blocks:
        assert any(ast.unparse(statement) == "run_command(main)" for statement in node.body), (
            f"{path.relative_to(REPO)}:{node.lineno}: the entry block does not call run_command(main)"
        )


if __name__ == "__main__":
    test_missing_file_stops()
    test_existing_output_stops_unless_replacing_is_allowed()
    test_set_below_one_batch_stops()
    test_list_that_does_not_rise_by_one_stops()
    test_comma_list_reads_as_whole_numbers_or_stops()
    test_command_prints_a_stop_as_its_message_alone()
    test_command_names_what_its_account_may_not_access()
    test_no_code_raises_the_plain_error_of_a_missing_file()
    test_every_entry_block_runs_through_run_command()
    print(
        "checks OK: a missing file, existing output and the option that replaces it, a set "
        "smaller than one batch, a list that does not rise by one and a comma list with a piece "
        "that is no whole number each stop with the values and the way on; a command line "
        "prints a stop as its message alone, and an error that is no stop passes through it, "
        "no code raises the plain error of a missing file, and "
        "every entry block of the code runs its command through run_command"
    )
