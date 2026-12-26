"""Checks shared by several commands, one function per kind of user error, so that the same
mistake produces the same message everywhere. Every message says what is wrong, with the values,
and what to do next.

A user error (a wrong argument, a missing input, an output that would be overwritten) raises a
:class:`Stop`. :func:`run_command`, which wraps the entry function of every command line, prints
only the message of a :class:`Stop` and exits with code 1. A file or folder that the account may
not access ends a command in one line as well. An error inside the computation is not a
:class:`Stop` and keeps its traceback.

Checks that concern one kind of data are defined next to that data. :mod:`alphawise.utils.paths`
checks for a location that names neither a run directory nor a template, for a phase outside the
protocol, and for a template that names one file for several phases.
:func:`alphawise.data.roots.no_triplet_message` words the error for a phase without a triplet.
"""

import argparse
import os
import re
from pathlib import Path
from typing import Callable, Iterable

from ..naming import OVERWRITE_OPTION, OVERWRITE_VARIABLE

#: The command that runs the steps of an artifact, as its user starts it.
ARTIFACT_RUNNER = "experiments/paper/reproduce.py"


class Stop(Exception):
    """A user error: an option, a setting, or a file that is missing or already exists. Each
    subclass below also derives from the built-in exception that its name refers to, so a caller
    that catches the built-in exception also catches the user error."""


class FileNotFoundStop(Stop, FileNotFoundError):
    """A file that a command was told to read was not found."""


class FileExistsStop(Stop, FileExistsError):
    """A command would write to a path that already exists and that it must not replace."""


class ValueStop(Stop, ValueError):
    """An option, a setting, or the content of a file that a command cannot work with."""


class RuntimeStop(Stop, RuntimeError):
    """A file or a set of data that does not contain what a command needs."""


class KeyStop(Stop, KeyError):
    """A name that the user gave is not a key of the mapping in which a command looks it up."""


def run_command(main: Callable[[], int]) -> None:
    """End the process with the exit code of ``main``, the entry function of a command line.
    A :class:`Stop` ends the process with only its message and exit code 1, and a
    ``PermissionError`` that names its file ends it in the same way. Every other exception passes
    through."""
    try:
        code = main()
    except Stop as stop:
        # The first argument is the message as written, whereas str() of a KeyError would quote it.
        raise SystemExit(str(stop.args[0])) from None
    except PermissionError as error:
        # A data loader raises the error of its worker again without the file name. The text of
        # that error holds the worker's traceback, which names the file.
        if error.filename is None:
            raise
        raise SystemExit(
            f"permission denied: {error.filename}. Give this account access to it and to the "
            f"folders above it, or name another path."
        ) from None
    raise SystemExit(code)


def add_overwrite_option(parser: argparse.ArgumentParser, output: str) -> None:
    """Add to ``parser`` the overwrite option that :func:`check_not_replacing` tells the user to
    pass. ``output`` names what the command writes, in the plural. The option is also on when
    the environment variable :data:`OVERWRITE_VARIABLE` is 1."""
    parser.add_argument(
        OVERWRITE_OPTION,
        action="store_true",
        default=os.environ.get(OVERWRITE_VARIABLE) == "1",
        help=f"replace {output} that exist already; without it an existing "
        f"one is an error. {OVERWRITE_VARIABLE}=1 in the environment "
        f"turns the option on as well, which is how {ARTIFACT_RUNNER} "
        f"{OVERWRITE_OPTION} hands it to the steps it runs",
    )


def check_file(path: str | os.PathLike[str], what: str, remedy: str) -> Path:
    """Raise a :class:`Stop` if ``path``, which a command is about to read as ``what``, does not
    exist or is a folder. A pipe, such as ``<(command)`` of a shell, is read like a file."""
    path = Path(path)
    if path.is_dir() or not path.exists():
        raise FileNotFoundStop(f"{what} is not there: {path}. {remedy}")
    return path


def check_not_replacing(
    path: str | os.PathLike[str], overwrite: bool, what: str, otherwise: str
) -> None:
    """Raise a :class:`Stop` if ``path`` exists and the user did not pass the overwrite option, or
    if it is a folder, which no option replaces. ``otherwise`` lists the alternatives and
    completes the sentence of the message."""
    if not overwrite and Path(path).exists():
        raise FileExistsStop(
            f"{what} exists already: {path}. Pass {OVERWRITE_OPTION} to replace it, or {otherwise}."
        )
    if Path(path).is_dir():
        raise FileExistsStop(
            f"{what} cannot replace a folder: {path}. Move the folder away, or {otherwise}."
        )


def check_one_batch(
    count: int, batch_size: int, what: str, batch_key: str, effect: str, remedy: str
) -> None:
    """Raise a :class:`Stop` if ``what``, a set read in full batches with the last partial one
    dropped, holds fewer samples than one batch, since no step would be taken on it."""
    if count < batch_size:
        raise ValueStop(
            f"{what} holds {count} samples, fewer than {batch_key} ({batch_size}), so "
            f"{effect}; {remedy}"
        )


def check_consecutive(numbers: Iterable[int], asked_by: str, reason: str) -> None:
    """Raise a :class:`Stop` unless the values of ``numbers``, the list given to the option
    ``asked_by``, are consecutive. ``reason`` says why the command needs consecutive values."""
    numbers = list(numbers)
    if any(later != earlier + 1 for earlier, later in zip(numbers, numbers[1:])):
        listed = ",".join(str(number) for number in numbers)
        complete = ",".join(str(number) for number in range(min(numbers), max(numbers) + 1))
        raise ValueStop(
            f"{asked_by} asks for {listed}; {reason}, so the list must rise by one from entry "
            f"to entry, for example {asked_by} {complete}"
        )


def check_whole_numbers(text: str, option: str) -> list[int]:
    """Return the whole numbers in ``text``, the comma-separated list given to ``option``. Raise a
    :class:`Stop` if a piece is not a whole number, so that the user reads this message and not
    Python's own error for it."""
    pieces = [piece.strip() for piece in text.split(",")]
    if not all(re.fullmatch(r"[+-]?\d+", piece) for piece in pieces):
        raise ValueStop(
            f"{option} got {text!r}, but it takes whole numbers separated by commas, "
            f"for example {option} 1,2,3."
        )
    return [int(piece) for piece in pieces]
