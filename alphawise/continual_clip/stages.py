"""Rules shared by the stages of both class-incremental benchmarks, so that the image and the
audio benchmark raise the same user errors and print the same notes. One function per rule:

* a stage never replaces a result of a task without the overwrite option
  (:func:`check_task_results`);
* every stage of an output folder runs under one class split: a stage that trains records
  it in ``class_order.json`` when the folder holds none, and every stage that reads data
  compares its own split with the record (:func:`record_class_order`,
  :func:`check_class_order`);
* a smoke run writes only into a folder that is new, empty, or its own
  (:func:`claim_smoke_folder`), and no stage of a real run writes into a folder of a smoke
  run (:func:`check_no_smoke_folder`);
* a fit of two equal endpoints after the first task prints a note
  (:func:`report_equal_endpoints`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Mapping, Sequence

from ..naming import ALPHAS_FILE
from ..utils.checks import FileExistsStop, ValueStop, check_not_replacing

if TYPE_CHECKING:
    from ..fusion.blend import TensorWiseBlend

#: The files a stage writes beside the checkpoint of a task by running a model.
EWC_STATE = "ewc_state.pth"
_KINDS = {EWC_STATE: "EWC state", ALPHAS_FILE: "coefficient file"}

#: The file that a smoke run leaves in every folder it writes into. A later smoke run
#: recognizes the folder by it.
SMOKE_MARK = "generated_by_smoke.txt"

#: How many characters of a recorded value a message quotes.
_QUOTED = 100

#: The alternatives to the overwrite option that the user error for an existing result names.
#: They hold for every stage and for ``run``, which takes no list of tasks itself.
WAYS_ON = (
    "name only the tasks that have none (train, merge, fit and evaluate take --tasks), "
    "or write this run to another folder (--set output_root=<folder>)"
)


def check_task_results(
    checkpoint_of: Callable[[str, int], Path],
    beside_checkpoint: Mapping[str, Sequence[str]],
    methods: Iterable[str],
    tasks: Sequence[int],
    overwrite: bool,
) -> None:
    """Raise a ``FileExistsStop`` before a stage works on its first task if a task of ``tasks``
    would replace a result of an earlier run and the overwrite option is not set.

    The results of a task are its checkpoint, ``checkpoint_of(method, task)``, and the files
    that ``beside_checkpoint`` names for the method. A task folder without them passes, so a
    run that was interrupted is continued by naming its missing tasks, and an output folder
    that exists is no obstacle by itself.
    """
    for method in methods:
        for task in tasks:
            checkpoint = Path(checkpoint_of(method, task))
            results = {checkpoint: "checkpoint"}
            results.update(
                (checkpoint.with_name(name), _KINDS[name])
                for name in beside_checkpoint.get(method, ())
            )
            for path, kind in results.items():
                check_not_replacing(path, overwrite, f"the task-{task} {kind} of {method}", WAYS_ON)


def class_order_file(output_root: str | Path) -> Path:
    return Path(output_root) / "class_order.json"


def _quoted(value: object) -> str:
    text = json.dumps(value)
    return text if len(text) <= _QUOTED else text[:_QUOTED] + " ..."


def check_class_order(path: str | Path, split: dict) -> None:
    """Raise a ``ValueStop`` if ``path`` records another class split than ``split``, the one this
    configuration gives.

    Every stage that reads data computes the split from its own configuration, and each entry of
    ``split`` is compared with the record: for the image benchmark the benchmark name, the seed,
    the task count, the class order and the class names of each task, for the audio benchmark
    the benchmark name, the seed and the class names of each session. A stage whose split
    differs would fit or score other classes than the checkpoints of the folder learned.
    """
    path = Path(path)
    if not path.is_file():
        return
    recorded, configured = json.loads(path.read_text()), json.loads(json.dumps(split))
    differing = [
        key
        for key in sorted(set(recorded) | set(configured))
        if recorded.get(key) != configured.get(key)
    ]
    if differing:
        both = "; ".join(
            f"{key} is {_quoted(recorded.get(key))} in the record and "
            f"{_quoted(configured.get(key))} under this configuration"
            for key in differing
        )
        raise ValueStop(
            f"{path} records the class split that the results of this folder were made "
            f"under, and this configuration gives another one: {both}. A stage under another "
            f"split would train, fit or score other classes than the checkpoints of the "
            f"folder learned. Run this stage with the benchmark, the seed, the task count and "
            f"the data_root of that run, or write a run under the new split to another "
            f"folder (--set output_root=<folder>)."
        )


def record_class_order(path: str | Path, split: dict, replace: bool = False) -> None:
    """Write ``split`` to ``path``, so that a results folder states the protocol it ran, or
    raise a ``ValueStop`` if the folder holds the record of another split.

    The overwrite option does not replace the record, because the other results of the
    folder were made under it. ``replace`` is for a smoke run, which runs every stage again in
    a folder of its own.
    """
    path = Path(path)
    if path.is_file() and not replace:
        check_class_order(path, split)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Two stages may start in one folder at once, for example the two trajectories on two
    # devices. The record is written under a draft name and then renamed, so that neither
    # stage reads half of what the other is writing.
    draft = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    draft.write_text(json.dumps(split, indent=2))
    os.replace(draft, path)


def claim_smoke_folder(folder: str | Path, key: str) -> None:
    """Mark ``folder`` as a folder of the smoke run, or raise a ``FileExistsStop`` if it is not
    empty and was not marked by an earlier smoke run. ``key`` is the setting that names it.

    A smoke run replaces what it finds where it writes, generated clips and checkpoints alike,
    so it writes only into a folder that is new, empty, or carries the file an earlier smoke
    run left there. A corpus or a results folder of the user's own never carries it.
    """
    folder = Path(folder)
    mark = folder / SMOKE_MARK
    if not mark.is_file() and folder.is_dir() and any(folder.iterdir()):
        raise FileExistsStop(
            f"{folder} is not empty and holds no {SMOKE_MARK}, the file a smoke leaves where "
            f"it writes, so a smoke did not generate what lies there. A smoke replaces what "
            f"it finds in its folders, and therefore writes only into a folder that is new, "
            f"empty or its own. Name such a folder with --set {key}=<folder>, or leave "
            f"--set {key} out to use the default place, or move {folder} away."
        )
    folder.mkdir(parents=True, exist_ok=True)
    mark.write_text(
        "Generated by the smoke of a class-incremental benchmark. A smoke replaces "
        "the files of this folder on every run.\n"
    )


def check_no_smoke_folder(output_root: str | Path) -> None:
    """Raise a ``FileExistsStop`` before a stage of a real run writes into a folder of a smoke run.

    The next smoke run would replace what the stage wrote there without asking, so the
    overwrite option does not lift this error.
    """
    mark = Path(output_root) / SMOKE_MARK
    if mark.is_file():
        raise FileExistsStop(
            f"{output_root} is a folder of the smoke (it holds {SMOKE_MARK}), and the next "
            f"smoke replaces what lies there, so no stage of a run of one's own writes into "
            f"it, with or without --overwrite. Write this run to another folder with "
            f"--set output_root=<folder>."
        )


def report_equal_endpoints(model: TensorWiseBlend, task: int) -> None:
    """Print one line when the two endpoints of the fit of ``task``, a task after the first,
    hold the same values in every parameter tensor.

    The fit is not stopped. At the first task no penalty has acted yet, so the two
    trajectories of a benchmark can hold one model there. That fit is a step of the protocol
    and gets no line.
    """
    # The import is local, so that the corpus readers and writers, which import this module for
    # its other rules, do not load the fitting code of the main pipeline.
    from ..fusion.fit import endpoints_equal

    if task > 1 and endpoints_equal(model):
        print(
            f"note: task {task}: the two endpoints hold the same values in every parameter "
            f"tensor, so every blend of them is that one model and the fused model equals "
            f"the endpoints, whatever the coefficients. After the first task the penalty "
            f"term sets the two trajectories apart, so equal endpoints mean that both hold "
            f"one model.",
            flush=True,
        )
