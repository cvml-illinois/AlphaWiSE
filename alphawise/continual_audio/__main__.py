"""Command-line driver for the class-incremental audio benchmark.

The driver is one entry point with a subcommand per stage. Every stage reads the flat config
(``--config`` YAML plus ``--set key=value``) and writes under ``output_root``:

    <output_root>/class_order.json                     the seeded class order and sessions
    <output_root>/<method>/task_<k>/model_weights.pth   ft, ewc, wiseft, magmax, alphawise
    <output_root>/results.csv                          one row per (method, train_task, eval_task)
    <output_root>/summary.md                           last and avg per method

    python -m alphawise.continual_audio --config configs/continual_audio_urbansound8k.yaml train --method ft
    python -m alphawise.continual_audio --config configs/continual_audio_urbansound8k.yaml train --method ewc
    python -m alphawise.continual_audio --config configs/continual_audio_urbansound8k.yaml merge [--tasks 3]
    python -m alphawise.continual_audio --config configs/continual_audio_urbansound8k.yaml fit [--tasks 3]
    python -m alphawise.continual_audio --config configs/continual_audio_urbansound8k.yaml evaluate
    python -m alphawise.continual_audio --config configs/continual_audio_urbansound8k.yaml summarize
    python -m alphawise.continual_audio --config configs/continual_audio_urbansound8k.yaml run
    python -m alphawise.continual_audio smoke

``train`` takes one ``--method``. ``merge``, ``fit``, and ``evaluate`` take a comma-separated
list ``--methods`` that defaults to every method of the stage. ``train``, ``merge``, ``fit``,
and ``evaluate`` also take ``--tasks``. ``run`` executes the six commands above in order.
``smoke`` is ``run`` on a generated corpus with two sessions of two classes and one epoch, and
it needs the backbone assets and nothing else.

A stage raises a user error before it replaces a result of an earlier run: the checkpoint, the
EWC state, or the coefficient file of a session, or the rows of a method and session in
``results.csv``. ``--overwrite`` after the stage name allows the replacement, and a run that
was interrupted is continued without it by naming the missing sessions with ``--tasks``.
``summarize`` always writes its table anew. ``train``, ``fit``, and ``evaluate`` stop when their
class order differs from the one that ``class_order.json`` records in the output root. ``smoke``
writes only into folders that are new, empty, or left by an earlier smoke run, and no other
stage writes into a folder of a smoke run.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Sequence

import torch

from ..continual_clip.config import parse_methods
from ..continual_clip.stages import (
    EWC_STATE,
    check_no_smoke_folder,
    check_task_results,
    claim_smoke_folder,
    class_order_file,
)
from ..continual_cls.metrics import (
    METHODS,
    check_rows,
    read_results,
    results_file,
    write_results,
    write_summary,
)
from ..naming import ALPHAS_FILE, SET_HELP
from ..utils.checks import add_overwrite_option, check_consecutive, run_command
from .config import load_config, parse_overrides
from .datasets import SessionPlan
from .evaluate import evaluate_methods
from .fuse import fit_task, merge_tasks
from .train import checkpoint_path, run_trajectory

MERGE_METHODS = ("wiseft", "magmax")
FIT_METHODS = ("alphawise",)
#: The stages that write the results of a run. None of them writes into a folder of a smoke run.
WRITING_STAGES = ("train", "merge", "fit", "evaluate", "run")
#: What a stage writes beside the checkpoint of a session by running a model, per method. With
#: the checkpoint these are the results that no stage replaces without the overwrite option.
BESIDE_CHECKPOINT = {"ewc": (EWC_STATE,), "alphawise": (ALPHAS_FILE,)}

#: What the smoke run changes: a generated corpus, the bare backbone, and one epoch of everything.
SMOKE_OVERRIDES = {
    "benchmark": "smoke",
    "data_root": "results/continual_audio_smoke/data",
    "output_root": "results/continual_audio_smoke",
    "init_checkpoint": None,
    "num_workers": 0,
    "batch_size": 4,
    "epochs": 1,
    "fisher_batches": 2,
    "memory_size": 4,
    "current_draw": 4,
    "alpha_batch_size": 4,
    "alpha_epochs": 1,
    "eval_batch_size": 4,
}


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _plan(cfg: dict) -> SessionPlan:
    return SessionPlan(cfg["benchmark"], cfg["data_root"], cfg["seed"])


def _all_tasks(cfg: dict) -> List[int]:
    return list(range(1, _plan(cfg).num_sessions + 1))


def _tasks(cfg: dict, text: str | None) -> List[int]:
    return [int(t) for t in text.split(",")] if text else _all_tasks(cfg)


def check_results(cfg: dict, methods: Iterable[str], tasks: Sequence[int], overwrite: bool) -> None:
    """Raise a ``FileExistsStop`` before ``methods`` are trained, merged, or fitted at ``tasks``
    over a result of an earlier run, unless the overwrite option is set."""
    check_task_results(
        lambda method, task: checkpoint_path(cfg["output_root"], method, task),
        BESIDE_CHECKPOINT,
        methods,
        tasks,
        overwrite,
    )


def do_evaluate(cfg: dict, methods: Iterable[str], tasks: Sequence[int]) -> List[dict]:
    rows = evaluate_methods(cfg, methods, tasks, _device())
    path = write_results(rows, results_file(cfg["output_root"]))
    print(f"wrote {path} ({len(rows)} new rows)", flush=True)
    return rows


def do_summarize(cfg: dict, csv_path: str | Path | None = None) -> str:
    """Write the summary of last and avg per method. The final session is the largest
    ``train_task`` in the CSV."""
    rows = read_results(csv_path or results_file(cfg["output_root"]))
    num_tasks = max((int(row["train_task"]) for row in rows), default=0)
    return write_summary(rows, cfg["output_root"], num_tasks)


def run_pipeline(cfg: dict, overwrite: bool = False) -> None:
    """Run every stage in order. Every result that the stages would replace is looked for before
    the first stage starts."""
    device = _device()
    tasks = _all_tasks(cfg)
    check_results(cfg, METHODS, tasks, overwrite)
    check_rows(results_file(cfg["output_root"]), METHODS, tasks, overwrite)
    for method in ("ft", "ewc"):
        run_trajectory(cfg, method, tasks, device)
    merge_tasks(cfg, tasks, MERGE_METHODS)
    for task in tasks:
        for method in FIT_METHODS:
            fit_task(cfg, task, method, device)
    do_evaluate(cfg, METHODS, tasks)
    do_summarize(cfg)


def do_smoke(cfg: dict) -> None:
    """Generate the corpus, then run every stage. The smoke run executes every stage again in
    folders of its own, so it replaces what an earlier smoke run left there, the record of the
    class order included."""
    from .synthetic import make_corpus

    claim_smoke_folder(cfg["output_root"], "output_root")
    make_corpus(cfg["data_root"], seed=cfg["seed"])
    _plan(cfg).record(class_order_file(cfg["output_root"]), replace=True)
    run_pipeline(cfg, overwrite=True)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m alphawise.continual_audio", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="flat YAML config, repeatable, later files win; the paper's "
        "settings are in configs/continual_audio_urbansound8k.yaml and "
        "differ from the built-in defaults",
    )
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train one trajectory, session after session")
    p.add_argument(
        "--method",
        required=True,
        choices=["ft", "ewc"],
        help="trajectory to train, sequential fine-tuning (ft) or EWC (ewc)",
    )
    p.add_argument("--tasks", help="comma-separated sessions, consecutive (default: all sessions)")
    add_overwrite_option(p, "session checkpoints")
    p = sub.add_parser(
        "merge", help="write the wiseft and magmax merges of the ft and ewc checkpoints"
    )
    p.add_argument("--tasks", help="comma-separated sessions (default: all sessions)")
    p.add_argument(
        "--methods",
        default=",".join(MERGE_METHODS),
        help="comma-separated methods to merge (default: %(default)s)",
    )
    add_overwrite_option(p, "merged checkpoints")
    p = sub.add_parser("fit", help="fit the alphawise coefficients")
    p.add_argument("--tasks", help="comma-separated sessions (default: all sessions)")
    p.add_argument(
        "--methods",
        default=",".join(FIT_METHODS),
        help="comma-separated methods to fit (default: %(default)s)",
    )
    add_overwrite_option(p, "fused checkpoints and coefficient files")
    p = sub.add_parser(
        "evaluate", help="write the seen-class accuracy per method and session into results.csv"
    )
    p.add_argument(
        "--methods",
        default=",".join(METHODS),
        help="comma-separated methods to evaluate (default: %(default)s)",
    )
    p.add_argument("--tasks", help="comma-separated sessions (default: all sessions)")
    add_overwrite_option(p, "rows of results.csv")
    p = sub.add_parser(
        "summarize", help="write last and avg per method from results.csv into summary.md"
    )
    p.add_argument("--csv", help="results CSV to summarize (default: <output_root>/results.csv)")
    p = sub.add_parser("run", help="run every stage in order")
    add_overwrite_option(p, "results of any stage")
    sub.add_parser("smoke", help="run every stage on a generated corpus")
    args = parser.parse_args(argv)

    overrides = parse_overrides(args.set)
    # The smoke profile is a set of defaults, so explicit --set roots still take precedence over it.
    if args.command == "smoke":
        overrides = {**SMOKE_OVERRIDES, **overrides}
    cfg = load_config(*args.config, overrides=overrides)
    if args.command in WRITING_STAGES:
        check_no_smoke_folder(cfg["output_root"])
    if args.command == "train":
        tasks = _tasks(cfg, args.tasks)
        check_consecutive(
            tasks,
            "--tasks",
            "each session starts from the checkpoint of the session trained before it",
        )
        check_results(cfg, [args.method], tasks, args.overwrite)
        run_trajectory(cfg, args.method, tasks, _device())
    elif args.command == "merge":
        methods, tasks = parse_methods(args.methods, MERGE_METHODS), _tasks(cfg, args.tasks)
        check_results(cfg, methods, tasks, args.overwrite)
        merge_tasks(cfg, tasks, methods)
    elif args.command == "fit":
        methods, tasks = parse_methods(args.methods, FIT_METHODS), _tasks(cfg, args.tasks)
        check_results(cfg, methods, tasks, args.overwrite)
        _plan(cfg).check_recorded(class_order_file(cfg["output_root"]))
        for task in tasks:
            for method in methods:
                fit_task(cfg, task, method, _device())
    elif args.command == "evaluate":
        methods, tasks = parse_methods(args.methods, METHODS), _tasks(cfg, args.tasks)
        check_rows(results_file(cfg["output_root"]), methods, tasks, args.overwrite)
        do_evaluate(cfg, methods, tasks)
    elif args.command == "summarize":
        do_summarize(cfg, args.csv)
    elif args.command == "run":
        run_pipeline(cfg, args.overwrite)
    elif args.command == "smoke":
        do_smoke(cfg)
    return 0


if __name__ == "__main__":
    run_command(main)
