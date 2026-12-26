"""Command-line driver for the class-incremental CLIP benchmark.

The driver is one entry point with one subcommand per stage.
Every stage reads a flat config (``--config`` YAML plus ``--set key=value`` overrides) and
writes under ``output_root`` in a fixed layout the later stages resolve:

    <output_root>/class_order.json                     the seeded class permutation, by task
    <output_root>/<method>/task_<k>/model_weights.pth  ft, ewc, wiseft, magmax, alphawise
    <output_root>/<method>/task_<k>/fitting_set.json   the training indices a fit used
    <output_root>/results.csv                          one row per (method, train_task, eval_task)
    <output_root>/summary.md                           last and avg per method

    python -m alphawise.continual_cls --config configs/continual_cls_cifar100.yaml train --method ft
    python -m alphawise.continual_cls --config configs/continual_cls_cifar100.yaml train --method ewc
    python -m alphawise.continual_cls --config configs/continual_cls_cifar100.yaml merge [--tasks 3]
    python -m alphawise.continual_cls --config configs/continual_cls_cifar100.yaml fit [--tasks 3]
    python -m alphawise.continual_cls --config configs/continual_cls_cifar100.yaml evaluate
    python -m alphawise.continual_cls --config configs/continual_cls_cifar100.yaml summarize
    python -m alphawise.continual_cls --config configs/continual_cls_cifar100.yaml run
    python -m alphawise.continual_cls smoke

``train`` takes one ``--method``. ``merge``, ``fit``, and ``evaluate`` take a comma-separated
list ``--methods`` that defaults to every method of the stage. ``run`` executes every stage in
order. ``smoke`` does the same on a generated corpus and a tiny CLIP, offline, and is the
first thing to run.

A stage raises a user error before it replaces a result of an earlier run: the checkpoint, the
EWC state, or the coefficient file of a task, or the rows of a method and task in
``results.csv``. ``--overwrite`` after the stage name allows the replacement, and a run that
was interrupted is continued without it by naming the missing tasks with ``--tasks``.
``summarize`` always writes its table anew. ``train``, ``fit``, and ``evaluate`` stop when their
class split differs from the one that ``class_order.json`` records in the output root. ``smoke``
writes only into folders that are new, empty, or left by an earlier smoke run, and no other
stage writes into a folder of a smoke run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import torch

from ..continual_clip.config import parse_methods
from ..continual_clip.stages import (
    EWC_STATE,
    check_class_order,
    check_no_smoke_folder,
    check_task_results,
    claim_smoke_folder,
    class_order_file,
    record_class_order,
)
from ..continual_clip.train import write_run_config
from ..naming import ALPHAS_FILE, SET_HELP
from ..utils.checks import FileNotFoundStop, add_overwrite_option, check_consecutive, run_command
from .config import load_config, parse_overrides
from .datasets import Benchmark, ImageSet, load_benchmark, seen_classes, task_classes
from .evaluate import evaluate_checkpoint
from .fuse import fit_alpha, magmax_merge, wiseft_blend
from .memory import fitting_set
from .metrics import METHODS, check_rows, read_results, results_file, write_results, write_summary
from .model import prompt
from .train import run_trajectory, task_checkpoint

MERGE_METHODS = ("wiseft", "magmax")
FIT_METHODS = ("alphawise",)
#: The stages that write the results of a run. None of them writes into a folder of a smoke run.
WRITING_STAGES = ("train", "merge", "fit", "evaluate", "run")
#: What a stage writes beside the checkpoint of a task by running a model, per method. With
#: the checkpoint these are the results that no stage replaces without the overwrite option.
BESIDE_CHECKPOINT = {"ewc": (EWC_STATE,), "wiseft": (ALPHAS_FILE,), "alphawise": (ALPHAS_FILE,)}

#: Overrides that turn the defaults into the offline smoke profile: the generated four-class
#: corpus in the ImageNet-R layout, a 32-pixel tiny CLIP, two tasks of two classes, one epoch
#: each. An explicit ``--set`` still takes precedence over them.
SMOKE_OVERRIDES = {
    "benchmark": "imagenet_r",
    "num_tasks": 2,
    "data_root": "results/continual_cls_smoke/data",
    "output_root": "results/continual_cls_smoke",
    "resolution": 32,
    "batch_size": 4,
    "num_workers": 0,
    "epochs": 1,
    "amp": False,
    "ewc_lambda": 100.0,
    "fisher_batches": 2,
    "memory_size": 8,
    "current_draw": 8,
    "alpha_batch_size": 4,
    "alpha_lr": 1.0e-2,
    "alpha_epochs": 2,
    "eval_batch_size": 8,
}


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _checkpoint(cfg: dict, method: str, task: int) -> Path:
    path = task_checkpoint(cfg["output_root"], method, task)
    if not path.is_file():
        raise FileNotFoundStop(
            f"{method} has no task-{task} checkpoint at {path}. Task numbers run from 1 to "
            f"{cfg['num_tasks']}, and each method is written by its own stage: train for ft and "
            f"ewc, merge for wiseft and magmax, fit for alphawise. Run that stage first, or "
            f"read another run with --set output_root=<folder>."
        )
    return path


def _benchmark(
    cfg: dict, *, record: bool, replace: bool = False
) -> tuple[Benchmark, list[list[int]]]:
    """Return the corpus and its task split, which has to be the split of the output root.

    A stage that trains records the split in ``class_order.json`` (``record``). A stage that
    fits or evaluates compares with the record. ``replace`` is for the smoke run in its own
    folder.
    """
    bench = load_benchmark(cfg)
    tasks = task_classes(len(bench.classes), cfg["num_tasks"], cfg["seed"])
    split = {
        "benchmark": bench.name,
        "seed": cfg["seed"],
        "num_tasks": cfg["num_tasks"],
        "class_order": [c for task in tasks for c in task],
        "tasks": [[bench.classes[c] for c in task] for task in tasks],
    }
    if record:
        record_class_order(class_order_file(cfg["output_root"]), split, replace)
    else:
        check_class_order(class_order_file(cfg["output_root"]), split)
    return bench, tasks


def _all_tasks(cfg: dict) -> list[int]:
    return list(range(1, cfg["num_tasks"] + 1))


def check_results(
    cfg: dict, methods: Iterable[str], task_ids: Sequence[int], overwrite: bool
) -> None:
    """Raise a ``FileExistsStop`` before ``methods`` are trained, merged, or fitted at ``task_ids``
    over a result of an earlier run, unless the overwrite option is set."""
    check_task_results(
        lambda method, task: task_checkpoint(cfg["output_root"], method, task),
        BESIDE_CHECKPOINT,
        methods,
        task_ids,
        overwrite,
    )


# --- stages ------------------------------------------------------------------------------


def do_train(
    cfg: dict, bench: Benchmark, tasks: Sequence[Sequence[int]], task_ids: Sequence[int]
) -> list[Path]:
    write_run_config(cfg, Path(cfg["output_root"]) / cfg["method"] / "config.json")
    return run_trajectory(cfg, bench, tasks, task_ids, _device())


def do_merge(cfg: dict, task: int, method: str) -> Path:
    ft, ewc = str(_checkpoint(cfg, "ft", task)), str(_checkpoint(cfg, "ewc", task))
    out_dir = Path(cfg["output_root"]) / method / f"task_{task}"
    if method == "wiseft":
        return wiseft_blend(cfg, ft, ewc, out_dir, _device())
    return magmax_merge(cfg, ft, ewc, out_dir)


def do_fit(
    cfg: dict, bench: Benchmark, tasks: Sequence[Sequence[int]], task: int, method: str
) -> Path:
    ft, ewc = str(_checkpoint(cfg, "ft", task)), str(_checkpoint(cfg, "ewc", task))
    out_dir = Path(cfg["output_root"]) / method / f"task_{task}"
    out_dir.mkdir(parents=True, exist_ok=True)
    subsets = fitting_set(bench.train, tasks, task, cfg)
    (out_dir / "fitting_set.json").write_text(json.dumps(subsets))
    # The balanced memory holds every earlier class, so the classes present in the fitting
    # set are exactly the classes seen so far, in head order.
    seen = seen_classes(tasks, task)
    dataset = ImageSet(
        bench.train,
        subsets["memory"] + subsets["current"],
        seen,
        train=False,
        resolution=cfg["resolution"],
    )
    print(
        f"[{method}] task {task}: fitting on {len(subsets['memory'])} memory + "
        f"{len(subsets['current'])} current-task images over {len(seen)} classes",
        flush=True,
    )
    return fit_alpha(
        cfg,
        ft,
        ewc,
        dataset,
        [prompt(bench.classes[c]) for c in seen],
        str(out_dir),
        _device(),
        task=task,
    )


def do_evaluate(
    cfg: dict,
    bench: Benchmark,
    tasks: Sequence[Sequence[int]],
    methods: Iterable[str],
    task_ids: Sequence[int],
) -> list[dict]:
    device = _device()
    rows = []
    for method in methods:
        for task in task_ids:
            rows.extend(
                evaluate_checkpoint(
                    str(_checkpoint(cfg, method, task)), cfg, bench, tasks, task, device, method
                )
            )
    path = write_results(rows, results_file(cfg["output_root"]))
    print(f"wrote {path} ({len(rows)} new rows)", flush=True)
    return rows


def do_summarize(cfg: dict) -> str:
    rows = read_results(results_file(cfg["output_root"]))
    return write_summary(rows, cfg["output_root"], cfg["num_tasks"])


def run_pipeline(cfg: dict, overwrite: bool = False) -> None:
    """Run every stage in order: both trajectories, the three fused models per task, evaluation of
    the five methods after every task, and the summary. Every result that the stages would
    replace is looked for before the first stage starts."""
    task_ids = _all_tasks(cfg)
    check_results(cfg, METHODS, task_ids, overwrite)
    check_rows(results_file(cfg["output_root"]), METHODS, task_ids, overwrite)
    bench, tasks = _benchmark(cfg, record=True)
    for method in ("ft", "ewc"):
        do_train({**cfg, "method": method}, bench, tasks, task_ids)
    for task in task_ids:
        for method in MERGE_METHODS:
            do_merge(cfg, task, method)
        for method in FIT_METHODS:
            do_fit(cfg, bench, tasks, task, method)
    do_evaluate(cfg, bench, tasks, METHODS, task_ids)
    do_summarize(cfg)
    write_run_config(cfg, Path(cfg["output_root"]) / "config.json")


def do_smoke(cfg: dict) -> None:
    """Run the offline end-to-end check on a generated corpus and a tiny CLIP.

    The smoke run executes every stage again in folders of its own, so it replaces what an
    earlier smoke run left there, the record of the class split included.
    """
    from ..continual_clip.synthetic import make_tiny_clip_checkpoint
    from .synthetic import make_corpus

    claim_smoke_folder(cfg["output_root"], "output_root")
    make_corpus(cfg["data_root"], seed=cfg["seed"])
    tiny = make_tiny_clip_checkpoint(
        Path(cfg["output_root"]) / "tiny_clip.pt", resolution=cfg["resolution"]
    )
    cfg = {**cfg, "backbone_checkpoint": str(tiny)}
    _benchmark(cfg, record=True, replace=True)
    run_pipeline(cfg, overwrite=True)


# --- argument parsing --------------------------------------------------------------------


def _task_ids(text: str | None, cfg: dict) -> list[int]:
    return [int(t) for t in str(text).split(",")] if text else _all_tasks(cfg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m alphawise.continual_cls", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="flat YAML config, repeatable, later files win; the paper's settings are in "
        "configs/continual_cls_cifar100.yaml, which equals the built-in defaults, and "
        "configs/continual_cls_imagenet_r.yaml",
    )
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("smoke", help="run every stage offline on a generated corpus")
    p_run = sub.add_parser("run", help="run every stage in order on the configured benchmark")
    p_train = sub.add_parser("train", help="train one trajectory over the task sequence")
    p_train.add_argument(
        "--method",
        required=True,
        choices=["ft", "ewc"],
        help="trajectory to train, sequential fine-tuning (ft) or EWC (ewc)",
    )
    p_fit = sub.add_parser("fit", help="learn the coefficients at each task")
    p_fit.add_argument(
        "--methods",
        default=",".join(FIT_METHODS),
        help="comma-separated methods to fit (default: %(default)s)",
    )
    p_merge = sub.add_parser(
        "merge", help="write the fixed blend and the MagMax selection at each task"
    )
    p_merge.add_argument(
        "--methods",
        default=",".join(MERGE_METHODS),
        help="comma-separated methods to merge (default: %(default)s)",
    )
    p_eval = sub.add_parser("evaluate", help="score methods after each task into results.csv")
    p_eval.add_argument(
        "--methods",
        default=",".join(METHODS),
        help="comma-separated methods to evaluate (default: %(default)s)",
    )
    for p in (p_train, p_fit, p_merge, p_eval):
        p.add_argument(
            "--tasks", help="comma-separated task ids, consecutive for train (default: all tasks)"
        )
    for p, output in (
        (p_run, "results of any stage"),
        (p_train, "task checkpoints"),
        (p_merge, "merged checkpoints"),
        (p_fit, "fused checkpoints and coefficient files"),
        (p_eval, "rows of results.csv"),
    ):
        add_overwrite_option(p, output)
    sub.add_parser(
        "summarize", help="write last and avg per method from results.csv into summary.md"
    )
    args = parser.parse_args(argv)

    overrides = parse_overrides(args.set)
    if args.command == "smoke":
        do_smoke(load_config(*args.config, overrides={**SMOKE_OVERRIDES, **overrides}))
        return 0
    cfg = load_config(*args.config, overrides=overrides)
    if args.command in WRITING_STAGES:
        check_no_smoke_folder(cfg["output_root"])
    if args.command == "run":
        run_pipeline(cfg, args.overwrite)
    elif args.command == "summarize":
        do_summarize(cfg)
    elif args.command == "merge":
        methods = parse_methods(args.methods, MERGE_METHODS)
        task_ids = _task_ids(args.tasks, cfg)
        check_results(cfg, methods, task_ids, args.overwrite)
        for task in task_ids:
            for method in methods:
                do_merge(cfg, task, method)
    elif args.command == "train":
        task_ids = _task_ids(args.tasks, cfg)
        check_consecutive(
            task_ids,
            "--tasks",
            "each task starts from the checkpoint of the task trained before it",
        )
        check_results(cfg, [args.method], task_ids, args.overwrite)
        bench, tasks = _benchmark(cfg, record=True)
        do_train({**cfg, "method": args.method}, bench, tasks, task_ids)
    elif args.command == "fit":
        methods = parse_methods(args.methods, FIT_METHODS)
        task_ids = _task_ids(args.tasks, cfg)
        check_results(cfg, methods, task_ids, args.overwrite)
        bench, tasks = _benchmark(cfg, record=False)
        for task in task_ids:
            for method in methods:
                do_fit(cfg, bench, tasks, task, method)
    elif args.command == "evaluate":
        methods = parse_methods(args.methods, METHODS)
        task_ids = _task_ids(args.tasks, cfg)
        check_rows(results_file(cfg["output_root"]), methods, task_ids, args.overwrite)
        bench, tasks = _benchmark(cfg, record=False)
        do_evaluate(cfg, bench, tasks, methods, task_ids)
    return 0


if __name__ == "__main__":
    run_command(main)
