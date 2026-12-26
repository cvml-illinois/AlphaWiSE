"""Evaluate registered checkpoints over the full phase grid and write one curves CSV.

The output is long form, one row per (method, train phase, eval phase) cell, and every
train phase is scored on every phase of the protocol. The cells with
``eval_phase <= train_phase`` are the retention curve the results tables aggregate. The
cells above the diagonal are the forward-transfer scores ``alphawise.eval.transfer``
needs. One sweep therefore serves both consumers. ``--seen-phases-only`` skips the cells
above the diagonal, 21 of the 56 per method, for a CSV that only the results tables and the
retention curves read.

``--method`` is repeatable and appends every method's rows into the same CSV, so a whole
table is one file and one command. ``--class-order`` selects the registry section (and
with it the phase-0 bootstrap lineage). ``--pool`` names the evaluation candidate pool
and is recorded in every row, because the pool changes the ranking of methods and must
never have to be reconstructed from context.

    python -m alphawise.eval.runner --config experiments/paper/artifacts/main_comparison.yaml \\
        --method normal --method ewc --class-order forward --pool per_phase \\
        --out results/main_comparison/phase_curves_840.csv
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from ..config import Config, load as load_config, overrides_from_cli
from ..data.audioset import (
    CLASS_ORDERS,
    POOLS,
    ContinualAudioSet,
    Corpus,
    collate_batch,
    unplaced_classes_line,
)
from ..data.roots import DataRoots, no_triplet_message
from ..models.audioclip import AudioCLIP
from ..models.factory import build_audioclip
from ..naming import SET_HELP, listed, metric_cols
from ..utils.checkpoint import load_blob, model_state_of, strip_prefixes
from ..utils.checks import (
    FileNotFoundStop,
    RuntimeStop,
    ValueStop,
    add_overwrite_option,
    check_not_replacing,
    check_whole_numbers,
    run_command,
)
from ..utils.paths import check_phase_requests, check_phase_template, phase_checkpoint, registry_row
from ..utils.seed import seed_everything, worker_init_fn
from . import retrieval

DEFAULT_SEED = 42

CSV_FIELDS = ("method", "class_order", "pool", "train_phase", "eval_phase") + tuple(metric_cols())


class EvalDataTooSmall(RuntimeStop):
    """The eval split is smaller than ``eval.min_eval_samples``."""


@dataclass(frozen=True)
class EvalSettings:
    """Everything the evaluation loop reads out of the config, resolved once per process.

    ``pool`` fixes the candidate pool the metrics are computed over. "per_phase" scores
    each phase against its own 79 classes (the published protocol), and "cumulative" scores
    it against every class seen up to it. ``num_phases`` is the protocol's full phase count
    rather than the subset a given run evaluates, because ``min_eval_samples`` is calibrated
    against the whole split.
    """

    roots: DataRoots
    batch_size: int
    num_workers: int
    pool: str
    min_eval_samples: int
    num_phases: int
    classes_per_phase: int
    seed: Optional[int]

    @classmethod
    def from_config(
        cls,
        cfg: Config,
        *,
        pool: Optional[str] = None,
        batch_size: Optional[int] = None,
        num_workers: Optional[int] = None,
        seed: Optional[int] = DEFAULT_SEED,
    ) -> "EvalSettings":
        """Read the ``eval.*`` keys plus ``continual.*`` from a resolved config.

        The keyword arguments are the CLI overrides. None means "keep the config value".
        """
        resolved_pool = cfg["eval.pool"] if pool is None else pool
        if resolved_pool not in POOLS:
            raise ValueStop(f"eval.pool must be one of {POOLS}, got {resolved_pool!r}")
        return cls(
            roots=DataRoots.from_config(cfg, "eval"),
            batch_size=cfg["eval.batch_size"] if batch_size is None else batch_size,
            num_workers=cfg["eval.num_workers"] if num_workers is None else num_workers,
            pool=resolved_pool,
            min_eval_samples=cfg["eval.min_eval_samples"],
            num_phases=cfg["continual.num_phases"],
            classes_per_phase=cfg["continual.classes_per_phase"],
            seed=seed,
        )


@dataclass(frozen=True)
class CheckpointEntry:
    """One registry row: where a method's run is stored and which phases it has weights for.

    ``root`` holds a ``phase_<k>`` subdirectory per trained phase. ``filename`` is None
    when the epoch to read is not fixed, in which case :func:`resolve_checkpoint` takes the
    highest epoch present. ``path``, a template in which ``{phase}`` stands for the phase
    number, names the checkpoints of a run stored in a custom layout and takes precedence
    over ``root`` and ``filename``. ``phases`` is what the registry declares, not what is on
    disk, so a method with no bootstrap of its own omits phase 0.
    """

    root: Optional[Path]
    filename: Optional[str]
    phases: Sequence[int]
    path: Optional[str] = None


def registry_entry(cfg: Config, method: str, class_order: str) -> CheckpointEntry:
    """Return the registry row of one method name in one class order.

    The row is looked up by :func:`alphawise.utils.paths.registry_row`, which never reads
    the file system, so an entry may name a run that has not been trained yet. A missing key
    raises a ``KeyStop`` that lists what the config does offer, and an entry with neither
    ``root`` nor ``path``, or without a list of ``phases``, raises a ``ValueStop``.
    """
    key, entry = registry_row(cfg, method, class_order)
    phases = entry.get("phases")
    if not isinstance(phases, list):
        raise ValueStop(
            f"{key}.phases is {phases!r}, but an entry lists the phases that its run holds. "
            f"Declare them as a list, for example {key}.phases: [1, 2, 3]."
        )
    return CheckpointEntry(
        root=Path(entry["root"]) if entry.get("root") is not None else None,
        filename=entry.get("filename"),
        phases=tuple(phases),
        path=entry.get("path"),
    )


def resolve_checkpoint(entry: CheckpointEntry, phase: int) -> Optional[Path]:
    """Return the path of the phase's checkpoint, or None when the run does not have one.

    A null filename means "take the highest epoch present", so a trajectory trained for
    another number of epochs (Table 19) resolves without a registry change. At phase 0 the
    function reads the bootstrap as the trainer does, a plain ``model_weights.pth`` first
    (:func:`alphawise.utils.paths.bootstrap_checkpoint`).
    """
    candidate = phase_checkpoint(entry.root, phase, entry.filename, entry.path)
    return candidate if candidate is not None and candidate.is_file() else None


def load_checkpoint(path: Path, device: str | torch.device) -> AudioCLIP:
    """Load a checkpoint as an evaluation-ready backbone.

    A tensor the checkpoint lacks would keep the value of the freshly built backbone, and the
    scores would not be the checkpoint's, so a checkpoint that lacks one raises a
    ``RuntimeStop``. Every published checkpoint holds the whole state dict, parameters and
    buffers. A tensor beyond the backbone's is left out. A load that meets either kind prints
    one line with the counts and the names. A checkpoint that holds the state dict of the
    backbone and nothing else loads without a line.
    """
    model = build_audioclip()
    state_dict = strip_prefixes(model_state_of(load_blob(path)))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    expected = model.state_dict()
    if missing or unexpected:
        named = [f" ({listed(names)})" if names else "" for names in (missing, unexpected)]
        print(
            f"  loaded {Path(path).name}: {len(missing)} of the {len(expected)} tensors of "
            f"the backbone missing{named[0]}, {len(unexpected)} unexpected{named[1]}",
            flush=True,
        )
    if missing:
        raise RuntimeStop(
            f"{path} lacks {len(missing)} of the {len(expected)} tensors of the backbone "
            f"({listed(missing)}). They would keep the values of the freshly built backbone, "
            f"so the scores would not be those of the checkpoint. A checkpoint to evaluate "
            f"holds the whole state dict of the backbone, bare or under 'model_state_dict' "
            f"or 'state_dict', with or without one leading 'module.' or 'base.' on its keys"
            + (
                f"; the {len(unexpected)} tensors it holds beyond the backbone's may be the "
                f"missing ones under other names"
                if unexpected
                else ""
            )
            + "."
        )
    model.to(device).eval()
    return model


def _phase_dataset(
    settings: EvalSettings, class_order: str, phase: int, corpus: Optional[Corpus] = None
) -> ContinualAudioSet:
    """Return one phase's evaluation split, over the candidate pool the protocol prescribes.

    ``classes_per_phase`` has to be the value the checkpoints were trained under. It is
    threaded through rather than defaulted, because a mismatch does not raise an error. It
    would quietly score a model against a different partition than the one it learned.
    """
    return ContinualAudioSet(
        settings.roots,
        phase,
        split="eval",
        class_order=class_order,
        pool=settings.pool,
        classes_per_phase=settings.classes_per_phase,
        corpus=corpus,
    )


def assert_sample_floor(
    datasets: Mapping[int, ContinualAudioSet], class_order: str, minimum: int
) -> int:
    """Return the eval sample count, or raise an ``EvalDataTooSmall`` if it is below ``minimum``.

    Too few eval samples mean that the YouTube-ID parser dropped data. The count covers the
    full phase set rather than the subset a given run evaluates, so the configured threshold
    keeps the meaning it was calibrated with.
    """
    total = sum(len(ds) for ds in datasets.values())
    if total < minimum:
        raise EvalDataTooSmall(
            f"eval split has {total} samples across {len(datasets)} {class_order} phases, "
            f"expected at least {minimum} (eval.min_eval_samples); on a corpus of one's own, "
            f"--set eval.min_eval_samples=0 turns the check off"
        )
    return total


def phase_datasets(settings: EvalSettings, class_order: str) -> Dict[int, ContinualAudioSet]:
    """Return the eval datasets of every phase of the protocol, keyed by phase index.

    All ``num_phases`` are built even when only a few are scored, so that
    :func:`assert_sample_floor` sees the whole split before any checkpoint is loaded. They
    are built once per process and shared by every method, since the pool depends only on
    class order and phase. A phase without a sample has no query to score, so it raises a
    ``ValueStop`` here, before any checkpoint is loaded.
    """
    corpus = Corpus.load(settings.roots)
    datasets = {
        k: _phase_dataset(settings, class_order, k, corpus) for k in range(settings.num_phases)
    }
    total = assert_sample_floor(datasets, class_order, settings.min_eval_samples)
    for phase, dataset in datasets.items():
        if not len(dataset):
            raise ValueStop(no_triplet_message(settings.roots, phase, "evaluation"))
    print(f"tripwire OK: {total} eval samples ({class_order}, pool={settings.pool})", flush=True)
    unplaced = unplaced_classes_line(datasets[0], settings.num_phases)
    if unplaced:
        print(unplaced, flush=True)
    return datasets


def _phase_loader(dataset: ContinualAudioSet, settings: EvalSettings) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=settings.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=settings.num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=(settings.num_workers > 0),
        # The factory must be called, because it returns the per-worker callable (or None).
        worker_init_fn=worker_init_fn(settings.seed),
    )


def evaluate_checkpoint(
    model: AudioCLIP,
    datasets: Mapping[int, ContinualAudioSet],
    eval_phases: Iterable[int],
    settings: EvalSettings,
    device: torch.device,
) -> Dict[int, Dict[str, float]]:
    """Return all six metrics of each requested eval phase, keyed by phase."""
    scores = {}
    for phase in eval_phases:
        dataset = datasets[phase]
        print(
            f"  phase {phase}: {len(dataset)} samples, {len(dataset.text_classes)} classes",
            flush=True,
        )
        scores[phase] = retrieval.evaluate_phase(
            model,
            _phase_loader(dataset, settings),
            dataset,
            device,
        )
    return scores


def evaluate_entry(
    entry: CheckpointEntry,
    method: str,
    datasets: Mapping[int, ContinualAudioSet],
    train_phases: Sequence[int],
    settings: EvalSettings,
    device: torch.device,
    seen_only: bool = False,
) -> List[dict]:
    """Return the long-form rows of the (train phase, eval phase) grid of one registry entry.

    Every eval phase is scored, or with ``seen_only`` those up to the train phase. A train
    phase that the registry declares and whose checkpoint is absent is an error
    (FileNotFoundStop) and is not skipped, because a partial grid would enter the tables
    and the transfer measures unnoticed.
    """
    rows = []
    for train_phase in train_phases:
        eval_phases = [p for p in sorted(datasets) if not seen_only or p <= train_phase]
        checkpoint = resolve_checkpoint(entry, train_phase)
        if checkpoint is None:
            raise FileNotFoundStop(
                f"{method}: no phase-{train_phase} checkpoint under "
                f"{entry.path or entry.root}; the "
                f"registry declares phases {list(entry.phases)}. Produce the run or narrow "
                f"--phases."
            )
        print(f"{method}: train_phase={train_phase} <- {checkpoint.name}", flush=True)
        model = load_checkpoint(checkpoint, device)
        scores = evaluate_checkpoint(model, datasets, eval_phases, settings, device)
        for eval_phase, cell in scores.items():
            rows.append(
                {
                    "method": method,
                    "pool": settings.pool,
                    "train_phase": train_phase,
                    "eval_phase": eval_phase,
                    **{col: f"{cell[col]:.6f}" for col in metric_cols()},
                }
            )
    return rows


def write_csv(rows: Iterable[dict], out_path: Path) -> None:
    """Write long-form rows to ``out_path``, creating parent directories.

    The header is always the full :data:`CSV_FIELDS`, so a sweep that produced no rows
    still leaves a file the summarizers can read.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _phase_list(value: Optional[str]) -> Optional[tuple]:
    return None if value is None else tuple(check_whole_numbers(value, "--phases"))


def check_entry_template(
    entry: CheckpointEntry, method: str, class_order: str, phases: Sequence[int]
) -> None:
    """Raise a ``ValueStop`` if the ``path`` of one method's registry entry names one file for
    several of ``phases``, the phases at which a command is about to read the entry's
    checkpoints."""
    check_phase_template(entry.path, phases, f"checkpoints.registry.{class_order}.{method}.path")


def requested_run(
    cfg: Config, method: str, class_order: str, requested_phases: Optional[Sequence[int]]
) -> tuple:
    """Return one method's registry entry and the train phases to evaluate, which are those of
    ``--phases`` when given and otherwise the entry's own.

    The function raises a ``ValueStop``, before any data or checkpoint is read, if a phase is
    not one of the ``continual.num_phases`` phases or the entry's ``path`` names one file for
    several.
    """
    entry = registry_entry(cfg, method, class_order)
    key = f"checkpoints.registry.{class_order}.{method}"
    train_phases = requested_phases if requested_phases is not None else entry.phases
    check_phase_requests(
        train_phases,
        cfg["continual.num_phases"],
        "--phases" if requested_phases is not None else f"{key}.phases",
    )
    check_entry_template(entry, method, class_order, train_phases)
    return entry, train_phases


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse the command line, which takes any number of methods in one class order.

    ``--phases`` names the train phases and defaults to each registry entry's declared
    phases. The eval phases are the protocol's full range unless ``--seen-phases-only`` is
    given, because the transfer measures need the cells above the diagonal.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="config overlay, repeatable; must resolve checkpoints.registry",
    )
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        help="key in checkpoints.registry.<class_order>, repeatable; "
        "every method's rows land in the same CSV",
    )
    parser.add_argument(
        "--class-order",
        required=True,
        choices=CLASS_ORDERS,
        help="class order, which also selects the registry section "
        "checkpoints.registry.<class_order>",
    )
    parser.add_argument(
        "--phases",
        default=None,
        help="comma-separated train phases (default: each registry entry's phases)",
    )
    parser.add_argument(
        "--pool",
        default=None,
        choices=POOLS,
        help="evaluation candidate pool (default: the config's eval.pool)",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="the curves CSV this call writes; one call writes one file, "
        "with the rows of every --method it names",
    )
    add_overwrite_option(parser, "curves files")
    parser.add_argument("--batch-size", type=int, default=None, help="overrides eval.batch_size")
    parser.add_argument("--num-workers", type=int, default=None, help="overrides eval.num_workers")
    parser.add_argument(
        "--seen-phases-only",
        action="store_true",
        help="score each checkpoint on the phases up to its train phase only; "
        "the CSV then serves the results tables but not the transfer "
        "measures, which need the cells above the diagonal",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="seed of every random number generator of the process; the "
        "evaluation is deterministic by construction (no shuffling, "
        "centered crops), so the seed fixes what randomness remains and "
        "changes no published number (default: %(default)s)",
    )
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Evaluate every requested method over the phase grid and write one curves CSV."""
    args = parse_args(argv)
    check_not_replacing(
        args.out,
        args.overwrite,
        "the curves file of this evaluation",
        "write to another file with --out; one call writes one file, so name every method "
        "whose rows belong in it in one call",
    )
    cfg = load_config(*args.config, cli_overrides=overrides_from_cli(args.set))
    settings = EvalSettings.from_config(
        cfg,
        pool=args.pool,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"methods={args.method} class_order={args.class_order} "
        f"pool={settings.pool} device={device}",
        flush=True,
    )

    requested_phases = _phase_list(args.phases)
    runs = [
        (method, *requested_run(cfg, method, args.class_order, requested_phases))
        for method in args.method
    ]
    datasets = phase_datasets(settings, args.class_order)
    rows: List[dict] = []
    for method, entry, train_phases in runs:
        rows.extend(
            evaluate_entry(
                entry,
                method,
                datasets,
                train_phases,
                settings,
                device,
                seen_only=args.seen_phases_only,
            )
        )
    # Class order is part of a row's identity. One CSV may hold both orders, and the
    # aggregation downstream keys on it.
    for row in rows:
        row["class_order"] = args.class_order
    write_csv(rows, args.out)
    print(f"wrote {args.out} ({len(rows)} cells, {len(args.method)} methods)", flush=True)
    return 0


if __name__ == "__main__":
    run_command(main)
