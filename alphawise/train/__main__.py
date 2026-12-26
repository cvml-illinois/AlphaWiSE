"""Train one continual-learning trajectory over a phase sequence, or the phase-0 bootstrap.

Phase 0 is the shared bootstrap of a class order: the pretrained backbone fine-tuned on the
phase-0 classes, trained once with ``--method bootstrap`` and written under
``paths.bootstrap_root``. Every trajectory of that class order starts phase 1 from it, and
every later phase resumes from the checkpoint the previous one wrote, which is what makes
the sequence continual rather than a set of independent runs.

``--method`` names the method and loads ``configs/method/<key>.yaml`` as the last config
overlay, so one flag selects both the implementation and its hyperparameters.

A run never replaces a checkpoint without being told to. An incremental phase whose
checkpoint exists is an error unless ``--overwrite`` is passed, and so is phase 0 unless
``--overwrite-bootstrap`` is passed. ``--start-checkpoint`` names the checkpoint the first
phase starts from when it is neither the bootstrap nor the previous phase of the same run.

    python -m alphawise.train --method bootstrap --class-order forward
    python -m alphawise.train --method ewc --class-order forward --phases 1,2,3,4,5,6,7
"""

import argparse
import os
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from ..config import ENV_PREFIX, Config, load, overrides_from_cli
from ..data.audioset import (
    CLASS_ORDERS,
    ContinualAudioSet,
    clip_count,
    collate_batch,
    unplaced_classes_line,
)
from ..data.roots import DataRoots, no_triplet_message
from ..models.factory import build_audioclip
from ..naming import BOOTSTRAP_METHOD, BOOTSTRAP_PHASE, OVERWRITE_OPTION, SET_HELP
from ..utils import dist
from ..utils.checks import (
    add_overwrite_option,
    check_consecutive,
    check_file,
    check_not_replacing,
    check_one_batch,
    check_whole_numbers,
    run_command,
)
from ..utils.paths import (
    bootstrap_dir,
    check_phase_requests,
    epoch_checkpoints,
    phase_dir,
    resolve_bootstrap,
    trajectory_dir,
)
from ..utils.seed import seed_everything, worker_init_fn
from .methods import build_method
from .loop import LoopConfig, print_epoch, run_phase

#: The per-rank batch of the paper's runs: four ranks of 48 at the global batch 192.
PAPER_RANK_BATCH = 48


def phase_loader(
    cfg: Config, phase: int, class_order: str, seed: Optional[int], emit_exemplar_flag: bool = False
) -> Tuple[
    ContinualAudioSet, DataLoader, Optional[torch.utils.data.distributed.DistributedSampler[Any]]
]:
    """Return this phase's dataset, its loader, and the sampler the loop reshuffles each epoch.

    ``train.batch_size`` is the global batch, so each rank loads its share of it. A phase
    that gives a rank fewer triplets than one batch raises a ``ValueStop``, because the loader
    drops the last partial batch and the phase would take no step and write its start as its
    result.
    """
    roots = DataRoots.from_config(cfg, "train")
    dataset = ContinualAudioSet(
        roots,
        phase=phase,
        class_order=class_order,
        memory_size=cfg["continual.memory.size"],
        classes_per_phase=cfg["continual.classes_per_phase"],
        balancing=cfg["continual.memory.balancing"],
        emit_exemplar_flag=emit_exemplar_flag,
    )
    if not len(dataset):
        raise SystemExit(no_triplet_message(roots, phase, "training"))
    sampler: Optional[torch.utils.data.distributed.DistributedSampler[Any]] = (
        torch.utils.data.distributed.DistributedSampler(dataset) if dist.is_distributed() else None
    )
    ranks = dist.world_size()
    rank_batch = dist.split_batch(cfg["train.batch_size"], ranks)
    # The distributed sampler deals every rank the same share, rounded up.
    share = -(-len(dataset) // ranks)
    check_one_batch(
        share,
        rank_batch,
        f"phase {phase}: the training set"
        if ranks == 1
        else f"phase {phase}: one rank's share of the {len(dataset)} training samples",
        f"train.batch_size over {ranks} rank(s)",
        "the phase would take no step",
        "lower train.batch_size or train on more data",
    )
    loader = DataLoader(
        dataset,
        batch_size=rank_batch,
        shuffle=sampler is None,
        sampler=sampler,
        collate_fn=collate_batch,
        num_workers=cfg["train.dataloader.num_workers"],
        pin_memory=True,
        drop_last=True,
        # The factory must be called, because it returns the per-worker callable, or None for
        # seed=None, which leaves the workers unseeded.
        worker_init_fn=worker_init_fn(seed),
    )
    return dataset, loader, sampler


def rank_batch_warning(batch_size: int, ranks: int) -> Optional[str]:
    """Return a one-line warning when the per-rank batch is not the paper's, otherwise None."""
    per_rank = dist.split_batch(batch_size, ranks)
    if per_rank == PAPER_RANK_BATCH:
        return None
    return (
        f"warning: {ranks} rank(s) load {per_rank} triplets each per step, while the paper's "
        f"runs use four ranks of {PAPER_RANK_BATCH}. The contrastive loss draws its "
        f"negatives within a rank and EWC normalizes its Fisher by the per-rank batch, so "
        f"this trains a different objective. One GPU cannot reproduce the paper's step, the "
        f"average over four ranks, without gradient accumulation."
    )


def missing_clips_warning(dataset: ContinualAudioSet, roots: DataRoots) -> Optional[str]:
    """Return a one-line warning when listed clips lack an image or a wav on disk, else None."""
    if dataset.clips_listed is None or dataset.clips_found == dataset.clips_listed:
        return None
    return (
        f"warning: {dataset.clips_listed - dataset.clips_found} of the "
        f"{dataset.clips_listed} clips listed in {roots.clip_list} have no image under "
        f"{roots.images} or no wav under {roots.wavs}; every phase trains on the clips "
        f"found, so it holds fewer triplets than on a complete copy of the corpus."
    )


def phase_config(
    cfg: Config, phase: int, overlays: Sequence[str | Path], overrides: Mapping[str, Any]
) -> Config:
    """Return the configuration that one phase of this run trains under.

    A method may declare ``method.first_phase``. Its phase 1 then trains as the method named
    there, on a memory of ``first_phase.memory_size`` exemplars. DER does, because at phase 1
    there is no earlier incremental phase for it to fuse with. That phase takes the method
    and train blocks of the named method's overlay, under the same overlays and train
    overrides, and keeps every other setting of this run, its data settings included.
    """
    first = cfg.get("method.first_phase")
    if phase != 1 or first is None:
        return cfg
    # The recipe supplies the method and train blocks. An override of a key that the recipe
    # does not declare (method.der.*) would be rejected, so only train overrides are passed.
    train_overrides = {key: value for key, value in overrides.items() if key.startswith("train.")}
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(ENV_PREFIX) or name.startswith(f"{ENV_PREFIX}TRAIN__")
    }
    recipe = load(
        *overlays, f"method/{first['method']}.yaml", cli_overrides=train_overrides, env=environment
    )
    document = cfg.to_dict()
    document["method"] = recipe["method"]
    document["train"] = recipe["train"]
    document["continual"]["memory"]["size"] = first["memory_size"]
    return Config(document)


def parse_phases(method: str, phases: Optional[str], num_phases: int = 8) -> list:
    """Return the phases to train, checked against the method.

    Phase 0 and the bootstrap go together. ``--method bootstrap`` trains phase 0 alone, and
    every other method trains incremental phases only, so the shared bootstrap is never
    written by a method's run. Without ``--phases`` a method trains the incremental phases 1
    to ``num_phases - 1`` (``continual.num_phases``), and a requested phase beyond them is an
    error, as it is in the fit and in the evaluation. The list has to be consecutive, because
    each phase is chained to the one trained before it. For example, ``2,4`` would start
    phase 4 from phase 2.
    """
    is_bootstrap = method == BOOTSTRAP_METHOD
    default = [BOOTSTRAP_PHASE] if is_bootstrap else list(range(1, num_phases))
    parsed = check_whole_numbers(phases, "--phases") if phases else default
    if not parsed:
        raise SystemExit(
            f"continual.num_phases is {num_phases}, so --method {method} has no phase to train; "
            f"set continual.num_phases to the number of phases, phase 0 included"
        )
    if is_bootstrap and parsed != [BOOTSTRAP_PHASE]:
        raise SystemExit(
            f"--method {BOOTSTRAP_METHOD} trains phase {BOOTSTRAP_PHASE} only, "
            f"got --phases {phases}"
        )
    if not is_bootstrap and BOOTSTRAP_PHASE in parsed:
        raise SystemExit(
            f"phase {BOOTSTRAP_PHASE} is the shared bootstrap of a class order; "
            f"train it once with --method {BOOTSTRAP_METHOD}"
        )
    check_phase_requests(parsed, num_phases, "--phases")
    check_consecutive(
        parsed, "--phases", "each phase starts from the checkpoint of the phase trained before it"
    )
    return parsed


def run_dir(cfg: Config, class_order: str, phase: int) -> Path:
    """Return the directory whose ``phase_<p>`` subdirectories this run writes.

    Phase 0 is the bootstrap every trajectory of the class order shares, so it goes under
    the bootstrap root. An incremental phase goes under the method's trajectory directory.
    """
    if phase == BOOTSTRAP_PHASE:
        return bootstrap_dir(cfg, class_order)
    return trajectory_dir(cfg, cfg["method.name"], class_order)


def phase_target(phase_cfg: Config, root: Path, phase: int) -> Path:
    """Return the checkpoint file that one phase of this run writes under its configuration."""
    return Path(LoopConfig.from_config(phase_cfg).checkpoint_path(phase_dir(root, phase)))


def start_checkpoint(
    cfg: Config, class_order: str, phase: int, previous: Optional[Path], named: Optional[str] = None
) -> Optional[Path]:
    """Return the checkpoint the first phase of this invocation starts from, None for the backbone.

    ``named``, the file of ``--start-checkpoint``, starts any incremental phase. Without it,
    phase 0 starts from the pretrained backbone and phase 1 from the bootstrap of the class
    order. A later phase continues phase p-1 of the same run directory from ``previous``, the
    file that phase writes under this configuration (:func:`phase_target`), so
    ``--phases 4,5,6,7`` resumes an interrupted trajectory where it stopped. The file of the
    configured epoch count is taken, not the highest epoch present, so a folder that also
    holds an older run of another epoch count is read for the run the configuration names.
    """
    if phase == BOOTSTRAP_PHASE:
        return None
    if named is not None:
        return check_file(
            named, "the file that --start-checkpoint names", "Name a checkpoint that exists."
        )
    if phase == 1:
        return resolve_bootstrap(cfg, class_order)
    # main passes None as previous only for phases 0 and 1, and both have returned above, so
    # previous is a path from here on.
    held = sorted(path.name for _, path in epoch_checkpoints(previous.parent))  # type: ignore[union-attr]
    return check_file(
        previous,  # type: ignore[arg-type]
        f"phase {phase} continues phase {phase - 1} of this run, whose checkpoint",
        f"{previous.parent} holds {', '.join(held) or 'no checkpoint'}. Train phase "  # type: ignore[union-attr]
        f"{phase - 1} first, set train.epochs to the epoch count of the run to continue, or "
        f"name the start with --start-checkpoint <path>.",
    )


def existing_bootstrap(cfg: Config, class_order: str, target: Path) -> Optional[Path]:
    """Return the bootstrap file a phase-0 run would replace or leave unused, or None.

    Two files are checked in this order: the bootstrap the trajectories of the class order
    start from, wherever the configuration resolves it, and the file this run is about to
    write.
    """
    for path in (resolve_bootstrap(cfg, class_order), target):
        if path is not None and Path(path).is_file():
            return Path(path)
    return None


def stale_checkpoints(target: Path, phase: int, epochs: int) -> list:
    """Return the checkpoint files beside ``target`` that a reader of the folder would take in
    its place, where ``target`` is the file of ``epochs`` epochs that a run is about to write.

    A reader with a null filename takes the highest ``model_weights_epoch_<N>.pth`` of a
    phase folder, so a file of a higher epoch count left by an earlier run would stand in
    for the new one, while a lower one would not. For the bootstrap, phase 0, every other
    file counts. :func:`alphawise.utils.paths.bootstrap_checkpoint`, through which the trainer
    and a registry entry with a null filename both read the bootstrap, prefers a plain
    ``model_weights.pth``, and the folder holds one bootstrap so that the lookup has no choice
    to make.
    """
    if phase == BOOTSTRAP_PHASE:
        candidates = [
            target.parent / "model_weights.pth",
            *target.parent.glob("model_weights_epoch_*.pth"),
        ]
        return sorted(path for path in candidates if path.is_file() and path.name != target.name)
    return sorted(path for number, path in epoch_checkpoints(target.parent) if number > epochs)


def check_run_targets(plans: Sequence[Tuple[int, Config]], root: Path, overwrite: bool) -> None:
    """Raise an error before any incremental phase of this run trains if a phase would replace
    an existing checkpoint, or write one that a file of a higher epoch count in its folder
    would hide.

    The first case raises a ``FileExistsStop`` and the second a ``SystemExit``. ``plans`` holds
    ``(phase, configuration)`` per phase. A phase folder without a checkpoint passes, so an
    interrupted trajectory resumes at its first unfinished phase.
    """
    for phase, phase_cfg in plans:
        target = phase_target(phase_cfg, root, phase)
        check_not_replacing(
            target,
            overwrite,
            f"the phase-{phase} checkpoint of this run",
            "train only the phases that have none (--phases), or write this run to another "
            "folder (--checkpoint-root)",
        )
        stale = stale_checkpoints(target, phase, phase_cfg["train.epochs"])
        if stale:
            raise SystemExit(
                f"{target.parent} holds {', '.join(path.name for path in stale)}, of a higher "
                f"epoch count than the {target.name} this run writes, and a reader that takes "
                f"the highest epoch of a phase folder would read that file in place of the "
                f"new one. Move every such file out of {target.parent}, or write this run to "
                f"another folder with --checkpoint-root. {OVERWRITE_OPTION} does not help "
                f"here, because it replaces only the file this run writes."
            )


def main(argv: Optional[List[str]] = None) -> int:
    """Run the phase sequence, chaining each phase's checkpoint into the next."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", default=[], help="config overlay, repeatable")
    parser.add_argument(
        "--method",
        required=True,
        help="method key; loads configs/method/<key>.yaml as the last overlay. "
        f"'{BOOTSTRAP_METHOD}' trains the shared phase-0 bootstrap",
    )
    parser.add_argument(
        "--class-order",
        required=True,
        choices=CLASS_ORDERS,
        help="class order, which also selects the phase-0 bootstrap",
    )
    parser.add_argument(
        "--phases",
        default=None,
        help=f"comma-separated phases to train (default: {BOOTSTRAP_PHASE} "
        f"for --method {BOOTSTRAP_METHOD}, otherwise the task phases 1 to "
        "continual.num_phases - 1)",
    )
    parser.add_argument(
        "--checkpoint-root",
        help="overrides paths.checkpoint_root, and with it every root derived "
        "from it (the bootstrap root unless ALPHAWISE_BOOTSTRAP is set)",
    )
    parser.add_argument("--seed", type=int, help="random seed of the run (default: no seeding)")
    parser.add_argument(
        "--from-backbone",
        action="store_true",
        help="start phase 1 from the pretrained backbone when no phase-0 "
        "bootstrap exists; without it a missing bootstrap is an error, "
        "because skipping it changes the protocol",
    )
    parser.add_argument(
        "--overwrite-bootstrap",
        action="store_true",
        help="with --method bootstrap, replace a phase-0 bootstrap that "
        "already exists; without it an existing one is an error",
    )
    add_overwrite_option(parser, "checkpoints of task phases")
    parser.add_argument(
        "--start-checkpoint",
        metavar="PATH",
        help="the checkpoint the first phase of --phases starts from, in "
        "place of the phase-0 bootstrap (phase 1) or of the previous "
        "phase of this run (a later phase)",
    )
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)

    overrides = overrides_from_cli(args.set)
    if args.checkpoint_root:
        overrides["paths.checkpoint_root"] = args.checkpoint_root
    cfg = load(*args.config, f"method/{args.method}.yaml", cli_overrides=overrides, appended=1)
    phases = parse_phases(args.method, args.phases, cfg["continual.num_phases"])
    if args.seed is not None:
        seed_everything(args.seed)

    config = LoopConfig.from_config(cfg, seed=args.seed)
    root = run_dir(cfg, args.class_order, phases[0])
    plans = [(phase, phase_config(cfg, phase, args.config, overrides)) for phase in phases]
    if phases == [BOOTSTRAP_PHASE]:
        if args.start_checkpoint:
            raise SystemExit(
                f"--start-checkpoint names the start of a task phase, and phase "
                f"{BOOTSTRAP_PHASE} starts from the pretrained backbone; drop the option, or "
                f"train a method with --phases."
            )
        target = Path(config.checkpoint_path(phase_dir(root, BOOTSTRAP_PHASE)))
        existing = (
            None if args.overwrite_bootstrap else existing_bootstrap(cfg, args.class_order, target)
        )
        if existing is not None:
            # Every trajectory of the class order starts from this file, so replacing it
            # splits the runs trained before from those trained after.
            raise SystemExit(
                f"a phase-0 bootstrap already exists at {existing}, and every "
                f"{args.class_order} trajectory starts from it. Pass --overwrite-bootstrap "
                f"to replace it, or set ALPHAWISE_BOOTSTRAP or --checkpoint-root to train "
                f"a new one elsewhere."
            )
        stale = (
            stale_checkpoints(target, BOOTSTRAP_PHASE, config.epochs)
            if args.overwrite_bootstrap
            else []
        )
        if stale:
            raise SystemExit(
                f"{target.parent} holds {', '.join(path.name for path in stale)} beside the "
                f"{target.name} this run writes, and the bootstrap lookup takes a plain "
                f"model_weights.pth or the highest epoch. Move it out of {target.parent}, "
                f"then rerun with --overwrite-bootstrap."
            )
    else:
        check_run_targets(plans, root, args.overwrite)

    # setup() joins the process group under torchrun. It has to run before the loaders are
    # built, because the per-rank batch and the DistributedSampler both read the group.
    device = torch.device(dist.setup(config.ddp_backend, config.ddp_timeout_s))

    first = phases[0]
    previous = (
        phase_target(phase_config(cfg, first - 1, args.config, overrides), root, first - 1)
        if first > 1
        else None
    )
    resume = start_checkpoint(cfg, args.class_order, first, previous, args.start_checkpoint)
    if resume is None and phases[0] != BOOTSTRAP_PHASE:
        searched = bootstrap_dir(cfg, args.class_order)
        message = (
            f"no phase-0 bootstrap declared or found under {searched}, so phase "
            f"{phases[0]} would start from the pretrained backbone, which is not the "
            f"protocol of the paper"
        )
        if not args.from_backbone:
            follows_root = args.checkpoint_root and Path(args.checkpoint_root) in searched.parents
            moved = (
                " The bootstrap root follows --checkpoint-root unless ALPHAWISE_BOOTSTRAP is set."
                if follows_root
                else ""
            )
            raise SystemExit(
                message + f".{moved} Train a bootstrap with --method {BOOTSTRAP_METHOD}, read "
                f"one from another folder with --set paths.bootstrap_root=<folder>, or pass "
                f"--from-backbone to start from the backbone anyway."
            )
        if dist.is_master():
            print(message + " (--from-backbone given, proceeding)", flush=True)
    warning = rank_batch_warning(cfg["train.batch_size"], dist.world_size())
    if warning and dist.is_master():
        print(warning, flush=True)

    for phase, phase_cfg in plans:
        checkpoint_dir = phase_dir(root, phase)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        config = LoopConfig.from_config(phase_cfg, seed=args.seed)
        method_name = phase_cfg["method.name"]
        method = build_method(method_name, **phase_cfg.get(f"method.{method_name}", {}))
        dataset, loader, sampler = phase_loader(
            phase_cfg,
            phase,
            args.class_order,
            args.seed,
            emit_exemplar_flag=method.needs_exemplar_flag,
        )
        if dist.is_master():
            start = resume or "the pretrained backbone"
            replayed = len(dataset.exemplars)
            print(
                f"\nphase {phase}: {len(dataset)} training triplets, "
                f"{len(dataset) - replayed} new and {replayed} replayed exemplars "
                f"{clip_count(dataset)}, starting from {start}",
                flush=True,
            )
            # Every phase of a run reads the same clip list, corpus, and class partition, so
            # what the first phase reports holds for the whole run.
            if phase == phases[0]:
                roots = DataRoots.from_config(phase_cfg, "train")
                for line in (
                    missing_clips_warning(dataset, roots),
                    unplaced_classes_line(dataset, phase_cfg["continual.num_phases"]),
                ):
                    if line:
                        print(line, flush=True)

        result = run_phase(
            build_audioclip(),
            loader,
            str(checkpoint_dir),
            config=config,
            method=method,
            sampler=sampler,
            phase=phase,
            class_order=args.class_order,
            resume_ckpt=str(resume) if resume else None,
            log=print_epoch,
            device=device,
        )
        # Chaining the checkpoint forward is what makes this continual. The next phase
        # never sees this phase's data again except through the exemplar memory.
        resume = result["checkpoint"]

    return 0


if __name__ == "__main__":
    run_command(main)
