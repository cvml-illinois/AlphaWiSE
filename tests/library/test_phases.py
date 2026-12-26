"""Phases follow the configuration, and phases and sets that do not fit the data stop with a
message: the trainer's default phases and the transfer measures follow continual.num_phases,
continual.phase_classes names each phase's classes for training, evaluation, the fitting set
and the held-out loss, a phase beyond the partition or beyond continual.num_phases stops, and
so do a list of phases that is no list of whole numbers or does not rise by one and a
fitting or training set smaller than one batch.

    python tests/library/test_phases.py      (or: python -m pytest tests)
"""

import contextlib
import csv
import dataclasses
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import alphawise.eval.runner as runner  # noqa: E402
import alphawise.eval.transfer as transfer  # noqa: E402
import alphawise.fusion.fit as fit  # noqa: E402
import alphawise.train.__main__ as trainer  # noqa: E402
from alphawise.config import config_dir, load  # noqa: E402
from alphawise.data.audioset import ContinualAudioSet, check_phase, phase_label_ids  # noqa: E402
from alphawise.data.fusion_memory import FusionMemoryAudioSet  # noqa: E402
from alphawise.data.roots import DataRoots  # noqa: E402
from alphawise.eval.runner import CSV_FIELDS, EvalSettings, phase_datasets  # noqa: E402
from alphawise.naming import metric_cols  # noqa: E402
from alphawise.utils import dist  # noqa: E402
from alphawise.utils.checks import FileNotFoundStop, RuntimeStop, ValueStop  # noqa: E402
from support import (  # noqa: E402
    CLIPS,
    ENDPOINT_SCRIPTS,
    LABELS,
    REPO,
    SCRIPTS,
    class_corpus,
    corpus,
    corpus_overrides,
    endpoint_script_main,
    fuse,
    load_module,
    patched,
    raises,
    repository_stand_in,
    train,
)


class _Blend:
    """Two different endpoints, which is all a fit reads of the blend before its data."""

    def __init__(self, *args, **kwargs):
        self.base = torch.nn.Linear(1, 1)
        self.state_dict_reg = self.base.state_dict()
        self.state_dict_un = {name: value + 1 for name, value in self.state_dict_reg.items()}


def test_fitting_set_below_one_batch_stops():
    """Four fitting samples at batch 64 would take no step; the fit stops instead."""
    with tempfile.TemporaryDirectory() as scratch:
        roots = corpus(Path(scratch) / "corpus")
        cfg = load(
            "fusion/normal_ewc.yaml",
            env={},
            cli_overrides={
                **corpus_overrides(roots),
                "data.train_clips": None,
                "continual.classes_per_phase": 2,
                "fusion.data.memory_size": 2,
            },
        )
        assert cfg["fusion.fit.batch_size"] == 64
        with (
            patched(fit, TensorWiseInterpolation=_Blend),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            raises(
                ValueError,
                lambda: fit.fit_phase(cfg, 1, Path(scratch) / "out"),
                "phase 1: the fitting set holds 4 samples",
                "fusion.fit.batch_size (64)",
            )


def test_fit_says_how_many_listed_clips_it_found():
    """The fit's line on the fitting set names the clips it found among the listed ones, as the
    trainer's line on the training set does, so a fit on an incomplete corpus says so."""
    listed = ["Yabcdefghij", "_bc-defgh_j", "abcdefghij_", "notondisk00", "wavlessclip"]
    with tempfile.TemporaryDirectory() as scratch:
        clip_list = Path(scratch) / "clips.txt"
        clip_list.write_text("\n".join(sorted(listed)) + "\n")
        roots = corpus(Path(scratch) / "corpus", wavless=("wavlessclip",))
        cfg = load(
            "fusion/normal_ewc.yaml",
            env={},
            cli_overrides={
                **corpus_overrides(roots),
                "data.train_clips": str(clip_list),
                "continual.classes_per_phase": 2,
                "fusion.data.memory_size": 2,
            },
        )
        printed = io.StringIO()
        with patched(fit, TensorWiseInterpolation=_Blend), contextlib.redirect_stdout(printed):
            raises(
                ValueError,
                lambda: fit.fit_phase(cfg, 1, Path(scratch) / "out"),
                "fewer than fusion.fit.batch_size (64)",
            )
        line = printed.getvalue().splitlines()[0]
        assert re.fullmatch(
            r"phase 1: \d+ exemplars \+ \d+ current = \d+ samples "
            r"from 3 of the 5 listed clips",
            line,
        ), line


def test_scripts_stop_on_a_fitting_set_below_one_batch():
    """The scripts that fit on the fitting set or scan it in whole batches stop on a set
    smaller than one batch, as the fit does: none writes a result of no step or no batch."""

    class Tied(_Blend):
        def alpha_report(self):
            return {"coefficients": 1}

    with tempfile.TemporaryDirectory() as scratch:
        roots = corpus(Path(scratch) / "corpus")
        settings = {
            **corpus_overrides(roots),
            "data.train_clips": None,
            "continual.classes_per_phase": 2,
            "fusion.data.memory_size": 2,
            "train.dataloader.num_workers": 0,
        }
        cfg = load("fusion/normal_ewc.yaml", env={}, cli_overrides=settings)
        out = Path(scratch) / "out"
        four_samples = (
            "phase 1: the fitting set holds 4 samples, fewer than "
            "fusion.fit.batch_size (64), so no coefficient would move"
        )
        granularity = load_module(SCRIPTS / "granularity.py")
        matched = load_module(SCRIPTS / "matched_updates.py")
        with (
            patched(granularity, TiedInterpolation=Tied),
            patched(matched, TensorWiseInterpolation=_Blend),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            raises(ValueError, lambda: granularity.fit_phase(cfg, 1, "tensor", out), four_samples)
            raises(ValueError, lambda: matched.fit_phase(cfg, 1, 840, out), four_samples)
            # The fit whose updates are matched takes whole batches as well.
            small_batch = load(
                "fusion/normal_ewc.yaml",
                env={},
                cli_overrides={**settings, "fusion.fit.batch_size": 4},
            )
            raises(
                ValueError,
                lambda: matched.fit_phase(small_batch, 1, 1, out),
                "phase 1: the fitting set at --reference-memory 1 holds 2 samples, fewer than "
                "fusion.fit.batch_size (4), so there would be no update to match",
            )
            # At a later phase that set is the memory and its share of the current phase,
            # which is less than twice the memory.
            later = load(
                "fusion/normal_ewc.yaml",
                env={},
                cli_overrides={
                    **settings,
                    "continual.classes_per_phase": 1,
                    "fusion.fit.batch_size": 2,
                },
            )
            raises(
                ValueError,
                lambda: matched.fit_phase(later, 2, 1, out),
                "phase 2: the fitting set at --reference-memory 1 holds 1 samples, fewer than "
                "fusion.fit.batch_size (2), so there would be no update to match",
            )
        assert not out.exists()

        barrier = load_module(SCRIPTS / "barrier.py")
        with contextlib.redirect_stdout(io.StringIO()):
            raises(
                ValueError,
                lambda: barrier.cache_batches(cfg, 1, 128),
                "phase 1: the fitting set holds 4 samples, fewer than --batch-size (128), so "
                "it would give no batch",
            )
            # A set of one batch passes the stop and is handed to the loader.
            with patched(barrier, DataLoader=lambda dataset, **settings: []):
                assert barrier.cache_batches(cfg, 1, 4) == []
        heldout = load_module(SCRIPTS / "heldout_loss.py")
        raises(
            ValueError,
            lambda: heldout.cache([None] * 3, 4, 0, "phase 1: the held-out set"),
            "phase 1: the held-out set holds 3 samples, fewer than --batch-size (4), so it "
            "would give no batch; lower --batch-size",
        )
        # The check alone: a held-out set with a clip passes, an empty one stops and counts the
        # clips of its arguments.
        pool = [(name, "wav", ["/t/0"]) for name in "abcd"]
        fitting = {"a", "b", "c"}
        assert heldout.check_held_out_set([pool[3]], pool, fitting, 2, [4, 8]) is None
        raises(
            ValueStop,
            lambda: heldout.check_held_out_set([], pool, fitting, 2, [4, 8]),
            "phase 2: the held-out set is empty",
            f"budgets 4, 8 use {len(fitting)} of the {len(pool)} clips of phases 0 to 2",
            f"one of the other {len(pool) - len(fitting)} with the primary label",
            "in --budgets,",
            "--set fusion.data.memory_size=<n>",
        )
        # An empty held-out set says why, with the counts of its place, and sends to the budgets
        # and the memory: --batch-size would not help it.
        everything = len(CLIPS)  # the two phases of the corpus use every clip of it
        sets = [
            arg
            for key, value in settings.items()
            for arg in ("--set", f"{key}={'null' if value is None else value}")
        ]
        message = raises(
            ValueStop,
            lambda: heldout.main(
                [
                    "--config",
                    "fusion/normal_ewc.yaml",
                    "--config",
                    "checkpoints/registry_840.yaml",
                    "--method",
                    "alphawise_n_ewc",
                    "--phases",
                    "1",
                    "--batch-size",
                    "4",
                    "--out",
                    str(Path(scratch) / "heldout.json"),
                    *sets,
                ]
            ),
            "phase 1: the held-out set is empty",
            f"use {everything} of the {everything} clips of phases 0 to 1",
            "one of the other 0 with the primary label of a fitting clip",
            "in --budgets,",
            "--set fusion.data.memory_size=<n>",
            "a corpus with more clips per class",
        )
        assert "--batch-size" not in message and not (Path(scratch) / "heldout.json").exists()


def test_training_set_below_one_batch_stops():
    """Six training samples at the batch of 192 would take no step; the phase stops before the
    loop starts, for one rank and for the share of each of four."""
    with tempfile.TemporaryDirectory() as scratch:
        roots = corpus(Path(scratch) / "corpus")
        settings = {
            **corpus_overrides(roots),
            "data.train_clips": None,
            "continual.classes_per_phase": 2,
        }

        def loader(batch_size=None):
            sized = {} if batch_size is None else {"train.batch_size": batch_size}
            return trainer.phase_loader(
                load(env={}, cli_overrides={**settings, **sized}), 1, "forward", None
            )

        raises(
            ValueError,
            loader,
            "phase 1: the training set holds 6 samples, fewer than train.batch_size over 1 "
            "rank(s) (192), so the phase would take no step",
            "lower train.batch_size or train on more data",
        )
        dataset, one_batch, _ = loader(6)
        assert len(dataset) == 6 and len(one_batch) == 1
        raises(ValueError, lambda: loader(7), "fewer than train.batch_size over 1 rank(s) (7)")
        with patched(dist, world_size=lambda: 4):
            assert loader(8)[1].batch_size == 2, "six samples deal each of four ranks two"
            raises(
                ValueError,
                lambda: loader(12),
                "phase 1: one rank's share of the 6 training samples holds 2 samples, fewer "
                "than train.batch_size over 4 rank(s) (3)",
            )


def write_curves(path: Path, num_phases: int) -> Path:
    """A curves file of the bootstrap and one method over a protocol of ``num_phases`` phases."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for method, train_phases in (("bootstrap", (0,)), ("ewc", range(1, num_phases))):
            for k in train_phases:
                for j in range(num_phases):
                    writer.writerow(
                        {
                            "method": method,
                            "class_order": "forward",
                            "pool": "per_phase",
                            "train_phase": k,
                            "eval_phase": j,
                            **{col: f"{0.1 * (k + 1) + 0.01 * j:.6f}" for col in metric_cols()},
                        }
                    )
    return path


def test_transfer_measures_follow_num_phases():
    """A protocol of four phases: the matrix stage measures task phases 1 to 3 and refuses the
    file under the eight phases of the paper. Three phases, two of them task phases, are the
    fewest it measures."""
    with tempfile.TemporaryDirectory() as scratch:
        curves = write_curves(Path(scratch) / "curves.csv", 4)
        out = transfer.summarize_curves(curves, Path(scratch) / "m.csv", num_phases=4)
        rows = list(csv.DictReader(out.open()))
        assert {row["method"] for row in rows} == {"EWC"} and len(rows) == len(metric_cols())
        raises(
            ValueError,
            lambda: transfer.summarize_curves(curves, Path(scratch) / "m8.csv"),
            "missing",
        )
        three = write_curves(Path(scratch) / "three.csv", 3)
        out = transfer.summarize_curves(three, Path(scratch) / "m3.csv", num_phases=3)
        rows = list(csv.DictReader(out.open()))
        assert {row["method"] for row in rows} == {"EWC"} and len(rows) == len(metric_cols())
        # One task phase has no other to be compared with.
        raises(
            ValueError,
            lambda: transfer.summarize_curves(curves, Path(scratch) / "m2.csv", num_phases=2),
            "continual.num_phases is 2;",
            "at least two task phases after phase 0",
            "continual.num_phases of 3 or more",
        )


def test_phase_selection():
    for method, phases in (("bootstrap", "1"), ("bootstrap", "0,1"), ("normal", "0,1")):
        try:
            trainer.parse_phases(method, phases)
        except SystemExit:
            continue
        raise AssertionError(f"--method {method} --phases {phases} must be rejected")
    assert trainer.parse_phases("bootstrap", None) == [0]
    assert trainer.parse_phases("ewc", None) == [1, 2, 3, 4, 5, 6, 7]


def test_phases_that_do_not_rise_by_one_stop():
    """Each phase is chained to the one trained before it, so a list that skips a phase, goes
    back or names one twice stops before anything is trained."""
    reason = "each phase starts from the checkpoint of the phase trained before it"
    for listed, complete in (("2,4", "2,3,4"), ("3,1", "1,2,3"), ("2,2", "2"), ("3,2", "2,3")):
        raises(
            ValueError,
            lambda: trainer.parse_phases("normal", listed),
            f"--phases asks for {listed}; {reason}",
            f"for example --phases {complete}",
        )
    assert trainer.parse_phases("normal", "4,5,6,7") == [4, 5, 6, 7]
    with repository_stand_in():
        train("--method", "bootstrap", "--class-order", "forward")
        raises(
            ValueError,
            lambda: train("--method", "normal", "--class-order", "forward", "--phases", "1,3"),
            "--phases asks for 1,3",
        )
        assert not Path("checkpoints/normal_forward").exists(), "nothing was trained"


def test_phases_that_are_no_whole_numbers_stop():
    """Each command and script that reads --phases stops on a piece that is no whole number
    before it reads anything else, and the message names the option, the text and an example."""
    named = (
        "--phases got '1,x', but it takes whole numbers separated by commas",
        "for example --phases 1,2,3.",
    )
    raises(ValueStop, lambda: trainer.parse_phases("normal", "1,x"), *named)
    with repository_stand_in():
        raises(
            ValueStop,
            lambda: fuse(
                "--config", "fusion/normal_ewc.yaml", "--out-dir", "fused", "--phases", "1,x"
            ),
            *named,
        )
        stand_ins = {"phase_datasets": lambda *a, **k: {}, "evaluate_entry": lambda *a, **k: []}
        with patched(runner, **stand_ins), contextlib.redirect_stdout(io.StringIO()):
            raises(
                ValueStop,
                lambda: runner.main(
                    [
                        "--config",
                        "checkpoints/registry_840.yaml",
                        "--method",
                        "alphawise_n_ewc",
                        "--class-order",
                        "forward",
                        "--out",
                        "x.csv",
                        "--phases",
                        "1,x",
                    ]
                ),
                *named,
            )
        for name in set(ENDPOINT_SCRIPTS) - {"compute_cost"}:  # it reads one --phase
            raises(
                ValueStop,
                lambda: endpoint_script_main(name, "fusion/normal_ewc.yaml", ("1", "x")),
                *named,
            )
        fused = ("--config", "fusion/normal_ewc.yaml")
        commands = {
            "soup": [*fused, "--out-dir", "soups"],
            "heldout_loss": [*fused, "--method", "normal", "--out", "heldout.json"],
            "alpha_decomposition": ["--method", "alphawise_n_ewc"],
            "coefficient_agreement": ["--ref", "reference", "run"],
            "retrieval_example": [
                "--config",
                "checkpoints/registry_840.yaml",
                "--method",
                "alphawise_n_ewc",
                "--search",
                "--out",
                "example.json",
            ],
        }
        for name, argv in commands.items():
            script = load_module(SCRIPTS / f"{name}.py")
            stand_ins = {"phase_datasets": lambda *a, **k: {}, "locate": lambda *a, **k: {}}
            stand_ins = {attr: value for attr, value in stand_ins.items() if hasattr(script, attr)}
            with patched(script, **stand_ins), contextlib.redirect_stdout(io.StringIO()):
                raises(ValueStop, lambda: script.main([*argv, "--phases", "1,x"]), *named)


def test_trainer_default_phases_follow_num_phases():
    assert trainer.parse_phases("ewc", None, 4) == [1, 2, 3]
    assert trainer.parse_phases("bootstrap", None, 4) == [0]
    with repository_stand_in():
        four = ("--class-order", "forward", "--set", "continual.num_phases=4")
        assert train("--method", "bootstrap", *four)[1] is None
        records, stop = train("--method", "normal", *four)
        assert stop is None and [r["phase"] for r in records] == [1, 2, 3], stop
        # A requested phase beyond them stops as it does in the fit and in the evaluation.
        raises(
            ValueStop,
            lambda: train("--method", "normal", *four, "--phases", "2,3,4"),
            "--phases asks for phase 4",
            "continual.num_phases is 4",
            "so the phases are 0 to 3",
            "Narrow --phases",
        )
        records, stop = train("--method", "normal", *four, "--phases", "2,3", "--overwrite")
        assert stop is None and [r["phase"] for r in records] == [2, 3], stop


def test_phase_beyond_the_partition_stops():
    """Four classes in phases of two give phases 0 and 1; phase 2 stops in every reader."""
    with tempfile.TemporaryDirectory() as scratch:
        roots = corpus(Path(scratch) / "corpus")
        for build in (
            lambda: ContinualAudioSet(roots, 2, classes_per_phase=2),
            lambda: ContinualAudioSet(
                roots, 2, split="eval", pool="cumulative", classes_per_phase=2
            ),
            lambda: FusionMemoryAudioSet(roots, 2, classes_per_phase=2, memory_size=2),
        ):
            raises(
                ValueError,
                build,
                "phase 2 is outside the class partition",
                "2 phases of 2 classes",
                "continual.num_phases",
            )
        cfg = load(
            env={},
            cli_overrides={
                **corpus_overrides(roots, "eval"),
                "continual.classes_per_phase": 2,
                "eval.min_eval_samples": 0,
            },
        )
        raises(
            ValueError,
            lambda: phase_datasets(EvalSettings.from_config(cfg), "forward"),
            "phase 2 is outside the class partition",
        )
    # The message gives the range of sizes when the phases are unequal, and 0 phases of 0 classes
    # when the ontology is too small for one phase.
    for phases, partition in (
        ([["a"], ["b", "c"], ["d", "e", "f"]], "3 phases of 1 to 3 classes"),
        ([], "0 phases of 0 classes"),
    ):
        raises(ValueError, lambda: check_phase(phases, 3), partition)


def test_settings_that_no_command_can_use_stop():
    """A setting that the trainer, the fit, or the evaluation refuses is the user's to correct, so
    the code raises a stop, whose message ends the command without a traceback."""

    def fit_under(**settings):
        overrides = {f"fusion.{key.replace('__', '.')}": value for key, value in settings.items()}
        return fit.fit_phase(
            load("fusion/normal_ewc.yaml", env={}, cli_overrides=overrides), 1, Path("nowhere")
        )

    for call, needle in (
        (lambda: fit.modality_mask("i2x"), "directions must be one of"),
        (lambda: fit.rescale_loss(None, "joint", "mean"), "unknown loss_normalization 'mean'"),
        (lambda: fit.CoefficientFitter(None, audio_ttf_term="other"), "audio_ttf_term has exactly"),
        (lambda: fit_under(alpha=0.5), "set fusion.fit.epochs to 0 or drop fusion.alpha"),
        (lambda: fit_under(fit__epochs=0), "a zero-epoch fit is the fixed-coefficient baseline"),
        (
            lambda: EvalSettings.from_config(load(env={}, cli_overrides={"eval.pool": "all"})),
            "eval.pool must be one of",
        ),
        (lambda: phase_label_ids(LABELS, class_order="backward"), "class_order must be one of"),
        (lambda: check_phase([["a"]], 1), "phase 1 is outside the class partition"),
        (lambda: dist.split_batch(5, 2), "the global batch size 5 does not split evenly"),
    ):
        raises(ValueStop, call, needle)
    with patched(dist, is_distributed=lambda: True):
        raises(RuntimeStop, fit_under, "coefficient fitting is single process")
    # The bootstrap is phase 0, so a protocol of one phase leaves a method nothing to train.
    raises(
        SystemExit,
        lambda: trainer.parse_phases("ewc", None, 1),
        "continual.num_phases is 1, so --method ewc has no phase to train",
    )


def write_phases(path: Path, lines) -> Path:
    path.write_text("".join(f"{line}\n" for line in lines))
    return path


def labels_of_triples(triples):
    return {label for _, _, labels in triples for label in labels}


def labels_of(dataset):
    return labels_of_triples(dataset.samples)


def test_phase_classes():
    """Three phases named by a file, read in both class orders, through the trainer's and the
    evaluation's own readers; the same partition as the default when the file reproduces it."""
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        roots = corpus(scratch / "corpus")
        three = write_phases(scratch / "three.txt", ["/t/2", "/t/0 /t/3", "/t/1"])
        names = [["class 2"], ["class 0", "class 3"], ["class 1"]]
        assert phase_label_ids(LABELS, phase_classes=three) == [
            ["/t/2"],
            ["/t/0", "/t/3"],
            ["/t/1"],
        ]
        assert phase_label_ids(LABELS, class_order="reverse", phase_classes=three) == [
            ["/t/1"],
            ["/t/0", "/t/3"],
            ["/t/2"],
        ]
        raises(
            ValueError,
            lambda: phase_label_ids(LABELS, class_order="backward"),
            "class_order must be one of ('forward', 'reverse'), got 'backward'",
        )
        # Ids that the ontology lacks are counted, and the first three are named.
        other = write_phases(scratch / "other.txt", ["/t/9 /t/8 /t/7 /t/6"])
        raises(
            ValueError,
            lambda: phase_label_ids(LABELS, phase_classes=other),
            f"{other} names 4 ids that are not in the ontology, for example "
            "['/t/6', '/t/7', '/t/8']",
        )
        overrides = {
            **corpus_overrides(roots),
            **corpus_overrides(roots, "eval"),
            "data.train_clips": None,
            "continual.num_phases": 3,
            "train.batch_size": 1,
            "continual.phase_classes": str(three),
            "eval.min_eval_samples": 0,
        }
        cfg = load("method/normal.yaml", env={}, cli_overrides=overrides)
        assert DataRoots.from_config(cfg, "eval").phase_classes == three
        # A relative path is read under the configs directory, as data.train_clips is.
        relative = os.path.relpath(three, config_dir())
        resolved = DataRoots.from_config(
            load(
                "method/normal.yaml",
                env={},
                cli_overrides={**overrides, "continual.phase_classes": relative},
            ),
            "train",
        ).phase_classes
        assert resolved == config_dir() / relative and resolved.resolve() == three.resolve()
        for order, expected in (("forward", names), ("reverse", names[::-1])):
            for phase in range(3):
                dataset, _, _ = trainer.phase_loader(cfg, phase, order, None)
                new = dataset.samples[: len(dataset) - len(dataset.exemplars)]
                assert labels_of_triples(new) == set(expected[phase]), (order, phase)
            with contextlib.redirect_stdout(io.StringIO()):
                pools = phase_datasets(EvalSettings.from_config(cfg), order)
            assert [sorted(labels_of(pools[p])) for p in range(3)] == expected, order
            # The fitting set of a phase draws its classes and replays those of the phases
            # before it; the balanced memory takes clips in pairs, so of the classes with two.
            for phase in (1, 2):
                fitting = FusionMemoryAudioSet(
                    DataRoots.from_config(cfg, "train"),
                    phase,
                    class_order=order,
                    memory_size=12,
                    classes_per_phase=cfg["continual.classes_per_phase"],
                )
                assert labels_of_triples(fitting.current_phase) == set(expected[phase]), (
                    order,
                    phase,
                )
                earlier = {name for names in expected[:phase] for name in names}
                assert labels_of_triples(fitting.exemplars) == earlier & {"class 0", "class 1"}, (
                    order,
                    phase,
                )

        # A file that reproduces the equal-size slicing gives the same indexes as no file.
        default = write_phases(scratch / "default.txt", ["/t/0 /t/1", "/t/2 /t/3"])
        for order in ("forward", "reverse"):
            for phase in (0, 1):
                plain = ContinualAudioSet(roots, phase, class_order=order, classes_per_phase=2)
                named = ContinualAudioSet(
                    dataclasses.replace(roots, phase_classes=default),
                    phase,
                    class_order=order,
                    classes_per_phase=2,
                )
                assert plain.samples == named.samples, (order, phase)

        stops = (
            (["/t/0 /t/9", "/t/1", "/t/2"], "names 1 ids that are not in the ontology"),
            (["/t/0 /t/1", "/t/1", "/t/2"], "/t/1 is listed in phase 0 and again in phase 1"),
            (["/t/0", "", "/t/2"], "line 2: no class"),
            (["/t/0", "/t/1"], "lists 2 phases, one per line, and continual.num_phases is 3"),
        )
        message = raises(
            FileNotFoundStop,
            lambda: DataRoots.from_config(
                load(
                    "method/normal.yaml",
                    env={},
                    cli_overrides={**overrides, "continual.phase_classes": "nosuch.txt"},
                ),
                "train",
            ),
            "the file of the phases that continual.phase_classes names is not there",
            str(config_dir() / "nosuch.txt"),
            "Set continual.phase_classes to the path of a file that exists",
        )
        assert message.endswith("A relative path is read under the configs folder."), message
        not_text = scratch / "notes.bin"
        not_text.write_bytes(b"\x80\x81")
        raises(
            ValueStop,
            lambda: phase_label_ids(LABELS, phase_classes=not_text),
            "the file of the phases that continual.phase_classes names is not a text file: "
            f"{not_text}. Set continual.phase_classes to the path of a text file.",
        )
        for lines, needle in stops:
            bad = write_phases(scratch / "bad.txt", lines)
            bad_cfg = {**overrides, "continual.phase_classes": str(bad)}
            raises(
                ValueError,
                lambda: trainer.phase_loader(
                    load("method/normal.yaml", env={}, cli_overrides=bad_cfg), 0, "forward", None
                ),
                needle,
                str(bad),
            )
            # The evaluation meets the same faults, and a Stop ends a command in one message.
            raises(
                ValueStop,
                lambda: phase_datasets(
                    EvalSettings.from_config(load(env={}, cli_overrides=bad_cfg)), "forward"
                ),
                needle,
                str(bad),
            )


def test_heldout_loss_follows_phase_classes():
    """The held-out loss assembles the fitting set of the fit under a phase file too, which its
    own comparison with the fit's dataset requires."""
    heldout = load_module(REPO / "experiments/analysis/heldout_loss.py")
    with repository_stand_in() as scratch:
        roots = corpus(scratch / "corpus")
        three = write_phases(scratch / "three.txt", ["/t/2", "/t/0 /t/3", "/t/1"])
        settings = {
            **corpus_overrides(roots),
            "data.train_clips": "null",
            "continual.num_phases": 3,
            "continual.phase_classes": three,
            "fusion.data.memory_size": 4,
        }
        # The corpus is too small to leave a clip out of the fitting sets, so that the held-out
        # set is empty, and neither its batches nor its stop are the subject here.
        with (
            patched(
                heldout,
                cache=lambda triples, batch_size, workers, what: [],
                check_held_out_set=lambda *args: None,
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            heldout.main(
                [
                    "--config",
                    "fusion/normal_ewc.yaml",
                    "--method",
                    "normal",
                    "--phases",
                    "1,2",
                    "--budgets",
                    "2",
                    "--out",
                    "heldout.json",
                    *(
                        arg
                        for key, value in settings.items()
                        for arg in ("--set", f"{key}={value}")
                    ),
                ]
            )
        rows = json.loads(Path("heldout.json").read_text())["phases"]
        assert [row["phase"] for row in rows] == [1, 2]
        for row in rows:
            fitting = FusionMemoryAudioSet(
                dataclasses.replace(roots, phase_classes=three), row["phase"], memory_size=4
            )
            assert row["n_fit"] == len(fitting) > 0, row


def test_heldout_loss_follows_balance_current():
    """The held-out loss rebuilds the fitting set of the fit under both values of
    fusion.data.balance_current. The script itself compares its set with that of the fit and
    raises an error if they differ."""
    heldout = load_module(SCRIPTS / "heldout_loss.py")
    with repository_stand_in() as scratch:
        roots = class_corpus(scratch / "corpus")
        for balance in ("true", "false"):
            settings = {
                **corpus_overrides(roots),
                "data.train_clips": "null",
                "continual.num_phases": 3,
                "continual.classes_per_phase": 2,
                "fusion.data.memory_size": 8,
                "fusion.data.balance_current": balance,
            }
            sets = [arg for key, value in settings.items() for arg in ("--set", f"{key}={value}")]
            asked = ["--config", "fusion/normal_ewc.yaml", "--method", "normal", "--phases", "2"]
            out = f"{balance}.json"
            with (
                patched(heldout, cache=lambda triples, batch_size, workers, what: []),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                heldout.main([*asked, "--budgets", "2", "--out", out, *sets])
            (row,) = json.loads(Path(out).read_text())["phases"]
            fitted = FusionMemoryAudioSet(
                roots, 2, memory_size=8, balancing=balance == "true", classes_per_phase=2
            )
            assert row["n_fit"] == len(fitted) > 0 and row["n_heldout"] > 0, (balance, row)


def test_phases_beyond_num_phases_stop():
    """Under a file of three phases, a phase list that asks for phase 3 stops before anything
    is read, and the message names the list that asked and continual.num_phases."""
    with repository_stand_in() as scratch:
        three = write_phases(scratch / "three.txt", ["/t/2", "/t/0 /t/3", "/t/1"])
        protocol = ("--set", "continual.num_phases=3", "--set", f"continual.phase_classes={three}")
        fused = ("--config", "fusion/normal_ewc.yaml", "--out-dir", "fused", *protocol)
        raises(
            ValueError,
            lambda: fuse(*fused),
            "fusion.phases asks for phase 3, 4, 5, 6, 7",
            "continual.num_phases is 3",
        )
        raises(
            ValueError,
            lambda: fuse(*fused, "--phases", "2,3"),
            "--phases asks for phase 3",
            "continual.num_phases is 3",
        )
        raises(ValueError, lambda: fuse(*fused, "--phases=-1,1"), "--phases asks for phase -1")
        assert sorted(fuse(*fused, "--phases", "1,2")) == [1, 2]

        evaluated = [
            "--config",
            "checkpoints/registry_840.yaml",
            "--method",
            "mine",
            "--class-order",
            "forward",
            "--out",
            "x.csv",
            *protocol,
            "--set",
            f"checkpoints.registry.forward.mine.path={scratch}/task{{phase}}.pt",
            "--set",
            "checkpoints.registry.forward.mine.phases=[1, 2, 3]",
        ]
        stand_ins = {"phase_datasets": lambda *a, **k: {}, "evaluate_entry": lambda *a, **k: []}
        with patched(runner, **stand_ins), contextlib.redirect_stdout(io.StringIO()):
            raises(
                ValueError,
                lambda: runner.main(evaluated),
                "checkpoints.registry.forward.mine.phases asks for phase 3",
                "continual.num_phases is 3",
            )
            raises(
                ValueError,
                lambda: runner.main([*evaluated, "--phases", "3"]),
                "--phases asks for phase 3",
            )
            assert runner.main([*evaluated, "--phases", "1,2"]) == 0


if __name__ == "__main__":
    test_fitting_set_below_one_batch_stops()
    test_fit_says_how_many_listed_clips_it_found()
    test_scripts_stop_on_a_fitting_set_below_one_batch()
    test_training_set_below_one_batch_stops()
    test_transfer_measures_follow_num_phases()
    test_phase_selection()
    test_phases_that_do_not_rise_by_one_stop()
    test_phases_that_are_no_whole_numbers_stop()
    test_trainer_default_phases_follow_num_phases()
    test_phase_beyond_the_partition_stops()
    test_settings_that_no_command_can_use_stop()
    test_phase_classes()
    test_heldout_loss_follows_phase_classes()
    test_heldout_loss_follows_balance_current()
    test_phases_beyond_num_phases_stop()
    print(
        "phases OK: phase 0 only with the bootstrap, a list of phases with a piece that is no "
        "whole number or that does not rise by one stops, a fitting set and a training set "
        "smaller than one batch stop, the transfer measures and the "
        "trainer's default phases follow continual.num_phases, one task phase stops the "
        "measures and two are enough, a phase beyond the partition or beyond "
        "continual.num_phases stops in the trainer, the fit and the evaluation, so does a "
        "setting that none of them can use, "
        "the held-out loss follows fusion.data.balance_current, "
        "continual.phase_classes names the phases in both class orders for training, "
        "evaluation, the fitting set and the held-out loss, and stops on an unknown id, a "
        "repeated id, an empty line and a count other than continual.num_phases"
    )
