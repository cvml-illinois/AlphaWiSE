"""The class-incremental benchmarks of Table 5 as someone runs them on data and settings of
their own: a stage that would replace a result of an earlier run, a smoke pointed at a folder
that is not its own and a stage pointed at a folder of the smoke, a task list that does not rise
by one, another class split than the one a folder was trained under, a set below one batch, an
EWC trajectory continued without its state or under another strength, a MagMax merge without
the initialization of a tensor, a fit of two endpoints with different text towers, a tensor
name of no encoder, a task number the run does not have, a results file that is not there,
a --set without key=value, a number written without a dot, and the two lines the benchmarks print
(clips of no fold list, two equal endpoints). Each stop names the values and the way on.

    python tests/library/test_class_incremental_guards.py      (or: python -m pytest tests)
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import alphawise.continual_audio.__main__ as audio_main  # noqa: E402
import alphawise.continual_audio.datasets as audio_datasets  # noqa: E402
import alphawise.continual_audio.evaluate as audio_evaluate  # noqa: E402
import alphawise.continual_audio.fuse as audio_fuse  # noqa: E402
import alphawise.continual_audio.train as audio_train  # noqa: E402
import alphawise.continual_clip.stages as stages  # noqa: E402
import alphawise.continual_cls.__main__ as image_main  # noqa: E402
import alphawise.continual_cls.fuse as image_fuse  # noqa: E402
from alphawise.continual_audio.datasets import SessionPlan  # noqa: E402
from alphawise.continual_clip.config import load_flat_config, parse_overrides  # noqa: E402
from alphawise.continual_clip.ewc import EWC  # noqa: E402
from alphawise.continual_clip.model import branch_of, build_clip  # noqa: E402
from alphawise.continual_clip.stages import (  # noqa: E402
    SMOKE_MARK,
    class_order_file,
    record_class_order,
)
from alphawise.continual_clip.synthetic import make_tiny_clip_checkpoint  # noqa: E402
from alphawise.continual_cls.metrics import write_results  # noqa: E402
from alphawise.continual_cls.synthetic import make_corpus  # noqa: E402
from alphawise.fusion.blend import coefficient_report  # noqa: E402
from alphawise.models.factory import TEXT_NAMES  # noqa: E402
from alphawise.utils.checks import FileExistsStop, FileNotFoundStop, ValueStop  # noqa: E402
from support import (  # noqa: E402
    REPO,
    Recorder,
    Resolved,
    patched,
    quiet,
    raises,
    repository_stand_in,
    toy_tokenizer,
    until_resolved,
    urbansound_like,
    weights,
)

#: The smoke profile of the image benchmark as the arguments of a stage of one's own run.
SMOKE_SETS = [
    arg for key, value in image_main.SMOKE_OVERRIDES.items() for arg in ("--set", f"{key}={value}")
]
EIGHT_CLASSES = [
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "siren",
]
ROW = {"method": "ft", "train_task": 1, "eval_task": 1, "n_test": 3, "acc": 0.5}
#: The ways on that a stop for an existing result names, from every stage and from ``run``,
#: which takes no --tasks itself.
WAYS_ON = (
    "Pass --overwrite to replace it, or name only the tasks that have none (train, merge, "
    "fit and evaluate take --tasks), or write this run to another folder "
    "(--set output_root=<folder>)."
)


def image_run(scratch: Path) -> list:
    """A generated corpus and a tiny CLIP under ``scratch``, and the arguments that point a
    stage of the image benchmark at them and at the output root ``scratch/run``."""
    quiet(make_corpus, scratch / "data")
    tiny = make_tiny_clip_checkpoint(scratch / "tiny_clip.pt", resolution=32)
    return [
        *SMOKE_SETS,
        "--set",
        f"data_root={scratch / 'data'}",
        "--set",
        f"output_root={scratch / 'run'}",
        "--set",
        f"backbone_checkpoint={tiny}",
    ]


def audio_run(scratch: Path, classes=EIGHT_CLASSES) -> list:
    """A metadata file of ``classes`` under ``scratch`` and the arguments that point a stage
    of the audio benchmark at it and at the output root ``scratch/run``."""
    root = urbansound_like(scratch / "data", classes)
    return ["--set", f"data_root={root}", "--set", f"output_root={scratch / 'run'}"]


class Driver:
    """The main of one benchmark with its stages replaced by a record of the stages reached,
    so that a test sees which stage a command line starts, and that none starts on a stop."""

    def __init__(self, main_module, base, stages):
        self.main, self.base, self.reached = main_module, base, []
        self.stubs = {name: self._record(name) for name in stages}

    def _record(self, name):
        return lambda *args, **kwargs: self.reached.append(name)

    def __call__(self, *stage, sets=()):
        """The stages that ``stage``, after the settings ``sets``, reaches, each once."""
        self.reached.clear()
        with patched(self.main, **self.stubs):
            quiet(self.main.main, [*self.base, *sets, *stage])
        return sorted(set(self.reached))


def image_driver(scratch: Path) -> Driver:
    return Driver(
        image_main,
        image_run(scratch),
        ("do_train", "do_merge", "do_fit", "do_evaluate", "do_summarize"),
    )


def audio_driver(scratch: Path) -> Driver:
    return Driver(
        audio_main,
        audio_run(scratch),
        ("run_trajectory", "merge_tasks", "fit_task", "do_evaluate", "do_summarize"),
    )


def quiet_errors(call, *args):
    """Run ``call`` with the lines the argument parser writes to the error stream captured."""
    with contextlib.redirect_stderr(io.StringIO()):
        return call(*args)


def replacing_stops(driver: Driver, out: Path, results, every_stage) -> None:
    """Each file of ``results``, {(stage arguments, file under ``out``): (what the message
    calls it, the stage reached)}, stops its stage and ``run`` before any stage starts, is
    left as it was, and yields to ``--overwrite`` and to the tasks that hold no result."""
    for (stage, name), (what, reached) in results.items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("of an earlier run")
        for command in (stage, ("run",)):
            raises(
                FileExistsError,
                lambda: driver(*command),
                f"{what} exists already: {target}. {WAYS_ON}",
            )
            assert driver.reached == [], (command, driver.reached)
        assert target.read_text() == "of an earlier run"
        task = name.split("task_")[1][0]
        assert driver(*stage, "--tasks", "2" if task == "1" else "1") == [reached], (
            "a run is continued by naming the tasks that hold no result"
        )
        assert driver(*stage, "--overwrite") == [reached]
        assert driver("run", "--overwrite") == every_stage
        os.environ["ALPHAWISE_OVERWRITE"] = "1"
        assert driver(*stage) == [reached], "the variable turns the option on"
        del os.environ["ALPHAWISE_OVERWRITE"]
        target.unlink()


def rows_stop(driver: Driver, out: Path, every_stage) -> None:
    """Rows of a requested method and task in results.csv stop the evaluation and ``run``,
    whichever place the method and the task have among those requested; rows of other
    methods and tasks do not, and ``summarize`` always writes anew."""
    for method, task in (("ewc", 2), ("ft", 1)):
        if (out / "results.csv").exists():
            (out / "results.csv").unlink()
        write_results([{**ROW, "method": method, "train_task": task}], out / "results.csv")
        for command in (("evaluate",), ("evaluate", "--methods", "ft,ewc"), ("run",)):
            raises(
                FileExistsError,
                lambda: driver(*command),
                f"the evaluation of {method} after task {task} exists already: "
                f"{out / 'results.csv'}. {WAYS_ON}",
            )
            assert driver.reached == []
    # The ways on that the stop of run names are commands the driver takes; run itself takes
    # no list of tasks.
    raises(SystemExit, lambda: quiet_errors(driver, "run", "--tasks", "2"))
    assert driver("evaluate", "--tasks", "2") == ["do_evaluate"]
    assert driver("evaluate", "--methods", "ewc") == ["do_evaluate"]
    assert driver("evaluate", "--methods", "ft", "--tasks", "2") == ["do_evaluate"]
    assert driver("evaluate", "--overwrite") == ["do_evaluate"]
    assert driver("run", "--overwrite") == every_stage
    assert driver("summarize") == ["do_summarize"], "a renderer takes no option and never stops"
    (out / "results.csv").unlink()


def test_image_stages_stop_before_they_replace_a_result():
    every_stage = ["do_evaluate", "do_fit", "do_merge", "do_summarize", "do_train"]
    with repository_stand_in() as scratch:
        driver, out = image_driver(scratch), scratch / "run"
        assert driver("run") == every_stage, "an output root without a result is no obstacle"
        replacing_stops(
            driver,
            out,
            {
                (("train", "--method", "ft"), "ft/task_2/model_weights.pth"): (
                    "the task-2 checkpoint of ft",
                    "do_train",
                ),
                (("train", "--method", "ewc"), "ewc/task_1/ewc_state.pth"): (
                    "the task-1 EWC state of ewc",
                    "do_train",
                ),
                (("merge",), "wiseft/task_1/learned_alphas.pth"): (
                    "the task-1 coefficient file of wiseft",
                    "do_merge",
                ),
                (("merge", "--methods", "magmax"), "magmax/task_2/model_weights.pth"): (
                    "the task-2 checkpoint of magmax",
                    "do_merge",
                ),
                (("fit",), "alphawise/task_2/learned_alphas.pth"): (
                    "the task-2 coefficient file of alphawise",
                    "do_fit",
                ),
                (("fit",), "alphawise/task_1/model_weights.pth"): (
                    "the task-1 checkpoint of alphawise",
                    "do_fit",
                ),
            },
            every_stage,
        )
        rows_stop(driver, out, every_stage)
        # By the result files and never by the folder: the folder of a task, and the record
        # of a fit in it, are no result.
        for method in ("ft", "ewc", "wiseft", "magmax", "alphawise"):
            for task in (1, 2):
                (out / method / f"task_{task}").mkdir(parents=True, exist_ok=True)
        (out / "alphawise/task_1/fitting_set.json").write_text("{}")
        assert driver("fit") == ["do_fit"] and driver("run") == every_stage


def test_audio_stages_stop_before_they_replace_a_result():
    every_stage = ["do_evaluate", "do_summarize", "fit_task", "merge_tasks", "run_trajectory"]
    with repository_stand_in() as scratch:
        driver, out = audio_driver(scratch), scratch / "run"
        assert driver("run") == every_stage
        replacing_stops(
            driver,
            out,
            {
                (("train", "--method", "ft"), "ft/task_2/model_weights.pth"): (
                    "the task-2 checkpoint of ft",
                    "run_trajectory",
                ),
                (("train", "--method", "ewc"), "ewc/task_1/ewc_state.pth"): (
                    "the task-1 EWC state of ewc",
                    "run_trajectory",
                ),
                (("merge",), "wiseft/task_1/model_weights.pth"): (
                    "the task-1 checkpoint of wiseft",
                    "merge_tasks",
                ),
                (("merge", "--methods", "magmax"), "magmax/task_2/model_weights.pth"): (
                    "the task-2 checkpoint of magmax",
                    "merge_tasks",
                ),
                (("fit",), "alphawise/task_2/learned_alphas.pth"): (
                    "the task-2 coefficient file of alphawise",
                    "fit_task",
                ),
            },
            every_stage,
        )
        rows_stop(driver, out, every_stage)
        # The audio benchmark's fixed blend writes no coefficient file, so a file of that
        # name beside its checkpoint is not one of its results.
        (out / "wiseft/task_1/learned_alphas.pth").write_text("not written by this merge")
        assert driver("merge") == ["merge_tasks"]


def writing_stages_refuse(driver: Driver, folder: Path) -> None:
    """No stage of a run of one's own writes into ``folder``, a folder of the smoke, with or
    without the option; ``summarize`` reads there and writes its table."""
    write_results([ROW], folder / "results.csv")
    for stage in (("train", "--method", "ft"), ("merge",), ("fit",), ("evaluate",), ("run",)):
        for option in ((), ("--overwrite",)):
            raises(
                FileExistsStop,
                lambda: driver(*stage, *option, sets=("--set", f"output_root={folder}")),
                f"{folder} is a folder of the smoke (it holds {SMOKE_MARK})",
                "with or without --overwrite",
                "--set output_root=<folder>",
            )
            assert driver.reached == []
    assert driver("summarize", sets=("--set", f"output_root={folder}")) == ["do_summarize"]


def test_image_smoke_keeps_to_folders_of_its_own():
    with repository_stand_in() as scratch:
        pipeline = []

        def run_smoke(data_root, output_root, *sets):
            """The smoke up to its pipeline, which is recorded instead of run."""
            with patched(
                image_main,
                run_pipeline=lambda cfg, overwrite=False: pipeline.append(
                    (cfg["output_root"], overwrite)
                ),
            ):
                quiet(
                    image_main.main,
                    [
                        "--set",
                        f"data_root={data_root}",
                        "--set",
                        f"output_root={output_root}",
                        *sets,
                        "smoke",
                    ],
                )

        # A corpus of one's own under data_root: its class list and its images stay.
        corpus = scratch / "mine/imagenet-r"
        (corpus / "imagenet-r/n01443537").mkdir(parents=True)
        (corpus / "imagenet-r/n01443537/art_0.jpg").write_bytes(b"an image of one's own")
        class_list = (
            "".join(f"n0000000{i}\tclass {i}\n" for i in range(6)) + "n01443537\tgoldfish\n"
        )
        (corpus / "wnid_to_name.txt").write_text(class_list)
        raises(
            FileExistsStop,
            lambda: run_smoke(scratch / "mine", scratch / "out"),
            f"{corpus} is not empty and holds no {SMOKE_MARK}",
            "--set data_root=<folder>",
            f"move {corpus} away",
        )
        assert (corpus / "wnid_to_name.txt").read_text() == class_list
        assert sorted(p.name for p in (corpus / "imagenet-r").iterdir()) == ["n01443537"]
        assert [p.name for p in (corpus / "imagenet-r/n01443537").iterdir()] == ["art_0.jpg"]
        assert pipeline == []

        # Results of one's own under output_root: nothing is generated and nothing replaced.
        mine = scratch / "results_of_mine"
        (mine / "ft/task_1").mkdir(parents=True)
        (mine / "ft/task_1/model_weights.pth").write_text("of a run of one's own")
        raises(
            FileExistsError,
            lambda: run_smoke(scratch / "data", mine),
            f"{mine} is not empty and holds no {SMOKE_MARK}",
            "--set output_root=<folder>",
        )
        assert sorted(p.name for p in mine.iterdir()) == ["ft"] and not (scratch / "data").exists()
        assert pipeline == []

        # A new folder, an empty one and one an earlier smoke left are the smoke's own.
        (scratch / "out").mkdir(exist_ok=True)
        for expected_runs in (1, 2):
            run_smoke(scratch / "data", scratch / "out")
            assert pipeline == [(str(scratch / "out"), True)] * expected_runs, (
                "in its own folder the smoke replaces what a smoke left"
            )
        assert (scratch / "out" / SMOKE_MARK).is_file()
        assert (scratch / "data/imagenet-r" / SMOKE_MARK).is_file()
        recorded = json.loads(class_order_file(scratch / "out").read_text())
        run_smoke(scratch / "data", scratch / "out", "--set", "seed=7")
        again = json.loads(class_order_file(scratch / "out").read_text())
        assert (recorded["seed"], again["seed"]) == (42, 7), (
            "the record of a smoke folder follows the smoke that ran last"
        )

        # The other direction: no stage of a run of one's own writes into the smoke's folder.
        driver = Driver(
            image_main,
            [*SMOKE_SETS, "--set", f"data_root={scratch / 'data'}"],
            ("do_train", "do_merge", "do_fit", "do_evaluate", "do_summarize"),
        )
        writing_stages_refuse(driver, scratch / "out")


def test_audio_smoke_keeps_to_folders_of_its_own():
    with repository_stand_in() as scratch:
        pipeline = []

        def run_smoke(data_root, output_root, *sets):
            with patched(
                audio_main,
                run_pipeline=lambda cfg, overwrite=False: pipeline.append(
                    (cfg["output_root"], overwrite)
                ),
            ):
                quiet(
                    audio_main.main,
                    [
                        "--set",
                        f"data_root={data_root}",
                        "--set",
                        f"output_root={output_root}",
                        *sets,
                        "smoke",
                    ],
                )

        root = urbansound_like(scratch / "mine", EIGHT_CLASSES, wavs=False)
        corpus = root / "urbansound8k/UrbanSound8K"
        metadata = (corpus / "metadata/UrbanSound8K.csv").read_text()
        raises(
            FileExistsError,
            lambda: run_smoke(root, scratch / "out"),
            f"{corpus} is not empty and holds no {SMOKE_MARK}",
            "--set data_root=<folder>",
        )
        assert (corpus / "metadata/UrbanSound8K.csv").read_text() == metadata
        assert len(metadata.splitlines()) == 1 + 8 * 10 * 2 and not (corpus / "audio").exists()
        assert pipeline == []

        for expected_runs in (1, 2):
            run_smoke(scratch / "data", scratch / "out")
            assert pipeline == [(str(scratch / "out"), True)] * expected_runs
        generated = scratch / "data/urbansound8k/UrbanSound8K"
        assert (generated / SMOKE_MARK).is_file() and (scratch / "out" / SMOKE_MARK).is_file()
        assert len(list((generated / "audio").rglob("*.wav"))) == 40
        recorded = json.loads(class_order_file(scratch / "out").read_text())
        run_smoke(scratch / "data", scratch / "out", "--set", "seed=7")
        again = json.loads(class_order_file(scratch / "out").read_text())
        assert (recorded["benchmark"], recorded["seed"], again["seed"]) == ("smoke", 42, 7)

        driver = Driver(
            audio_main,
            ["--set", f"data_root={root}"],
            ("run_trajectory", "merge_tasks", "fit_task", "do_evaluate", "do_summarize"),
        )
        writing_stages_refuse(driver, scratch / "out")


def test_tasks_of_a_trajectory_rise_by_one():
    with repository_stand_in() as scratch:
        (scratch / "image").mkdir()
        (scratch / "audio").mkdir()
        image, audio = image_driver(scratch / "image"), audio_driver(scratch / "audio")
        cases = (
            (
                image,
                "do_train",
                ("--set", "num_tasks=4"),
                "each task starts from the checkpoint of the task trained before it",
            ),
            (
                audio,
                "run_trajectory",
                (),
                "each session starts from the checkpoint of the session trained before it",
            ),
        )
        for driver, reached, sets, reason in cases:
            for asked, complete in (
                ("2,4", "2,3,4"),
                ("3,1", "1,2,3"),
                ("2,2", "2"),
                ("2,1", "1,2"),
            ):
                raises(
                    ValueError,
                    lambda: driver("train", "--method", "ft", "--tasks", asked, sets=sets),
                    f"--tasks asks for {asked}; {reason}, so the list must rise by one from "
                    f"entry to entry, for example --tasks {complete}",
                )
                assert driver.reached == []
            for asked in ("1", "2,3", "1,2,3,4"):
                assert driver("train", "--method", "ft", "--tasks", asked, sets=sets) == [reached]
            # The other stages take any list: each of their tasks reads its own two endpoints.
            assert driver("merge", "--tasks", "3,1", sets=sets)
            assert driver("fit", "--tasks", "2,4", sets=sets)


def test_a_setting_without_key_and_value_stops_both_drivers():
    """``--set foo`` is one stop, worded like the trainer's, whichever benchmark reads it."""
    for main_module in (image_main, audio_main):
        raises(
            ValueStop,
            lambda: main_module.main(["--set", "foo", "summarize"]),
            "expected key=value, got 'foo'",
        )


def test_merge_before_any_training_stops():
    """The merge of the audio benchmark names the checkpoint that no training wrote, and the CLIP
    loader of the image benchmark names a file that the configuration has wrong."""
    with repository_stand_in() as scratch:
        sets = ["--set", f"output_root={scratch}"]
        raises(
            FileNotFoundStop,
            lambda: audio_main.main([*sets, "merge", "--tasks", "1", "--methods", "wiseft"]),
            f"the checkpoint is not there: {scratch / 'ft/task_1/model_weights.pth'}",
        )
        raises(
            FileNotFoundStop,
            lambda: build_clip(scratch / "typo.pt"),
            f"the checkpoint is not there: {scratch / 'typo.pt'}",
        )


def test_summarize_before_any_evaluation_stops():
    """A results file that no evaluation wrote is a stop that names the stage to run."""
    with repository_stand_in() as scratch:
        for name, main_module in (("image", image_main), ("audio", audio_main)):
            raises(
                FileNotFoundStop,
                lambda: quiet(
                    main_module.main, ["--set", f"output_root={scratch / name}", "summarize"]
                ),
                f"the results file is not there: {scratch / name / 'results.csv'}",
                "Run the evaluate stage first",
                "--set output_root=<folder>",
            )


def test_drivers_keep_a_root_with_a_space():
    """Both shell drivers hand a data root and an output root with a space to every stage as one
    argument each, and run the stages with the interpreter that PYTHON names."""
    with tempfile.TemporaryDirectory(prefix="two words ") as scratch:
        data, out, log = (Path(scratch) / name for name in ("data", "out", "calls"))
        interpreter = Path(scratch) / "my python"
        interpreter.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" "" >> "$CALLS"\n')
        interpreter.chmod(0o755)
        for benchmark, package, script in (
            ("cifar100", "alphawise.continual_cls", "run_continual_cls.sh"),
            ("urbansound8k", "alphawise.continual_audio", "run_continual_audio.sh"),
        ):
            log.write_text("")
            subprocess.run(
                ["bash", str(REPO / "scripts" / script), benchmark, str(data), str(out)],
                env={**os.environ, "PYTHON": str(interpreter), "CALLS": str(log)},
                stdout=subprocess.DEVNULL,
                check=True,
            )
            calls = [call.split("\n") for call in log.read_text().strip().split("\n\n")]
            assert len(calls) == 6, calls
            for call in calls:
                assert call[:2] == ["-m", package], call
                assert f"data_root={data}" in call and f"output_root={out}" in call, call


def test_the_words_of_two_comparisons_say_what_they_compare():
    """The audio trainer says that ft and ewc train one objective at session 1, not that their
    weights are equal, and the two comparisons of a folder's record say which entries they read."""
    assert "train the same objective there" in " ".join(audio_train.__doc__.split())
    assert "coincide" not in audio_train.__doc__
    strength = " ".join(EWC.load_state_dict.__doc__.split())
    assert "The strength is the only entry of ``state`` that is compared" in strength, strength
    split = " ".join(stages.check_class_order.__doc__.split())
    for entry in (
        "the benchmark name, the seed, the task count, the class order and the class "
        "names of each task",
        "the benchmark name, the seed and the class names of each session",
    ):
        assert entry in split, split
    assert "corpus" not in split, "another corpus behind the same class names is not compared"


def test_image_stages_keep_to_the_class_split_of_their_folder():
    with repository_stand_in() as scratch:
        driver, record = image_driver(scratch), class_order_file(scratch / "run")
        assert driver("fit") == ["do_fit"] and driver("evaluate") == ["do_evaluate"]
        assert not record.exists(), "a stage that fits or evaluates writes no record"
        assert driver("train", "--method", "ft") == ["do_train"]
        written = record.read_text()
        split = json.loads(written)
        assert (split["benchmark"], split["seed"], split["num_tasks"]) == ("imagenet_r", 42, 2)
        assert sorted(split["class_order"]) == [0, 1, 2, 3] and len(split["tasks"]) == 2

        other_seed, other_count = ("--set", "seed=7"), ("--set", "num_tasks=4")
        for stage in (
            ("train", "--method", "ewc"),
            ("fit", "--overwrite"),
            ("evaluate",),
            ("run", "--overwrite"),
        ):
            message = raises(
                ValueStop,
                lambda: driver(*stage, sets=other_seed),
                f"{record} records the class split",
                "seed is 42 in the record and 7 under this configuration",
                "--set output_root=<folder>",
            )
            assert f"class_order is {json.dumps(split['class_order'])} in the record" in message
            assert driver.reached == [], stage
        raises(
            ValueError,
            lambda: driver("evaluate", sets=other_count),
            "num_tasks is 2 in the record and 4 under this configuration",
        )
        assert record.read_text() == written, "no stage and no option replaces the record"

        # Two stages may start in one folder at once: the record reaches its name whole,
        # through a file of another name, and that file does not stay.
        arrived = []
        real_replace = os.replace

        def replace(draft, target):
            arrived.append(
                (json.loads(Path(draft).read_text()), Path(target).name, Path(target).exists())
            )
            real_replace(draft, target)

        with patched(stages.os, replace=replace):
            record_class_order(scratch / "new/class_order.json", split)
        assert arrived == [(split, "class_order.json", False)]
        assert [p.name for p in (scratch / "new").iterdir()] == ["class_order.json"]
        assert json.loads((scratch / "new/class_order.json").read_text()) == split
        # The stages of the driver script, each under the configuration of the first one.
        for stage, reached in (
            (("train", "--method", "ewc"), "do_train"),
            (("fit",), "do_fit"),
            (("evaluate",), "do_evaluate"),
        ):
            assert driver(*stage) == [reached]
        assert record.read_text() == written


def test_audio_stages_keep_to_the_class_order_of_their_folder():
    with repository_stand_in() as scratch:
        root = urbansound_like(scratch / "data", EIGHT_CLASSES)
        record = class_order_file(scratch / "run")
        cfg = {
            "benchmark": "urbansound8k",
            "data_root": str(root),
            "output_root": str(scratch / "run"),
            "seed": 42,
            "init_checkpoint": None,
            "ewc_lambda": 1.0,
            "fisher_batches": 1,
            "memory_size": 4,
            "current_draw": 4,
            "alpha_batch_size": 4,
            "num_workers": 0,
        }

        def stopped_at_the_model(*args, **kwargs):
            raise Resolved

        # The trajectory records the class order before it loads a model.
        with patched(audio_train, load_init_model=stopped_at_the_model):
            until_resolved(audio_train.run_trajectory, cfg, "ft", [1], "cpu")
        written = record.read_text()
        assert json.loads(written) == {
            "benchmark": "urbansound8k",
            "seed": 42,
            "sessions": SessionPlan("urbansound8k", root, 42).sessions,
        }
        other = {**cfg, "seed": 7}
        with (
            patched(audio_train, load_init_model=stopped_at_the_model),
            patched(audio_evaluate, load_checkpoint=stopped_at_the_model),
        ):
            for stage in (
                lambda: audio_train.run_trajectory(other, "ewc", [1], "cpu"),
                lambda: audio_evaluate.evaluate_methods(other, ["ft"], [1], "cpu"),
            ):
                raises(
                    ValueError,
                    stage,
                    f"{record} records the class split",
                    "seed is 42 in the record and 7 under this configuration",
                    "sessions is ",
                    "--set output_root=<folder>",
                )
            # Under the configuration of the training every stage goes on to its model, and
            # the evaluation leaves the record as the training wrote it.
            stamp = record.stat().st_mtime_ns
            until_resolved(audio_train.run_trajectory, cfg, "ewc", [1], "cpu")
            until_resolved(audio_evaluate.evaluate_methods, cfg, ["ft"], [1], "cpu")
        assert record.read_text() == written and record.stat().st_mtime_ns == stamp

        # The fit compares where its command starts, before the first session is fitted.
        driver = Driver(
            audio_main,
            ["--set", f"data_root={root}", "--set", f"output_root={scratch / 'run'}"],
            ("run_trajectory", "merge_tasks", "fit_task", "do_evaluate", "do_summarize"),
        )
        raises(
            ValueError,
            lambda: driver("fit", sets=("--set", "seed=7")),
            f"{record} records the class split",
            "seed is 42 in the record and 7",
        )
        assert driver.reached == []
        assert driver("fit") == ["fit_task"] and record.stat().st_mtime_ns == stamp

        plan = SessionPlan("urbansound8k", root, 7)
        raises(ValueError, lambda: plan.record(record), "seed is 42 in the record and 7")
        raises(ValueError, lambda: plan.check_recorded(record), "seed is 42 in the record and 7")
        plan.record(record, replace=True)
        assert json.loads(record.read_text())["seed"] == 7, "the smoke replaces its own record"
        plan.check_recorded(scratch / "nowhere/class_order.json")
        assert not (scratch / "nowhere").exists(), "a comparison writes nothing"


@toy_tokenizer
def test_task_or_fitting_set_below_one_batch_stops():
    with repository_stand_in() as scratch:
        run, out = image_run(scratch), scratch / "run"
        for method in ("ft", "ewc"):
            raises(
                ValueError,
                lambda: quiet(
                    image_main.main,
                    [*run, "--set", "batch_size=64", "train", "--method", method, "--tasks", "1"],
                ),
                "task 1: the training set holds ",
                " samples, fewer than batch_size (64), so the task would take no step",
                "lower batch_size or train on more images",
            )
            assert not (out / method / "task_1").exists(), "no checkpoint of a task without a step"
        raises(
            ValueError,
            lambda: image_fuse.fit_alpha(
                {"alpha_batch_size": 64},
                "ft.pth",
                "ewc.pth",
                range(16),
                [],
                str(out / "alphawise/task_2"),
                "cpu",
                task=2,
            ),
            "task 2: the fitting set holds 16 samples, fewer than alpha_batch_size (64), so no "
            "coefficient would move",
            "lower alpha_batch_size or raise memory_size",
        )
        assert not (out / "alphawise").exists()

        # The audio benchmark's two stops, through the same function.
        class Empty(list):
            dataset = [1, 2, 3]

        raises(
            ValueError,
            lambda: audio_train.train_session(
                {"optimizer": "adam", "batch_size": 4}, None, Empty(), None, torch.device("cpu")
            ),
            "the session holds 3 samples, fewer than batch_size (4), so the session would "
            "take no step; lower batch_size or train on more clips",
        )
        root = urbansound_like(scratch / "audio", EIGHT_CLASSES)
        small = {
            "benchmark": "urbansound8k",
            "data_root": str(root),
            "seed": 42,
            "memory_size": 4,
            "current_draw": 4,
            "alpha_batch_size": 32,
            "num_workers": 0,
            "output_root": str(scratch / "audio_run"),
        }
        raises(
            ValueError,
            lambda: audio_fuse.fit_task(small, 1, "alphawise", "cpu"),
            "task 1: the fitting set holds 4 samples, fewer than alpha_batch_size (32), so no "
            "coefficient would move",
        )


@toy_tokenizer
def test_ewc_trajectory_continued_in_a_new_process():
    with repository_stand_in() as scratch:
        run, out = [*image_run(scratch), "--set", "num_tasks=4"], scratch / "run"
        quiet(image_main.main, [*run, "train", "--method", "ewc", "--tasks", "1"])
        assert torch.load(out / "ewc/task_1/ewc_state.pth", weights_only=True)["scaling"] == 100.0

        def train_task(task, *sets):
            quiet(image_main.main, [*run, *sets, "train", "--method", "ewc", "--tasks", str(task)])

        # A task the run does not have is told from a task whose earlier tasks were not trained.
        for task in (5, 0):
            raises(
                FileNotFoundStop,
                lambda: train_task(task),
                f"task {task} resumes from the checkpoint of task {task - 1}, which was not "
                f"found at {out / f'ewc/task_{task - 1}/model_weights.pth'}",
                "Task numbers run from 1 to 4",
                "in --tasks as well",
                "--set output_root=<folder>",
            )
        for stage in (("evaluate", "--methods", "ft"), ("merge",), ("fit",)):
            raises(
                FileNotFoundStop,
                lambda: quiet(image_main.main, [*run, *stage, "--tasks", "5"]),
                f"ft has no task-5 checkpoint at {out / 'ft/task_5/model_weights.pth'}",
                "Task numbers run from 1 to 4",
                "train for ft and ewc, merge for wiseft and magmax, fit for alphawise",
                "--set output_root=<folder>",
            )
        raises(
            ValueStop,
            lambda: train_task(2, "--set", "ewc_lambda=5.0"),
            "the EWC state was saved with the strength ewc_lambda at 100.0, and this run is "
            "configured with 5.0",
            "continue with it",
            "another output folder",
        )
        assert not (out / "ewc/task_2").exists()
        # Every task after the first needs the state of the task before it, not task 2 alone.
        for task in (2, 3):
            state_file = out / f"ewc/task_{task - 1}/ewc_state.pth"
            state_file.rename(state_file.with_name("ewc_state.moved"))
            raises(
                FileNotFoundError,
                lambda: train_task(task),
                f"the EWC state of task {task - 1} is not there: {state_file}",
                "plain fine-tuning",
                "train the trajectory again from task 1",
            )
            assert not (out / f"ewc/task_{task}").exists()
            state_file.with_name("ewc_state.moved").rename(state_file)
            if task == 2:
                train_task(2)
        assert (
            len(torch.load(out / "ewc/task_2/ewc_state.pth", weights_only=True)["snapshots"]) == 2
        )

    saved = EWC(scaling=100.0)
    saved.snapshots = [{"anchor": {}, "fisher": {}}]
    resumed = EWC(scaling=100)
    resumed.load_state_dict(saved.state_dict())
    assert resumed.snapshots == saved.snapshots and resumed.scaling == 100.0
    # Another strength stops in both directions, a weaker run as a stronger one.
    for stored, configured in ((100.0, 5.0), (5.0, 100.0)):
        other = EWC(scaling=configured)
        raises(
            ValueError,
            lambda: other.load_state_dict({**saved.state_dict(), "scaling": stored}),
            f"the strength ewc_lambda at {stored}",
            f"configured with {configured}",
        )
        assert other.scaling == configured and other.snapshots == [], "a refused state is not taken"


def test_magmax_needs_the_initialization_of_every_tensor():
    un = {"w": torch.tensor([3.0, 0.5]), "steps": torch.tensor(7), "scale": torch.tensor([4.0])}
    reg = {"w": torch.tensor([1.0, 2.0]), "steps": torch.tensor(9), "scale": torch.tensor([2.0])}
    init = {"w": torch.tensor([1.0, 1.0]), "scale": torch.tensor([1.0])}
    merged = audio_fuse.magmax_merge(init, un, reg)
    assert merged["w"].tolist() == [3.0, 2.0] and int(merged["steps"]) == 9
    assert merged["scale"].tolist() == [4.0]
    # Every floating-point tensor needs its initialization, a tensor of one element as well.
    for lacking, names in (
        ({}, "w, scale"),
        ({"module.w": init["w"]}, "w, scale"),
        ({"steps": torch.tensor(0)}, "w, scale"),
        ({"w": init["w"]}, "scale"),
        ({"scale": init["scale"]}, "w"),
    ):
        raises(
            ValueStop,
            lambda: audio_fuse.magmax_merge(lacking, un, reg),
            f"the initialization lacks {names.count(',') + 1} of the 3 tensors of the endpoints "
            f"({names})",
            "Name that checkpoint in init_checkpoint",
        )

    with repository_stand_in() as scratch:
        for method, state in (("ft", un), ("ewc", reg)):
            (scratch / "out" / method / "task_1").mkdir(parents=True)
            torch.save(state, scratch / "out" / method / "task_1/model_weights.pth")
        cfg = {"output_root": str(scratch / "out"), "init_checkpoint": str(scratch / "init.pth")}
        # A wrapper prefix on every key of the initialization is dropped when it is read; a
        # prefix on some keys is part of the names, and those tensors are then missing.
        torch.save(
            {"module.w": init["w"], "module.scale": init["scale"], "module.steps": torch.tensor(0)},
            scratch / "init.pth",
        )
        quiet(audio_fuse.merge_tasks, cfg, [1], ["magmax"])
        assert weights(scratch / "out/magmax/task_1/model_weights.pth")["w"].tolist() == [3.0, 2.0]
        torch.save(
            {"module.w": init["w"], "module.scale": init["scale"], "steps": torch.tensor(0)},
            scratch / "init.pth",
        )
        raises(
            ValueError,
            lambda: audio_fuse.merge_tasks(cfg, [1], ["magmax"]),
            "the initialization lacks 2 of the 3 tensors of the endpoints (w, scale)",
        )


def test_image_fit_needs_one_text_tower():
    with repository_stand_in() as scratch:
        first = make_tiny_clip_checkpoint(scratch / "first.pt", resolution=32, seed=1)
        second = make_tiny_clip_checkpoint(scratch / "second.pt", resolution=32, seed=2)
        state = torch.load(first, weights_only=True)
        moved = {
            name: value + 1.0 if name.startswith("visual.") else value
            for name, value in state.items()
        }
        torch.save(moved, scratch / "image_tower_moved.pt")
        cfg = {"alpha_batch_size": 4, "seed": 42, "init_alpha": 0.5}

        def fit(un, reg, task):
            return image_fuse.fit_alpha(
                cfg, str(un), str(reg), range(8), [], str(scratch / "fused"), "cpu", task=task
            )

        message = raises(
            ValueStop,
            lambda: fit(first, second, 1),
            "task 1: the two endpoints differ in ",
            "outside the image tower",
            str(first),
            str(second),
            "would not be the one the fit scored",
        )
        assert "positional_embedding" in message and "logit_scale" not in message
        # The temperature is outside the image tower as the text tower is.
        torch.save({**state, "logit_scale": state["logit_scale"] + 1.0}, scratch / "temperature.pt")
        raises(
            ValueStop,
            lambda: fit(scratch / "temperature.pt", first, 1),
            "task 1: the two endpoints differ in 1 tensor(s) outside the image tower (logit_scale)",
            "the same text tower and temperature",
        )
        assert not (scratch / "fused").exists()

        # Endpoints that differ in the image tower alone, as the trajectories of the benchmark
        # leave them, go on to the head; so do two equal ones, with one printed line after
        # the first task and none at it, where equal endpoints are the rule.
        def stopped_at_the_head(*args, **kwargs):
            raise Resolved

        with patched(image_fuse, ZeroShotClassifier=stopped_at_the_head):
            for un, task, line in (
                (scratch / "image_tower_moved.pt", 2, False),
                (first, 1, False),
                (first, 2, True),
            ):
                went_on = []

                def fit_to_the_head():
                    try:
                        fit(un, first, task)
                    except Resolved:
                        went_on.append(task)

                _, text = quiet(fit_to_the_head)
                assert went_on == [task], "the fit is not stopped"
                assert (
                    f"note: task {task}: the two endpoints hold the same values in every "
                    f"parameter tensor" in text
                ) == line, text


def test_audio_fit_reports_two_equal_endpoints():
    class Equal(Recorder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.state_dict_un = self.state_dict_reg

    class Stopped:
        def __init__(self, model, **kwargs):
            pass

        def run(self, loader, epochs):
            raise Resolved

    with repository_stand_in() as scratch:
        root = urbansound_like(scratch / "data", EIGHT_CLASSES)
        cfg = {
            "benchmark": "urbansound8k",
            "data_root": str(root),
            "output_root": str(scratch / "out"),
            "seed": 42,
            "memory_size": 4,
            "current_draw": 4,
            "alpha_batch_size": 4,
            "num_workers": 0,
            "alpha_lr": 0.01,
            "alpha_epochs": 1,
            "init_alpha": 0.5,
        }
        for blend, task, line in ((Equal, 1, False), (Equal, 2, True), (Recorder, 2, False)):
            with patched(audio_fuse, TensorWiseInterpolation=blend, CoefficientFitter=Stopped):
                _, text = quiet(until_resolved, audio_fuse.fit_task, cfg, task, "alphawise", "cpu")
            assert (
                f"note: task {task}: the two endpoints hold the same values in every parameter "
                f"tensor, so every blend of them is that one model" in text
            ) == line, text
            assert ("equal endpoints mean that both hold one model" in text) == line


def test_branch_of_a_clip_tensor_name():
    assert [branch_of(name) for name in ("visual.proj", "logit_scale")] == ["image", "temperature"]
    assert (
        all(branch_of(f"{name}.weight") == "text" for name in TEXT_NAMES) and len(TEXT_NAMES) == 5
    )
    assert [
        branch_of(name) for name in ("adapter.weight", "audio.fc.weight", "module.visual.proj")
    ] == ["other"] * 3, "a name of neither encoder is counted in no encoder"
    alphas = {
        "visual.proj": 0.25,
        "ln_final.weight": 0.5,
        "logit_scale": 0.5,
        "adapter.weight": 0.75,
    }
    report = coefficient_report(alphas, branch_of, ("image", "text", "temperature"))
    assert list(report) == ["image", "text", "temperature", "other", "all"]
    assert (report["text"]["count"], report["other"]["count"], report["other"]["mean"]) == (
        1,
        1,
        0.75,
    )
    del alphas["adapter.weight"]
    assert list(coefficient_report(alphas, branch_of, ("image", "text", "temperature"))) == [
        "image",
        "text",
        "temperature",
        "all",
    ], "the report of a CLIP gains no key"


def test_numbers_of_the_flat_configuration():
    parsed = parse_overrides(
        [
            "lr=1e-5",
            "ewc_lambda=1e6",
            "alpha_lr=1.0e-3",
            "weight_decay=1E-1",
            "epochs=3",
            "name='1e-5'",
        ]
    )
    assert parsed == {
        "lr": 1e-5,
        "ewc_lambda": 1e6,
        "alpha_lr": 1e-3,
        "weight_decay": 0.1,
        "epochs": 3,
        "name": "1e-5",
    }
    assert [type(parsed[key]) for key in ("lr", "ewc_lambda", "epochs", "name")] == [
        float,
        float,
        int,
        str,
    ], "a number without a dot is a number; a quoted one stays text"
    with repository_stand_in() as scratch:
        (scratch / "mine.yaml").write_text("lr: 1e-4\newc_lambda: 1e6\nname: '1e-4'\n")
        cfg = load_flat_config({"lr": 0.0, "ewc_lambda": 0.0, "name": ""}, scratch / "mine.yaml")
    assert cfg == {"lr": 1e-4, "ewc_lambda": 1e6, "name": "1e-4"} and type(cfg["lr"]) is float


def test_listed_wav_that_is_not_on_disk_stops():
    """A wav that the metadata file lists and the disk lacks stops a stage that reads the corpus
    before its model is loaded, with the name of the first such wav and the count. Without a fold
    folder all of its wavs are missing, and the wavs of a fold that the benchmark does not read
    are not looked for."""
    with repository_stand_in() as scratch:
        root = urbansound_like(scratch / "data", EIGHT_CLASSES, folds=range(1, 12))
        folds = root / "urbansound8k/UrbanSound8K/audio"
        listed = len(EIGHT_CLASSES) * 10 * 2
        with patched(audio_datasets, _REPORTED_UNREAD={("urbansound8k", str(root))}):

            def stop_names(first, count):
                message = raises(
                    FileNotFoundStop,
                    lambda: audio_main.main(
                        ["--set", f"data_root={root}", "train", "--method", "ft"]
                    ),
                )
                assert message == (
                    f"{count} of the {listed} wavs that the benchmark reads are not there, the "
                    f"first of them {first}. Unpack the audio of the corpus again, or take the "
                    f"rows of the missing wavs out of the metadata file."
                ), message

            for wav in (folds / "fold11").iterdir():
                wav.unlink()
            SessionPlan("urbansound8k", root, 42)
            wav = folds / "fold9/3-9-1.wav"
            wav.unlink()
            stop_names(wav, 1)
            wav.symlink_to(scratch / "nowhere.wav")
            stop_names(wav, 1)
            (folds / "fold2").rename(scratch / "elsewhere")
            stop_names(folds / "fold2/0-2-0.wav", 1 + 2 * len(EIGHT_CLASSES))


def test_audio_classes_and_folds_that_no_session_reads():
    with repository_stand_in() as scratch:
        five = urbansound_like(scratch / "five", EIGHT_CLASSES[:5])
        raises(
            ValueStop,
            lambda: SessionPlan("urbansound8k", five, 42),
            "5 classes do not split into sessions of 2",
            "1 of the classes under",
            "never trained and never evaluated",
            "a multiple of 2",
        )

        whole = urbansound_like(scratch / "whole", EIGHT_CLASSES)
        held_out = urbansound_like(scratch / "held_out", EIGHT_CLASSES[:4], folds=(1, 2, 9, 11, 12))
        with patched(audio_datasets, _REPORTED_UNREAD=set()):
            _, printed = quiet(SessionPlan, "urbansound8k", whole, 42)
            assert printed == "", "the folds of the shipped corpus are all read"
            plan, printed = quiet(SessionPlan, "urbansound8k", held_out, 42)
            assert printed == (
                f"note: 16 of the 40 clips under {held_out} lie in fold(s) 11, 12, which benchmark "
                f"'urbansound8k' reads neither for training (folds 1, 2, 3, 4, 5, 6, 7, 8) nor for "
                f"testing (folds 9, 10); they are never trained on and never scored. Give a clip "
                f"one of those folds in the metadata file to have it read.\n"
            )
            assert (len(plan.train_triples(1)), len(plan.test_triples(1))) == (8, 4)
            _, printed = quiet(SessionPlan, "urbansound8k", held_out, 42)
            assert printed == "", "every stage builds its plan, and the line is printed once"
            other = urbansound_like(scratch / "other", EIGHT_CLASSES[:4], folds=(1, 2, 9, 11))
            _, printed = quiet(SessionPlan, "urbansound8k", other, 42)
            assert printed.startswith(f"note: 8 of the 32 clips under {other} lie in fold(s) 11"), (
                "once per corpus: another corpus of the benchmark gets its own line"
            )


if __name__ == "__main__":
    test_image_stages_stop_before_they_replace_a_result()
    test_audio_stages_stop_before_they_replace_a_result()
    test_image_smoke_keeps_to_folders_of_its_own()
    test_audio_smoke_keeps_to_folders_of_its_own()
    test_tasks_of_a_trajectory_rise_by_one()
    test_a_setting_without_key_and_value_stops_both_drivers()
    test_merge_before_any_training_stops()
    test_summarize_before_any_evaluation_stops()
    test_drivers_keep_a_root_with_a_space()
    test_the_words_of_two_comparisons_say_what_they_compare()
    test_image_stages_keep_to_the_class_split_of_their_folder()
    test_audio_stages_keep_to_the_class_order_of_their_folder()
    test_task_or_fitting_set_below_one_batch_stops()
    test_ewc_trajectory_continued_in_a_new_process()
    test_magmax_needs_the_initialization_of_every_tensor()
    test_image_fit_needs_one_text_tower()
    test_audio_fit_reports_two_equal_endpoints()
    test_branch_of_a_clip_tensor_name()
    test_numbers_of_the_flat_configuration()
    test_listed_wav_that_is_not_on_disk_stops()
    test_audio_classes_and_folds_that_no_session_reads()
    print(
        "class-incremental guards OK: no stage replaces a result without --overwrite, a smoke "
        "keeps to folders of its own and no other stage writes into them, a task list has "
        "to rise by one, every stage keeps to the class split of its folder, a set below one batch, a "
        "lost EWC state, another strength, a MagMax merge without its initialization, a fit "
        "of two text towers, a task the run does not have, a merge before any training, a "
        "results file that is not there, a listed wav that is not on disk "
        "and a --set without key=value each stop with the values and the way on, both "
        "shell drivers keep a root with a space, and the "
        "words of two comparisons say what they compare"
    )
