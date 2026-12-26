"""The train split keeps the clips of its clip list, whatever the names of their wavs.

The clip id of a wav, read off each of its three name forms; selection by list under every
form; clips outside the list ignored; listed clips missing on disk counted; a null list
keeping every clip; the trainer's report of the clips it found, with one warning per run when
some are missing, and the fitting set's counts; a list that matches no clip stopping the
trainer and the fitting set with a message; and one line for wavs whose names are in no form.

    python tests/library/test_clip_ids.py      (or: python -m pytest tests)
"""

import contextlib
import dataclasses
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import alphawise.train.__main__ as trainer  # noqa: E402
from alphawise.config import config_dir, load  # noqa: E402
from alphawise.data.audioset import ContinualAudioSet, clip_count  # noqa: E402
from alphawise.data.clip_files import (  # noqa: E402
    extract_yt_id,
    report_skipped_wavs,
    wav_clip_id,
)
from alphawise.data.fusion_memory import FusionMemoryAudioSet  # noqa: E402
from alphawise.data.roots import DataRoots  # noqa: E402
from alphawise.utils.checks import FileNotFoundStop, ValueStop  # noqa: E402
from support import (  # noqa: E402
    CLIPS,
    FIRST_LIST,
    FORMS,
    corpus,
    corpus_overrides,
    patched,
    raises,
    repository_stand_in,
)


def test_wav_clip_id():
    for clip in CLIPS:
        for form in FORMS.values():
            assert wav_clip_id(f"/wavs/{form.format(clip)}") == clip, (clip, form)
    # A 12-character stem is the Y<id> form even when the id starts with "Y".
    assert wav_clip_id("YYabcdefghij.wav") == "Yabcdefghij"
    for name in (
        "abc.wav",
        "abcdefghijkl.wav",
        "Yabcdefghijkl.wav",
        "abcdefghijk_30.0.wav",
        "abcdefghijk_a_b.wav",
        "abcdefghijk.0_1.wav",
        "abcdefghijk_\u0663\u0660_40.wav",  # digits of another script
    ):
        assert wav_clip_id(name) is None, name
    # The id of an image is the first 11 characters of its name; a shorter name has none.
    assert extract_yt_id("/img/abcdefghijk") == "abcdefghijk"
    assert extract_yt_id("/img/abcdefghij") is None


def phases(roots: DataRoots):
    """Every phase's samples as (image name, clip id of its wav, labels), and the dataset."""
    out, dataset = [], None
    for phase in (0, 1):
        dataset = ContinualAudioSet(roots, phase, classes_per_phase=2, memory_size=2)
        out.append(
            [(Path(image).name, wav_clip_id(wav), labels) for image, wav, labels in dataset.samples]
        )
    return out, dataset


def test_selection_by_list():
    listed = ["Yabcdefghij", "_bc-defgh_j", "abcdefghij_", "notondisk00", "wavlessclip"]
    selected = None
    for form in FORMS.values():
        with tempfile.TemporaryDirectory() as scratch:
            clip_list = Path(scratch) / "clips.txt"
            clip_list.write_text("\n".join(sorted(listed)) + "\n")
            roots = corpus(Path(scratch) / "corpus", form, wavless=("wavlessclip",))
            index, dataset = phases(dataclasses.replace(roots, clip_list=clip_list))
            everything, unlisted = phases(roots)
        clips = {name[:11] for phase in index for name, _, _ in phase}
        assert clips == {"Yabcdefghij", "_bc-defgh_j", "abcdefghij_"}, (form, clips)
        assert all(wav == name[:11] for phase in index for name, wav, _ in phase), form
        # The same index under every name form of the wavs.
        assert selected in (None, index), form
        selected = index
        assert (dataset.clips_found, dataset.clips_listed) == (3, 5), form
        # A null list keeps every clip with an image and a wav.
        assert {name[:11] for phase in everything for name, _, _ in phase} == set(CLIPS), form
        assert (unlisted.clips_found, unlisted.clips_listed) == (len(CLIPS), None), form


def test_fitting_set_reports_found_clips():
    """The fitting set repeats the counts of its corpus, and they read as the trainer's do."""
    listed = ["Yabcdefghij", "_bc-defgh_j", "abcdefghij_", "notondisk00", "wavlessclip"]
    with tempfile.TemporaryDirectory() as scratch:
        clip_list = Path(scratch) / "clips.txt"
        clip_list.write_text("\n".join(sorted(listed)) + "\n")
        roots = corpus(Path(scratch) / "corpus", FORMS["Y<id>"], wavless=("wavlessclip",))
        for clip_roots, counts, words in (
            (
                dataclasses.replace(roots, clip_list=clip_list),
                (3, 5),
                "from 3 of the 5 listed clips",
            ),
            (roots, (len(CLIPS), None), f"from all {len(CLIPS)} clips found (no clip list)"),
        ):
            dataset = FusionMemoryAudioSet(clip_roots, 1, classes_per_phase=2, memory_size=2)
            assert (dataset.clips_found, dataset.clips_listed) == counts, counts
            assert clip_count(dataset) == words, words
            assert clip_count(ContinualAudioSet(clip_roots, 1, classes_per_phase=2)) == words


def test_no_listed_clip_stops():
    """A list that matches no clip, with the class-balanced memory, stops the trainer at phase 1
    and the fitting set with a message that names the list, not inside the memory."""
    with tempfile.TemporaryDirectory() as scratch:
        roots = corpus(Path(scratch) / "corpus", FORMS["Y<id>"])
        clip_list = Path(scratch) / "clips.txt"
        clip_list.write_text("notondisk00\nnotondisk01\n")
        cfg = load(
            "method/normal.yaml",
            env={},
            cli_overrides={
                **corpus_overrides(roots),
                "data.train_clips": str(clip_list),
                "continual.classes_per_phase": 2,
                "continual.memory.balancing": True,
            },
        )
        assert cfg["continual.memory.balancing"] is True
        assert DataRoots.from_config(cfg, "train").clip_list == clip_list
        assert DataRoots.from_config(cfg, "eval").clip_list is None, "the eval split has no list"
        try:
            trainer.phase_loader(cfg, 1, "forward", None)
        except SystemExit as stop:
            message = str(stop)
        else:
            raise AssertionError("a phase with no listed clip must stop the run")
        assert message.startswith("phase 1: no training triplet found"), message
        assert str(clip_list) in message and message.endswith(
            "To draw from every clip found instead, pass --set data.train_clips=null."
        ), message
        try:
            FusionMemoryAudioSet(
                dataclasses.replace(roots, clip_list=clip_list),
                1,
                classes_per_phase=2,
                memory_size=2,
                balancing=True,
            )
        except ValueStop as stop:
            message = str(stop)
        else:
            raise AssertionError("an empty fitting set must stop")
        assert message.startswith("phase 1: no fitting triplet found"), message
        assert str(clip_list) in message and message.endswith(
            "To draw from every clip found instead, pass --set data.train_clips=null."
        ), message
        # Phase 0 has no fitting set and a budget of 0 draws no clip: each stop says so.
        message = raises(
            ValueStop,
            lambda: FusionMemoryAudioSet(roots, 0, classes_per_phase=2, memory_size=2),
            "phase 0 has no fitting set",
        )
        assert message.endswith("Ask for phases from 1 on, for example --phases 1."), message
        message = raises(
            ValueStop,
            lambda: FusionMemoryAudioSet(roots, 1, classes_per_phase=2, memory_size=0),
            "phase 1: fusion.data.memory_size is 0",
        )
        assert message.endswith("Set it above 0, for example --set fusion.data.memory_size=<n>."), (
            message
        )
        # A clip list that is not there names its key and where a relative path is read.
        missing = Path(scratch) / "nosuch.txt"
        message = raises(
            FileNotFoundStop,
            lambda: ContinualAudioSet(
                dataclasses.replace(roots, clip_list=missing), 1, classes_per_phase=2
            ),
            "the clip list that data.train_clips names is not there",
            str(missing),
            "Set data.train_clips to the path of a file that exists",
        )
        assert message.endswith("A relative path is read under the configs folder."), message
        missing.write_bytes(b"\x80\x81")
        message = raises(
            ValueStop,
            lambda: ContinualAudioSet(
                dataclasses.replace(roots, clip_list=missing), 1, classes_per_phase=2
            ),
        )
        assert message == (
            f"the clip list that data.train_clips names is not a text file: {missing}. Set "
            f"data.train_clips to the path of a text file."
        ), message


def test_skipped_wav_names():
    """Two wavs whose names are in no form: left out of the index of either split, reported
    in one line with the count and an example, once per root."""
    for split in ("train", "eval"):
        with tempfile.TemporaryDirectory() as scratch:
            roots = corpus(
                Path(scratch) / "corpus",
                FORMS["<id>_<start>_<end>"],
                other_wavs=("notes.wav", "abcdefghijk_30.wav"),
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                for phase in (0, 1):
                    dataset = ContinualAudioSet(roots, phase, split=split, classes_per_phase=2)
            lines = output.getvalue().splitlines()
            assert lines == [
                f"skipped 2 wav files under {roots.wavs} whose names have none of the "
                f"forms Y<id>.wav, <id>.wav and <id>_<start>_<end>.wav, for example "
                f"abcdefghijk_30.wav"
            ], (split, lines)
            assert dataset.clips_found == len(CLIPS), split
    # A log file holds the line as soon as it is printed, and not only once the run has ended.
    log = io.TextIOWrapper(io.BytesIO())
    with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(log):
        report_skipped_wavs(root, ["notes.wav"])
    assert b"skipped 1 wav files" in log.buffer.getvalue()


class _Phase:
    exemplars = ()
    label_to_name, phase_label_ids = {}, ()

    def __init__(self, found, listed):
        self.clips_found, self.clips_listed = found, listed

    def __len__(self):
        return 10


def trainer_output(found, listed) -> str:
    def run_phase(
        model,
        loader,
        checkpoint_dir,
        config=None,
        method=None,
        sampler=None,
        *,
        phase,
        class_order="forward",
        resume_ckpt=None,
        log=None,
        device=None,
    ):
        written = Path(config.checkpoint_path(checkpoint_dir))
        written.touch()
        return {"metrics": {}, "checkpoint": str(written)}

    stubs = {
        "run_phase": run_phase,
        "build_audioclip": lambda *a, **k: None,
        "phase_loader": lambda *a, **k: (_Phase(found, listed), None, None),
    }
    output = io.StringIO()
    with repository_stand_in(), patched(trainer, **stubs), contextlib.redirect_stdout(output):
        trainer.main(
            [
                "--method",
                "normal",
                "--class-order",
                "forward",
                "--phases",
                "1,2,3",
                "--from-backbone",
                "--set",
                f"data.train_clips={FIRST_LIST}",
            ]
        )
    return output.getvalue()


def test_trainer_reports_found_clips():
    output = trainer_output(338000, 340869)
    assert output.count("from 338000 of the 340869 listed clips") == 3, output
    assert output.count("warning: 2869 of the 340869 clips listed in") == 1, output
    assert str(config_dir() / FIRST_LIST) in output, output
    output = trainer_output(340869, 340869)
    assert output.count("from 340869 of the 340869 listed clips") == 3 and "listed in" not in output
    output = trainer_output(96, None)
    assert output.count("from all 96 clips found (no clip list)") == 3, output


if __name__ == "__main__":
    test_wav_clip_id()
    test_selection_by_list()
    test_fitting_set_reports_found_clips()
    test_trainer_reports_found_clips()
    test_no_listed_clip_stops()
    test_skipped_wav_names()
    print(
        "clip ids OK: the clip id of every wav name form, selection by list under each form, "
        "clips outside the list ignored, missing clips counted, a null list keeps every clip, "
        "the fitting set holds the counts and the trainer reports the clips found and warns "
        "once, a list matching no clip stops training and fitting, wavs named in no form "
        "reported once"
    )
