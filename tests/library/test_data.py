"""The corpus as the datasets read it: the exemplar memory of both kinds on hand-made triplets, a
segment csv in AudioSet's form and in ordinary csv quoting, the phase dataset of each split on
a corpus of three phases, the fitting set, the decoding of one triple, the generated corpus, the
wav of a clip under every name form in the draw of the evaluation subset, and the line on
classes that no phase holds, in the trainer and in the evaluation.

    python tests/library/test_data.py      (or: python -m pytest tests)
"""

import contextlib
import dataclasses
import io
import math
import random
import struct
import sys
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import alphawise.data.audioset as audioset  # noqa: E402
import alphawise.eval.runner as runner  # noqa: E402
import alphawise.train.__main__ as trainer  # noqa: E402
from alphawise.config import load  # noqa: E402
from alphawise.data.audioset import (  # noqa: E402
    ContinualAudioSet,
    build_exemplars,
    collate_batch,
    phase_label_ids,
    unplaced_classes_line,
)
from alphawise.data.clip_files import read_label_csv, read_ontology, read_segments  # noqa: E402
from alphawise.data.fusion_memory import (  # noqa: E402
    FusionMemoryAudioSet,
    draw_current_phase,
)
from alphawise.data.roots import DataRoots  # noqa: E402
from alphawise.eval.subset import build_eval_subset  # noqa: E402
from alphawise.utils.checks import FileNotFoundStop, ValueStop  # noqa: E402
from support import (  # noqa: E402
    CLIPS,
    FORMS,
    class_clip,
    class_corpus,
    clip_ids,
    corpus,
    corpus_overrides,
    patched,
    quiet,
    raises,
    repository_stand_in,
)


def triple(name, *labels):
    return (f"/img/{name}.jpg", f"/wav/{name}.wav", list(labels))


def names(triples):
    return [Path(image).stem for image, _, _ in triples]


class CountedLabel(str):
    """A label whose lookups are counted. A draw looks a label up a few times per triplet, so a draw
    that never ends fails here at once and does not hold up the run."""

    lookups = 0

    def __hash__(self):
        self.lookups += 1
        assert self.lookups < 1000, "the draw does not end"
        return super().__hash__()


def test_exemplar_memory_of_both_kinds():
    near = [
        triple("n0", "b", "a"),
        triple("n1", "a"),
        triple("n2", "a"),
        triple("n3", "b"),
        triple("n4", "b"),
    ]
    far = [
        triple("f0", "c"),
        triple("f1", "c"),
        triple("f2", "d"),
        triple("f3", "c"),
        triple("f4", "d"),
    ]
    assert build_exemplars([], 4) == []
    # Unbalanced: each previous phase gives its first size // phases triplets, nearest phase first.
    assert names(build_exemplars([near, far], 4)) == ["n0", "n1", "f0", "f1"]
    assert names(build_exemplars([near, far], 5)) == ["n0", "n1", "f0", "f1"]
    # A budget above the supply takes every pair and ends.
    pair = [triple("n0", CountedLabel("a")), triple("n1", CountedLabel("a"))]
    assert names(build_exemplars([pair], 4, balancing=True)) == ["n0", "n1"]
    # Balanced: an even quota per label, the label of a triplet being its first one, then a
    # top-up of two at a time while the budget lasts.
    assert names(build_exemplars([near], 4, balancing=True)) == ["n0", "n3", "n1", "n2"]
    assert names(build_exemplars([near, far], 6, balancing=True)) == [
        "n0",
        "n3",
        "n1",
        "n2",
        "f0",
        "f1",
    ]
    # A label with three triplets gives two of them, whatever the budget.
    assert names(build_exemplars([near], 12, balancing=True)) == ["n0", "n3", "n1", "n2"]
    assert build_exemplars([[]], 4, balancing=True) == []
    # The triplets of a label are sorted by their string form, which writes a name with an
    # apostrophe in double quotes and so puts it first.
    quoted = [triple("a0", "a"), triple("it's", "a")]
    assert names(build_exemplars([quoted], 2, balancing=True)) == ["it's", "a0"]


def test_draw_of_the_current_phase():
    """A phase with fewer clips than the fit asks for gives all of them, once each."""
    pair = [triple("n0", CountedLabel("a")), triple("n1", CountedLabel("a"))]
    assert sorted(names(draw_current_phase(pair, 4, balanced=True))) == ["n0", "n1"]


def transforms_of(dataset):
    return [type(step).__name__ for step in dataset.audio_transforms.transforms]


def test_label_csv_in_the_form_of_audioset():
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "segments.csv"
        path.write_text(
            "# one\n# two\n# YTID, start_seconds, end_seconds, positive_labels\n"
            'clip0000001, 30.000, 40.000, "/t/0,/t/1,/t/4"\nclip0000002, 0.000, 10.000, "/t/2"\n'
        )
        assert read_label_csv(path) == {
            "clip0000001": ["/t/0", "/t/1", "/t/4"],
            "clip0000002": ["/t/2"],
        }, "every label of a clip is read"


def test_missing_ontology_or_segment_csv_stops():
    """A missing ontology or segment CSV stops with a message that names the file and each config
    key, option, and environment variable that sets its path. A folder is no file."""
    with tempfile.TemporaryDirectory() as scratch:
        for absent in (Path(scratch) / "typo", Path(scratch)):
            for read, what, way_on in (
                (
                    read_ontology,
                    "the ontology",
                    "Point data.ontology (or --ontology, where a command has it) at the file, "
                    "or set AUDIOSET_ONT.",
                ),
                (
                    read_label_csv,
                    "the segment CSV",
                    "Point data.train.meta_csv or data.eval.meta_csv, whichever split is read "
                    "(or --meta-csv, where a command has it), at the file, or set "
                    "AUDIOSET_TRAIN_CSV or AUDIOSET_EVAL_CSV.",
                ),
            ):
                message = raises(FileNotFoundStop, lambda: read(absent))
                assert message == f"{what} is not there: {absent}. {way_on}", message


def test_ontology_or_segment_csv_of_no_use_stops():
    """An ontology without a class and a segment CSV that labels no clip on disk stop with a message
    that names the file and the ways to set its path: an empty or a cut file, a file that is not
    text, the two files given for each other, and the segment CSV of another split."""
    not_text = b"\x80\x81"
    with tempfile.TemporaryDirectory() as scratch:
        roots = corpus(Path(scratch) / "corpus")
        ontology, segments = roots.ontology.read_bytes(), roots.meta_csv.read_bytes()
        header = b"# YTID, start_seconds, end_seconds, positive_labels\n"
        clip = next(iter(CLIPS))
        for read, path, message, contents in (
            (
                read_ontology,
                roots.ontology,
                f"the ontology has to be a JSON list of classes, each with an id and a name, and "
                f"no such list was read from {roots.ontology}. Point data.ontology (or "
                f"--ontology, where a command has it) at the file, or set AUDIOSET_ONT.",
                (
                    *(b"", ontology[:-2], not_text, segments, b"[]", b"{}", b'{"id": "/t/0"}'),
                    *(b"[1]", b'[{"name": "class 0"}]', b'[{"id": "/t/0"}]'),
                ),
            ),
            (
                lambda path: read_segments(path, set(CLIPS)),
                roots.meta_csv,
                f"the segment CSV labels none of the {len(CLIPS)} clips that were found: "
                f"{roots.meta_csv}. Each row of a segment CSV holds a clip id, a start, an end, "
                f"and the labels of the clip. Point data.train.meta_csv or data.eval.meta_csv, "
                f"whichever split is read (or --meta-csv, where a command has it), at the file, "
                f"or set AUDIOSET_TRAIN_CSV or AUDIOSET_EVAL_CSV.",
                (
                    *(b"", header, not_text, ontology, ontology.replace(b", ", b",\n  ")),
                    *(f"{clip}, 0, 1{labels}\n".encode() for labels in ("", ', ""')),
                    b"othersplit0, 0, 1, /t/0\n",
                ),
            ),
        ):
            whole = path.read_bytes()
            for content in contents:
                path.write_bytes(content)
                assert raises(ValueStop, lambda: read(path)) == message, content
                for command_reads in (
                    lambda: ContinualAudioSet(roots, 0, classes_per_phase=2),
                    lambda: build_eval_subset(
                        roots.images,
                        roots.wavs,
                        roots.meta_csv,
                        roots.ontology,
                        explicit_classes=["class 0"],
                    ),
                ):
                    assert raises(ValueStop, command_reads) == message, content
            path.write_bytes(whole)
        # One labeled clip is enough, and without a clip on disk the csv is not at fault.
        assert read_segments(roots.meta_csv, {clip}) == read_label_csv(roots.meta_csv)
        assert read_segments(roots.meta_csv, {clip, "othersplit0"})
        roots.meta_csv.write_bytes(b"")
        assert read_segments(roots.meta_csv, set()) == {}


def test_phase_dataset_of_each_split():
    with tempfile.TemporaryDirectory() as scratch:
        roots = class_corpus(Path(scratch) / "corpus", extra={"Mxc00000000": ["/t/0", "/t/2"]})
        # Training, phase 2 of three: the eight clips of the phase, then the replayed ones, the
        # nearest phase first.
        train = ContinualAudioSet(roots, 2, classes_per_phase=2, memory_size=4)
        current = [class_clip(label, i) for label in (4, 5) for i in range(4)]
        replayed = [class_clip(2, 0), class_clip(2, 1), class_clip(0, 0), class_clip(0, 1)]
        assert (
            clip_ids(train.exemplars) == replayed and clip_ids(train.samples) == current + replayed
        )
        assert len(train.text_classes) == 6, "training reads the whole label vocabulary"
        assert (
            clip_ids(
                ContinualAudioSet(
                    roots, 2, classes_per_phase=2, memory_size=4, include_exemplars=False
                ).samples
            )
            == current
        )
        assert (
            clip_ids(
                ContinualAudioSet(roots, 2, classes_per_phase=2, memory_size=4, length=3).samples
            )
            == current[:3]
        )
        balanced = ContinualAudioSet(roots, 2, classes_per_phase=2, memory_size=4, balancing=True)
        assert clip_ids(balanced.exemplars) == [
            class_clip(2, 0),
            class_clip(2, 1),
            class_clip(3, 0),
            class_clip(3, 1),
        ]
        assert "RandomNoise" in transforms_of(train)

        # A clip with labels of two phases is a triplet of both.
        assert "Mxc00000000" in clip_ids(ContinualAudioSet(roots, 0, classes_per_phase=2).samples)
        assert "Mxc00000000" in clip_ids(ContinualAudioSet(roots, 1, classes_per_phase=2).samples)

        # Evaluation: no replay, no augmentation, and the candidates of the phase's pool only.
        evaluation = ContinualAudioSet(roots, 1, split="eval", classes_per_phase=2)
        assert evaluation.text_classes == ["class 2", "class 3"] and evaluation.exemplars == []
        assert transforms_of(evaluation) == ["ToTensor1D", "RandomPadding", "RandomCrop"]
        cumulative = ContinualAudioSet(
            roots, 1, split="eval", pool="cumulative", classes_per_phase=2
        )
        assert cumulative.text_classes == [f"class {label}" for label in range(4)]
        assert len(cumulative) == 17, "sixteen clips of phases 0 and 1 and the two-label clip once"

        raises(
            ValueError,
            lambda: ContinualAudioSet(roots, -1, classes_per_phase=2),
            "phase -1 is outside",
        )
        # A remainder of the ontology that fills no phase is in no phase.
        assert phase_label_ids(list("abcde"), classes_per_phase=2) == [["a", "b"], ["c", "d"]]

        # The is-exemplar flag of the distillation methods.
        flagged = ContinualAudioSet(
            roots, 2, classes_per_phase=2, memory_size=4, emit_exemplar_flag=True
        )
        with patched(audioset, load_triple=lambda triple, *_: ("audio", "image", "text")):
            assert [flagged[i][-1] for i in (0, 7, 8, 11)] == [False, False, True, True]

        # Two wavs of one clip: the last name in sorted order is read.
        (roots.wavs / f"{class_clip(0, 0)}.wav").touch()
        first = ContinualAudioSet(roots, 0, classes_per_phase=2).samples[0]
        assert Path(first[1]).name == f"Y{class_clip(0, 0)}.wav"

        empty = Path(scratch) / "empty"
        empty.mkdir()
        raises(
            FileNotFoundStop,
            lambda: ContinualAudioSet(
                DataRoots(
                    images=empty, wavs=roots.wavs, meta_csv=roots.meta_csv, ontology=roots.ontology
                ),
                0,
                classes_per_phase=2,
            ),
            "no *.jpg under",
            "Only *.jpg files directly in that folder",
            "data.train.img_root",
            "AUDIOSET_EVAL_IMG",
        )
        raises(
            FileNotFoundStop,
            lambda: ContinualAudioSet(
                DataRoots(
                    images=roots.images,
                    wavs=empty,
                    meta_csv=roots.meta_csv,
                    ontology=roots.ontology,
                ),
                0,
                classes_per_phase=2,
            ),
            "no *.wav under",
            "data.eval.wav_root",
            "AUDIOSET_TRAIN_WAV",
        )

    kept = collate_batch([(torch.zeros(1, 0), "image", ["a"]), (torch.zeros(1, 5), "image", ["b"])])
    assert len(kept[0]) == 1 and kept[2] == [["b"]], "a clip that decodes to no sample is dropped"
    raises(
        RuntimeError,
        lambda: collate_batch([(torch.zeros(1, 0), "image", ["a"])]),
        "failed to decode",
    )


def labels_of(triples):
    return sorted(label for _, _, labels in triples for label in labels)


def test_fitting_set():
    with tempfile.TemporaryDirectory() as scratch:
        roots = class_corpus(Path(scratch) / "corpus")
        random.seed(0)
        second = FusionMemoryAudioSet(roots, 2, classes_per_phase=2, memory_size=8)
        # The class-balanced memory, the nearest phase first, and memory // phase clips of the
        # current phase, spread evenly over its classes.
        assert clip_ids(second.exemplars) == [
            class_clip(label, i) for label in (2, 3, 0, 1) for i in range(2)
        ]
        assert labels_of(second.current_phase) == ["class 4", "class 4", "class 5", "class 5"]
        assert second.samples == second.exemplars + second.current_phase and len(second) == 12
        assert "RandomNoise" in transforms_of(second), "the fitting set is read with augmentation"
        first = FusionMemoryAudioSet(roots, 1, classes_per_phase=2, memory_size=8)
        assert (len(first.exemplars), len(first.current_phase)) == (8, 8)
        # The draw of the current phase is random under the global generator and repeats with it.
        draws = []
        for seed in (0, 1, 2, 3, 4, 5, 0):
            random.seed(seed)
            draws.append(
                tuple(
                    sorted(
                        clip_ids(
                            FusionMemoryAudioSet(
                                roots, 2, classes_per_phase=2, memory_size=8
                            ).current_phase
                        )
                    )
                )
            )
        assert draws[0] == draws[-1] and len(set(draws)) > 1

        phases = Path(scratch) / "four.txt"
        phases.write_text("/t/0\n/t/1\n/t/2 /t/3\n/t/4 /t/5\n")
        cfg = load(
            env={},
            cli_overrides={"continual.phase_classes": str(phases), "continual.num_phases": 3},
        )
        raises(
            ValueError,
            lambda: DataRoots.from_config(cfg, "train"),
            "lists 4 phases, one per line, and continual.num_phases is 3",
        )


def test_decoding_one_triple():
    """One real wav and one real image through the loader's own decoding."""
    from PIL import Image

    with tempfile.TemporaryDirectory() as scratch:
        wav_path, image_path = Path(scratch) / "tone.wav", Path(scratch) / "red.jpg"
        rate, frames = 22050, 2205  # a tenth of a second
        samples = (int(16384 * math.sin(2 * math.pi * 440 * n / rate)) for n in range(frames))
        with wave.open(str(wav_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes(b"".join(struct.pack("<h", s) for s in samples))
        Image.new("RGB", (64, 48), (255, 0, 0)).save(image_path, format="JPEG", quality=95)
        wav, image, text = audioset.load_triple(
            (str(image_path), str(wav_path), ["label"]),
            audioset.image_transforms(),
            audioset.audio_transforms(augment=False),
        )
    assert tuple(wav.shape) == (1, 220500), "five seconds at 44.1 kHz"
    peak = float(wav.abs().max())
    assert 14700 < peak < 18000, peak  # half scale of 16 bit
    loud = int((wav.abs() > 0.5 * peak).sum())
    assert 2700 < loud < 3200, loud  # a tenth of a second, resampled to 44.1 kHz
    assert tuple(image.shape) == (3, 224, 224) and text == ["label"]
    assert abs(float(image[0].mean()) - (1 - 0.48145466) / 0.26862954) < 0.06, (
        "CLIP's normalization"
    )


def test_synthetic_corpus():
    """The generated corpus: disjoint splits, both wav name forms, the same bytes for a seed."""
    import hashlib

    from alphawise.data.synthetic import generate

    def digest(folder):
        return {
            path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*"))
            if path.is_file()
        }

    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        for copy in ("a", "b"):
            for offset, split in enumerate(("train", "eval")):
                summary = generate(
                    scratch / copy / split, classes=2, per_class=2, seed=7 + offset, split=split
                )
                assert summary["clips"] == 4
        train = {path.stem for path in (scratch / "a/train/images").iterdir()}
        evaluation = {path.stem for path in (scratch / "a/eval/images").iterdir()}
        assert len(train) == len(evaluation) == 4 and not train & evaluation, (
            "no clip is in both splits"
        )
        assert {path.name for path in (scratch / "a/train/audio").iterdir()} == {
            f"Y{clip}.wav" for clip in train
        }
        assert {path.name for path in (scratch / "a/eval/audio").iterdir()} == {
            f"{clip}.wav" for clip in evaluation
        }
        assert digest(scratch / "a") == digest(scratch / "b"), "the same seed writes the same bytes"
        roots = DataRoots(
            images=scratch / "a/train/images",
            wavs=scratch / "a/train/audio",
            meta_csv=scratch / "a/train/segments.csv",
            ontology=scratch / "a/train/ontology.json",
        )
        assert [
            len(ContinualAudioSet(roots, phase, classes_per_phase=1, include_exemplars=False))
            for phase in (0, 1)
        ] == [2, 2]


TABLE = {
    "clip0000001": ["/t/0", "/t/1"],
    "clip0000002": ["/t/2"],
    "clip0000003": ["/t/3"],
    "clip0000004": ["/t/0"],
}
COMMENTS = "# one\n# two\n# YTID, start_seconds, end_seconds, positive_labels\n"


def csv_rows(separator: str) -> str:
    return "".join(
        f'{clip}{separator}30.000{separator}40.000{separator}"{",".join(labels)}"\n'
        for clip, labels in TABLE.items()
    )


def test_segment_csv_in_both_dialects():
    """AudioSet's form with a space after each comma, the same rows without the spaces as a
    spreadsheet writes them, and a file without the three comment rows give one mapping."""
    dialects = {
        "the form of AudioSet": COMMENTS + csv_rows(", "),
        "no space after the commas": COMMENTS + csv_rows(","),
        "no comment row": csv_rows(","),
        "a comment and an empty row among the clips": csv_rows(", ").replace(
            "clip0000004", "# a note\n\nclip0000004"
        ),
    }
    with tempfile.TemporaryDirectory() as scratch:
        for name, text in dialects.items():
            path = Path(scratch) / "segments.csv"
            path.write_text(text)
            assert read_label_csv(path) == TABLE, name
        # Through the dataset: a clip of two labels is a triplet of its phase either way.
        roots = corpus(Path(scratch) / "corpus")
        spaced = roots.meta_csv.read_text()
        triples = {}
        for name, text in (("spaced", spaced), ("plain", spaced.replace(", ", ","))):
            roots.meta_csv.write_text(text.replace('"/t/0"', '"/t/0,/t/2"'))
            triples[name] = [
                ContinualAudioSet(
                    roots, phase, classes_per_phase=2, include_exemplars=False
                ).samples
                for phase in (0, 1)
            ]
        assert triples["plain"] == triples["spaced"] and len(triples["plain"][1]) == 4, triples


#: Three clips of each of two classes, some with ids that start with "Y" or hold "_" and "-".
SUBSET_CLIPS = {
    "Yabcdefghij": "/t/0",
    "klmnopqrstu": "/t/0",
    "Y0123456789": "/t/0",
    "_bc-defgh_j": "/t/1",
    "abcdefghij_": "/t/1",
    "-bcdefghijk": "/t/1",
}


def test_subset_pairs_under_every_wav_name_form():
    """The evaluation subset pairs each image with the wav of its own clip, whichever of the
    three name forms the wavs have, as the dataset does, and reports a wav of no such form."""
    with tempfile.TemporaryDirectory() as scratch:
        for label, form in FORMS.items():
            roots = corpus(
                Path(scratch) / label.strip("<>").replace(">_<", "_"),
                form,
                on_disk=SUBSET_CLIPS,
                other_wavs=("notes.wav",),
            )
            subset, printed = quiet(
                build_eval_subset,
                roots.images,
                roots.wavs,
                roots.meta_csv,
                roots.ontology,
                samples_per_class=3,
                explicit_classes=["class 0", "class 1"],
            )
            assert (
                printed.startswith(
                    f"skipped 1 wav files under {roots.wavs} whose names have none of the forms"
                )
                and "notes.wav" in printed
            ), printed
            for name, wanted in (("class 0", "/t/0"), ("class 1", "/t/1")):
                pairs = {
                    Path(image).name[:11]: Path(wav).name for image, wav in subset.samples[name]
                }
                assert pairs == {
                    clip: form.format(clip)
                    for clip, class_id in SUBSET_CLIPS.items()
                    if class_id == wanted
                }, (label, name, pairs)


def trainer_lines(*settings) -> str:
    """What the trainer prints for two phases of a corpus, with the loop and the backbone
    replaced and the data read by its own loader."""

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

    printed = io.StringIO()
    stand_ins = {"run_phase": run_phase, "build_audioclip": lambda *a, **k: None}
    with patched(trainer, **stand_ins), contextlib.redirect_stdout(printed):
        trainer.main(
            [
                "--method",
                "normal",
                "--class-order",
                "forward",
                "--phases",
                "1,2",
                "--from-backbone",
                "--overwrite",
                *(arg for setting in settings for arg in ("--set", setting)),
            ]
        )
    return printed.getvalue()


def test_classes_in_no_phase_are_reported():
    """Four classes in three phases of one: the trainer and the evaluation each say once that
    one class is in no phase, and say nothing when every class is in one."""
    line = (
        "note: the 3 phase(s) of this protocol hold 3 of the 4 classes of the ontology; in "
        "no phase: 1 (class 3). A class in no phase is never trained and never evaluated. To "
        "place it, change continual.classes_per_phase or continual.num_phases, or name the "
        "classes of every phase in a continual.phase_classes file."
    )
    with repository_stand_in() as scratch:
        roots = corpus(scratch / "corpus")
        data = [f"{key}={value}" for key, value in corpus_overrides(roots).items()]
        common = (
            *data,
            "data.train_clips=null",
            "train.batch_size=1",
            "continual.classes_per_phase=1",
        )
        printed = trainer_lines(*common, "continual.num_phases=3")
        assert printed.count(line) == 1 and printed.count("note:") == 1, printed
        assert "note:" not in trainer_lines(*common, "continual.num_phases=4")

        settings = runner.EvalSettings(
            roots=roots,
            batch_size=4,
            num_workers=0,
            pool="per_phase",
            min_eval_samples=0,
            num_phases=3,
            classes_per_phase=1,
            seed=42,
        )
        for num_phases, expected in ((3, 1), (4, 0)):
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                runner.phase_datasets(
                    dataclasses.replace(settings, num_phases=num_phases), "forward"
                )
            assert printed.getvalue().count(line) == expected, printed.getvalue()
            assert printed.getvalue().count("note:") == expected, printed.getvalue()

    # A remainder of the equal slicing, more classes than the line names, and names with commas.
    names = {f"/t/{index}": f"class {index}, wide" for index in range(10)}
    sliced = SimpleNamespace(
        label_to_name=names,
        phase_label_ids=[
            ["/t/0", "/t/1", "/t/2"],
            ["/t/3", "/t/4", "/t/5"],
            ["/t/6", "/t/7", "/t/8"],
        ],
    )
    assert (
        "the 3 phase(s) of this protocol hold 9 of the 10 classes of the ontology; in no "
        "phase: 1 (class 9, wide)."
    ) in unplaced_classes_line(sliced, 8)
    report = unplaced_classes_line(sliced, 1)
    assert (
        "the 1 phase(s) of this protocol hold 3 of the 10 classes of the ontology; in no "
        "phase: 7 (class 3, wide; class 4, wide; class 5, wide; class 6, wide; class 7, wide; "
        "and 2 more). A class in no phase"
    ) in report, report
    assert (
        unplaced_classes_line(
            SimpleNamespace(label_to_name=names, phase_label_ids=[list(names)]), 1
        )
        is None
    )


if __name__ == "__main__":
    test_exemplar_memory_of_both_kinds()
    test_draw_of_the_current_phase()
    test_label_csv_in_the_form_of_audioset()
    test_missing_ontology_or_segment_csv_stops()
    test_ontology_or_segment_csv_of_no_use_stops()
    test_phase_dataset_of_each_split()
    test_fitting_set()
    test_decoding_one_triple()
    test_synthetic_corpus()
    test_segment_csv_in_both_dialects()
    test_subset_pairs_under_every_wav_name_form()
    test_classes_in_no_phase_are_reported()
    print(
        "data OK: both exemplar memories, a segment csv with and without spaces and comment "
        "rows, the phase dataset of each split, the fitting set, the decoding of one triple, "
        "the generated corpus, the evaluation subset under every wav name form, and the "
        "report of classes that no phase holds"
    )
