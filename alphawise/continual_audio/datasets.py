"""UrbanSound8K as a class-incremental audio benchmark, after PACE.

The protocol is that of PACE (Li, Zhou, and Wang, "PACE: Pretrained Audio Continual Learning",
ICLR 2026). UrbanSound8K's 10 classes are learned in 5 sessions of 2. The class order is one
permutation of the sorted class names drawn from the config seed and recorded in the output
directory. Train and test are split by the folds the corpus ships. The benchmark trains on
folds 1 to 8 and tests on folds 9 and 10. The rule is a lookup, never a draw.

The data layout under ``data_root`` is that of the official archive:

    urbansound8k/UrbanSound8K/audio/fold*/*.wav and metadata/UrbanSound8K.csv

Every clip is decoded with librosa at the paper's 44.1 kHz, scaled to the 16-bit range, and
brought to the paper's fixed 220500 samples (five seconds) by the transforms of
``alphawise.data.audioset``: centered pad or crop for evaluation and fitting, the random
pad, crop, flip, scale, and noise pipeline for training. UrbanSound8K clips are at most four
seconds and are padded.

A sample is the paper's triplet ``(image, wav, [text])`` with ``None`` in the image slot
and the prompt ``"a sound of a {class name}."`` as the text, so the paper's
``collate_batch``, coefficient fitter, and audio-to-text ranking apply unchanged.
"""

from __future__ import annotations

import csv
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..continual_clip.memory import balanced_quota
from ..continual_clip.stages import check_class_order, record_class_order
from ..data.audioset import SAMPLE_RATE, WAV_SCALE, audio_transforms, collate_batch
from ..utils.checks import FileNotFoundStop, ValueStop
from ..utils.seed import worker_init_fn

AudioTriple = Tuple[None, str, List[str]]

PROMPT = "a sound of a {}."


def prompt_of(class_name: str) -> str:
    """Return the class prompt. The corpora spell multi-word names with underscores."""
    return PROMPT.format(class_name.replace("_", " "))


@dataclass(frozen=True)
class Clip:
    path: str
    label: str
    fold: int


def read_urbansound8k(root: Path) -> List[Clip]:
    base = root / "urbansound8k" / "UrbanSound8K"
    metadata = base / "metadata" / "UrbanSound8K.csv"
    if not metadata.is_file():
        raise FileNotFoundStop(
            f"UrbanSound8K not found: expected {metadata} and the audio under "
            f"{base / 'audio'}/fold<N>. Unpack UrbanSound8K.tar.gz in "
            f"{root / 'urbansound8k'}, or read it from another folder with --set "
            f"data_root=<folder that holds urbansound8k/>."
        )
    with open(metadata, newline="") as handle:
        return [
            Clip(
                str(base / "audio" / f"fold{row['fold']}" / row["slice_file_name"]),
                row["class"],
                int(row["fold"]),
            )
            for row in csv.DictReader(handle)
        ]


@dataclass(frozen=True)
class Benchmark:
    reader: Callable[[Path], List[Clip]]
    classes_per_session: int
    train_folds: frozenset
    test_folds: frozenset


BENCHMARKS: Dict[str, Benchmark] = {
    "urbansound8k": Benchmark(read_urbansound8k, 2, frozenset(range(1, 9)), frozenset({9, 10})),
    # The generated smoke corpus: the UrbanSound8K layout with four classes and five folds,
    # two sessions of two.
    "smoke": Benchmark(read_urbansound8k, 2, frozenset({1, 2, 3, 4}), frozenset({5})),
}

#: The corpora whose clips outside the fold lists this process has reported. Every stage
#: builds its own plan, and the line is printed once.
_REPORTED_UNREAD: Set[Tuple[str, str]] = set()


def _folds(folds: Iterable[int]) -> str:
    return ", ".join(str(fold) for fold in sorted(folds))


def report_unread_clips(benchmark: str, data_root: str | Path, clips: Sequence[Clip]) -> None:
    """Print one line when clips lie in a fold that the benchmark reads neither for training
    nor for testing. Holding folds out is a legitimate use, so no error is raised."""
    spec = BENCHMARKS[benchmark]
    unread = [clip.fold for clip in clips if clip.fold not in spec.train_folds | spec.test_folds]
    if not unread or (benchmark, str(data_root)) in _REPORTED_UNREAD:
        return
    _REPORTED_UNREAD.add((benchmark, str(data_root)))
    print(
        f"note: {len(unread)} of the {len(clips)} clips under {data_root} lie in fold(s) "
        f"{_folds(set(unread))}, which benchmark {benchmark!r} reads neither for training "
        f"(folds {_folds(spec.train_folds)}) nor for testing (folds "
        f"{_folds(spec.test_folds)}); they are never trained on and never scored. Give a "
        f"clip one of those folds in the metadata file to have it read.",
        flush=True,
    )


def check_clips(clips: Sequence[Clip]) -> None:
    """Raise a ``FileNotFoundStop`` that counts the wavs of ``clips`` that are not on disk and
    names the first one. The error of a loader's worker that decodes such a wav names no file.
    Each fold folder is listed once, instead of a look at every wav."""
    folders = {Path(clip.path).parent for clip in clips}
    found = {
        entry.path
        for folder in folders
        if folder.is_dir()
        for entry in os.scandir(folder)
        if entry.is_file()
    }
    missing = [clip.path for clip in clips if clip.path not in found]
    if missing:
        raise FileNotFoundStop(
            f"{len(missing)} of the {len(clips)} wavs that the benchmark reads are not there, the "
            f"first of them {missing[0]}. Unpack the audio of the corpus again, or take the rows "
            f"of the missing wavs out of the metadata file."
        )


def balanced_draw(
    by_label: Dict[str, Sequence[AudioTriple]], budget: int, seed: int
) -> List[AudioTriple]:
    """Return ``budget`` clips spread evenly over the labels, the remainder one per label in order.

    Each label's clips are permuted once by a seed private to that label and a draw takes
    a prefix of that permutation, so the draws of successive sessions overlap as far as
    their quotas allow instead of resampling. A label with fewer clips than its quota
    contributes what it has.
    """
    labels = list(by_label)
    if not labels:
        return []
    drawn: List[AudioTriple] = []
    for label, quota in zip(labels, balanced_quota(budget, len(labels))):
        pool = list(by_label[label])
        random.Random(f"{seed}:{label}").shuffle(pool)
        drawn.extend(pool[:quota])
    return drawn


class SessionPlan:
    """The class order, the sessions, and the per-session clip lists of one benchmark."""

    def __init__(self, benchmark: str, data_root: str | Path, seed: int):
        if benchmark not in BENCHMARKS:
            raise ValueStop(
                f"benchmark is {benchmark!r}. It must be one of "
                f"{', '.join(BENCHMARKS)}, for example --set benchmark=urbansound8k."
            )
        spec = BENCHMARKS[benchmark]
        clips = spec.reader(Path(data_root))
        classes = sorted({clip.label for clip in clips})
        random.Random(seed).shuffle(classes)
        per = spec.classes_per_session
        if len(classes) % per:
            raise ValueStop(
                f"{len(classes)} classes do not split into sessions of {per}: benchmark "
                f"{benchmark!r} learns {per} classes per session, and {len(classes) % per} "
                f"of the classes under {data_root} would be in no session, never trained "
                f"and never evaluated. Give the corpus a class count that is a multiple of "
                f"{per}."
            )
        report_unread_clips(benchmark, data_root, clips)
        check_clips([c for c in clips if c.fold in spec.train_folds | spec.test_folds])
        self.benchmark = benchmark
        self.seed = seed
        self.sessions: List[List[str]] = [
            classes[i * per : (i + 1) * per] for i in range(len(classes) // per)
        ]
        self._train: Dict[str, List[AudioTriple]] = defaultdict(list)
        self._test: Dict[str, List[AudioTriple]] = defaultdict(list)
        for clip in sorted(clips, key=lambda c: c.path):
            triple = (None, clip.path, [prompt_of(clip.label)])
            if clip.fold in spec.train_folds:
                self._train[clip.label].append(triple)
            elif clip.fold in spec.test_folds:
                self._test[clip.label].append(triple)

    @property
    def num_sessions(self) -> int:
        return len(self.sessions)

    def classes_seen(self, task: int) -> List[str]:
        return [name for session in self.sessions[:task] for name in session]

    def prompts_seen(self, task: int) -> List[str]:
        """Return the candidate pool after session ``task``, in class order."""
        return [prompt_of(name) for name in self.classes_seen(task)]

    def train_triples(self, task: int) -> List[AudioTriple]:
        return [t for name in self.sessions[task - 1] for t in self._train[name]]

    def test_triples(self, task: int) -> List[AudioTriple]:
        return [t for name in self.sessions[task - 1] for t in self._test[name]]

    def fitting_triples(
        self, task: int, memory_size: int, current_draw: int
    ) -> Tuple[List[AudioTriple], List[AudioTriple]]:
        """Return the exemplar memory of the sessions before ``task`` and the current session's
        draw, both class balanced and both from the training split."""
        memory = balanced_draw(
            {name: self._train[name] for name in self.classes_seen(task - 1)},
            memory_size,
            self.seed,
        )
        current = balanced_draw(
            {name: self._train[name] for name in self.sessions[task - 1]}, current_draw, self.seed
        )
        return memory, current

    def _split(self) -> dict:
        return {"benchmark": self.benchmark, "seed": self.seed, "sessions": self.sessions}

    def record(self, path: str | Path, replace: bool = False) -> None:
        """Write the class order, so that a results directory states the protocol it ran, or raise
        a ``ValueStop`` if the directory holds the record of another class order. ``replace`` is
        for the smoke run in its own folder."""
        record_class_order(path, self._split(), replace)

    def check_recorded(self, path: str | Path) -> None:
        """Raise a ``ValueStop`` if ``path`` records another class order than this plan's."""
        check_class_order(path, self._split())


def load_clip(path: str, transform: Callable[[np.ndarray], torch.Tensor]) -> torch.Tensor:
    """Load a waveform as the paper's ``(1, 220500)`` tensor, the wav branch of ``load_triple``."""
    # The import is local, as in alphawise.data.audioset, so that the split logic stays
    # importable without the audio stack.
    import librosa

    wav, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return transform((wav[np.newaxis, :] * WAV_SCALE).astype(np.float32))


class ClipDataset(torch.utils.data.Dataset):
    """Triplets as ``(audio, None, [prompt])`` items, plus the prompt pool the ranking reads.

    ``text_classes`` and ``class_to_idx`` are the two attributes
    :func:`alphawise.eval.retrieval.audio_to_text` reads off its dataset.
    """

    def __init__(self, triples: Sequence[AudioTriple], prompts: Sequence[str], *, augment: bool):
        self.samples = list(triples)
        self.text_classes = list(prompts)
        self.class_to_idx = {prompt: index for index, prompt in enumerate(self.text_classes)}
        self.transform = audio_transforms(augment=augment)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, None, List[str]]:
        _, path, text = self.samples[index]
        return load_clip(path, self.transform), None, text

    def __len__(self) -> int:
        return len(self.samples)


def make_loader(
    dataset: ClipDataset,
    batch_size: int,
    *,
    shuffle: bool,
    drop_last: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        collate_fn=collate_batch,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn(seed),
    )
