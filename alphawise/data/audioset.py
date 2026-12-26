"""AudioSet as a continual-learning corpus.

One dataset covers every configuration of the protocol: forward or reverse class order,
train or eval split, any phase index, any exemplar budget, exemplars on or off. The
exemplar budget is a plain number, so 840 (the paper setting) and any larger budget are
the same code path with a different value.

Three orderings are load-bearing and must not be "tidied":

* images and wavs are enumerated with `sorted(glob(...))`, and the unbalanced exemplar
  path slices each previous phase's list in exactly that order;
* the balanced path sorts every label bucket with `sort(key=str)` before slicing;
* exemplars are appended after the current phase's samples, and `length` truncates the
  combined list.
"""

from collections import defaultdict
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Container, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchvision
from PIL import Image

from ..utils.transforms import (
    RandomCrop,
    RandomFlip,
    RandomNoise,
    RandomPadding,
    RandomScale,
    ToTensor1D,
)
from ..utils import dist
from ..utils.checks import FileNotFoundStop, ValueStop
from .clip_files import (
    build_wav_lookup,
    extract_yt_id,
    read_ontology,
    read_segments,
    report_skipped_wavs,
)
from .roots import SPLITS, DataRoots, read_listed_file, read_phase_classes

if TYPE_CHECKING:
    from .fusion_memory import FusionMemoryAudioSet

CLASSES_PER_PHASE = 79
SAMPLE_RATE = 44100
WAV_SCALE = 32768.0
WAV_OUT_LEN = 220500
CLASS_ORDERS = ("forward", "reverse")
# The evaluation candidate pool. "per_phase" scores each phase against its own ~79
# classes, which is the published protocol. "cumulative" scores against every class seen
# so far, a different protocol that gives different numbers.
POOLS = ("per_phase", "cumulative")
#: How many of the classes outside every phase the report names before it counts the rest.
UNPLACED_CLASSES_NAMED = 5

# A sample: image path, wav path, the names of its labels inside the allowed pool.
Triple = Tuple[str, str, List[str]]


def read_clip_list(path: str | Path) -> frozenset:
    """Return the clip ids of a clip list file, which lists one id per line."""
    lines = read_listed_file(path, "the clip list", "data.train_clips").splitlines()
    return frozenset(line.strip() for line in lines if line.strip())


def phase_label_ids(
    label_ids: Sequence[str],
    *,
    class_order: str = "forward",
    classes_per_phase: int = CLASSES_PER_PHASE,
    phase_classes: Optional[Path] = None,
) -> List[List[str]]:
    """Return the label ids of every phase, indexed by phase number. Every training set,
    exemplar memory, fitting set, and evaluation pool is drawn from this one partition.

    Without ``phase_classes`` the ontology splits into consecutive phases of
    ``classes_per_phase`` labels, and a trailing remainder of fewer labels is dropped. With
    it, the phases are the lines of that file (:func:`alphawise.data.roots.read_phase_classes`),
    phase 0 first, and an id that is not in the ontology raises a ``ValueStop``. Reverse
    class order reads the phases last to first in both cases, so that phase 0 of a reverse
    run trains on the last one. With the 632-class ontology every phase then has the same
    class set as when the label list is reversed before partitioning.
    """
    if class_order not in CLASS_ORDERS:
        raise ValueStop(f"class_order must be one of {CLASS_ORDERS}, got {class_order!r}")
    if phase_classes is None:
        phases = [
            list(label_ids[i * classes_per_phase : (i + 1) * classes_per_phase])
            for i in range(len(label_ids) // classes_per_phase)
        ]
    else:
        phases = read_phase_classes(phase_classes)
        unknown = sorted({label for classes in phases for label in classes} - set(label_ids))
        if unknown:
            raise ValueStop(
                f"{phase_classes} names {len(unknown)} ids that are not in the "
                f"ontology, for example {unknown[:3]}"
            )
    return phases if class_order == "forward" else phases[::-1]


def unplaced_classes_line(dataset: "ContinualAudioSet", num_phases: int) -> Optional[str]:
    """Return one line on the classes of the ontology that none of the ``num_phases`` phases
    of a protocol holds, or None when every class is in a phase.

    Such classes are never trained and never evaluated. A protocol shorter than the ontology
    is a legitimate choice, so the line only reports and no error is raised.
    """
    phases = dataset.phase_label_ids[:num_phases]
    placed = {label for classes in phases for label in classes}
    outside = [name for label, name in dataset.label_to_name.items() if label not in placed]
    if not outside:
        return None
    rest = len(outside) - UNPLACED_CLASSES_NAMED
    named = "; ".join(outside[:UNPLACED_CLASSES_NAMED]) + (f"; and {rest} more" if rest > 0 else "")
    return (
        f"note: the {len(phases)} phase(s) of this protocol hold {len(placed)} of the "
        f"{len(dataset.label_to_name)} classes of the ontology; in no phase: {len(outside)} "
        f"({named}). A class in no phase is never trained and never evaluated. To place it, "
        f"change continual.classes_per_phase or continual.num_phases, or name the classes "
        f"of every phase in a continual.phase_classes file."
    )


def clip_count(dataset: "ContinualAudioSet | FusionMemoryAudioSet") -> str:
    """Return a phrase that states how many clips ``dataset`` was drawn from, against the clip
    list of its split. Any dataset with ``clips_found`` and ``clips_listed`` is accepted."""
    if dataset.clips_listed is None:
        return f"from all {dataset.clips_found} clips found (no clip list)"
    return f"from {dataset.clips_found} of the {dataset.clips_listed} listed clips"


def check_phase(phases: Sequence[List[str]], phase: int) -> None:
    """Raise a ``ValueStop`` if ``phase`` is not a phase of the partition, in place of the
    index error that would otherwise follow."""
    if 0 <= phase < len(phases):
        return
    sizes = sorted({len(classes) for classes in phases}) or [0]
    size = str(sizes[0]) if len(sizes) == 1 else f"{sizes[0]} to {sizes[-1]}"
    raise ValueStop(
        f"phase {phase} is outside the class partition: the ontology splits into "
        f"{len(phases)} phases of {size} classes, numbered from 0 (continual.classes_per_phase, "
        f"or the lines of continual.phase_classes), and continual.num_phases must not exceed "
        f"that count"
    )


def build_exemplars(
    previous_phase_triples: Sequence[List[Triple]], memory_size: int, *, balancing: bool = False
) -> List[Triple]:
    """Fill the exemplar memory from the phases already seen, nearest phase first.

    Unbalanced: each previous phase contributes its first `memory_size // n_phases`
    samples in sorted-glob order. Balanced: samples are pooled across phases into
    per-label buckets, each bucket sorted by its string form, and every label gets an even
    quota, topped up two at a time round-robin until fewer than two slots of the budget
    remain or no bucket has two samples left.
    """
    n_phases = len(previous_phase_triples)
    if n_phases == 0:
        return []
    if not balancing:
        quota = memory_size // n_phases
        return [t for phase in previous_phase_triples for t in phase[:quota]]

    buckets: Dict[str, List[Triple]] = {}
    total_labels = 0
    for phase_triples in previous_phase_triples:
        phase_buckets = defaultdict(list)
        for triple in phase_triples:
            phase_buckets[triple[2][0]].append(triple)
        for bucket in phase_buckets.values():
            bucket.sort(key=str)
        total_labels += len(phase_buckets)
        buckets.update(phase_buckets)
    # No previous phase has a triplet, as when no listed clip is on disk. The memory is then
    # empty, and the caller's check of an empty set reports it.
    if not total_labels:
        return []

    # Even quotas keep the memory splittable into pairs, which the top-up below relies on.
    per_label_quota = (memory_size // total_labels) & ~1
    exemplars: List[Triple] = []
    taken: Dict[str, int] = {}
    for label, bucket in buckets.items():
        take = min(per_label_quota, len(bucket)) & ~1
        exemplars.extend(bucket[:take])
        taken[label] = take

    remaining = memory_size - len(exemplars)
    while remaining >= 2:
        progressed = False
        for label, bucket in buckets.items():
            if remaining < 2:
                break
            start = taken[label]
            if start + 1 < len(bucket):
                exemplars.extend(bucket[start : start + 2])
                taken[label] += 2
                remaining -= 2
                progressed = True
        if not progressed:
            break
    return exemplars


@dataclass(frozen=True)
class Corpus:
    """One split read off disk: the image list, the lookups from clip id to wav, from clip id to
    label ids, and from label id to class name, and how many clips were found against the
    split's clip list."""

    images: List[str]
    id_to_wav: Dict[str, str]
    id_to_labels: Dict[str, List[str]]
    label_to_name: Dict[str, str]
    #: Clips with both an image and a wav, among the listed clips when there is a list.
    clips_found: int
    #: The number of ids in the split's clip list, None without one.
    clips_listed: Optional[int]

    @classmethod
    def load(cls, roots: DataRoots) -> "Corpus":
        """Read one split off disk, with the image list in the sorted-glob order everything
        downstream slices in.

        With a clip list only the images of listed clips are kept, so the phases, the
        exemplar memory, and the fitting set all draw from the listed clips alone. The method
        raises FileNotFoundError when either directory is empty rather than returning a corpus
        that yields no triplets, which is otherwise only noticed at the first batch.
        """
        images = sorted(glob(str(Path(roots.images) / "*.jpg")))
        wavs = sorted(glob(str(Path(roots.wavs) / "*.wav")))
        for paths, root, kind, key, variable in (
            (images, roots.images, "*.jpg", "img_root", "IMG"),
            (wavs, roots.wavs, "*.wav", "wav_root", "WAV"),
        ):
            if not paths:
                raise FileNotFoundStop(
                    f"no {kind} under {root}. Only {kind} files directly in that folder are "
                    f"read. Point data.train.{key} or data.eval.{key}, whichever split is read, "
                    f"at the folder that holds them, or set AUDIOSET_TRAIN_{variable} or "
                    f"AUDIOSET_EVAL_{variable}."
                )
        clips_listed = None
        if roots.clip_list is not None:
            listed = read_clip_list(roots.clip_list)
            images = [image for image in images if extract_yt_id(image) in listed]
            clips_listed = len(listed)
        id_to_wav, skipped = build_wav_lookup(wavs)
        if dist.is_master():
            report_skipped_wavs(roots.wavs, skipped)
        found = id_to_wav.keys() & {extract_yt_id(image) for image in images}
        return cls(
            images=images,
            id_to_wav=id_to_wav,
            id_to_labels=read_segments(roots.meta_csv, found),
            label_to_name=read_ontology(roots.ontology),
            clips_found=len(found),
            clips_listed=clips_listed,
        )

    def triples(self, allowed_label_ids: Container[str]) -> List[Triple]:
        """Return a triplet for each image with a wav, a metadata row, and an allowed label."""
        out: List[Triple] = []
        for image in self.images:
            yt_id = extract_yt_id(image)
            if yt_id not in self.id_to_labels or yt_id not in self.id_to_wav:
                continue
            names = [
                self.label_to_name[label]
                for label in self.id_to_labels[yt_id]
                if label in allowed_label_ids
            ]
            if names:
                out.append((image, self.id_to_wav[yt_id], names))
        return out


def image_transforms() -> torchvision.transforms.Compose:
    """Return CLIP's own preprocessing: bicubic resize to 224, center crop, CLIP normalization.

    Images are never augmented, on either split, so the same file yields the same pixels
    during training and evaluation.
    """
    return torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize(
                224, interpolation=torchvision.transforms.InterpolationMode.BICUBIC
            ),
            torchvision.transforms.CenterCrop(224),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
            ),
        ]
    )


def audio_transforms(*, augment: bool) -> torchvision.transforms.Compose:
    """Return a pipeline that yields a fixed 220500-sample waveform, five seconds at 44.1 kHz.

    With `augment` the clip reaches that length by a random pad or crop and is also flipped,
    rescaled, and noised at random. Without it, padding and cropping are centered and nothing
    else is applied, so evaluation is deterministic.
    """
    if augment:
        return torchvision.transforms.Compose(
            [
                ToTensor1D(),
                RandomFlip(p=0.5),
                RandomScale(max_scale=1.50),
                RandomPadding(out_len=WAV_OUT_LEN),
                RandomCrop(out_len=WAV_OUT_LEN),
                RandomNoise(snr_min_db=10.0, snr_max_db=120.0, p=0.25),
            ]
        )
    return torchvision.transforms.Compose(
        [
            ToTensor1D(),
            RandomPadding(out_len=WAV_OUT_LEN, train=False),
            RandomCrop(out_len=WAV_OUT_LEN, train=False),
        ]
    )


def load_triple(
    triple: Triple,
    image_transform: Callable[[Image.Image], torch.Tensor],
    audio_transform: Callable[[np.ndarray], torch.Tensor],
) -> Tuple[torch.Tensor | np.ndarray, torch.Tensor, List[str]]:
    """Decode one triplet into (audio tensor, image tensor, label names)."""
    # Imported here so the sampling logic stays importable without the audio stack.
    import librosa

    image_path, wav_path, text = triple
    wav, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    if wav.ndim == 1:
        wav = wav[:, np.newaxis]
    wav = (wav.T * WAV_SCALE).astype(np.float32)
    try:
        # The transform takes the array and returns a tensor.
        wav = audio_transform(wav)  # type: ignore[assignment]
    except IndexError:
        # A handful of clips decode to zero samples, which the padding transform cannot
        # index. The empty array is returned for collate_batch to drop. The transform still
        # runs first, so a seeded run draws the same random numbers either way. Any other
        # failure is a real error and propagates.
        if wav.shape[-1] != 0:
            raise
        print(f"skipping {wav_path}: it decodes to zero samples", flush=True)
    return wav, image_transform(Image.open(image_path).convert("RGB")), text


def collate_batch(batch: Sequence[tuple]) -> List[list]:
    """Transpose a batch into per-field lists, dropping clips whose audio failed to decode.

    The function works for both the 3-tuple and the 4-tuple (exemplar-flag) item layout.
    """
    batch = [item for item in batch if getattr(item[0], "shape", (0,))[-1] > 0]
    if not batch:
        raise RuntimeError("collate_batch: every clip in the batch failed to decode")
    return [list(field) for field in zip(*batch)]


class ContinualAudioSet(torch.utils.data.Dataset):
    """One phase of the continual AudioSet protocol.

    ``clips_found`` and ``clips_listed`` repeat the counts of :class:`Corpus`.
    ``label_to_name`` holds the class names of the ontology by label id and
    ``phase_label_ids`` the label ids of every phase. :func:`unplaced_classes_line` reads
    both.

    Args:
        roots: locations of the split's images, wavs, csv, and ontology, and its clip list.
        phase: phase number. 0 is the bootstrap phase (no exemplars).
        split: "train" adds augmentation and replay. "eval" scores against a candidate
            pool and never injects exemplars.
        class_order: "forward" or "reverse". It selects which classes of the ontology a
            phase trains on, nothing else.
        memory_size: exemplar budget. 840 is the paper setting, and any other value is the
            same code path.
        include_exemplars: append the exemplar memory to the phase's samples. The memory is
            built either way and stays available as `.exemplars`.
        balancing: pool the memory per label instead of taking each phase's first slice.
        pool: eval only. "per_phase" scores against the current phase's 79 classes, which
            is the published protocol. "cumulative" scores against every class seen so far,
            a different protocol that gives different numbers.
        emit_exemplar_flag: yield 4-tuples ending in an is-exemplar bool, for the
            distillation methods that treat replayed samples differently.
        augment: audio augmentation, defaulting to the split's choice. It is a separate
            argument so that the training corpus can be read with deterministic transforms,
            a combination that the split alone cannot express.
        length: truncate the assembled sample list, after exemplars were appended.
        classes_per_phase: classes per phase. At 79 the 632-class ontology splits into the
            bootstrap phase plus the seven incremental phases of the protocol. The roots'
            ``phase_classes`` file, when there is one, replaces this partition.
        corpus: the corpus at ``roots``, for a caller that builds several phases of it from
            one read. By default it is read off disk.
    """

    def __init__(
        self,
        roots: DataRoots,
        phase: int,
        *,
        split: str = "train",
        augment: Optional[bool] = None,
        class_order: str = "forward",
        memory_size: int = 840,
        include_exemplars: bool = True,
        balancing: bool = False,
        pool: str = "per_phase",
        emit_exemplar_flag: bool = False,
        length: Optional[int] = None,
        classes_per_phase: int = CLASSES_PER_PHASE,
        corpus: Optional[Corpus] = None,
    ):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if pool not in POOLS:
            raise ValueError(f"pool must be one of {POOLS}, got {pool!r}")

        if corpus is None:
            corpus = Corpus.load(roots)
        self.clips_found, self.clips_listed = corpus.clips_found, corpus.clips_listed
        phases = phase_label_ids(
            list(corpus.label_to_name),
            class_order=class_order,
            classes_per_phase=classes_per_phase,
            phase_classes=roots.phase_classes,
        )
        check_phase(phases, phase)
        self.label_to_name, self.phase_label_ids = corpus.label_to_name, phases
        if split == "eval" and pool == "cumulative":
            allowed = {label for i in range(phase, -1, -1) for label in phases[i]}
        else:
            allowed = set(phases[phase])

        # Training reads out of the full label vocabulary. Evaluation retrieves against
        # the phase's candidate pool only, which defines the per-phase protocol.
        text_label_ids = sorted(corpus.label_to_name) if split == "train" else sorted(allowed)
        self.text_classes = [corpus.label_to_name[label] for label in text_label_ids]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.text_classes)}
        self.idx_to_class = dict(enumerate(self.text_classes))

        self.samples = corpus.triples(allowed)
        self.exemplars: List[Triple] = []
        if split == "train" and phase:
            previous = [corpus.triples(set(phases[i])) for i in range(phase - 1, -1, -1)]
            self.exemplars = build_exemplars(previous, memory_size, balancing=balancing)
            if include_exemplars:
                self.samples.extend(self.exemplars)
        if length:
            self.samples = self.samples[:length]

        self._exemplar_images = None
        if emit_exemplar_flag:
            self._exemplar_images = {image for image, _, _ in self.exemplars}
        self.image_transforms = image_transforms()
        self.audio_transforms = audio_transforms(
            augment=(split == "train") if augment is None else augment
        )

    def __getitem__(self, idx: int) -> tuple:
        triple = self.samples[idx]
        item = load_triple(triple, self.image_transforms, self.audio_transforms)
        if self._exemplar_images is None:
            return item
        return (*item, triple[0] in self._exemplar_images)

    def __len__(self) -> int:
        return len(self.samples)
