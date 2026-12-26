"""The dataset the AlphaWiSE interpolation coefficients are fitted on.

Fitting the coefficients differs from training an endpoint. The objective has to see the
old classes that the stability endpoint preserves and the new classes that the plastic
endpoint fits, in comparable amounts. This dataset therefore pairs the full balanced
exemplar memory with a class-balanced draw from the current phase, so a phase is never
dominated by whichever side happens to have more data on disk.

This is the fitting set of the paper's Section 4.1 and Appendix D. At the budget of 840
its sizes are fixed by arithmetic alone, 840 exemplars plus 840 // phase current-phase
samples:

    phase   1     2     3     4     5     6     7
    total   1680  1260  1120  1050  1008  980   960
"""

import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..utils.checks import ValueStop
from .audioset import (
    Corpus,
    CLASSES_PER_PHASE,
    Triple,
    audio_transforms,
    build_exemplars,
    check_phase,
    image_transforms,
    load_triple,
    phase_label_ids,
)
from .roots import DataRoots, no_triplet_message


def draw_current_phase(triples: List[Triple], target: int, *, balanced: bool) -> List[Triple]:
    """Draw `target` samples from the current phase, spread evenly over its labels if `balanced`.

    The balanced path buckets by primary label, shuffles each bucket, gives every label an
    equal quota, and then distributes the remainder one at a time, round-robin. The other path
    shuffles all samples and takes the first `target`. Both paths shuffle through the global
    `random` module, the stream the paper's fits drew from. `alphawise.utils.seed` seeds it
    when a run has to be repeatable.
    """
    if not balanced:
        pool = list(triples)
        random.shuffle(pool)
        return pool[: min(target, len(pool))]

    buckets: Dict[str, List[Triple]] = defaultdict(list)
    for triple in triples:
        buckets[triple[2][0]].append(triple)
    for bucket in buckets.values():
        random.shuffle(bucket)

    per_label_quota = target // len(buckets) if buckets else 0
    drawn: List[Triple] = []
    taken: Dict[str, int] = {}
    for label, bucket in buckets.items():
        take = min(per_label_quota, len(bucket))
        drawn.extend(bucket[:take])
        taken[label] = take

    remaining = target - len(drawn)
    while remaining > 0:
        progressed = False
        for label, bucket in buckets.items():
            if remaining <= 0:
                break
            start = taken[label]
            if start < len(bucket):
                drawn.append(bucket[start])
                taken[label] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return drawn


class FusionMemoryAudioSet(torch.utils.data.Dataset):
    """Exemplar memory plus a current-phase draw, for fitting the interpolation coefficients.

    The draw holds `memory_size // phase` current-phase samples, one previous phase's
    share of the memory. ``clips_found`` and ``clips_listed`` repeat the counts of
    :class:`Corpus`.

    Args:
        roots: locations of the split's images, wavs, csv, and ontology, and its clip list.
        phase: phase for which the coefficients are fitted.
        class_order: "forward" or "reverse", as in ContinualAudioSet.
        memory_size: exemplar budget, 840 in the paper.
        balancing: balance both the exemplar memory and the current-phase draw per label.
        split: "train" augments the audio, "eval" does not.
        augment: overrides the split's augmentation choice, so the training corpus can be
            read with deterministic transforms.
        classes_per_phase: classes per phase, as in ContinualAudioSet. It must
            match the value the phase's checkpoints were trained with.
    """

    def __init__(
        self,
        roots: DataRoots,
        phase: int,
        *,
        class_order: str = "forward",
        memory_size: int = 840,
        balancing: bool = True,
        split: str = "train",
        augment: Optional[bool] = None,
        classes_per_phase: int = CLASSES_PER_PHASE,
    ):
        corpus = Corpus.load(roots)
        self.clips_found, self.clips_listed = corpus.clips_found, corpus.clips_listed
        phases = phase_label_ids(
            list(corpus.label_to_name),
            class_order=class_order,
            classes_per_phase=classes_per_phase,
            phase_classes=roots.phase_classes,
        )
        check_phase(phases, phase)

        text_label_ids = sorted(corpus.label_to_name)
        self.text_classes = [corpus.label_to_name[label] for label in text_label_ids]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.text_classes)}
        self.idx_to_class = dict(enumerate(self.text_classes))

        previous = [corpus.triples(set(phases[i])) for i in range(phase - 1, -1, -1)]
        self.exemplars = build_exemplars(previous, memory_size, balancing=balancing)

        target = memory_size // phase if phase else len(self.exemplars)
        self.current_phase = draw_current_phase(
            corpus.triples(set(phases[phase])), target, balanced=balancing and bool(self.exemplars)
        )

        self.samples = self.exemplars + self.current_phase
        if not self.samples:
            raise ValueStop(no_triplet_message(roots, phase, "fitting", memory_size))
        self.image_transforms = image_transforms()
        self.audio_transforms = audio_transforms(
            augment=(split == "train") if augment is None else augment
        )

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor | np.ndarray, torch.Tensor, List[str]]:
        return load_triple(self.samples[idx], self.image_transforms, self.audio_transforms)

    def __len__(self) -> int:
        return len(self.samples)
