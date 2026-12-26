"""The small per-class evaluation subset the embedding-space analyses draw on (Figure 4).

Given the raw media roots the module pairs every eval image with its wav by the clip id,
read from the file names and the segment csv as the dataset reads them
(:mod:`alphawise.data.clip_files`), buckets the pairs by ontology class name, and draws a
capped sample per requested class plus one background pair per class that was not requested.

Two properties differ from the run behind the paper's Figure 4, and the provenance notes
of ``experiments/paper/artifacts/embedding_tsne.yaml`` record the first:

* the per-class draw is seeded. ``random.seed(seed)`` is called immediately before it
  (default 42), whereas the paper's run shuffled with the unseeded global ``random``
  module;
* a requested class that the pool cannot supply is an error instead of a warning, because
  silently dropping one shifts every later class onto the wrong color.

The module is pure path and csv work. It needs neither torch nor the audio stack, so a
subset can be drawn (or a recorded one replayed) on any machine that can read the media.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Dict, Sequence, Tuple

from ..data.clip_files import (
    build_wav_lookup,
    extract_yt_id,
    read_ontology,
    read_segments,
    report_skipped_wavs,
)
from ..utils.checks import FileNotFoundStop, ValueStop, check_not_replacing

#: One usable sample: its image path and its wav path, matched by YouTube id.
Pair = Tuple[str, str]

DEFAULT_SEED = 42


@dataclass(frozen=True)
class EvalSubset:
    """The drawn subset. ``classes`` keeps the requested order, which fixes the palette."""

    classes: Tuple[str, ...]
    samples: Dict[str, Tuple[Pair, ...]]  # class name -> its drawn (image, wav) pairs
    background: Tuple[Pair, ...]  # one pair per class outside ``classes``


def _class_pools(
    img_root: str | Path, wav_root: str | Path, meta_csv: str | Path, ont_path: str | Path
) -> Dict[str, list]:
    """Return every usable (image, wav) pair of the eval split, bucketed by class name.

    A pair is usable when the image's YouTube id has both a wav and a metadata row. A
    multi-label clip is placed in every one of its classes.
    """
    label_to_name = read_ontology(ont_path)
    id_to_wav, skipped = build_wav_lookup(sorted(glob(str(Path(wav_root) / "*.wav"))))
    report_skipped_wavs(wav_root, skipped)
    images = sorted(glob(str(Path(img_root) / "*.jpg")))
    found = id_to_wav.keys() & {extract_yt_id(image) for image in images}
    id_to_labels = read_segments(meta_csv, found)

    pools: Dict[str, list] = defaultdict(list)
    for image_path in images:
        yt_id = extract_yt_id(image_path)
        if yt_id not in id_to_labels or yt_id not in id_to_wav:
            continue
        for label_id in id_to_labels[yt_id]:
            if label_id in label_to_name:
                pools[label_to_name[label_id]].append((image_path, id_to_wav[yt_id]))
    if not pools:
        raise FileNotFoundStop(
            f"no usable (image, wav) pairs under {img_root} / {wav_root}; "
            "point the roots at the eval split"
        )
    return pools


def _read_manifest(path: Path) -> EvalSubset:
    try:
        recorded = json.loads(path.read_text())
        return EvalSubset(
            classes=tuple(recorded["classes"]),
            samples={
                cls: tuple(tuple(pair) for pair in pairs)
                for cls, pairs in recorded["samples"].items()
            },
            background=tuple(tuple(pair) for pair in recorded["background"]),
        )
    except (ValueError, TypeError, KeyError):  # not JSON, or JSON of another shape
        raise ValueStop(
            f"the manifest cannot be read as the record of a draw: {path}. Name the file of an "
            f"earlier run to repeat its draw, or a path that does not exist yet to record this one."
        ) from None


def _write_manifest(path: Path, subset: EvalSubset, seed: int, samples_per_class: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "seed": seed,
                "samples_per_class": samples_per_class,
                "classes": list(subset.classes),
                "samples": {
                    cls: [list(pair) for pair in pairs] for cls, pairs in subset.samples.items()
                },
                "background": [list(pair) for pair in subset.background],
            },
            indent=1,
        )
    )


def build_eval_subset(
    img_root: str | Path,
    wav_root: str | Path,
    meta_csv: str | Path,
    ont_path: str | Path,
    *,
    samples_per_class: int = 25,
    explicit_classes: Sequence[str] | None = None,
    with_background: bool = False,
    seed: int = DEFAULT_SEED,
    manifest: str | Path | None = None,
) -> EvalSubset:
    """Draw (or replay) the per-class evaluation subset.

    ``samples_per_class`` is a cap, not a count. A class supplies at most that many
    pairs, and all of its pairs when it has fewer. The classes are the caller's
    ``explicit_classes``, in their given order. A requested class must reach the
    eligibility floor of ``max(samples_per_class // 3, 3)`` usable pairs.

    With ``with_background``, one pair is drawn per unselected class that has any
    usable pair, from a dedicated ``random.Random(seed + 1)`` stream over the classes
    in sorted order.

    ``manifest`` decouples the draw from the media. An existing manifest is replayed
    verbatim (nothing is globbed, nothing is seeded), and a missing one is written after
    the draw, so that the run that produced a figure leaves its subset behind. A folder at the
    path of the manifest raises a ``FileExistsStop`` before the draw.
    """
    if manifest is not None:
        check_not_replacing(
            manifest, True, "the manifest of this draw", "name another path for the manifest"
        )
        if Path(manifest).is_file():
            return _read_manifest(Path(manifest))

    if not explicit_classes:
        raise ValueError("explicit_classes must name at least one class")

    pools = _class_pools(img_root, wav_root, meta_csv, ont_path)

    floor = max(samples_per_class // 3, 3)
    short = [
        f"{cls} ({len(pools.get(cls, ()))} < {floor})"
        for cls in explicit_classes
        if len(pools.get(cls, ())) < floor
    ]
    if short:
        raise ValueStop(
            f"requested class(es) below the {floor}-pair eligibility floor: {short}. "
            f"A count of 0 means that the name is not in the ontology {ont_path}, for instance "
            "because a comma list split a name that holds a comma, or that the corpus holds no "
            "usable pair of the class. Name classes that the ontology lists and that have at "
            f"least {floor} usable pairs, since dropping one silently would shift every later "
            "class onto the wrong color."
        )

    # The draw shuffles with the global RNG, so it is seeded immediately before the
    # shuffles it feeds.
    random.seed(seed)
    samples = {}
    for cls in explicit_classes:
        pairs = list(pools[cls])
        random.shuffle(pairs)
        samples[cls] = tuple(pairs[:samples_per_class])

    background: Tuple[Pair, ...] = ()
    if with_background:
        selected = set(explicit_classes)
        background_rng = random.Random(seed + 1)
        background = tuple(
            background_rng.choice(pools[cls]) for cls in sorted(pools) if cls not in selected
        )

    subset = EvalSubset(classes=tuple(explicit_classes), samples=samples, background=background)
    if manifest is not None:
        _write_manifest(Path(manifest), subset, seed, samples_per_class)
    return subset
