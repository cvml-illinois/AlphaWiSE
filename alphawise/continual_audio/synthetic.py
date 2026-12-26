"""A generated UrbanSound8K-shaped corpus, so the pipeline can be checked without the data.

The corpus has four classes, five folds, and a few one-second tones per class and fold, in the
exact layout ``datasets.read_urbansound8k`` parses:
``audio/fold<k>/<fsID>-<classID>-0-<take>.wav`` and ``metadata/UrbanSound8K.csv`` with the
official columns. Each class has its own frequency and every clip a small seeded jitter, so
train and test clips differ and a model that trains at all separates the classes. One second
keeps the corpus small and exercises the padding path. Numbers on it are not results. The
corpus is written only into a folder that is new, empty, or left by an earlier smoke run
(:func:`alphawise.continual_clip.stages.claim_smoke_folder`), never over the metadata file
and among the clips of the user's own corpus.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from ..continual_clip.stages import claim_smoke_folder
from ..data.synthetic import write_wav

CLASSES = ("dog_bark", "siren", "drilling", "street_music")
FOLDS = 5
URBANSOUND8K_COLUMNS = (
    "slice_file_name",
    "fsID",
    "start",
    "end",
    "salience",
    "fold",
    "classID",
    "class",
)


def make_corpus(data_root: str | Path, *, per_fold: int = 2, seed: int = 42) -> Path:
    """Write ``<data_root>/urbansound8k/UrbanSound8K`` and return it."""
    base = Path(data_root) / "urbansound8k" / "UrbanSound8K"
    claim_smoke_folder(base, "data_root")
    (base / "metadata").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = []
    source = 100000
    for target, category in enumerate(CLASSES):
        frequency = 220.0 * 2 ** (target / 2)
        for fold in range(1, FOLDS + 1):
            (base / "audio" / f"fold{fold}").mkdir(parents=True, exist_ok=True)
            for take in range(per_fold):
                source += 1
                filename = f"{source}-{target}-0-{take}.wav"
                write_wav(
                    base / "audio" / f"fold{fold}" / filename,
                    frequency * rng.uniform(0.98, 1.02),
                    phase=rng.uniform(0.0, 2.0 * math.pi),
                )
                rows.append((filename, source, 0.0, 1.0, 1, fold, target, category))
    with open(base / "metadata" / "UrbanSound8K.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(URBANSOUND8K_COLUMNS)
        writer.writerows(rows)
    print(f"wrote the smoke corpus under {base}", flush=True)
    return base
