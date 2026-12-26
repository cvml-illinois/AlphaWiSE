"""A generated four-class corpus in the ImageNet-R layout, so the pipeline runs offline.

The smoke run needs the ImageNet-R layout under ``data_root`` and nothing else: the class
folders ``imagenet-r/imagenet-r/<wnid>/*.jpg`` and the class list ``imagenet-r/wnid_to_name.txt``,
here for four ImageNet-R classes. The tiny CLIP comes from
:func:`alphawise.continual_clip.synthetic.make_tiny_clip_checkpoint`. Solid-color images and
a random backbone put every number at chance, so the run checks only that the stages connect.
The corpus is written only into a folder that is new, empty, or left by an earlier smoke run
(:func:`alphawise.continual_clip.stages.claim_smoke_folder`), never among the user's own
images.
"""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image

from ..continual_clip.stages import claim_smoke_folder

#: Four ImageNet-R classes, two tasks of two in the smoke run.
SMOKE_CLASSES = (
    ("n01443537", "goldfish"),
    ("n01484850", "great white shark"),
    ("n01494475", "hammerhead shark"),
    ("n01498041", "stingray"),
)


def make_corpus(root: str | Path, *, n_per_class: int = 30, size: int = 48, seed: int = 42) -> Path:
    """Write ``n_per_class`` solid-color jpgs per smoke class and the class list under
    ``<root>/imagenet-r``."""
    base = Path(root) / "imagenet-r"
    claim_smoke_folder(base, "data_root")
    folder = base / "imagenet-r"
    rng = random.Random(seed)
    for wnid, _ in SMOKE_CLASSES:
        (folder / wnid).mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            color = tuple(rng.randrange(256) for _ in range(3))
            Image.new("RGB", (size, size), color).save(folder / wnid / f"{i}.jpg")
    (base / "wnid_to_name.txt").write_text(
        "".join(f"{wnid}\t{name}\n" for wnid, name in SMOKE_CLASSES)
    )
    return folder
