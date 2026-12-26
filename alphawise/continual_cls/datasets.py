"""The two class-incremental benchmarks and their task splits.

CIFAR-100 and ImageNet-R are the standard benchmarks of class-incremental learning with
pretrained backbones (L2P, DualPrompt, CODA-Prompt, MagMax, CoFiMA). The classes are permuted
once with the seed and cut into ``num_tasks`` tasks of equal size, and the model is trained on
the tasks in that order. CIFAR-100 keeps its official 50k/10k split. ImageNet-R has no split
of its own, so its 30k images are divided 80/20 into 24,000 train and 6,000 test with the
seed, as DualPrompt and MagMax do. Both reduce to the same record, image sources with an
integer label each and the class names those labels index, so everything downstream is
benchmark-agnostic. Image preprocessing is CLIP's, reused from
:func:`alphawise.continual_clip.datasets.image_transforms`.

The files on disk, relative to ``data_root``, are all read as plain files:

    cifar100/cifar-100-python/{train,test,meta}   the python pickles of the official release
    imagenet-r/imagenet-r/<wnid>/*.jpg            the 200 class folders of ImageNet-R
    imagenet-r/wnid_to_name.txt                   one "wnid<TAB>class name" line per class

Class names are the CIFAR-100 fine-label names with underscores turned into spaces (the
spelling CLIP publishes for CIFAR-100) and, for ImageNet-R, the names in ``wnid_to_name.txt``,
with labels in wnid order so the benchmark does not depend on that file's line order.
"""

from __future__ import annotations

import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..continual_clip.datasets import image_transforms
from ..utils.checks import FileNotFoundStop, ValueStop

#: The share of ImageNet-R that becomes training data. The rest is the test split.
IMAGENET_R_TRAIN_FRACTION = 0.8


@dataclass
class Split:
    """One split of a benchmark: image sources (paths or uint8 HWC arrays) and their labels."""

    images: list | np.ndarray
    labels: np.ndarray

    def indices_of(self, classes: Iterable[int]) -> np.ndarray:
        return np.flatnonzero(np.isin(self.labels, list(classes)))


@dataclass
class Benchmark:
    name: str
    classes: tuple[str, ...]
    train: Split
    test: Split


def _unpickle(path: Path) -> dict:
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="bytes")


def load_cifar100(root: Path) -> Benchmark:
    folder = root / "cifar100" / "cifar-100-python"
    if not all((folder / name).is_file() for name in ("train", "test", "meta")):
        raise FileNotFoundStop(
            f"CIFAR-100 not found: expected the python pickles train, test and meta under "
            f"{folder}. Unpack cifar-100-python.tar.gz in {root / 'cifar100'}, or read it from "
            f"another folder with --set data_root=<folder that holds cifar100/>."
        )
    splits = {}
    for name in ("train", "test"):
        batch = _unpickle(folder / name)
        # Each image is stored as 3072 bytes in CHW order, and PIL expects HWC.
        images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        splits[name] = Split(np.ascontiguousarray(images), np.asarray(batch[b"fine_labels"]))
    names = _unpickle(folder / "meta")[b"fine_label_names"]
    classes = tuple(name.decode().replace("_", " ") for name in names)
    return Benchmark("cifar100", classes, splits["train"], splits["test"])


def _read_class_list(path: Path) -> list[tuple[str, str]]:
    classes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        wnid, sep, name = line.partition("\t")
        if not sep:
            raise ValueStop(
                f"{path}: expected 'wnid<TAB>class name', got {line!r}. Write each "
                f"class on its own line as its wnid, a tab and its name."
            )
        classes.append((wnid.strip(), name.strip()))
    return sorted(classes)


def load_imagenet_r(root: Path, seed: int) -> Benchmark:
    folder = root / "imagenet-r" / "imagenet-r"
    names = root / "imagenet-r" / "wnid_to_name.txt"
    if not folder.is_dir() or not names.is_file():
        raise FileNotFoundStop(
            f"ImageNet-R not found: expected {folder}/<wnid>/*.jpg and the class list {names}. "
            f"Put both under {root / 'imagenet-r'}, or read them from another folder with "
            f"--set data_root=<folder that holds imagenet-r/>."
        )
    classes = _read_class_list(names)
    records: list[tuple[str, int]] = []
    skipped: list[Path] = []
    for label, (wnid, _) in enumerate(classes):
        files: list[Path] = []
        for path in sorted((folder / wnid).glob("*")):
            (files if path.suffix.lower() in (".jpg", ".jpeg") else skipped).append(path)
        if not files:
            raise FileNotFoundStop(
                f"no images found under {folder / wnid}, a class folder that {names} lists. "
                f"Unpack ImageNet-R completely under {folder}, or read it from another folder "
                f"with --set data_root=<folder that holds imagenet-r/>."
            )
        records.extend((str(path), label) for path in files)
    if skipped:
        print(
            f"skipped {len(skipped)} files under {folder} that are neither .jpg nor .jpeg, "
            f"for example {skipped[0].relative_to(folder)}",
            flush=True,
        )
    # One seeded shuffle of the whole corpus and an 80/20 cut give the DualPrompt / MagMax split.
    random.Random(seed).shuffle(records)
    n_train = round(IMAGENET_R_TRAIN_FRACTION * len(records))

    def split(chunk: Sequence[tuple[str, int]]) -> Split:
        return Split([path for path, _ in chunk], np.asarray([label for _, label in chunk]))

    return Benchmark(
        "imagenet_r",
        tuple(name for _, name in classes),
        split(records[:n_train]),
        split(records[n_train:]),
    )


BENCHMARKS = {
    "cifar100": lambda root, seed: load_cifar100(root),
    "imagenet_r": load_imagenet_r,
}


def load_benchmark(cfg: dict) -> Benchmark:
    if cfg["benchmark"] not in BENCHMARKS:
        raise ValueStop(
            f"benchmark is {cfg['benchmark']!r}. It must be one of "
            f"{', '.join(BENCHMARKS)}, for example --set benchmark=cifar100."
        )
    return BENCHMARKS[cfg["benchmark"]](Path(cfg["data_root"]), cfg["seed"])


def task_classes(num_classes: int, num_tasks: int, seed: int) -> list[list[int]]:
    """Return equal-size tasks over a seeded permutation of the class indices."""
    if num_classes % num_tasks:
        raise ValueStop(
            f"{num_classes} classes do not split into {num_tasks} equal tasks. "
            f"Set num_tasks to a divisor of {num_classes} with "
            f"--set num_tasks=<divisor>."
        )
    order = np.random.RandomState(seed).permutation(num_classes)
    size = num_classes // num_tasks
    return [order[i * size : (i + 1) * size].tolist() for i in range(num_tasks)]


def seen_classes(tasks: Sequence[Sequence[int]], up_to: int) -> list[int]:
    """Return the classes of tasks 1..up_to in task order, the order of the zero-shot head."""
    return [c for task in tasks[:up_to] for c in task]


class ImageSet(Dataset):
    """An index subset of one split as ``(image, target)`` pairs, CLIP-preprocessed.

    ``target`` is the position of the image's class in ``classes``, the class list of the
    zero-shot head the images are scored against, so the pairs feed
    :class:`alphawise.continual_cls.model.ZeroShotClassifier` directly.
    """

    def __init__(
        self,
        split: Split,
        indices: Sequence[int] | np.ndarray,
        classes: Iterable[int],
        *,
        train: bool,
        resolution: int = 224,
    ):
        self.split = split
        self.indices = np.asarray(indices)
        self.target_of = {int(c): i for i, c in enumerate(classes)}
        self.transform = image_transforms(train=train, resolution=resolution)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        idx = self.indices[i]
        source = self.split.images[idx]
        pil = Image.open(source) if isinstance(source, str) else Image.fromarray(source)
        return self.transform(pil), self.target_of[int(self.split.labels[idx])]
