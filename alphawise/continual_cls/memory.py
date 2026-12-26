"""The fitting set the coefficients are learned on: exemplar memory plus a current-task draw.

The coefficients of task t are fitted on training images only (Eq. 3 of the paper): a
class-balanced exemplar memory of the classes of tasks 1..t-1 under a fixed budget
(``memory_size``), plus a class-balanced draw of the current task's training images
(``current_draw``), every image paired with its class prompt. Each class keeps one seeded
permutation of its training images and always contributes its first ``quota`` entries, so
spreading the budget over more classes shrinks the share of each class by dropping exemplars
rather than resampling them, the way a bounded memory behaves. Nothing here reads the test
split.
"""

from __future__ import annotations

import random
from typing import Sequence

from ..continual_clip.memory import balanced_quota
from .datasets import Split, seen_classes


def balanced_draw(split: Split, classes: Sequence[int], budget: int, seed: int) -> list[int]:
    """Return ``budget`` training indices spread as evenly as possible over ``classes``."""
    chosen = []
    for cls, quota in zip(classes, balanced_quota(budget, len(classes))):
        pool = split.indices_of([cls]).tolist()
        random.Random(seed * 1_000_003 + int(cls)).shuffle(pool)
        chosen.extend(pool[:quota])
    return chosen


def fitting_set(
    split: Split, tasks: Sequence[Sequence[int]], task: int, cfg: dict
) -> dict[str, list[int]]:
    """Return the memory and current-task indices for fitting at ``task``. The memory is empty at
    task 1, where nothing has been seen before."""
    previous = seen_classes(tasks, task - 1)
    memory = balanced_draw(split, previous, cfg["memory_size"], cfg["seed"]) if previous else []
    current = balanced_draw(split, tasks[task - 1], cfg["current_draw"], cfg["seed"])
    return {"memory": memory, "current": current}
