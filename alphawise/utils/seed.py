"""Opt-in RNG seeding.

The paper's endpoints were trained without a seed, so the trainer seeds nothing unless
``--seed`` is passed. The coefficient fit passes ``fusion.data.seed``, and the evaluation
runner passes its own ``--seed``. Passing ``seed=None`` leaves ``random``, ``numpy``, and
``torch`` untouched. Passing an integer makes a run repeatable from that point on.

Repeatable is not the same as deterministic. cuDNN autotuning and the nondeterministic
CUDA kernels stay enabled, because turning them off is a second, much larger behavior
change. A seeded run reproduces its own sample order and initialization, not necessarily
its floating-point results.
"""

import random
from typing import Callable, Optional

import numpy as np
import torch


def seed_everything(seed: Optional[int]) -> Optional[int]:
    """Seed ``random``, ``numpy``, and ``torch`` (CPU and every CUDA device).

    ``seed=None`` is a no-op and returns None, so callers can pass an unset config value
    straight through without branching.
    """
    if seed is None:
        return None
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def worker_init_fn(seed: Optional[int]) -> Optional[Callable[[int], None]]:
    """Build a DataLoader ``worker_init_fn`` that gives each worker a distinct seed.

    This function is a factory. Pass ``worker_init_fn(seed)``, never the bare function. The
    DataLoader calls whatever it is given as ``fn(worker_id)``, so passing the factory
    itself builds and discards a closure once per worker and reseeds nothing, silently.

    The factory returns None for ``seed=None``, which is exactly what ``DataLoader`` expects in
    order to keep its default (unseeded) worker behavior.

    Worker ``w`` is seeded with ``seed + w`` each time it starts. A loader whose workers
    stay alive across epochs (``persistent_workers``, as the coefficient fit sets) seeds
    them once, and their draws continue from epoch to epoch. A loader that starts its
    workers anew every epoch, as the trainer's does, gives each worker the same seed again,
    so the random draws made inside the workers, those of the audio augmentation, repeat
    from epoch to epoch.
    """
    if seed is None:
        return None

    def init(worker_id: int) -> None:
        seed_everything(seed + worker_id)

    return init
