"""Torch-distributed helpers, so DDP details exist once instead of in every trainer.

Every function here is safe to call in a single process with no ``torchrun`` around it,
so a plain ``python -m alphawise.train`` runs on a machine without a process group.
"""

import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .checks import ValueStop


def is_distributed() -> bool:
    """Return True only once a process group has been initialized, not merely when several GPUs
    are visible."""
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    """Return this process's rank in the process group, or 0 when there is no process group."""
    return dist.get_rank() if is_distributed() else 0


def world_size() -> int:
    """Return the number of ranks in the process group, or 1 when there is no process group."""
    return dist.get_world_size() if is_distributed() else 1


def split_batch(batch_size: int, ranks: int) -> int:
    """Return one rank's share of a batch size stated globally across ``ranks`` ranks.

    A remainder would make the global batch differ from the configured one without any
    sign of it, so a batch size the rank count does not divide is an error.
    """
    if batch_size % ranks:
        raise ValueStop(
            f"the global batch size {batch_size} does not split evenly over "
            f"{ranks} ranks; choose a multiple of {ranks}"
        )
    return batch_size // ranks


def is_master() -> bool:
    return get_rank() == 0


def barrier() -> None:
    if is_distributed():
        dist.barrier()


def local_rank() -> int:
    """Return this process's device index on its own node, from ``LOCAL_RANK``, or 0 when unset.

    The index is node-local, so it, and not :func:`get_rank`, is the index to pass to
    ``cuda.set_device`` and to DDP's ``device_ids``.
    """
    return int(os.environ.get("LOCAL_RANK", 0))


def setup(backend: str = "nccl", timeout_s: int = 7200) -> str:
    """Select this rank's device and, under torchrun, join the process group.

    The function returns the device string. With no ``RANK`` in the environment there is no
    rendezvous, so importing and calling this on a single CPU-only machine is a no-op rather
    than a hang. The default timeout is two hours because rank 0 alone works while the other
    ranks wait at a collective. Rank 0 writes each phase checkpoint while the other ranks wait
    at the barrier.
    """
    rank = local_rank()
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        device = f"cuda:{rank}"
    else:
        device = "cpu"
    if "RANK" in os.environ and dist.is_available() and not dist.is_initialized():
        dist.init_process_group(backend=backend, timeout=timedelta(seconds=timeout_s))
    return device


def wrap(
    model: torch.nn.Module,
    find_unused_parameters: bool = True,
    broadcast_buffers: bool = False,
    static_graph: bool = False,
) -> torch.nn.Module:
    """Wrap ``model`` for DDP, or return it unchanged when there is one rank or none.

    The test is the world size, not the local GPU count, so one GPU per node across several
    nodes, and CPU ranks under gloo, are wrapped too. ``device_ids`` is set only for a CUDA
    module, because DDP rejects it for a CPU one. ``broadcast_buffers=False`` drops the
    per-forward buffer-sync collective, which can stall rank 0 after a cold DataLoader
    start. ``static_graph`` is needed when a parameter is read both inside and outside the
    wrapped forward (DER reads the temperature scalars directly). Otherwise DDP's hooks can
    fire twice for it.
    """
    if world_size() <= 1:
        return model
    device = next(model.parameters()).device
    return DistributedDataParallel(
        model,
        device_ids=[device] if device.type == "cuda" else None,
        find_unused_parameters=find_unused_parameters,
        broadcast_buffers=broadcast_buffers,
        static_graph=static_graph,
    )


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """Return the bare module inside a DDP wrapper, or the model itself if it is not wrapped.

    Checkpoint reads and writes go through this so that saved keys never carry the
    ``module.`` prefix DDP would otherwise add.
    """
    # torch types an attribute that a Module does not declare as Tensor | Module.
    return model.module if hasattr(model, "module") else model  # type: ignore[return-value]
