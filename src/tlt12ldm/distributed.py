"""Minimal helpers for single- and multi-GPU (DDP) training launched with torchrun."""

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist

import contextlib
from torch.nn.parallel import DistributedDataParallel as DDP


@dataclass
class DistInfo:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        """Only rank 0 logs, samples and writes files."""
        return self.rank == 0


def setup_distributed() -> DistInfo:
    """Read the torchrun environment and initialise the process group if needed.

    Also works without torchrun (plain `python script.py`), as a single process.
    """
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group("nccl")
    return DistInfo(rank, local_rank, world_size, torch.device("cuda", local_rank))


def cleanup_distributed(world: DistInfo) -> None:
    if world.world_size > 1:
        dist.destroy_process_group()


def all_reduce_mean(value: torch.Tensor, world: DistInfo) -> torch.Tensor:
    """Average a tensor over all processes. Must be called by every rank."""
    if world.world_size == 1:
        return value
    value = value.clone()
    dist.all_reduce(value)
    return value / world.world_size


def barrier(world: DistInfo) -> None:
    """Wait until every process reaches this point. Must be called by every rank."""
    if world.world_size > 1:
        dist.barrier()


def no_sync(model):
    """Context manager that skips DDP gradient sync for this backward (no-op without DDP)."""
    return model.no_sync() if isinstance(model, DDP) else contextlib.nullcontext()