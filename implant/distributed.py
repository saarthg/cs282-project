"""Multi-GPU training for continued pretraining of models too large for one GPU.

    torchrun --nproc_per_node 4 -m implant.train --config configs/full_9b.yaml budget=1000 seed=0

Launched with torchrun (WORLD_SIZE > 1), `implant.train` shards a `full` run with FSDP: every rank
holds 1/world of the FP32 master weights, gradients and AdamW state, and computes in BF16. Each
optimizer step still sees one batch of `train.batch_size` documents: every rank draws the same
shuffled batch and keeps documents rank, rank + world, ... of it, and the loss is scaled so the
reduced gradient equals the single-GPU full-batch gradient. A plain `python -m implant.train` run
(WORLD_SIZE unset) never touches this module's process group.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_distributed() -> bool:
    return world_size() > 1


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def is_main() -> bool:
    return rank() == 0


def init() -> None:
    """Join the torchrun process group and pin this rank to its GPU (no-op for a single process)."""
    if is_distributed() and not dist.is_initialized():
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local))


def shutdown() -> None:
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def all_reduce_sum(*values: float) -> list[float]:
    """Sum Python numbers over ranks (returned unchanged for a single process)."""
    if not dist.is_initialized():
        return list(values)
    t = torch.tensor(values, dtype=torch.float64, device="cuda")
    dist.all_reduce(t)
    return t.tolist()
