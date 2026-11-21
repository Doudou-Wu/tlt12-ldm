"""Quick check that NCCL communication works: every rank should print 3.0 with 2 GPUs."""

import torch
import torch.distributed as dist

from tlt12ldm.distributed import cleanup_distributed, setup_distributed

world = setup_distributed()
x = torch.full((1,), float(world.rank + 1), device=world.device)
dist.all_reduce(x)                       # 1 + 2 = 3
print(f"rank {world.rank}: {x.item()}", flush=True)
cleanup_distributed(world)