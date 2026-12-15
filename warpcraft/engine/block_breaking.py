from __future__ import annotations

# A timed break tracks one cell per player. The task decides whether a block
# can be broken and how long it takes; simulation and crack rendering share
# this progress packet, so neither needs an environment's private fields.
from dataclasses import dataclass

import torch
import warp as wp


@wp.struct
class BlockBreakProgress:
    x: wp.array(dtype=wp.int32)
    y: wp.array(dtype=wp.int32)
    z: wp.array(dtype=wp.int32)
    ticks: wp.array(dtype=wp.int32)


@dataclass
class BlockBreakState:
    x: torch.Tensor
    y: torch.Tensor
    z: torch.Tensor
    ticks: torch.Tensor
    wp: BlockBreakProgress

    @classmethod
    def allocate(cls, *, num_worlds: int, device) -> BlockBreakState:
        x = torch.full((num_worlds,), -1, dtype=torch.int32, device=device)
        y, z = x.clone(), x.clone()
        ticks = torch.zeros_like(x)
        view = BlockBreakProgress()
        view.x, view.y, view.z = (wp.from_torch(a, dtype=wp.int32) for a in (x, y, z))
        view.ticks = wp.from_torch(ticks, dtype=wp.int32)
        return cls(x, y, z, ticks, view)
