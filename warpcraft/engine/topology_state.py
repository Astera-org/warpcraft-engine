from __future__ import annotations

# Static, upright seam geometry is shared by every world in the batch. Its
# buffers have stable addresses so installing topology invalidates graphs once
# while subsequent movement and queries read the same device packet.
from dataclasses import dataclass
import torch
import warp as wp

PORTAL_CAPACITY = 256
MAX_PORTAL_CROSSINGS = wp.constant(64)


@wp.struct
class TopologyPacket:
    count: wp.array(dtype=wp.int32)
    source: wp.array(dtype=wp.vec3)
    target: wp.array(dtype=wp.vec3)
    normal: wp.array(dtype=wp.vec2)
    rotation: wp.array(dtype=wp.float32)
    half_width: wp.array(dtype=wp.float32)
    height: wp.array(dtype=wp.float32)
    reversible: wp.array(dtype=wp.int32)
    framed: wp.array(dtype=wp.int32)


@dataclass(frozen=True)
class TopologyState:
    count: torch.Tensor
    source: torch.Tensor
    target: torch.Tensor
    normal: torch.Tensor
    rotation: torch.Tensor
    half_width: torch.Tensor
    height: torch.Tensor
    reversible: torch.Tensor
    framed: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device) -> TopologyState:
        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.float32, device=device)
        return cls(torch.zeros(1, dtype=torch.int32, device=device),
                   zeros(PORTAL_CAPACITY, 3), zeros(PORTAL_CAPACITY, 3),
                   zeros(PORTAL_CAPACITY, 2), zeros(PORTAL_CAPACITY),
                   zeros(PORTAL_CAPACITY), zeros(PORTAL_CAPACITY),
                   torch.zeros(PORTAL_CAPACITY, dtype=torch.int32, device=device),
                   torch.ones(PORTAL_CAPACITY, dtype=torch.int32, device=device))

    def to_warp(self) -> TopologyPacket:
        packet = TopologyPacket()
        packet.count = wp.from_torch(self.count)
        packet.source = wp.from_torch(self.source, dtype=wp.vec3)
        packet.target = wp.from_torch(self.target, dtype=wp.vec3)
        packet.normal = wp.from_torch(self.normal, dtype=wp.vec2)
        packet.rotation = wp.from_torch(self.rotation)
        packet.half_width = wp.from_torch(self.half_width)
        packet.height = wp.from_torch(self.height)
        packet.reversible = wp.from_torch(self.reversible)
        packet.framed = wp.from_torch(self.framed)
        return packet
