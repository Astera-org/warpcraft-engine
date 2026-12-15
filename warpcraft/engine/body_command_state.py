from __future__ import annotations

# Commands and simulation ticks have different clocks. The packet below owns
# command actuation and counters on device; native movement reads it without
# changing its captured kernel arguments. A zero active flag selects ordinary
# action stepping, preserving the existing action protocol.
from dataclasses import dataclass
import torch
import warp as wp


@wp.struct
class CommandPacket:
    odometry: wp.array(dtype=wp.vec4)
    active: wp.array(dtype=wp.int32)
    remaining: wp.array(dtype=wp.int32)
    intent: wp.array(dtype=wp.vec2)
    move_factor: wp.array(dtype=wp.float32)
    counter: wp.array(dtype=wp.int32)
    native_ticks: wp.array(dtype=wp.int32)
    contact: wp.array(dtype=wp.int32)


@dataclass(frozen=True)
class CommandState:
    odometry: torch.Tensor
    active: torch.Tensor
    remaining: torch.Tensor
    intent: torch.Tensor
    move_factor: torch.Tensor
    counter: torch.Tensor
    native_ticks: torch.Tensor
    contact: torch.Tensor

    @classmethod
    def allocate(cls, count: int, device: torch.device) -> CommandState:
        return cls(odometry=torch.zeros((count, 4), dtype=torch.float32, device=device),
            active=torch.zeros(count, dtype=torch.int32, device=device),
            remaining=torch.zeros(count, dtype=torch.int32, device=device),
            intent=torch.zeros((count, 2), dtype=torch.float32, device=device),
            move_factor=torch.ones(count, dtype=torch.float32, device=device),
            counter=torch.zeros(count, dtype=torch.int32, device=device),
            native_ticks=torch.zeros(count, dtype=torch.int32, device=device),
            contact=torch.zeros(count, dtype=torch.int32, device=device))

    def to_warp(self) -> CommandPacket:
        packet = CommandPacket()
        packet.odometry = wp.from_torch(self.odometry, dtype=wp.vec4)
        packet.active = wp.from_torch(self.active)
        packet.remaining = wp.from_torch(self.remaining)
        packet.intent = wp.from_torch(self.intent, dtype=wp.vec2)
        packet.move_factor = wp.from_torch(self.move_factor)
        packet.counter = wp.from_torch(self.counter)
        packet.native_ticks = wp.from_torch(self.native_ticks)
        packet.contact = wp.from_torch(self.contact)
        return packet

    def reset(self, world_indices: torch.Tensor) -> None:
        for tensor in (self.odometry, self.active, self.remaining, self.intent, self.counter,
                       self.native_ticks, self.contact):
            tensor.index_fill_(0, world_indices, 0)
        self.move_factor.index_fill_(0, world_indices, 1.0)


@wp.func
def reset_command_state(command: CommandPacket, world: int):
    command.odometry[world] = wp.vec4(0.0, 0.0, 0.0, 0.0)
    command.active[world] = 0
    command.remaining[world] = 0
    command.intent[world] = wp.vec2(0.0, 0.0)
    command.move_factor[world] = 1.0
    command.counter[world] = 0
    command.native_ticks[world] = 0
    command.contact[world] = 0
