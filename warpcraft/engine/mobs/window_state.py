from __future__ import annotations

# Mob positions are window-local; remembered homes are source coordinates.
# Both terrain environments record horizontal homes, suspend off-window mobs,
# restore their kinematics and compact a stable active index. Height, health,
# energy, corpse and hostile-spawn policy remain with the environment.
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MobHomeView:
    x: torch.Tensor
    y: torch.Tensor
    z: torch.Tensor


@dataclass(frozen=True)
class MobActivationInputs:
    positions: torch.Tensor
    species: torch.Tensor
    health: torch.Tensor
    ai_timer: float


def record_horizontal_mob_homes(mobs, homes: MobHomeView, sliding, num_slots: int) -> torch.Tensor:
    living = (mobs.alive[:, :num_slots] != 0) & (mobs.hp[:, :num_slots] > 0.0)
    # A mob outside the shifted window can have negative local coordinates.
    # Cells use floor, not truncation toward zero, on either side of origin.
    source_x = torch.floor(mobs.pos[:, :num_slots, 0]).to(torch.int32) + sliding.window_origin_x[:, None]
    source_y = torch.floor(mobs.pos[:, :num_slots, 1]).to(torch.int32) + sliding.window_origin_y[:, None]
    homes.x[:, :num_slots].copy_(torch.where(living, source_x, homes.x[:, :num_slots]))
    homes.y[:, :num_slots].copy_(torch.where(living, source_y, homes.y[:, :num_slots]))
    return living


def activate_window_mobs(mobs, activate: torch.Tensor, inputs: MobActivationInputs) -> None:
    num_slots = int(activate.shape[1])
    position_mask = activate.unsqueeze(-1)
    mobs.pos[:, :num_slots].copy_(torch.where(position_mask, inputs.positions, mobs.pos[:, :num_slots]))
    # Only the mobs entering the window start at rest. This used to be
    # `activate.any()`, a pool-wide flag that stopped every mob in every world
    # whenever any one mob anywhere was activated.
    mobs.vel[:, :num_slots].masked_fill_(position_mask, 0.0)
    for target, value in ((mobs.yaw, 0.0), (mobs.target_yaw, 0.0),
                          (mobs.alive, 1), (mobs.on_ground, 1), (mobs.ai_state, 0),
                          (mobs.ai_timer, inputs.ai_timer), (mobs.attack_timer, 0.0)):
        target[:, :num_slots].masked_fill_(activate, value)
    mobs.species_id[:, :num_slots].copy_(torch.where(activate, inputs.species, mobs.species_id[:, :num_slots]))
    mobs.hp[:, :num_slots].copy_(torch.where(activate, inputs.health, mobs.hp[:, :num_slots]))


def compact_active_mobs(mobs, indices: torch.Tensor, counts: torch.Tensor, num_slots: int) -> None:
    present = mobs.alive[:, :num_slots] != 0
    counts.copy_(present.sum(dim=1).to(torch.int32))
    # Stable ordering preserves predator/prey traversal and tie-breaking.
    order = torch.argsort((~present).to(torch.int32), dim=1, stable=True)
    indices[:, :num_slots] = order.to(torch.int32)
