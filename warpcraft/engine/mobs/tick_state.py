from __future__ import annotations

# Actors choose their next action from one completed state of the population.
# This persistent device packet holds that tick-entry state and reserved birth
# slots while the AI pass writes each actor's next state into live storage.
import warp as wp

from ..kernel_components import MobStorage


@wp.struct
class MobTickSnapshot:
    pos: wp.array3d(dtype=wp.float32)
    alive: wp.array2d(dtype=wp.int32)
    ai_state: wp.array2d(dtype=wp.int32)
    species_id: wp.array2d(dtype=wp.int32)
    birth_slot: wp.array2d(dtype=wp.int32)


def allocate_mob_tick_snapshot(mobs: MobStorage) -> MobTickSnapshot:
    snapshot = MobTickSnapshot()
    snapshot.pos = wp.empty_like(mobs.pos)
    snapshot.alive = wp.empty_like(mobs.alive)
    snapshot.ai_state = wp.empty_like(mobs.ai_state)
    snapshot.species_id = wp.empty_like(mobs.species_id)
    snapshot.birth_slot = wp.empty_like(mobs.alive)
    return snapshot


def choose_mob_step_max_blocks(device: str) -> int:
    # Warp's grid-stride traversal still visits every logical actor. A bounded
    # physical grid avoids scheduling mostly empty population-capacity blocks;
    # the tick snapshot keeps neighbor reads independent of visitation order.
    execution_device = wp.get_device(device)
    return execution_device.sm_count * 4 if execution_device.is_cuda else 0
