from __future__ import annotations

# Pickup randomness and respawn shared by BOAD and Globo.
#
# Both tasks scatter food pickups on one surface layer. Collecting one may
# despawn it with some chance and then respawn the same block type at a random
# free cell, so the supply never runs out. Each pickup event draws from its
# own deterministic stream: the same world, step, cell and block always make
# the same choices, with no RNG state stored between steps.
#
#     pickup event (world, step, x, y, block)
#            |
#            v
#     pickup_event_rng(PICKUP_DESPAWN_STREAM)  -> despawn roll (task-specific threshold)
#            |
#            v
#     pickup_event_rng(PICKUP_RESPAWN_STREAM)  -> respawn_pickup_in_window:
#                                                 up to 10 random interior cells, first air wins
#
# The two draws use separate streams. With one shared stream, the respawn's
# first number (its x) is the same number that just passed the despawn roll,
# so at a 25% despawn chance every respawn lands in the leftmost quarter.
import warp as wp

from warpcraft.engine.constants import BLOCK_AIR
from warpcraft.engine.device_random import spatial_hash_rng
from warpcraft.engine.grid_access import get_block_by_window_coords
from warpcraft.engine.grid_types import grid_coord, grid_shape, window_voxel_view
from warpcraft.engine.kernel_components import SlidingWindowState, WorldLayout, WorldStorage
from warpcraft.engine.persistent_edit_kernels import apply_window_edit

RESPAWN_MAX_ATTEMPTS = 10
PICKUP_DESPAWN_STREAM = 0
PICKUP_RESPAWN_STREAM = 1


# The pickup's y coordinate and the stream need extra independent
# multipliers, so they are folded into the base seed before the standard
# four-field hash.
@wp.func
def pickup_event_rng(
    random_seed: int,
    stream: int,
    world: int,
    step_count: int,
    pickup_x: int,
    pickup_y: int,
    pickup_block: int,
) -> wp.uint32:
    return spatial_hash_rng(
        random_seed + pickup_y * 29712157 + stream * 1640531527, world, step_count, pickup_x, pickup_block,
    )


# Place `block` at a random free interior cell on the pickup layer.
#
# Candidates exclude the one-cell window border and the cell just collected.
# The placement is a persistent edit, so it survives slides and refills.
# Returns 1 when a cell was found within the attempt budget.
@wp.func
def respawn_pickup_in_window(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    rng: wp.uint32,
    collected_x: int,
    collected_y: int,
    pickup_local_z: int,
    block: int,
) -> int:
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    candidate_span_x = geometry.window_x - 2
    candidate_span_y = geometry.window_y - 2
    if candidate_span_x <= 0 or candidate_span_y <= 0:
        return 0

    state = rng
    for _attempt in range(RESPAWN_MAX_ATTEMPTS):
        candidate_x = 1 + int(wp.randf(state) * float(candidate_span_x)) % candidate_span_x
        candidate_y = 1 + int(wp.randf(state) * float(candidate_span_y)) % candidate_span_y
        if candidate_x == collected_x and candidate_y == collected_y:
            continue
        candidate_coord = grid_coord(candidate_x, candidate_y, pickup_local_z)
        if get_block_by_window_coords(window, world, candidate_coord, shape) == BLOCK_AIR:
            apply_window_edit(storage, sliding, geometry, world, candidate_coord, block, 0)
            return 1

    return 0


__all__ = [
    "PICKUP_DESPAWN_STREAM",
    "PICKUP_RESPAWN_STREAM",
    "RESPAWN_MAX_ATTEMPTS",
    "pickup_event_rng",
    "respawn_pickup_in_window",
]
