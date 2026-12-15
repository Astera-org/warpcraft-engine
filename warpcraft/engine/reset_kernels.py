from __future__ import annotations

# Common reset-time world rebuild logic.
#
# Big picture:
#   Many tasks want the same fresh-episode baseline before they layer on
#   env-specific spawn tweaks or puzzle state. This file owns that shared reset
#   rebuild inside Warp.
#
# The state this file cares about:
#   sliding bookkeeping   = reset to the initial source-window origin
#   persistent edits      = cleared so reset means pristine source state
#   world storage         = fully rebuilt from source
#   player/episode state  = neutral baseline plus starting inventory policy
#
# Lecture outline:
#   reset trigger
#         |
#         v
#   restore initial world/source relationship
#         |
#         v
#   rebuild active world from source
#         |
#         v
#   choose spawn + reset player/inventory/episode outputs
import warp as wp
from .body_command_state import reset_command_state

from .constants import (
    BLOCK_AIR,
    BLOCK_SPAWN_NODE,
    INVENTORY_SIZE,
    PLAYER_HEIGHT,
    PLAYER_START_BODY_TEMP,
)
from .contracts import RenderDirtyState
from .grid_access import get_block_by_window_coords
from .grid_types import GridShape, WindowVoxelView, grid_coord, grid_shape, window_voxel_view
from .kernel_components import (
    BlockRules,
    EpisodeState,
    PlayerState,
    ResetPolicy,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from .grid_access import get_block_by_source_coords
from .persistent_edit_kernels import PersistentEditSample, write_resolved_window_sample
from .kernel_components import PersistentEditOverlay


@wp.func
def _spawn_block_is_passable(
    materials: BlockRules,
    block: int,
    from_top: int,
) -> int:
    if block == BLOCK_AIR:
        return 1
    if block == BLOCK_SPAWN_NODE:
        return 1
    if from_top != 0 and materials.spawn_passable[block] != wp.uint8(0):
        return 1
    return 0


@wp.func
def _find_standable_floor_z(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    shape: GridShape,
    cx: int,
    cy: int,
    window_z: int,
    from_top: int,
) -> int:
    max_z = window_z - 2
    for z_idx in range(0, max_z + 1):
        z = z_idx
        if from_top != 0:
            z = max_z - z_idx
        block = get_block_by_window_coords(window, world, grid_coord(cx, cy, z), shape)
        if block == BLOCK_AIR:
            continue
        if from_top != 0 and _spawn_block_is_passable(materials, block, from_top) != 0:
            continue
        above = z + 1
        max_clear_z = wp.int32(wp.ceil(wp.float(above) + PLAYER_HEIGHT - 1.0e-4)) - 1
        if max_clear_z >= window_z:
            continue
        headroom_ok = int(1)
        for clear_z in range(above, max_clear_z + 1):
            hb = get_block_by_window_coords(
                window, world, grid_coord(cx, cy, clear_z), shape,
            )
            if _spawn_block_is_passable(materials, hb, from_top) == 0:
                headroom_ok = 0
        if headroom_ok != 0:
            return above
    return -1


@wp.func
def _spawn_footprint_clear(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    shape: GridShape,
    cx: int,
    cy: int,
    base_z: int,
    window_z: int,
    from_top: int,
) -> int:
    max_clear_z = wp.int32(wp.ceil(wp.float(base_z) + PLAYER_HEIGHT - 1.0e-4)) - 1
    if max_clear_z >= window_z:
        return 0
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            x = cx + dx
            y = cy + dy
            if x < 0 or x >= shape.x or y < 0 or y >= shape.y:
                return 0
            for z in range(base_z, max_clear_z + 1):
                blk = get_block_by_window_coords(
                    window, world, grid_coord(x, y, z), shape,
                )
                if _spawn_block_is_passable(materials, blk, from_top) == 0:
                    return 0
    return 1


_SPAWN_SPIRAL_MAX_RADIUS = wp.constant(4)


@wp.func
def _reset_prep_for_world(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    reset_policy: ResetPolicy,
    world: int,
) -> None:
    # Phase A of reset: compute the new window origin (with optional spawn
    # jitter), zero the sliding-window page-ring base, and clear the edit
    # overlay's count scalar.  Heavy hash-table clear and the
    # voxel refill from source are not done here; they run in dedicated
    # parallel kernels (`parallel_reset_hash_clear_kernel` /
    # `parallel_reset_refill_kernel`) launched after this prep stage so the
    # work scales across `window_x × window_y` / `hash_capacity` threads
    # instead of being serialized inside one per-world thread.
    origin_x = reset_policy.initial_window_origin_x
    origin_y = reset_policy.initial_window_origin_y
    # An authored spawn places the player exactly; jittering the window around
    # it could only move the window off the spawn.
    if reset_policy.spawn_jitter_radius > 0 and reset_policy.authored_spawn == 0:
        rng_x = wp.rand_init(reset_policy.spawn_rand_seed[0] + world * 73856093)
        rng_y = wp.rand_init(reset_policy.spawn_rand_seed[0] + world * 19349663 + 1)
        span = 2 * reset_policy.spawn_jitter_radius + 1
        dx = wp.int32(wp.randf(rng_x) * wp.float(span)) - reset_policy.spawn_jitter_radius
        dy = wp.int32(wp.randf(rng_y) * wp.float(span)) - reset_policy.spawn_jitter_radius
        # Only an axis that slides moves. One that does not (the source is
        # no wider than the window) keeps its fixed placement, which centres
        # a narrower source; clamping it into the source range moved it off.
        if geometry.source_x > geometry.window_x:
            origin_x = wp.clamp(origin_x + dx, geometry.source_origin_x,
                                geometry.source_origin_x + geometry.source_x - geometry.window_x)
        if geometry.source_y > geometry.window_y:
            origin_y = wp.clamp(origin_y + dy, geometry.source_origin_y,
                                geometry.source_origin_y + geometry.source_y - geometry.window_y)
    sliding.window_origin_x[world] = origin_x
    sliding.window_origin_y[world] = origin_y
    sliding.ring_base_px[world] = 0
    sliding.ring_base_py[world] = 0
    sliding.pending_shift_dx_page[world] = 0
    sliding.pending_shift_dy_page[world] = 0
    storage.edits.count[world] = 0


@wp.func
def _search_spawn_position(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    shape: GridShape,
    geometry: WorldLayout,
    reset_policy: ResetPolicy,
) -> wp.vec3:
    # Spiral out from the window centre to the first standable cell with a
    # clear footprint; fall back to the centre column's floor.
    center_x = geometry.window_x // 2
    center_y = geometry.window_y // 2
    spawn_x = int(center_x)
    spawn_y = int(center_y)
    spawn_z = int(geometry.window_z // 2)
    from_top_flag = int(0)
    if reset_policy.spawn_search_from_top != 0:
        from_top_flag = 1
    found_spawn = int(0)

    for r in range(0, int(_SPAWN_SPIRAL_MAX_RADIUS) + 1):
        if found_spawn != 0:
            break
        for dx in range(-r, r + 1):
            if found_spawn != 0:
                break
            for dy in range(-r, r + 1):
                if found_spawn != 0:
                    break
                if wp.max(wp.abs(dx), wp.abs(dy)) != r:
                    continue
                cx = center_x + dx
                cy = center_y + dy
                if cx < 1 or cx >= geometry.window_x - 1:
                    continue
                if cy < 1 or cy >= geometry.window_y - 1:
                    continue
                floor_z = _find_standable_floor_z(
                    window, materials, world, shape, cx, cy,
                    geometry.window_z, from_top_flag,
                )
                if floor_z < 0:
                    continue
                if _spawn_footprint_clear(
                    window, materials, world, shape, cx, cy,
                    floor_z, geometry.window_z, from_top_flag,
                ) == 0:
                    continue
                spawn_x = cx
                spawn_y = cy
                spawn_z = floor_z
                found_spawn = 1

    if found_spawn == 0:
        fallback_z = _find_standable_floor_z(
            window, materials, world, shape, center_x, center_y,
            geometry.window_z, from_top_flag,
        )
        if fallback_z >= 0:
            spawn_x = center_x
            spawn_y = center_y
            spawn_z = fallback_z

    return wp.vec3(wp.float(spawn_x) + 0.5, wp.float(spawn_y) + 0.5, wp.float(spawn_z))


# Everything a player carries from one episode to the next, back to its start:
# motion, the viewer's continuous intent, the survival meters and the episode
# counters. Position, view, grounding and inventory depend on the spawn and are
# set by each reset. The continuous intent used to survive a reset and keep
# steering the next episode over the discrete action.
@wp.func
def reset_player_episode_state(player: PlayerState, world: int):
    for axis in range(3):
        player.vel[world, axis] = 0.0
    player.yaw_vel[world] = 0.0
    player.pitch_vel[world] = 0.0
    player.move_intent[world] = wp.vec2(0.0, 0.0)
    player.health[world] = 1.0
    player.hunger[world] = 1.0
    player.thirst[world] = 1.0
    player.energy[world] = 1.0
    player.air[world] = 1.0
    player.body_temp[world] = PLAYER_START_BODY_TEMP
    player.score[world] = 0.0
    player.jump_buffer_timer[world] = 0.0
    player.coyote_timer[world] = 0.0
    player.fall_distance[world] = 0.0
    player.contact[world] = 0
    player.step_count[world] = 0
    reset_command_state(player.command, world)


@wp.func
def _reset_spawn_and_state_for_world(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    reset_policy: ResetPolicy,
    world: int,
    clear_outputs: int,
) -> wp.vec3:
    # Phase D of reset: spawn-spiral search over the freshly-refilled window,
    # then write a clean baseline for player + inventory + episode state.
    # Assumes `_reset_prep_for_world` has already set the new window origin
    # and the parallel refill/hash-clear kernels have rewritten the live
    # window from source.
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    spawn_pos = wp.vec3(0.0, 0.0, 0.0)
    spawn_yaw = float(0.0)
    if reset_policy.authored_spawn != 0:
        # Authored spawns are global; reset prep has already set the window origin.
        spawn_pos = reset_policy.authored_spawn_pos - wp.vec3(
            wp.float(sliding.window_origin_x[world]),
            wp.float(sliding.window_origin_y[world]),
            wp.float(geometry.window_origin_z),
        )
        spawn_yaw = reset_policy.authored_spawn_yaw
    else:
        spawn_pos = _search_spawn_position(window, materials, world, shape, geometry, reset_policy)
    player.pos[world, 0] = spawn_pos[0]
    player.pos[world, 1] = spawn_pos[1]
    player.pos[world, 2] = spawn_pos[2]
    player.yaw[world] = spawn_yaw
    player.pitch[world] = 0.0
    player.on_ground[world] = 0
    reset_player_episode_state(player, world)

    for slot in range(INVENTORY_SIZE):
        player.inventory[world, slot] = 0
    if (
        reset_policy.starting_inventory_block > 0
        and reset_policy.starting_inventory_block < INVENTORY_SIZE
        and reset_policy.starting_inventory_count > 0
    ):
        player.inventory[world, reset_policy.starting_inventory_block] = reset_policy.starting_inventory_count
        player.selected_block[world] = reset_policy.starting_inventory_block
    else:
        player.selected_block[world] = 0
    episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)

    if clear_outputs != 0:
        episode.reward[world] = 0.0
        episode.done[world] = 0
        episode.time_limit[world] = 0

    return spawn_pos


@wp.func
def reset_common_world(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    reset_policy: ResetPolicy,
    world: int,
    clear_outputs: int,
) -> wp.vec3:
    # Compatibility prep/spawn wrapper for maybe_reset_basic_world_kernel.
    # This does not clear hash slots or refill voxels. The ordinary runtime
    # reset launches prep, parallel hash clear/refill and finalize separately;
    # see engine/runtime_api.py:reset_basic_worlds.
    _reset_prep_for_world(storage, sliding, geometry, reset_policy, world)
    return _reset_spawn_and_state_for_world(
        storage, materials, episode, player, sliding, geometry,
        reset_policy, world, clear_outputs,
    )


# ---------------------------------------------------------------------------
# Parallel-launch fast path: hash-table clear + window refill
# ---------------------------------------------------------------------------
# These kernels distribute reset writes across the batch: one thread per
# (world, hash_slot) for the hash
# clear, and a bounded group of lanes per world for the refill. Inactive
# worlds return before distributing columns, keeping ordinary ticks cheap.


@wp.func
def _should_reset_world(
    episode: EpisodeState,
    reset_policy: ResetPolicy,
    world: int,
) -> int:
    if episode.reset[world] != 0:
        return 1
    if reset_policy.auto_reset_enabled != 0 and episode.done[world] != 0:
        return 1
    return 0


@wp.kernel
def parallel_reset_hash_clear_kernel(
    edits: PersistentEditOverlay,
    episode: EpisodeState,
    reset_policy: ResetPolicy,
) -> None:
    world, slot = wp.tid()
    if _should_reset_world(episode, reset_policy, world) == 0:
        return
    edits.hash_slot[world, slot] = -1


RESET_REFILL_LANES_PER_WORLD = wp.constant(128)


# A bounded group checks each world's reset flag before touching its columns.
# Most ticks reset no worlds; bounded groups avoid launching a thread for
# every column merely to check the same inactive reset flag.
@wp.kernel
def parallel_reset_refill_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    episode: EpisodeState,
    reset_policy: ResetPolicy,
) -> None:
    world, lane = wp.tid()
    if _should_reset_world(episode, reset_policy, world) == 0:
        return
    # `_reset_prep_for_world` ran just before this kernel and wrote the new
    # window_origin + ring_base = 0 + edits.count = 0.  We can therefore
    # skip the overlay-resolve path entirely (edits.count == 0 makes it a
    # no-op anyway) and write source samples directly into the live window.
    source_shape = grid_shape(geometry.source_x, geometry.source_y, geometry.source_z)
    for column in range(lane, geometry.window_x * geometry.window_y, RESET_REFILL_LANES_PER_WORLD):
        local_x = column // geometry.window_y
        local_y = column % geometry.window_y
        source_local_x = sliding.window_origin_x[world] + local_x - geometry.source_origin_x
        source_local_y = sliding.window_origin_y[world] + local_y - geometry.source_origin_y
        for local_z in range(geometry.window_z):
            source_local_z = geometry.source_window_z_start + local_z
            local_coord = grid_coord(local_x, local_y, local_z)
            source_coord = grid_coord(source_local_x, source_local_y, source_local_z)
            sampled_block = get_block_by_source_coords(
                storage.source_world, source_coord, source_shape,
            )
            resolved = PersistentEditSample()
            resolved.found = 0
            resolved.block = int(sampled_block)
            resolved.placed = 0
            write_resolved_window_sample(
                storage, sliding, geometry, world, local_coord, resolved,
            )
