from __future__ import annotations

import warp as wp

# Flora kernels mutate discrete episode state; they expose no differentiable
# simulation operation. Skip unused adjoints to keep cold CUDA builds bounded.

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_CLAY, MOB_AI_DEAD, SIMULATION_DT, WINDOW_PAGE_SIZE_XY
from warpcraft.engine.contracts import RenderDirtyState
from warpcraft.engine.grid_access import (
    get_block_by_window_coords,
    get_block_by_window_coords_prehoisted,
    set_block_by_window_coords,
)
from warpcraft.engine.grid_types import WindowVoxelView, grid_coord, grid_shape, window_voxel_view
from warpcraft.engine.kernel_components import (
    BlockRules,
    EpisodeState,
    MobStorage,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)

from .blocks import BLOCK_GRASSLAND_BARREN_SOIL
from .flora import (
    BLOCK_PULSE_BLOSSOM,
    BLOCK_PULSE_BLOSSOM_ON,
    BLOCK_THORNS,
    BLOCK_THORNS_FRUIT,
)
from warpcraft.engine.light_propagation import PendingLightEdits, record_light_edit
from .noon_light import globo_noon_light
from .plant_events import (
    BURIED_GRASS_EVENTS,
    CANE_GROWTH_EVENTS,
    FLORA_SPREAD_EVENTS,
    MUSHROOM_SPREAD_EVENTS,
    SURFACE_SPREAD_EVENTS,
    THORNS_FRUIT_EVENTS,
    UNDERSEA_SPREAD_EVENTS,
    plant_event_gap_scale,
    plant_event_seed,
)


@wp.struct
class PulseBlossomWindowIndex:
    local_x: wp.array2d(dtype=wp.int32)
    local_y: wp.array2d(dtype=wp.int32)
    local_z: wp.array2d(dtype=wp.int32)
    count: wp.array(dtype=wp.int32)
    phase_slot: wp.array2d(dtype=wp.int32)


@wp.struct
class PulseBlossomPhaseState:
    source_position: wp.array2d(dtype=wp.vec3i)
    phase: wp.array2d(dtype=wp.int32)
    timer: wp.array2d(dtype=wp.float32)


# Episode resets discard identities before generation. Ordinary recenters keep
# this packet so reconstruction can restore the surviving plants' block states.
@wp.kernel(enable_backward=False)
def clear_pulse_blossom_identities_kernel(
    indices: wp.array(dtype=wp.int32),
    phases: PulseBlossomPhaseState,
):
    selected, slot = wp.tid()
    world = indices[selected]
    if world >= 0:
        phases.source_position[world, slot] = wp.vec3i(-2147483647)


# Generation recreates the catalog's initial ON state. Restore overlapping
# plants before scanning and baking light, including dormant plants whose OFF
# voxel is runtime state rather than a persistent player edit.
@wp.kernel(enable_backward=False)
def restore_pulse_blossom_blocks_kernel(
    indices: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    phases: PulseBlossomPhaseState,
):
    selected, slot = wp.tid()
    world = indices[selected]
    if world < 0:
        return
    position = phases.source_position[world, slot]
    if position[0] == -2147483647:
        return
    coord = grid_coord(
        position[0] + geometry.source_origin_x - sliding.window_origin_x[world],
        position[1] + geometry.source_origin_y - sliding.window_origin_y[world],
        position[2] - geometry.source_window_z_start,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    block = get_block_by_window_coords(window, world, coord, shape)
    if block != BLOCK_PULSE_BLOSSOM and block != BLOCK_PULSE_BLOSSOM_ON:
        return
    phase = phases.phase[world, slot]
    if phase == 0:
        set_block_by_window_coords(window, world, coord, shape, BLOCK_PULSE_BLOSSOM)
    elif phase > 0:
        set_block_by_window_coords(window, world, coord, shape, BLOCK_PULSE_BLOSSOM_ON)


# The same logical window is scanned after generation and after page rotation.
# Reading through its view keeps cached plant coordinates independent of the
# physical page that happens to hold the voxel today. Each voxel visits only
# the compact selection; its length stays on device during captured refills.
@wp.kernel(enable_backward=False)
def scan_pulse_blossom_window_kernel(
    selected_worlds: wp.array(dtype=wp.int32),
    selected_count: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    geometry: WorldLayout,
    index: PulseBlossomWindowIndex,
    capacity: int,
):
    x, y, z = wp.tid()
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    for selected in range(selected_count[0]):
        world = selected_worlds[selected]
        block = get_block_by_window_coords(window, world, grid_coord(x,y,z), shape)
        if block == BLOCK_PULSE_BLOSSOM or block == BLOCK_PULSE_BLOSSOM_ON:
            slot = wp.atomic_add(index.count, world, 1)
            if slot < capacity:
                index.local_x[world,slot] = x
                index.local_y[world,slot] = y
                index.local_z[world,slot] = z
                index.phase_slot[world,slot] = slot
            else:
                wp.atomic_min(index.count, world, capacity)


# A rescan can enumerate the same plants in a different slot order. Match
# source coordinates before committing the new list, preserving overlapping
# plants while giving newly visible plants their own device-generated phase.
@wp.kernel(enable_backward=False)
def reconcile_pulse_blossom_phases_kernel(
    indices: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    index: PulseBlossomWindowIndex,
    current: PulseBlossomPhaseState,
    pending: PulseBlossomPhaseState,
    episode_seed: wp.array(dtype=wp.int64),
    dormant_min: float,
    dormant_max: float,
):
    selected, slot = wp.tid()
    world = indices[selected]
    if world < 0:
        return
    position = wp.vec3i(-2147483647)
    phase = int(-1)
    timer = float(0.0)
    if slot < index.count[world]:
        x = index.local_x[world, slot]
        y = index.local_y[world, slot]
        z = index.local_z[world, slot]
        position = wp.vec3i(
            x + sliding.window_origin_x[world] - geometry.source_origin_x,
            y + sliding.window_origin_y[world] - geometry.source_origin_y,
            z + geometry.source_window_z_start,
        )
        seed = wp.uint32(episode_seed[world]) ^ (wp.uint32(position[0]) * wp.uint32(73856093))
        seed = seed ^ (wp.uint32(position[1]) * wp.uint32(19349663)) ^ (wp.uint32(position[2]) * wp.uint32(83492791))
        rng = wp.rand_init(int(seed))
        timer = dormant_min + (dormant_max - dormant_min) * 0.5 * (wp.randf(rng) + wp.randf(rng))
        for old in range(current.phase.shape[1]):
            if current.source_position[world, old] == position:
                old_phase = current.phase[world, old]
                shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
                block = get_block_by_window_coords(window, world, grid_coord(x,y,z), shape)
                if (old_phase == 0 and block == BLOCK_PULSE_BLOSSOM) or (old_phase > 0 and block == BLOCK_PULSE_BLOSSOM_ON):
                    phase = old_phase
                    timer = current.timer[world, old]
                break
    pending.source_position[world, slot] = position
    pending.phase[world, slot] = phase
    pending.timer[world, slot] = timer


@wp.kernel(enable_backward=False)
def commit_pulse_blossom_phases_kernel(
    indices: wp.array(dtype=wp.int32),
    pending: PulseBlossomPhaseState,
    current: PulseBlossomPhaseState,
):
    selected, slot = wp.tid()
    world = indices[selected]
    if world >= 0:
        current.source_position[world, slot] = pending.source_position[world, slot]
        current.phase[world, slot] = pending.phase[world, slot]
        current.timer[world, slot] = pending.timer[world, slot]


@wp.kernel(enable_backward=False)
def advance_pulse_reset_seed_kernel(indices: wp.array(dtype=wp.int32),
                                   seed: wp.array(dtype=wp.int64)):
    active = int(0)
    for slot in range(indices.shape[0]):
        if indices[slot] >= 0:
            active = 1
    if active != 0:
        seed[0] = wp.int64(wp.uint32(seed[0]) * wp.uint32(1103515245) + wp.uint32(12345))


@wp.kernel(enable_backward=False)
def reset_globo_pulse_blossom_state_kernel(
    world_indices: wp.array(dtype=wp.int32),
    pb_state: wp.array2d(dtype=wp.int32),
    pb_timer: wp.array2d(dtype=wp.float32),
    base_seed: wp.array(dtype=wp.int64),
    dormant_min_seconds: float,
    dormant_max_seconds: float,
) -> None:
    slot, src_idx = wp.tid()
    world = world_indices[slot]
    if world < 0:
        return
    seed = (
        wp.uint32(world) * wp.uint32(2654435761)
        + wp.uint32(src_idx) * wp.uint32(374761393)
        + wp.uint32(base_seed[0])
    )
    rng = wp.rand_init(int(seed))
    span = dormant_max_seconds - dormant_min_seconds
    r0 = dormant_min_seconds + wp.randf(rng) * span
    r1 = dormant_min_seconds + wp.randf(rng) * span
    # Resolve authored/generated ON versus OFF from the actual voxel on its
    # first tick, after reset/refill has finished writing the window.
    pb_state[world, src_idx] = -1
    pb_timer[world, src_idx] = 0.5 * (r0 + r1)


@wp.func
def _apply_pulse_blossom_damage(
    player: PlayerState,
    mobs: MobStorage,
    max_mobs: int,
    world: int,
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    damage: float,
    corpse_duration_seconds: float,
) -> None:
    # Positions are already centered in x and y with z at the feet, like
    # Luanti object positions; the blossom center is its cell center. Adding
    # half a block to every axis used to move the hit sphere diagonally.
    r_sq = radius * radius
    # Player hit
    px = player.pos[world, 0]
    py = player.pos[world, 1]
    pz = player.pos[world, 2]
    dxp = px - cx
    dyp = py - cy
    dzp = pz - cz
    if dxp * dxp + dyp * dyp + dzp * dzp <= r_sq:
        # Several generated blossoms may hit the same entity in this launch.
        wp.atomic_sub(player.health, world, damage)
        wp.atomic_max(player.health, world, 0.0)
    # Mob hit
    for m in range(max_mobs):
        if mobs.alive[world, m] == 0:
            continue
        if mobs.ai_state[world, m] == MOB_AI_DEAD:
            continue
        mx = mobs.pos[world, m, 0]
        my = mobs.pos[world, m, 1]
        mz = mobs.pos[world, m, 2]
        dxm = mx - cx
        dym = my - cy
        dzm = mz - cz
        if dxm * dxm + dym * dym + dzm * dzm <= r_sq:
            previous_hp = wp.atomic_sub(mobs.hp, world, m, damage)
            wp.atomic_max(mobs.hp, world, m, 0.0)
            if previous_hp <= damage:
                mobs.ai_state[world, m] = MOB_AI_DEAD
                mobs.ai_timer[world, m] = corpse_duration_seconds


@wp.kernel(enable_backward=False)
def tick_globo_pulse_blossoms_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    player: PlayerState,
    mobs: MobStorage,
    max_mobs: int,
    pb_local_x: wp.array2d(dtype=wp.int32),
    pb_local_y: wp.array2d(dtype=wp.int32),
    pb_local_z: wp.array2d(dtype=wp.int32),
    pb_src_idx: wp.array2d(dtype=wp.int32),
    pb_count: wp.array(dtype=wp.int32),
    pb_state: wp.array2d(dtype=wp.int32),
    pb_timer: wp.array2d(dtype=wp.float32),
    pulse_radius: float,
    pulse_damage: float,
    pulse_count: int,
    active_warmup_seconds: float,
    pulse_interval_seconds: float,
    dormant_min_seconds: float,
    dormant_max_seconds: float,
    step_count_arr: wp.array(dtype=wp.int32),
    light_dirty: wp.array(dtype=wp.uint8),
    episode: EpisodeState,
    corpse_duration_seconds: float,
) -> None:
    world, slot = wp.tid()
    step_count = step_count_arr[world]
    if slot >= pb_count[world]:
        return
    src_idx = pb_src_idx[world, slot]
    state = pb_state[world, src_idx]
    timer = pb_timer[world, src_idx]
    # Movement rotates the window before this system; its cached index is
    # refreshed during the later refill. Translate the outgoing coordinates
    # into the new frame so a due pulse still reads and damages at its plant.
    lx = pb_local_x[world, slot] - sliding.pending_shift_dx_page[world] * WINDOW_PAGE_SIZE_XY
    ly = pb_local_y[world, slot] - sliding.pending_shift_dy_page[world] * WINDOW_PAGE_SIZE_XY
    lz = pb_local_z[world, slot]
    if state < 0:
        initial_window = window_voxel_view(storage.voxels, sliding.sliding_enabled,
                                          sliding.ring_base_px, sliding.ring_base_py)
        initial_shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
        initial_coord = grid_coord(lx, ly, lz)
        state = 0
        if get_block_by_window_coords(initial_window, world, initial_coord, initial_shape) == BLOCK_PULSE_BLOSSOM_ON:
            state = 1
            timer = active_warmup_seconds
        pb_state[world, src_idx] = state
    timer = timer - SIMULATION_DT
    if timer > 0.0:
        pb_timer[world, src_idx] = timer
        return

    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    coord = grid_coord(lx, ly, lz)
    current_block = get_block_by_window_coords(window, world, coord, shape)

    # Slot order is incidental to a parallel window scan; source coordinates
    # keep the same plant's subsequent dormant draws stable across rescans.
    seed = (
        wp.uint32(world) * wp.uint32(2654435761)
        + wp.uint32(lx + sliding.window_origin_x[world] - geometry.source_origin_x) * wp.uint32(73856093)
        + wp.uint32(ly + sliding.window_origin_y[world] - geometry.source_origin_y) * wp.uint32(19349663)
        + wp.uint32(lz + geometry.source_window_z_start) * wp.uint32(83492791)
        + wp.uint32(step_count) * wp.uint32(19349663)
        + wp.uint32(2166136261)
    )
    rng = wp.rand_init(int(seed))
    span = dormant_max_seconds - dormant_min_seconds

    if state == 0:
        if current_block == BLOCK_PULSE_BLOSSOM:
            set_block_by_window_coords(window, world, coord, shape, BLOCK_PULSE_BLOSSOM_ON)
            light_dirty[world] = wp.uint8(1)
            wp.atomic_or(episode.render_dirty, world, int(RenderDirtyState.VISUALS_INVALIDATED))
            pb_state[world, src_idx] = 1
            pb_timer[world, src_idx] = active_warmup_seconds
        else:
            r0 = dormant_min_seconds + wp.randf(rng) * span
            r1 = dormant_min_seconds + wp.randf(rng) * span
            pb_timer[world, src_idx] = 0.5 * (r0 + r1)
        return

    if current_block != BLOCK_PULSE_BLOSSOM_ON:
        pb_state[world, src_idx] = 0
        r0 = dormant_min_seconds + wp.randf(rng) * span
        r1 = dormant_min_seconds + wp.randf(rng) * span
        pb_timer[world, src_idx] = 0.5 * (r0 + r1)
        return

    if state == 1:
        pb_state[world, src_idx] = 2
        pb_timer[world, src_idx] = pulse_interval_seconds
        return

    if state <= pulse_count + 1:
        cx = float(lx) + 0.5
        cy = float(ly) + 0.5
        cz = float(lz) + 0.5
        _apply_pulse_blossom_damage(
            player, mobs, max_mobs, world,
            cx, cy, cz, pulse_radius, pulse_damage, corpse_duration_seconds,
        )
        pb_state[world, src_idx] = state + 1
        pb_timer[world, src_idx] = pulse_interval_seconds
        return

    set_block_by_window_coords(window, world, coord, shape, BLOCK_PULSE_BLOSSOM)
    light_dirty[world] = wp.uint8(1)
    wp.atomic_or(episode.render_dirty, world, int(RenderDirtyState.VISUALS_INVALIDATED))
    pb_state[world, src_idx] = 0
    r0 = dormant_min_seconds + wp.randf(rng) * span
    r1 = dormant_min_seconds + wp.randf(rng) * span
    pb_timer[world, src_idx] = 0.5 * (r0 + r1)


@wp.func
def _tick_globo_flora_spread_for_slot(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    light_level: wp.array4d(dtype=wp.uint8),
    flora_local_x: wp.array2d(dtype=wp.int32),
    flora_local_y: wp.array2d(dtype=wp.int32),
    flora_local_z: wp.array2d(dtype=wp.int32),
    flora_block_id: wp.array2d(dtype=wp.int32),
    flora_count: wp.array(dtype=wp.int32),
    chance_per_step: float,
    density_cap: int,
    step_count_arr: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
    world: int,
    slot: int,
) -> None:
    step_count = step_count_arr[world]
    if slot >= flora_count[world]:
        return
    seed = (
        wp.uint32(world) * wp.uint32(2654435761)
        + wp.uint32(slot) * wp.uint32(374761393)
        + wp.uint32(step_count) * wp.uint32(19349663)
        + wp.uint32(2166136261)
    )
    rng = wp.rand_init(int(seed))
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    lx = flora_local_x[world, slot]
    ly = flora_local_y[world, slot]
    lz = flora_local_z[world, slot]
    block_id = flora_block_id[world, slot]
    current = get_block_by_window_coords(window, world, grid_coord(lx, ly, lz), shape)
    if current != block_id:
        return
    # Flora spread requires daylight >= 13 at the source node.
    src_light = globo_noon_light(light_level, materials.collision_solid, window, world, lx, ly, lz, shape)
    if src_light < 13:
        return
    ox = wp.randi(rng, -4, 5)
    oy = wp.randi(rng, -4, 5)
    oz = wp.randi(rng, -2, 3)
    tx = lx + ox
    ty = ly + oy
    tz = lz + oz
    if ox == 0 and oy == 0 and oz == 0:
        return
    target_coord = grid_coord(tx, ty, tz)
    target_block = get_block_by_window_coords(window, world, target_coord, shape)
    if target_block != BLOCK_AIR:
        return
    below_coord = grid_coord(tx, ty, tz - 1)
    below = get_block_by_window_coords(window, world, below_coord, shape)
    if materials.food_for_grazing[below] == wp.uint8(0):
        return
    tgt_light = globo_noon_light(light_level, materials.collision_solid, window, world, tx, ty, tz, shape)
    if tgt_light < 13:
        return
    density = int(0)
    for nx in range(-4, 5):
        for ny in range(-4, 5):
            neighbor = get_block_by_window_coords(
                window, world, grid_coord(tx + nx, ty + ny, tz), shape,
            )
            if neighbor == block_id:
                density = density + 1
                if density >= density_cap:
                    return
    set_block_by_window_coords(window, world, target_coord, shape, block_id)
    record_light_edit(light_edits, world, target_coord, BLOCK_AIR, block_id)


# One thread per world walks that world's list in order. Plants of one world
# read and write neighbouring cells, so a thread per plant raced: repeated or
# captured runs grew different worlds on CUDA.
@wp.kernel(enable_backward=False)
def tick_globo_flora_spread_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    light_level: wp.array4d(dtype=wp.uint8),
    air_temperature: wp.array(dtype=wp.float32),
    flora_local_x: wp.array2d(dtype=wp.int32),
    flora_local_y: wp.array2d(dtype=wp.int32),
    flora_local_z: wp.array2d(dtype=wp.int32),
    flora_block_id: wp.array2d(dtype=wp.int32),
    flora_count: wp.array(dtype=wp.int32),
    chance_per_step: float,
    density_cap: int,
    step_count_arr: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
) -> None:
    world = wp.tid()
    # Walk the list by geometric gaps between acting plants (plant_events).
    if chance_per_step <= 0.0:
        return
    temp = air_temperature[0]
    if temp < 0.0 or temp > 40.0:
        return
    plants = wp.min(flora_count[world], flora_local_x.shape[1])
    gap_scale = plant_event_gap_scale(chance_per_step)
    rng = wp.rand_init(plant_event_seed(world, step_count_arr[world], FLORA_SPREAD_EVENTS))
    slot = int(0)
    while slot < plants:
        gap = wp.floor(wp.log(1.0 - wp.randf(rng)) * gap_scale)
        if gap >= float(plants - slot):
            break
        slot = slot + int(gap)
        _tick_globo_flora_spread_for_slot(
            storage, materials, sliding, geometry, light_level, flora_local_x, flora_local_y, flora_local_z, flora_block_id, flora_count, chance_per_step, density_cap, step_count_arr, light_edits,
            world, slot,
        )
        slot = slot + 1


@wp.func
def _tick_globo_mushroom_spread_for_slot(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    light_level: wp.array4d(dtype=wp.uint8),
    mushroom_local_x: wp.array2d(dtype=wp.int32),
    mushroom_local_y: wp.array2d(dtype=wp.int32),
    mushroom_local_z: wp.array2d(dtype=wp.int32),
    mushroom_block_id: wp.array2d(dtype=wp.int32),
    mushroom_count: wp.array(dtype=wp.int32),
    chance_per_step: float,
    light_max: int,
    step_count_arr: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
    world: int,
    slot: int,
) -> None:
    step_count = step_count_arr[world]
    if slot >= mushroom_count[world]:
        return
    seed = (
        wp.uint32(world) * wp.uint32(2654435761)
        + wp.uint32(slot) * wp.uint32(374761393)
        + wp.uint32(step_count) * wp.uint32(19349663)
        + wp.uint32(2166136261)
    )
    rng = wp.rand_init(int(seed))
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    lx = mushroom_local_x[world, slot]
    ly = mushroom_local_y[world, slot]
    lz = mushroom_local_z[world, slot]
    block_id = mushroom_block_id[world, slot]
    current = get_block_by_window_coords(window, world, grid_coord(lx, ly, lz), shape)
    if current != block_id:
        return
    src_light = globo_noon_light(light_level, materials.collision_solid, window, world, lx, ly, lz, shape)
    if src_light > light_max:
        return
    ox = wp.randi(rng, -1, 2)
    oy = wp.randi(rng, -1, 2)
    oz = wp.randi(rng, -2, 2)
    if ox == 0 and oy == 0 and oz == 0:
        return
    tx = lx + ox
    ty = ly + oy
    tz = lz + oz
    target_coord = grid_coord(tx, ty, tz)
    target_block = get_block_by_window_coords(window, world, target_coord, shape)
    if target_block != BLOCK_AIR:
        return
    below = get_block_by_window_coords(window, world, grid_coord(tx, ty, tz - 1), shape)
    if materials.food_for_grazing[below] == wp.uint8(0):
        return
    tgt_light = globo_noon_light(light_level, materials.collision_solid, window, world, tx, ty, tz, shape)
    if tgt_light > light_max:
        return
    set_block_by_window_coords(window, world, target_coord, shape, block_id)
    record_light_edit(light_edits, world, target_coord, BLOCK_AIR, block_id)


# One thread per world walks that world's list in order. Plants of one world
# read and write neighbouring cells, so a thread per plant raced: repeated or
# captured runs grew different worlds on CUDA.
@wp.kernel(enable_backward=False)
def tick_globo_mushroom_spread_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    light_level: wp.array4d(dtype=wp.uint8),
    mushroom_local_x: wp.array2d(dtype=wp.int32),
    mushroom_local_y: wp.array2d(dtype=wp.int32),
    mushroom_local_z: wp.array2d(dtype=wp.int32),
    mushroom_block_id: wp.array2d(dtype=wp.int32),
    mushroom_count: wp.array(dtype=wp.int32),
    chance_per_step: float,
    light_max: int,
    step_count_arr: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
) -> None:
    world = wp.tid()
    # Walk the list by geometric gaps between acting plants (plant_events).
    if chance_per_step <= 0.0:
        return
    plants = wp.min(mushroom_count[world], mushroom_local_x.shape[1])
    gap_scale = plant_event_gap_scale(chance_per_step)
    rng = wp.rand_init(plant_event_seed(world, step_count_arr[world], MUSHROOM_SPREAD_EVENTS))
    slot = int(0)
    while slot < plants:
        gap = wp.floor(wp.log(1.0 - wp.randf(rng)) * gap_scale)
        if gap >= float(plants - slot):
            break
        slot = slot + int(gap)
        _tick_globo_mushroom_spread_for_slot(
            storage, materials, sliding, geometry, light_level, mushroom_local_x, mushroom_local_y, mushroom_local_z, mushroom_block_id, mushroom_count, chance_per_step, light_max, step_count_arr, light_edits,
            world, slot,
        )
        slot = slot + 1


@wp.func
def _tick_globo_cane_growth_for_slot(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    cane_local_x: wp.array2d(dtype=wp.int32),
    cane_local_y: wp.array2d(dtype=wp.int32),
    cane_local_z: wp.array2d(dtype=wp.int32),
    cane_block_id: wp.array2d(dtype=wp.int32),
    cane_count: wp.array(dtype=wp.int32),
    chance_per_step: float,
    light_min: int,
    max_height: int,
    step_count_arr: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
    world: int,
    slot: int,
) -> None:
    if slot >= cane_count[world]:
        return
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    bx = cane_local_x[world, slot]
    by = cane_local_y[world, slot]
    bz = cane_local_z[world, slot]
    block_id = cane_block_id[world, slot]
    base_block = get_block_by_window_coords(window, world, grid_coord(bx, by, bz), shape)
    if base_block != block_id:
        return
    h = int(0)
    tz = bz
    while h < max_height:
        tz = bz + h
        cur = get_block_by_window_coords(window, world, grid_coord(bx, by, tz), shape)
        if cur != block_id:
            break
        h = h + 1
    if h >= max_height:
        return
    next_block = get_block_by_window_coords(window, world, grid_coord(bx, by, tz), shape)
    if next_block != BLOCK_AIR:
        return
    sky_light = globo_noon_light(light_level, collision_solid, window, world, bx, by, tz, shape)
    if sky_light < light_min:
        return
    set_block_by_window_coords(window, world, grid_coord(bx, by, tz), shape, block_id)
    record_light_edit(light_edits, world, grid_coord(bx, by, tz), BLOCK_AIR, block_id)


# One thread per world walks that world's list in order. Plants of one world
# read and write neighbouring cells, so a thread per plant raced: repeated or
# captured runs grew different worlds on CUDA.
@wp.kernel(enable_backward=False)
def tick_globo_cane_growth_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    air_temperature: wp.array(dtype=wp.float32),
    cane_local_x: wp.array2d(dtype=wp.int32),
    cane_local_y: wp.array2d(dtype=wp.int32),
    cane_local_z: wp.array2d(dtype=wp.int32),
    cane_block_id: wp.array2d(dtype=wp.int32),
    cane_count: wp.array(dtype=wp.int32),
    chance_per_step: float,
    light_min: int,
    max_height: int,
    step_count_arr: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
) -> None:
    world = wp.tid()
    # Walk the list by geometric gaps between acting plants (plant_events).
    if chance_per_step <= 0.0:
        return
    temp = air_temperature[0]
    if temp < 10.0 or temp > 40.0:
        return
    plants = wp.min(cane_count[world], cane_local_x.shape[1])
    gap_scale = plant_event_gap_scale(chance_per_step)
    rng = wp.rand_init(plant_event_seed(world, step_count_arr[world], CANE_GROWTH_EVENTS))
    slot = int(0)
    while slot < plants:
        gap = wp.floor(wp.log(1.0 - wp.randf(rng)) * gap_scale)
        if gap >= float(plants - slot):
            break
        slot = slot + int(gap)
        _tick_globo_cane_growth_for_slot(
            storage, sliding, geometry, light_level, collision_solid, cane_local_x, cane_local_y, cane_local_z, cane_block_id, cane_count, chance_per_step, light_min, max_height, step_count_arr, light_edits,
            world, slot,
        )
        slot = slot + 1


@wp.func
def _tick_globo_surface_spread_for_slot(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    barren_local_x: wp.array2d(dtype=wp.int32),
    barren_local_y: wp.array2d(dtype=wp.int32),
    barren_local_z: wp.array2d(dtype=wp.int32),
    barren_count: wp.array(dtype=wp.int32),
    soil_sediment_lut: wp.array(dtype=wp.int32),
    sea_level_z: int,
    chance_per_step: float,
    light_min: int,
    step_count_arr: wp.array(dtype=wp.int32),
    time_of_day: wp.array(dtype=wp.float32),
    light_edits: PendingLightEdits,
    world: int,
    slot: int,
) -> None:
    if time_of_day[world] < 0.2 or time_of_day[world] > 0.8:
        return
    if slot >= barren_count[world]:
        return
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    lx = barren_local_x[world, slot]
    ly = barren_local_y[world, slot]
    lz = barren_local_z[world, slot]
    # Surface grass spread requires altitude y >= 5 above sea level.
    if lz + geometry.source_window_z_start - sea_level_z < 5:
        return
    current = get_block_by_window_coords(window, world, grid_coord(lx, ly, lz), shape)
    if current == BLOCK_AIR or soil_sediment_lut[current] != 0:
        return
    # Barren grassland soil spreads back into grassland soil just like bare clay.
    target_sediment = current
    if current == BLOCK_GRASSLAND_BARREN_SOIL:
        target_sediment = BLOCK_CLAY
    # Above must be air with daylight >= light_min.
    above = get_block_by_window_coords(window, world, grid_coord(lx, ly, lz + 1), shape)
    if above != BLOCK_AIR:
        return
    above_light = globo_noon_light(light_level, collision_solid, window, world, lx, ly, lz + 1, shape)
    if above_light < light_min:
        return
    spread_to = int(0)
    for nx in range(-1, 2):
        for ny in range(-1, 2):
            for nz in range(-1, 2):
                if nx == 0 and ny == 0 and nz == 0:
                    continue
                n = get_block_by_window_coords(
                    window, world, grid_coord(lx + nx, ly + ny, lz + nz), shape,
                )
                if soil_sediment_lut[n] == target_sediment:
                    spread_to = n
    if spread_to == 0:
        return
    set_block_by_window_coords(
        window, world, grid_coord(lx, ly, lz), shape, spread_to,
    )
    record_light_edit(light_edits, world, grid_coord(lx, ly, lz), current, spread_to)


# One thread per world walks that world's list in order. Plants of one world
# read and write neighbouring cells, so a thread per plant raced: repeated or
# captured runs grew different worlds on CUDA.
@wp.kernel(enable_backward=False)
def tick_globo_surface_spread_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    barren_local_x: wp.array2d(dtype=wp.int32),
    barren_local_y: wp.array2d(dtype=wp.int32),
    barren_local_z: wp.array2d(dtype=wp.int32),
    barren_count: wp.array(dtype=wp.int32),
    soil_sediment_lut: wp.array(dtype=wp.int32),
    sea_level_z: int,
    chance_per_step: float,
    light_min: int,
    step_count_arr: wp.array(dtype=wp.int32),
    time_of_day: wp.array(dtype=wp.float32),
    light_edits: PendingLightEdits,
) -> None:
    world = wp.tid()
    # Walk the list by geometric gaps between acting plants (plant_events).
    if chance_per_step <= 0.0:
        return
    plants = wp.min(barren_count[world], barren_local_x.shape[1])
    gap_scale = plant_event_gap_scale(chance_per_step)
    rng = wp.rand_init(plant_event_seed(world, step_count_arr[world], SURFACE_SPREAD_EVENTS))
    slot = int(0)
    while slot < plants:
        gap = wp.floor(wp.log(1.0 - wp.randf(rng)) * gap_scale)
        if gap >= float(plants - slot):
            break
        slot = slot + int(gap)
        _tick_globo_surface_spread_for_slot(
            storage, sliding, geometry, light_level, collision_solid, barren_local_x, barren_local_y, barren_local_z, barren_count, soil_sediment_lut, sea_level_z, chance_per_step, light_min, step_count_arr, time_of_day, light_edits,
            world, slot,
        )
        slot = slot + 1


@wp.func
def _tick_globo_buried_grass_for_slot(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    grass_local_x: wp.array2d(dtype=wp.int32),
    grass_local_y: wp.array2d(dtype=wp.int32),
    grass_local_z: wp.array2d(dtype=wp.int32),
    grass_count: wp.array(dtype=wp.int32),
    soil_sediment_lut: wp.array(dtype=wp.int32),
    chance_per_step: float,
    light_max: int,
    step_count_arr: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
    world: int,
    slot: int,
) -> None:
    if slot >= grass_count[world]:
        return
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    lx = grass_local_x[world, slot]
    ly = grass_local_y[world, slot]
    lz = grass_local_z[world, slot]
    current = get_block_by_window_coords(window, world, grid_coord(lx, ly, lz), shape)
    reverted = soil_sediment_lut[current]
    if reverted == 0:
        return
    above_light = globo_noon_light(light_level, collision_solid, window, world, lx, ly, lz + 1, shape)
    if above_light >= light_max:
        return
    set_block_by_window_coords(
        window, world, grid_coord(lx, ly, lz), shape, reverted,
    )
    record_light_edit(light_edits, world, grid_coord(lx, ly, lz), current, reverted)


# One thread per world walks that world's list in order. Plants of one world
# read and write neighbouring cells, so a thread per plant raced: repeated or
# captured runs grew different worlds on CUDA.
@wp.kernel(enable_backward=False)
def tick_globo_buried_grass_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    grass_local_x: wp.array2d(dtype=wp.int32),
    grass_local_y: wp.array2d(dtype=wp.int32),
    grass_local_z: wp.array2d(dtype=wp.int32),
    grass_count: wp.array(dtype=wp.int32),
    soil_sediment_lut: wp.array(dtype=wp.int32),
    chance_per_step: float,
    light_max: int,
    step_count_arr: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
) -> None:
    world = wp.tid()
    # Walk the list by geometric gaps between acting plants (plant_events).
    if chance_per_step <= 0.0:
        return
    plants = wp.min(grass_count[world], grass_local_x.shape[1])
    gap_scale = plant_event_gap_scale(chance_per_step)
    rng = wp.rand_init(plant_event_seed(world, step_count_arr[world], BURIED_GRASS_EVENTS))
    slot = int(0)
    while slot < plants:
        gap = wp.floor(wp.log(1.0 - wp.randf(rng)) * gap_scale)
        if gap >= float(plants - slot):
            break
        slot = slot + int(gap)
        _tick_globo_buried_grass_for_slot(
            storage, sliding, geometry, light_level, collision_solid, grass_local_x, grass_local_y, grass_local_z, grass_count, soil_sediment_lut, chance_per_step, light_max, step_count_arr, light_edits,
            world, slot,
        )
        slot = slot + 1


@wp.func
def _tick_globo_undersea_spread_for_slot(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    submerged_overlay: WindowVoxelView,
    local_x: wp.array2d(dtype=wp.int32),
    local_y: wp.array2d(dtype=wp.int32),
    local_z: wp.array2d(dtype=wp.int32),
    block_id_arr: wp.array2d(dtype=wp.int32),
    substrate_arr: wp.array2d(dtype=wp.int32),
    count: wp.array(dtype=wp.int32),
    water_block_id: int,
    chance_per_step: float,
    density_cap: int,
    step_count_arr: wp.array(dtype=wp.int32),
    world: int,
    slot: int,
) -> None:
    step_count = step_count_arr[world]
    if slot >= count[world]:
        return
    seed = (
        wp.uint32(world) * wp.uint32(2654435761)
        + wp.uint32(slot) * wp.uint32(374761393)
        + wp.uint32(step_count) * wp.uint32(19349663)
        + wp.uint32(2166136261)
    )
    rng = wp.rand_init(int(seed))
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    # Reads use the raw voxel arrays and this world's ring scalars, like the
    # engine's raycasts. Passing the two window views through the 81-cell
    # density scan and the seabed walk compiled to an out-of-bounds local
    # read on CUDA (an illegal memory access) once this system started
    # running in generated worlds.
    main = storage.voxels
    overlay = submerged_overlay.voxels
    ring_on = sliding.sliding_enabled[world]
    ring_px = sliding.ring_base_px[world]
    ring_py = sliding.ring_base_py[world]
    lx = local_x[world, slot]
    ly = local_y[world, slot]
    lz = local_z[world, slot]
    block_id = block_id_arr[world, slot]
    substrate = substrate_arr[world, slot]
    overlay_current = get_block_by_window_coords_prehoisted(
        overlay, world, lx, ly, lz, shape, ring_on, ring_px, ring_py,
    )
    if overlay_current != block_id:
        return
    density = int(0)
    for nx in range(-4, 5):
        for ny in range(-4, 5):
            n = get_block_by_window_coords_prehoisted(
                overlay, world, lx + nx, ly + ny, lz, shape, ring_on, ring_px, ring_py,
            )
            if n == block_id:
                density = density + 1
                if density >= density_cap:
                    return
    ox = wp.randi(rng, -4, 5)
    oy = wp.randi(rng, -4, 5)
    oz = wp.randi(rng, -2, 3)
    tx = lx + ox
    ty = ly + oy
    tz = lz + oz
    target_main = get_block_by_window_coords_prehoisted(main, world, tx, ty, tz, shape, ring_on, ring_px, ring_py)
    if target_main != water_block_id:
        return
    seabed_z = tz
    for _ in range(geometry.window_z):
        below = get_block_by_window_coords_prehoisted(
            main, world, tx, ty, seabed_z - 1, shape, ring_on, ring_px, ring_py,
        )
        if below != water_block_id:
            break
        seabed_z = seabed_z - 1
        if seabed_z <= 0:
            return
    seabed_block = get_block_by_window_coords_prehoisted(
        main, world, tx, ty, seabed_z - 1, shape, ring_on, ring_px, ring_py,
    )
    if seabed_block != substrate:
        return
    overlay_at_target = get_block_by_window_coords_prehoisted(
        overlay, world, tx, ty, seabed_z, shape, ring_on, ring_px, ring_py,
    )
    if overlay_at_target != 0:
        return
    set_block_by_window_coords(
        submerged_overlay, world, grid_coord(tx, ty, seabed_z), shape, block_id,
    )


# One thread per world walks that world's list in order. Plants of one world
# read and write neighbouring cells, so a thread per plant raced: repeated or
# captured runs grew different worlds on CUDA.
@wp.kernel(enable_backward=False)
def tick_globo_undersea_spread_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    submerged_overlay: WindowVoxelView,
    local_x: wp.array2d(dtype=wp.int32),
    local_y: wp.array2d(dtype=wp.int32),
    local_z: wp.array2d(dtype=wp.int32),
    block_id_arr: wp.array2d(dtype=wp.int32),
    substrate_arr: wp.array2d(dtype=wp.int32),
    count: wp.array(dtype=wp.int32),
    water_block_id: int,
    chance_per_step: float,
    density_cap: int,
    step_count_arr: wp.array(dtype=wp.int32),
) -> None:
    world = wp.tid()
    # Walk the list by geometric gaps between acting plants (plant_events).
    if chance_per_step <= 0.0:
        return
    plants = wp.min(count[world], local_x.shape[1])
    gap_scale = plant_event_gap_scale(chance_per_step)
    rng = wp.rand_init(plant_event_seed(world, step_count_arr[world], UNDERSEA_SPREAD_EVENTS))
    slot = int(0)
    while slot < plants:
        gap = wp.floor(wp.log(1.0 - wp.randf(rng)) * gap_scale)
        if gap >= float(plants - slot):
            break
        slot = slot + int(gap)
        _tick_globo_undersea_spread_for_slot(
            storage, sliding, geometry, submerged_overlay, local_x, local_y, local_z, block_id_arr, substrate_arr, count, water_block_id, chance_per_step, density_cap, step_count_arr,
            world, slot,
        )
        slot = slot + 1


@wp.func
def _tick_globo_thorns_fruit_for_slot(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    thorns_local_x: wp.array2d(dtype=wp.int32),
    thorns_local_y: wp.array2d(dtype=wp.int32),
    thorns_local_z: wp.array2d(dtype=wp.int32),
    thorns_count: wp.array(dtype=wp.int32),
    chance_per_step: float,
    step_count_arr: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
    world: int,
    slot: int,
) -> None:
    if slot >= thorns_count[world]:
        return
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    lx = thorns_local_x[world, slot]
    ly = thorns_local_y[world, slot]
    lz = thorns_local_z[world, slot]
    coord = grid_coord(lx, ly, lz)
    current = get_block_by_window_coords(window, world, coord, shape)
    if current != BLOCK_THORNS:
        return
    set_block_by_window_coords(window, world, coord, shape, BLOCK_THORNS_FRUIT)
    record_light_edit(light_edits, world, coord, BLOCK_THORNS, BLOCK_THORNS_FRUIT)


# One thread per world walks that world's list in order. Plants of one world
# read and write neighbouring cells, so a thread per plant raced: repeated or
# captured runs grew different worlds on CUDA.
@wp.kernel(enable_backward=False)
def tick_globo_thorns_fruit_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    thorns_local_x: wp.array2d(dtype=wp.int32),
    thorns_local_y: wp.array2d(dtype=wp.int32),
    thorns_local_z: wp.array2d(dtype=wp.int32),
    thorns_count: wp.array(dtype=wp.int32),
    chance_per_step: float,
    step_count_arr: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
) -> None:
    world = wp.tid()
    # Walk the list by geometric gaps between acting plants (plant_events).
    if chance_per_step <= 0.0:
        return
    plants = wp.min(thorns_count[world], thorns_local_x.shape[1])
    gap_scale = plant_event_gap_scale(chance_per_step)
    rng = wp.rand_init(plant_event_seed(world, step_count_arr[world], THORNS_FRUIT_EVENTS))
    slot = int(0)
    while slot < plants:
        gap = wp.floor(wp.log(1.0 - wp.randf(rng)) * gap_scale)
        if gap >= float(plants - slot):
            break
        slot = slot + int(gap)
        _tick_globo_thorns_fruit_for_slot(
            storage, sliding, geometry, thorns_local_x, thorns_local_y, thorns_local_z, thorns_count, chance_per_step, step_count_arr, light_edits,
            world, slot,
        )
        slot = slot + 1


__all__ = [
    "reset_globo_pulse_blossom_state_kernel",
    "tick_globo_pulse_blossoms_kernel",
    "tick_globo_thorns_fruit_kernel",
    "tick_globo_flora_spread_kernel",
    "tick_globo_mushroom_spread_kernel",
    "tick_globo_cane_growth_kernel",
    "tick_globo_surface_spread_kernel",
    "tick_globo_buried_grass_kernel",
    "tick_globo_undersea_spread_kernel",
]
