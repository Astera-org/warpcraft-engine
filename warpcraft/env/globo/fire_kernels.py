from __future__ import annotations

# Globo fire: flames, embers, lava sparks and lightning.
#
# A flame burns in an air cell next to the flammable block feeding it; when it
# burns out it may leave an ember in that block, and an ember may set its
# flammable neighbours alight. Each world keeps its flames and embers in two
# lists of window-local cells with timers.
#
# One thread per world walks each list in slot order. It draws from a per-world
# random stream, queues its block edits in order and appends to the other list
# itself, so a run repeats exactly; a thread per slot raced for the appends and
# the edit queue. The walk also compacts the list: entries that burnt out or
# lost their block drop out and later ones move down, so the slots are reused
# and the count is the number of live fires. A fire starts only when its list
# has a free slot, so no fire block exists without an entry to burn it out.
#
# A slide or recenter can carry a fire out of the window. Its block is then in
# the persistent edits but no longer in the window, so the walk burns it out
# there, recording air at its world cell; otherwise it would burn forever when
# the player came back. New fires start only inside the window: window reads
# return air outside it, which says nothing about the real block.
import warp as wp

from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_ICE,
    BLOCK_LAVA,
    BLOCK_PACKED_ICE,
    BLOCK_SNOW,
    BLOCK_SNOW_LAYER,
    BLOCK_WATER,
    SIMULATION_DT,
)
from .blocks import BLOCK_FRESHWATER
from .noon_light import globo_noon_light
from warpcraft.engine.grid_access import get_block_by_window_coords
from warpcraft.engine.grid_types import GridShape, WindowVoxelView, grid_coord, grid_shape, window_voxel_view
from warpcraft.engine.kernel_components import (
    BlockRules,
    PendingEditQueue,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from warpcraft.engine.light_propagation import PendingLightEdits, record_light_edit
from warpcraft.engine.persistent_edit_kernels import enqueue_window_edit, record_persistent_edit

from .flora import BLOCK_EMBER, BLOCK_FLAME
from .plant_events import (
    EMBER_EVENTS,
    FLAME_EVENTS,
    LAVA_SPARK_EVENTS,
    plant_event_gap_scale,
    plant_event_seed,
)
from .temperature_state import GloboFireState
from .weather_kernels import LightningStrike

_LIGHTNING_BURST_FLASH_AT_A = 8
_FLAME_SECONDS_MIN = 20.0
_FLAME_SECONDS_SPREAD = 30.0
_EMBER_SECONDS = 30.0


@wp.func
def _in_window(shape: GridShape, x: int, y: int, z: int) -> bool:
    return x >= 0 and x < shape.x and y >= 0 and y < shape.y and z >= 0 and z < shape.z


@wp.func
def _burn_out_beyond_window(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    x: int,
    y: int,
    z: int,
) -> None:
    record_persistent_edit(
        storage.edits, world,
        sliding.window_origin_x[world] + x - geometry.source_origin_x,
        sliding.window_origin_y[world] + y - geometry.source_origin_y,
        geometry.source_window_z_start + z,
        BLOCK_AIR, 0,
    )


@wp.func
def _start_flame(
    fire: GloboFireState,
    world: int,
    x: int,
    y: int,
    z: int,
    source_x: int,
    source_y: int,
    source_z: int,
    ttl: float,
) -> None:
    slot = fire.flame_count[world]
    fire.flame_local_x[world, slot] = x
    fire.flame_local_y[world, slot] = y
    fire.flame_local_z[world, slot] = z
    fire.flame_source_x[world, slot] = source_x
    fire.flame_source_y[world, slot] = source_y
    fire.flame_source_z[world, slot] = source_z
    fire.flame_ttl[world, slot] = ttl
    fire.flame_count[world] = slot + 1


@wp.func
def _start_ember(fire: GloboFireState, world: int, x: int, y: int, z: int) -> None:
    slot = fire.ember_count[world]
    fire.ember_local_x[world, slot] = x
    fire.ember_local_y[world, slot] = y
    fire.ember_local_z[world, slot] = z
    fire.ember_ttl[world, slot] = _EMBER_SECONDS
    fire.ember_count[world] = slot + 1


@wp.func
def _flame_has_room(fire: GloboFireState, world: int) -> bool:
    return fire.flame_count[world] < fire.flame_local_x.shape[1]


@wp.func
def _ember_has_room(fire: GloboFireState, world: int) -> bool:
    return fire.ember_count[world] < fire.ember_local_x.shape[1]


@wp.func
def _is_puts_out_fire_block(block_id: int) -> int:
    if (
        block_id == BLOCK_WATER
        or block_id == BLOCK_FRESHWATER
        or block_id == BLOCK_SNOW
        or block_id == BLOCK_SNOW_LAYER
        or block_id == BLOCK_ICE
        or block_id == BLOCK_PACKED_ICE
    ):
        return 1
    return 0


@wp.func
def _has_puts_out_fire_neighbor(window: WindowVoxelView, shape: GridShape, world: int, x: int, y: int, z: int) -> int:
    flat = int(0)
    while flat < 27:
        nx = (flat // 9) - 1
        ny = ((flat // 3) % 3) - 1
        nz = (flat % 3) - 1
        flat = flat + 1
        if nx == 0 and ny == 0 and nz == 0:
            continue
        tx = x + nx
        ty = y + ny
        tz = z + nz
        if not _in_window(shape, tx, ty, tz):
            continue
        b = get_block_by_window_coords(window, world, grid_coord(tx, ty, tz), shape)
        if _is_puts_out_fire_block(b) != 0:
            return 1
    return 0


@wp.func
def _is_rain_exposed(
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    world: int,
    x: int,
    y: int,
    z: int,
    sea_level_z: int,
    rain_active: int,
) -> int:
    if rain_active == 0 or z < sea_level_z - 30:
        return 0
    sky = globo_noon_light(light_level, collision_solid, window, world, x, y, z + 1, shape)
    return 1 if sky >= 15 else 0


@wp.kernel
def tick_globo_flames_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    queue: PendingEditQueue,
    fire: GloboFireState,
    rain_active: wp.array(dtype=wp.int32),
    light_level: wp.array4d(dtype=wp.uint8),
    sea_level_z: int,
    light_dirty_mask: wp.array(dtype=wp.uint8),
    step_count_arr: wp.array(dtype=wp.int32),
) -> None:
    world = wp.tid()
    count = wp.min(fire.flame_count[world], fire.flame_local_x.shape[1])
    if count == 0:
        return
    window = window_voxel_view(storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    rng = wp.rand_init(plant_event_seed(world, step_count_arr[world], FLAME_EVENTS))
    kept = int(0)
    for slot in range(count):
        ttl = fire.flame_ttl[world, slot]
        fx = fire.flame_local_x[world, slot]
        fy = fire.flame_local_y[world, slot]
        fz = fire.flame_local_z[world, slot]
        sx = fire.flame_source_x[world, slot]
        sy = fire.flame_source_y[world, slot]
        sz = fire.flame_source_z[world, slot]
        if ttl <= 0.0:
            continue
        if not _in_window(shape, fx, fy, fz):
            _burn_out_beyond_window(storage, sliding, geometry, world, fx, fy, fz)
            continue
        if get_block_by_window_coords(window, world, grid_coord(fx, fy, fz), shape) != BLOCK_FLAME:
            continue
        ttl = ttl - SIMULATION_DT
        if ttl > 0.0:
            fire.flame_local_x[world, kept] = fx
            fire.flame_local_y[world, kept] = fy
            fire.flame_local_z[world, kept] = fz
            fire.flame_source_x[world, kept] = sx
            fire.flame_source_y[world, kept] = sy
            fire.flame_source_z[world, kept] = sz
            fire.flame_ttl[world, kept] = ttl
            kept += 1
            continue
        # Burnt out: remove flame, and leave an ember unless exposed to rain,
        # adjacent to puts_out_fire, or the 10% burnout roll fails.
        source_block = get_block_by_window_coords(window, world, grid_coord(sx, sy, sz), shape)
        enqueue_window_edit(queue, world, grid_coord(fx, fy, fz), BLOCK_AIR, 0)
        light_dirty_mask[world] = wp.uint8(1)
        if (
            _is_rain_exposed(light_level, materials.collision_solid, window, shape, world, fx, fy, fz, sea_level_z, rain_active[0]) != 0
            or _has_puts_out_fire_neighbor(window, shape, world, fx, fy, fz) != 0
            or wp.randf(rng) < 0.1
        ):
            continue
        if (materials.flammable_level[source_block] > wp.uint8(0) and _in_window(shape, sx, sy, sz)
                and _ember_has_room(fire, world)):
            enqueue_window_edit(queue, world, grid_coord(sx, sy, sz), BLOCK_EMBER, 0)
            _start_ember(fire, world, sx, sy, sz)
    for slot in range(kept, count):
        fire.flame_ttl[world, slot] = 0.0
    fire.flame_count[world] = kept


@wp.kernel
def tick_globo_embers_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    queue: PendingEditQueue,
    fire: GloboFireState,
    rain_active: wp.array(dtype=wp.int32),
    light_level: wp.array4d(dtype=wp.uint8),
    sea_level_z: int,
    light_dirty_mask: wp.array(dtype=wp.uint8),
    step_count_arr: wp.array(dtype=wp.int32),
) -> None:
    world = wp.tid()
    count = wp.min(fire.ember_count[world], fire.ember_local_x.shape[1])
    if count == 0:
        return
    window = window_voxel_view(storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    rng = wp.rand_init(plant_event_seed(world, step_count_arr[world], EMBER_EVENTS))
    kept = int(0)
    for slot in range(count):
        ttl = fire.ember_ttl[world, slot]
        ex = fire.ember_local_x[world, slot]
        ey = fire.ember_local_y[world, slot]
        ez = fire.ember_local_z[world, slot]
        if ttl <= 0.0:
            continue
        if not _in_window(shape, ex, ey, ez):
            _burn_out_beyond_window(storage, sliding, geometry, world, ex, ey, ez)
            continue
        if get_block_by_window_coords(window, world, grid_coord(ex, ey, ez), shape) != BLOCK_EMBER:
            continue
        ttl = ttl - SIMULATION_DT
        # Embers re-check every 30 s: 5% die, exposed rain or puts_out_fire
        # extinguishes, else reset the 30 s timer and spread with chance
        # flammable * 0.25 / 100.
        timer_fired = ttl <= 0.0
        if timer_fired:
            dies = (
                wp.randf(rng) < 0.05
                or _is_rain_exposed(light_level, materials.collision_solid, window, shape, world, ex, ey, ez, sea_level_z, rain_active[0]) != 0
                or _has_puts_out_fire_neighbor(window, shape, world, ex, ey, ez) != 0
            )
            if dies:
                enqueue_window_edit(queue, world, grid_coord(ex, ey, ez), BLOCK_AIR, 0)
                light_dirty_mask[world] = wp.uint8(1)
                continue
            ttl = _EMBER_SECONDS
        fire.ember_local_x[world, kept] = ex
        fire.ember_local_y[world, kept] = ey
        fire.ember_local_z[world, kept] = ez
        fire.ember_ttl[world, kept] = ttl
        kept += 1
        if not timer_fired:
            continue
        # Each flammable neighbour catches with chance flammable * 0.25 / 100,
        # lighting a flame in the first air cell beside it.
        flat_n = int(0)
        while flat_n < 27:
            nx = (flat_n // 9) - 1
            ny = ((flat_n // 3) % 3) - 1
            nz = (flat_n % 3) - 1
            flat_n = flat_n + 1
            if nx == 0 and ny == 0 and nz == 0:
                continue
            tx = ex + nx
            ty = ey + ny
            tz = ez + nz
            if not _in_window(shape, tx, ty, tz):
                continue
            tinder = get_block_by_window_coords(window, world, grid_coord(tx, ty, tz), shape)
            tinder_level = int(materials.flammable_level[tinder])
            if tinder_level == 0:
                continue
            if wp.randf(rng) * 100.0 >= float(tinder_level) * 0.25:
                continue
            flat_a = int(0)
            while flat_a < 27:
                ax_off = (flat_a // 9) - 1
                ay_off = ((flat_a // 3) % 3) - 1
                az_off = (flat_a % 3) - 1
                flat_a = flat_a + 1
                if ax_off == 0 and ay_off == 0 and az_off == 0:
                    continue
                ax = tx + ax_off
                ay = ty + ay_off
                az = tz + az_off
                if not _in_window(shape, ax, ay, az):
                    continue
                if get_block_by_window_coords(window, world, grid_coord(ax, ay, az), shape) != BLOCK_AIR:
                    continue
                if _flame_has_room(fire, world):
                    enqueue_window_edit(queue, world, grid_coord(ax, ay, az), BLOCK_FLAME, 0)
                    light_dirty_mask[world] = wp.uint8(1)
                    _start_flame(fire, world, ax, ay, az, tx, ty, tz,
                                 _FLAME_SECONDS_MIN + wp.randf(rng) * _FLAME_SECONDS_SPREAD)
                break
    for slot in range(kept, count):
        fire.ember_ttl[world, slot] = 0.0
    fire.ember_count[world] = kept


@wp.func
def _tick_globo_lava_spark_for_slot(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    queue: PendingEditQueue,
    lava_local_x: wp.array2d(dtype=wp.int32),
    lava_local_y: wp.array2d(dtype=wp.int32),
    lava_local_z: wp.array2d(dtype=wp.int32),
    fire: GloboFireState,
    chance_per_step: float,
    light_edits: PendingLightEdits,
    step_count_arr: wp.array(dtype=wp.int32),
    world: int,
    slot: int,
) -> None:
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    lx = lava_local_x[world, slot]
    ly = lava_local_y[world, slot]
    lz = lava_local_z[world, slot]
    if get_block_by_window_coords(window, world, grid_coord(lx, ly, lz), shape) != BLOCK_LAVA:
        return
    rng = wp.rand_init(plant_event_seed(world, step_count_arr[world] + slot * 131, LAVA_SPARK_EVENTS))
    placed = int(0)
    flat_n = int(0)
    while flat_n < 125:
        nx = (flat_n // 25) - 2
        ny = ((flat_n // 5) % 5) - 2
        nz = (flat_n % 5) - 2
        flat_n = flat_n + 1
        if nx == 0 and ny == 0 and nz == 0:
            continue
        ax = lx + nx
        ay = ly + ny
        az = lz + nz
        if not _in_window(shape, ax, ay, az):
            continue
        neighbour = get_block_by_window_coords(
            window, world, grid_coord(ax, ay, az), shape,
        )
        if neighbour == BLOCK_AIR and placed == 0:
            placed = 1
            if _ember_has_room(fire, world):
                enqueue_window_edit(
                    queue, world, grid_coord(ax, ay, az), BLOCK_EMBER, 0,
                )
                record_light_edit(light_edits, world, grid_coord(ax, ay, az), BLOCK_AIR, BLOCK_EMBER)
                _start_ember(fire, world, ax, ay, az)
        elif wp.abs(nx) <= 1 and wp.abs(ny) <= 1 and wp.abs(nz) <= 1:
            # Lava sparks also ignite adjacent flammable blocks directly
            # with factor 1.0 (flammable / 100).
            tinder_level = int(materials.flammable_level[neighbour])
            if tinder_level > 0 and wp.randi(rng, 0, 100) < tinder_level and _flame_has_room(fire, world):
                flat_f = int(0)
                while flat_f < 27:
                    fx_off = (flat_f // 9) - 1
                    fy_off = ((flat_f // 3) % 3) - 1
                    fz_off = (flat_f % 3) - 1
                    flat_f = flat_f + 1
                    fx = ax + fx_off
                    fy = ay + fy_off
                    fz = az + fz_off
                    if not _in_window(shape, fx, fy, fz):
                        continue
                    if get_block_by_window_coords(window, world, grid_coord(fx, fy, fz), shape) == BLOCK_AIR:
                        enqueue_window_edit(queue, world, grid_coord(fx, fy, fz), BLOCK_FLAME, 0)
                        record_light_edit(light_edits, world, grid_coord(fx, fy, fz), BLOCK_AIR, BLOCK_FLAME)
                        _start_flame(
                            fire, world, fx, fy, fz, ax, ay, az,
                            _FLAME_SECONDS_MIN + wp.randf(rng) * _FLAME_SECONDS_SPREAD,
                        )
                        break


# One thread per world walks its lava list in order, so embers take their
# slots in the same order on every run; a thread per lava cell raced for them.
@wp.kernel
def tick_globo_lava_sparks_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    queue: PendingEditQueue,
    lava_local_x: wp.array2d(dtype=wp.int32),
    lava_local_y: wp.array2d(dtype=wp.int32),
    lava_local_z: wp.array2d(dtype=wp.int32),
    lava_count: wp.array(dtype=wp.int32),
    fire: GloboFireState,
    chance_per_step: float,
    light_edits: PendingLightEdits,
    step_count_arr: wp.array(dtype=wp.int32),
) -> None:
    world = wp.tid()
    # Walk the list by geometric gaps between acting plants (plant_events).
    if chance_per_step <= 0.0:
        return
    plants = wp.min(lava_count[world], lava_local_x.shape[1])
    gap_scale = plant_event_gap_scale(chance_per_step)
    rng = wp.rand_init(plant_event_seed(world, step_count_arr[world], LAVA_SPARK_EVENTS))
    slot = int(0)
    while slot < plants:
        gap = wp.floor(wp.log(1.0 - wp.randf(rng)) * gap_scale)
        if gap >= float(plants - slot):
            break
        slot = slot + int(gap)
        _tick_globo_lava_spark_for_slot(
            storage, materials, sliding, geometry, queue, lava_local_x, lava_local_y, lava_local_z,
            fire, chance_per_step, light_edits, step_count_arr, world, slot,
        )
        slot = slot + 1


# A strike that hit solid ground may set fire to the air cell above it.
@wp.kernel
def tick_globo_lightning_ignite_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    queue: PendingEditQueue,
    materials: BlockRules,
    burst_counter: wp.array(dtype=wp.int32),
    strike: LightningStrike,
    fire: GloboFireState,
    ignite_chance: float,
    light_dirty_mask: wp.array(dtype=wp.uint8),
    step_count_arr: wp.array(dtype=wp.int32),
) -> None:
    world = wp.tid()
    if burst_counter[world] != _LIGHTNING_BURST_FLASH_AT_A:
        return
    ground_z = strike.ground_z[world]
    if ground_z < 0:
        return
    step_count = step_count_arr[world]
    seed = (
        wp.uint32(world) * wp.uint32(2654435761)
        + wp.uint32(step_count) * wp.uint32(374761393)
        + wp.uint32(2166136261)
    )
    rng = wp.rand_init(int(seed))
    if wp.randf(rng) >= ignite_chance:
        return
    window = window_voxel_view(storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    tx = strike.column_x[world]
    ty = strike.column_y[world]
    flame_z = ground_z + 1
    if not _in_window(shape, tx, ty, flame_z) or not _flame_has_room(fire, world):
        return
    ground = get_block_by_window_coords(window, world, grid_coord(tx, ty, ground_z), shape)
    if materials.collision_solid[ground] == wp.uint8(0):
        return
    if get_block_by_window_coords(window, world, grid_coord(tx, ty, flame_z), shape) != BLOCK_AIR:
        return
    enqueue_window_edit(queue, world, grid_coord(tx, ty, flame_z), BLOCK_FLAME, 0)
    light_dirty_mask[world] = wp.uint8(1)
    _start_flame(fire, world, tx, ty, flame_z, tx, ty, ground_z,
                 _FLAME_SECONDS_MIN + wp.randf(rng) * _FLAME_SECONDS_SPREAD)


@wp.kernel
def tick_globo_lava_player_damage_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    player: PlayerState,
    extra_damage_per_step: float,
) -> None:
    world = wp.tid()
    px = player.pos[world, 0]
    py = player.pos[world, 1]
    pz = player.pos[world, 2]
    fx = int(wp.floor(px))
    fy = int(wp.floor(py))
    fz = int(wp.floor(pz + 1.0e-4))
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    block = get_block_by_window_coords(window, world, grid_coord(fx, fy, fz), shape)
    if block != BLOCK_LAVA:
        return
    new_hp = player.health[world] - extra_damage_per_step
    if new_hp < 0.0:
        new_hp = 0.0
    player.health[world] = new_hp


__all__ = [
    "tick_globo_embers_kernel",
    "tick_globo_flames_kernel",
    "tick_globo_lava_sparks_kernel",
    "tick_globo_lightning_ignite_kernel",
    "tick_globo_lava_player_damage_kernel",
]
