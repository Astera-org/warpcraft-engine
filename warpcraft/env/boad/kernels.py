from __future__ import annotations

# BOAD-specific survival and pickup mechanics layered on top of the shared engine.
#
# Big picture:
#   The engine already handles movement, collision, stepping, and rendering.
#   BOAD adds only the rules that make it a survival-collection game:
#   1. apples replenish food
#   2. snow replenishes water
#   3. roses add score
#   4. food/water drain over time and eventually damage HP
import warp as wp

from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_APPLE,
    BLOCK_ROSE,
    BLOCK_SNOW,
    BLOCK_STONE,
    FALL_OUT_Z,
    REWARD_FALL_OUT,
)
from warpcraft.engine.contracts import ActionChannel, InteractAction
from warpcraft.engine.grid_access import get_block_by_window_coords, set_block_by_window_coords
from warpcraft.engine.grid_types import GridShape, WindowVoxelView, grid_coord, grid_shape, window_voxel_view
from warpcraft.engine.interaction_kernels import apply_window_edit, interaction_direction, interaction_eye
from warpcraft.engine.kernel_components import (
    BlockRules,
    EpisodeState,
    MovementParams,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from warpcraft.engine.raycast_dda import raycast_for_interaction
from warpcraft.engine.runtime_kernels import (
    episode_reset_requested,
    advance_standard_mechanics,
    begin_standard_step,
    finalize_step_with_task_debug,
)
from warpcraft.engine.debug_kernels import make_env_debug_values
from warpcraft.engine.runtime_packets import StepState
from warpcraft.engine.device_random import spatial_hash_rng
from warpcraft.env.pickup_respawn_kernels import (
    PICKUP_DESPAWN_STREAM,
    PICKUP_RESPAWN_STREAM,
    pickup_event_rng,
    respawn_pickup_in_window,
)

RESET_LAYOUT_SEGMENT_ATTEMPTS = 512


@wp.struct
class BoadComponent:
    health_max: float
    food_max: float
    water_max: float
    survival_step_seconds: float
    survival_tick_interval: int
    food_drain_per_second: float
    water_drain_per_second: float
    survival_damage_per_second: float
    apple_food_gain: float
    snow_water_gain: float
    apple_reward: float
    snow_reward: float
    rose_reward: float
    death_reward: float
    apple_despawn_chance_percentage: int
    snow_despawn_chance_percentage: int
    respawn_food: int
    random_seed: int
    pickup_local_z: int


@wp.struct
class BoadResetLayoutComponent:
    random_seed: int
    layout_seed: int
    pickup_local_z: int
    interior_wall_segments: int
    interior_wall_len_min: int
    interior_wall_len_max: int
    interior_wall_local_z_min: int
    interior_wall_local_z_max: int
    apple_count: int
    snow_count: int
    rose_count: int


def make_boad_component(
    *,
    health_max: float,
    food_max: float,
    water_max: float,
    survival_step_seconds: float,
    survival_tick_interval: int,
    food_drain_per_second: float,
    water_drain_per_second: float,
    survival_damage_per_second: float,
    apple_food_gain: float,
    snow_water_gain: float,
    apple_reward: float,
    snow_reward: float,
    rose_reward: float,
    death_reward: float,
    apple_despawn_chance_percentage: int,
    snow_despawn_chance_percentage: int,
    respawn_food: int,
    random_seed: int,
    pickup_local_z: int,
) -> BoadComponent:
    component = BoadComponent()
    component.health_max = float(health_max)
    component.food_max = float(food_max)
    component.water_max = float(water_max)
    component.survival_step_seconds = float(survival_step_seconds)
    component.survival_tick_interval = int(survival_tick_interval)
    component.food_drain_per_second = float(food_drain_per_second)
    component.water_drain_per_second = float(water_drain_per_second)
    component.survival_damage_per_second = float(survival_damage_per_second)
    component.apple_food_gain = float(apple_food_gain)
    component.snow_water_gain = float(snow_water_gain)
    component.apple_reward = float(apple_reward)
    component.snow_reward = float(snow_reward)
    component.rose_reward = float(rose_reward)
    component.death_reward = float(death_reward)
    component.apple_despawn_chance_percentage = int(apple_despawn_chance_percentage)
    component.snow_despawn_chance_percentage = int(snow_despawn_chance_percentage)
    component.respawn_food = int(respawn_food)
    component.random_seed = int(random_seed)
    component.pickup_local_z = int(pickup_local_z)
    return component


def make_boad_reset_layout_component(
    *,
    random_seed: int,
    layout_seed: int,
    pickup_local_z: int,
    interior_wall_segments: int,
    interior_wall_len_min: int,
    interior_wall_len_max: int,
    interior_wall_local_z_min: int,
    interior_wall_local_z_max: int,
    apple_count: int,
    snow_count: int,
    rose_count: int,
) -> BoadResetLayoutComponent:
    component = BoadResetLayoutComponent()
    component.random_seed = int(random_seed)
    component.layout_seed = int(layout_seed)
    component.pickup_local_z = int(pickup_local_z)
    component.interior_wall_segments = int(interior_wall_segments)
    component.interior_wall_len_min = int(interior_wall_len_min)
    component.interior_wall_len_max = int(interior_wall_len_max)
    component.interior_wall_local_z_min = int(interior_wall_local_z_min)
    component.interior_wall_local_z_max = int(interior_wall_local_z_max)
    component.apple_count = int(apple_count)
    component.snow_count = int(snow_count)
    component.rose_count = int(rose_count)
    return component


@wp.struct
class BoadPickupResult:
    valid: int
    target_block: int
    target_x: int
    target_y: int
    target_z: int
    raycast_block: int


@wp.func
def _clamp_meter(value: float, max_value: float) -> float:
    return wp.max(0.0, wp.min(value, max_value))


@wp.func
def _boad_reset_layout_seed(world: int, reset_counter: int, boad: BoadResetLayoutComponent) -> int:
    return (
        boad.random_seed
        + boad.layout_seed * 1009
        + world * 1_000_003
        + reset_counter * 9_176
    )


@wp.func
def _rand_int_exclusive(rng: wp.uint32, low: int, high_exclusive: int) -> int:
    span = high_exclusive - low
    if span <= 1:
        return low
    offset = int(wp.randf(rng) * float(span))
    if offset >= span:
        offset = span - 1
    return low + offset


@wp.func
def _rand_int_inclusive(rng: wp.uint32, low: int, high_inclusive: int) -> int:
    return _rand_int_exclusive(rng, low, high_inclusive + 1)


@wp.func
def _is_reserved_surface_cell(geometry: WorldLayout, local_x: int, local_y: int) -> int:
    return 1 if (local_x == geometry.window_x // 2 and local_y == geometry.window_y // 2) else 0


@wp.func
def _surface_cell_occupied(
    window: WindowVoxelView,
    world: int,
    shape: GridShape,
    geometry: WorldLayout,
    boad: BoadResetLayoutComponent,
    local_x: int,
    local_y: int,
) -> int:
    if _is_reserved_surface_cell(geometry, local_x, local_y) != 0:
        return 1
    return 1 if get_block_by_window_coords(window, world, grid_coord(local_x, local_y, boad.pickup_local_z), shape) != BLOCK_AIR else 0


@wp.func
def _clear_randomizable_region(
    window: WindowVoxelView,
    world: int,
    shape: GridShape,
    geometry: WorldLayout,
    boad: BoadResetLayoutComponent,
) -> None:
    for local_x in range(2, geometry.window_x - 1):
        for local_y in range(2, geometry.window_y - 1):
            for local_z in range(boad.interior_wall_local_z_min, boad.interior_wall_local_z_max + 1):
                set_block_by_window_coords(window, world, grid_coord(local_x, local_y, local_z), shape, BLOCK_AIR)


@wp.func
def _try_place_reset_wall_segment(
    window: WindowVoxelView,
    world: int,
    shape: GridShape,
    geometry: WorldLayout,
    boad: BoadResetLayoutComponent,
    base_seed: int,
    segment_idx: int,
    attempt_idx: int,
) -> int:
    # Each choice hashes its own channel. `_rand_int_*` receive the RNG state
    # by value, so drawing every choice from one state gives all four the
    # same number: walls then sit on the x ~ y diagonal with a span tied to
    # their orientation.
    span = _rand_int_inclusive(
        spatial_hash_rng(base_seed, 11, segment_idx, attempt_idx, 0),
        boad.interior_wall_len_min,
        boad.interior_wall_len_max,
    )
    segment_len = span + 1
    horizontal = _rand_int_exclusive(spatial_hash_rng(base_seed, 11, segment_idx, attempt_idx, 1), 0, 2)
    start_x_rng = spatial_hash_rng(base_seed, 11, segment_idx, attempt_idx, 2)
    start_y_rng = spatial_hash_rng(base_seed, 11, segment_idx, attempt_idx, 3)

    if horizontal == 0:
        start_x = _rand_int_exclusive(start_x_rng, 2, geometry.window_x - 1 - span)
        start_y = _rand_int_exclusive(start_y_rng, 2, geometry.window_y - 1)
        for offset in range(segment_len):
            if _surface_cell_occupied(window, world, shape, geometry, boad, start_x + offset, start_y) != 0:
                return 0
        for offset in range(segment_len):
            for local_z in range(boad.interior_wall_local_z_min, boad.interior_wall_local_z_max + 1):
                set_block_by_window_coords(
                    window,
                    world,
                    grid_coord(start_x + offset, start_y, local_z),
                    shape,
                    BLOCK_STONE,
                )
        return 1

    start_x = _rand_int_exclusive(start_x_rng, 2, geometry.window_x - 1)
    start_y = _rand_int_exclusive(start_y_rng, 2, geometry.window_y - 1 - span)
    for offset in range(segment_len):
        if _surface_cell_occupied(window, world, shape, geometry, boad, start_x, start_y + offset) != 0:
            return 0
    for offset in range(segment_len):
        for local_z in range(boad.interior_wall_local_z_min, boad.interior_wall_local_z_max + 1):
            set_block_by_window_coords(
                window,
                world,
                grid_coord(start_x, start_y + offset, local_z),
                shape,
                BLOCK_STONE,
            )
    return 1


@wp.func
def _place_reset_pickups(
    window: WindowVoxelView,
    world: int,
    shape: GridShape,
    geometry: WorldLayout,
    boad: BoadResetLayoutComponent,
    base_seed: int,
    block_id: int,
    count: int,
) -> None:
    candidate_span_x = geometry.window_x - 3
    candidate_span_y = geometry.window_y - 3
    candidate_count = candidate_span_x * candidate_span_y
    if candidate_count <= 0:
        return

    for placement_idx in range(count):
        rng = spatial_hash_rng(base_seed, 29, block_id, placement_idx, 0)
        start_index = _rand_int_exclusive(rng, 0, candidate_count)
        for offset in range(candidate_count):
            flat_index = start_index + offset
            if flat_index >= candidate_count:
                flat_index = flat_index - candidate_count
            local_x = 2 + (flat_index % candidate_span_x)
            local_y = 2 + (flat_index // candidate_span_x)
            if _surface_cell_occupied(window, world, shape, geometry, boad, local_x, local_y) != 0:
                continue
            set_block_by_window_coords(
                window,
                world,
                grid_coord(local_x, local_y, boad.pickup_local_z),
                shape,
                block_id,
            )
            break


@wp.func
def perform_boad_pickup_interaction(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    world: int,
    interact: int,
    state: StepState,
) -> BoadPickupResult:
    result = BoadPickupResult()
    result.valid = 0
    result.target_block = BLOCK_AIR
    result.target_x = 0
    result.target_y = 0
    result.target_z = 0
    result.raycast_block = BLOCK_AIR

    if interact != int(InteractAction.BREAK_BLOCK):
        return result

    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    eye = interaction_eye(state, movement)
    direction = interaction_direction(state)
    hit = raycast_for_interaction(window, world, eye, direction, movement.max_interact_distance, shape, materials.drawtype, materials.aabb_min, materials.aabb_max)
    if hit.valid == 0:
        return result

    hit_coord = grid_coord(hit.bx, hit.by, hit.bz)
    target_block = get_block_by_window_coords(window, world, hit_coord, shape)
    result.raycast_block = target_block
    if target_block != BLOCK_APPLE and target_block != BLOCK_SNOW and target_block != BLOCK_ROSE:
        return result

    result.valid = 1
    result.target_block = target_block
    result.target_x = hit.bx
    result.target_y = hit.by
    result.target_z = hit.bz
    return result


@wp.func
def apply_boad_pickup_effects(
    episode: EpisodeState,
    player: PlayerState,
    world: int,
    boad: BoadComponent,
    pickup: BoadPickupResult,
) -> None:
    if pickup.target_block == BLOCK_APPLE:
        player.hunger[world] = _clamp_meter(player.hunger[world] + boad.apple_food_gain, boad.food_max)
        player.score[world] = player.score[world] + boad.apple_reward
        episode.reward[world] = episode.reward[world] + boad.apple_reward
    elif pickup.target_block == BLOCK_SNOW:
        player.thirst[world] = _clamp_meter(player.thirst[world] + boad.snow_water_gain, boad.water_max)
        player.score[world] = player.score[world] + boad.snow_reward
        episode.reward[world] = episode.reward[world] + boad.snow_reward
    elif pickup.target_block == BLOCK_ROSE:
        player.score[world] = player.score[world] + boad.rose_reward
        episode.reward[world] = episode.reward[world] + boad.rose_reward


@wp.func
def _consume_threshold(block: int, boad: BoadComponent) -> float:
    if block == BLOCK_APPLE:
        return float(boad.apple_despawn_chance_percentage) * 0.01
    if block == BLOCK_SNOW:
        return float(boad.snow_despawn_chance_percentage) * 0.01
    if block == BLOCK_ROSE:
        return 1.0
    return 0.0


@wp.func
def _should_consume_pickup(world: int, state: StepState, pickup: BoadPickupResult, boad: BoadComponent) -> int:
    threshold = _consume_threshold(pickup.target_block, boad)
    if threshold <= 0.0:
        return 0
    if threshold >= 1.0:
        return 1
    rng = pickup_event_rng(boad.random_seed, PICKUP_DESPAWN_STREAM, world, state.step_count, pickup.target_x, pickup.target_y, pickup.target_block)
    return 1 if wp.randf(rng) < threshold else 0


@wp.func
def _try_respawn_pickup(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    state: StepState,
    pickup: BoadPickupResult,
    boad: BoadComponent,
) -> int:
    if boad.respawn_food == 0:
        return 0
    rng = pickup_event_rng(boad.random_seed, PICKUP_RESPAWN_STREAM, world, state.step_count, pickup.target_x, pickup.target_y, pickup.target_block)
    return respawn_pickup_in_window(
        storage, sliding, geometry, world, rng,
        pickup.target_x, pickup.target_y, boad.pickup_local_z, pickup.target_block,
    )


@wp.func
def apply_boad_pickup_consumption(
    storage: WorldStorage,
    episode: EpisodeState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    state: StepState,
    boad: BoadComponent,
    pickup: BoadPickupResult,
) -> None:
    if pickup.valid == 0:
        return
    if _should_consume_pickup(world, state, pickup, boad) == 0:
        return

    apply_window_edit(
        storage,
        sliding,
        geometry,
        world,
        grid_coord(pickup.target_x, pickup.target_y, pickup.target_z),
        BLOCK_AIR,
        0,
    )
    _try_respawn_pickup(storage, sliding, geometry, world, state, pickup, boad)
    episode.render_dirty[world] = 1


@wp.func
def apply_boad_survival_rules(
    episode: EpisodeState,
    player: PlayerState,
    world: int,
    state: StepState,
    boad: BoadComponent,
    max_episode_steps: int,
) -> None:
    if state.step_count % boad.survival_tick_interval == 0:
        player.hunger[world] = _clamp_meter(
            player.hunger[world] - (boad.food_drain_per_second * boad.survival_step_seconds),
            boad.food_max,
        )
        player.thirst[world] = _clamp_meter(
            player.thirst[world] - (boad.water_drain_per_second * boad.survival_step_seconds),
            boad.water_max,
        )

        damage_per_second = 0.0
        if player.hunger[world] <= 0.0:
            damage_per_second = damage_per_second + boad.survival_damage_per_second
        if player.thirst[world] <= 0.0:
            damage_per_second = damage_per_second + boad.survival_damage_per_second

        if damage_per_second > 0.0:
            player.health[world] = _clamp_meter(
                player.health[world] - (damage_per_second * boad.survival_step_seconds),
                boad.health_max,
            )
            if player.health[world] <= 0.0 and episode.done[world] == 0:
                player.score[world] = player.score[world] + boad.death_reward
                episode.reward[world] = episode.reward[world] + boad.death_reward
                episode.done[world] = 1
                episode.time_limit[world] = 0

    if state.pos_z < FALL_OUT_Z:
        episode.reward[world] = episode.reward[world] + REWARD_FALL_OUT
        episode.done[world] = 1

    # max_episode_steps = 0 means no limit (it used to end every episode on
    # its first step).
    if max_episode_steps > 0 and state.step_count >= max_episode_steps and episode.done[world] == 0:
        episode.done[world] = 1
        episode.time_limit[world] = 1


@wp.kernel(enable_backward=False)
def step_boad_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    boad: BoadComponent,
    max_episode_steps: int,
) -> None:
    world = wp.tid()

    begin_standard_step(episode, world)
    if episode_reset_requested(episode, world) != 0:
        return

    state = advance_standard_mechanics(
        storage,
        materials,
        episode,
        player,
        sliding,
        geometry,
        movement,
        world,
    )

    interact = episode.action[world, int(ActionChannel.INTERACT)]
    pickup = perform_boad_pickup_interaction(
        storage,
        materials,
        sliding,
        geometry,
        movement,
        world,
        interact,
        state,
    )
    if pickup.valid != 0:
        apply_boad_pickup_effects(episode, player, world, boad, pickup)
        apply_boad_pickup_consumption(storage, episode, sliding, geometry, world, state, boad, pickup)
    apply_boad_survival_rules(episode, player, world, state, boad, max_episode_steps)
    finalize_step_with_task_debug(
        player, sliding, world, state,
        make_env_debug_values(float(pickup.raycast_block), -1.0, 0.0, -1.0),
    )


@wp.kernel
def randomize_boad_reset_layout_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    boad: BoadResetLayoutComponent,
    world_indices: wp.array(dtype=wp.int32),
    layout_reset_counter: wp.array(dtype=wp.int32),
) -> None:
    world_slot = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return

    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    _clear_randomizable_region(window, world, shape, geometry, boad)

    base_seed = _boad_reset_layout_seed(world, int(layout_reset_counter[world]), boad)
    for segment_idx in range(boad.interior_wall_segments):
        for attempt_idx in range(RESET_LAYOUT_SEGMENT_ATTEMPTS):
            if _try_place_reset_wall_segment(
                window,
                world,
                shape,
                geometry,
                boad,
                base_seed,
                segment_idx,
                attempt_idx,
            ) != 0:
                break

    _place_reset_pickups(window, world, shape, geometry, boad, base_seed, BLOCK_APPLE, boad.apple_count)
    _place_reset_pickups(window, world, shape, geometry, boad, base_seed, BLOCK_SNOW, boad.snow_count)
    _place_reset_pickups(window, world, shape, geometry, boad, base_seed, BLOCK_ROSE, boad.rose_count)
    layout_reset_counter[world] += 1


__all__ = [
    "BoadComponent",
    "BoadResetLayoutComponent",
    "make_boad_component",
    "make_boad_reset_layout_component",
    "randomize_boad_reset_layout_kernel",
    "step_boad_kernel",
]
