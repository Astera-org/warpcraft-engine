from __future__ import annotations

# GLOBO-specific survival and pickup mechanics layered on top of the shared engine.
#
# Big picture:
#   The engine already handles movement, collision, stepping, and rendering.
#   GLOBO adds only the rules that make it a survival-collection game:
#   1. apples replenish hunger
#   2. snow replenishes thirst
#   3. /egg lays a player egg; +egg_reward score on HATCH (600 sim-sec later)
#   4. hunger/thirst drain over time and eventually damage HP
import warp as wp
from .climate_state import current_weather
from .runtime_rules import GloboComponent, GloboSurvivalRules
from .temperature_state import GloboTemperatureInputs, GloboFireState
from .noon_light import globo_noon_light
from .temperature_kernels import _compute_globo_ambient_temp
from warpcraft.engine.block_breaking import BlockBreakProgress
from warpcraft.engine.fluid_pipeline import FluidFloodRequests

from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_WATER,
    FALL_OUT_Z,
    REWARD_FALL_OUT,
)
from .blocks import (
    BLOCK_EGG,
    BLOCK_FRESHWATER,
    BLOCK_GUMBOLINE,
    BLOCK_SLEEP,
)
from warpcraft.engine.item_render_kernels import spawn_item, throw_and_land_item
from warpcraft.engine.item_storage import DroppedItemWarpView
from warpcraft.engine.constants import (
    MOB_AI_ATTACK,
    MOB_AI_CHARGE,
    MOB_AI_DEAD,
    MOB_AI_FLEE,
    MOB_AI_RETREAT,
    MOB_KNOCKBACK_DIST,
    MOB_RETREAT_DURATION,
    SIMULATION_DT,
)
from warpcraft.engine.collision_geometry import is_aabb_overlapping_solid_voxels, pack_player_bounds
from warpcraft.engine.mobs.constants import MOB_COLLISION_RADIUS, MOB_HEIGHT
from warpcraft.engine.mobs.step_kernels import shift_mobs_for_window_slide_kernel
from warpcraft.engine.mob_specs import MobSpeciesTable
from .food_table import FoodRulesTable

# Damage flash: how long the red vignette lasts (seconds).
DAMAGE_FLASH_DURATION = 1.0

PLAYER_PUNCH_DAMAGE = 5.0
PLAYER_PUNCH_COOLDOWN_SECONDS = 1.0
from warpcraft.engine.contracts import ActionChannel, InteractAction, LocomotionAction
from .actions import GloboInventoryAction
from warpcraft.engine.grid_access import get_block_by_window_coords, is_coord_in_world_bounds, set_block_by_window_coords
from warpcraft.engine.persistent_edit_kernels import lookup_persistent_edit, record_persistent_edit
from warpcraft.engine.grid_types import GridShape, WindowVoxelView, grid_coord, grid_shape, window_voxel_view
from warpcraft.engine.interaction_kernels import (
    apply_window_edit,
    choose_relaxed_place_target,
    interaction_direction,
    interaction_eye,
)
from warpcraft.engine.light_propagation import PendingLightEdits, record_light_edit, widen_light_edit_box
from warpcraft.engine.kernel_components import (
    BlockRules,
    EpisodeState,
    MobStorage,
    MovementParams,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from warpcraft.engine.luanti.movement_kernels import apply_fall_damage
from warpcraft.engine.push_gravity_kernels import settle_gravity_affected_blocks_above_coord
from warpcraft.engine.raycast_dda import raycast_for_interaction
from warpcraft.engine.runtime_kernels import (
    advance_day_night_clock,
    episode_reset_requested,
    advance_standard_mechanics,
    begin_standard_step,
    finalize_step_with_task_debug,
)
from warpcraft.engine.debug_kernels import make_env_debug_values
from warpcraft.engine.runtime_packets import InteractionResult, StepState

from .flora import (
    BLOCK_MOON_BERRY,
    BLOCK_PULSE_BLOSSOM,
    BLOCK_PULSE_BLOSSOM_ON,
    BLOCK_SUN_BERRY,
)
from .hud_kernels import HOTBAR_NUM_LOOT_SLOTS, HOTBAR_SLOT_EGG, HOTBAR_SLOT_SLEEP
from warpcraft.env.pickup_respawn_kernels import (
    PICKUP_DESPAWN_STREAM,
    PICKUP_RESPAWN_STREAM,
    pickup_event_rng,
    respawn_pickup_in_window,
)

MAX_EGGS_PER_WORLD = 16

# is_sleeping state encoding.
SLEEP_AWAKE = 0
SLEEP_SLEEPING = 1
SLEEP_BLOCKED = 2  # tried to sleep but no room; cleared after one step



@wp.func
def _max_contact_damage_per_second(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    shape: GridShape,
    pos_x: float,
    pos_y: float,
    pos_z: float,
    player_half_width: float,
    player_height: float,
) -> float:
    # Thin xcross flora should hurt when the body brushes past it, not
    # only when the AABB crosses a voxel boundary by a single floating
    # point epsilon. Expand the probe radius slightly so adjacent
    # side-contact with brambles / thorns / tiken still registers.
    contact_probe_margin = 0.05
    probe_half_width = player_half_width + contact_probe_margin
    x_lo = int(wp.floor(pos_x - probe_half_width + 1.0e-4))
    x_hi = int(wp.floor(pos_x + probe_half_width - 1.0e-4))
    y_lo = int(wp.floor(pos_y - probe_half_width + 1.0e-4))
    y_hi = int(wp.floor(pos_y + probe_half_width - 1.0e-4))
    x_mid = int(wp.floor(pos_x))
    y_mid = int(wp.floor(pos_y))
    foot_z = int(wp.floor(pos_z + 1.0e-4))
    head_z = int(wp.floor(pos_z + player_height - 1.0e-4))

    max_dps = float(0.0)

    block = get_block_by_window_coords(window, world, grid_coord(x_lo, y_lo, foot_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_mid, y_lo, foot_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_hi, y_lo, foot_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_lo, y_mid, foot_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_mid, y_mid, foot_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_hi, y_mid, foot_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_lo, y_hi, foot_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_mid, y_hi, foot_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_hi, y_hi, foot_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))

    block = get_block_by_window_coords(window, world, grid_coord(x_lo, y_lo, head_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_mid, y_lo, head_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_hi, y_lo, head_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_lo, y_mid, head_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_mid, y_mid, head_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_hi, y_mid, head_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_lo, y_hi, head_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_mid, y_hi, head_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    block = get_block_by_window_coords(window, world, grid_coord(x_hi, y_hi, head_z), shape)
    max_dps = wp.max(max_dps, float(materials.damage_per_second[block]))
    return max_dps


@wp.struct
class GloboPickupResult:
    valid: int
    food_index: int   # index into FoodRulesTable; valid only when valid == 1
    target_block: int
    target_x: int
    target_y: int
    target_z: int
    raycast_block: int
    is_flora: int     # 1 when the hit came from the submerged-flora overlay


@wp.func
def _clamp_meter(value: float, max_value: float) -> float:
    return wp.max(0.0, wp.min(value, max_value))


@wp.struct
class StatModifiers:
    speed_multiplier: float           # 1 + mov/100, clamped to >= 0
    jump_multiplier: float            # 1 + jum/100, clamped to >= 0
    heal_per_second: float            # signed (base_heal + h_mod) / 60
    energy_per_second: float          # signed (base_recovery + r_mod) / 60
    thirst_drain_per_second: float    # max(0, (base_thirst_drain - t_mod) / 60)
    hunger_drain_per_second: float    # max(0, (base_hunger_drain - hun_mod) / 60)
    is_lethal: int                    # 1 when body_temp <= 0 or >= 100


@wp.func
def calc_health_mods(player: PlayerState, survival: GloboSurvivalRules, world: int, in_water: int) -> StatModifiers:
    health = player.health[world]
    energy = player.energy[world]
    hunger = player.hunger[world]
    thirst = player.thirst[world]
    body_temp = player.body_temp[world]

    # Base rates per minute, which the condition modifiers below adjust.
    # They come from GloboConfig, whose defaults are 2 heal, 6 energy,
    # -10 thirst and -3 hunger per minute.
    base_heal = survival.health_recovery_per_second * 60.0
    base_recovery = survival.energy_recovery_per_second * 60.0
    base_thirst_drain = -survival.thirst_drain_per_second * 60.0
    base_hunger_drain = -survival.hunger_drain_per_second * 60.0

    mov = float(0.0)
    jum = float(0.0)
    h_rate = base_heal
    r_rate = base_recovery
    t_rate = base_thirst_drain
    hun_rate = base_hunger_drain

    if health <= 50.0:
        mov = mov - 50.0
        jum = jum - 50.0
        h_rate = h_rate - 3.0
        r_rate = r_rate - 4.0
    elif health < 200.0:
        mov = mov - 25.0
        jum = jum - 25.0
        h_rate = h_rate - 2.0
        r_rate = r_rate - 2.0
    elif health < 400.0:
        mov = mov - 20.0
        jum = jum - 20.0
        h_rate = h_rate - 1.0
        r_rate = r_rate - 1.0
    elif health < 600.0:
        mov = mov - 15.0
        jum = jum - 15.0
    elif health < 800.0:
        mov = mov - 10.0
        jum = jum - 10.0

    # Hunger stays at the base drain rate regardless of energy bands.
    if energy > 800.0:
        h_rate = h_rate + 2.0
        mov = mov + 15.0
        jum = jum + 15.0
    elif energy < 10.0:
        h_rate = h_rate - 1.0
        mov = mov - 40.0
        jum = jum - 40.0
        t_rate = t_rate - 120.0
    elif energy < 200.0:
        h_rate = h_rate - 1.0
        mov = mov - 20.0
        jum = jum - 20.0
        t_rate = t_rate - 40.0
    elif energy < 400.0:
        mov = mov - 10.0
        jum = jum - 10.0
        t_rate = t_rate - 30.0
    elif energy < 600.0:
        mov = mov - 5.0
        jum = jum - 5.0
        t_rate = t_rate - 20.0

    # Thirst bands are tested against 80 / 10 / 20 / 40 / 60.
    if thirst > 80.0:
        h_rate = h_rate + 1.0
        r_rate = r_rate + 2.0
        mov = mov + 1.0
        jum = jum + 1.0
    elif thirst < 10.0:
        h_rate = h_rate - 12.0
        r_rate = r_rate - 10.0
        mov = mov - 30.0
        jum = jum - 30.0
    elif thirst < 20.0:
        h_rate = h_rate - 2.0
        r_rate = r_rate - 2.0
        mov = mov - 20.0
        jum = jum - 20.0
    elif thirst < 40.0:
        h_rate = h_rate - 1.0
        r_rate = r_rate - 1.0
        mov = mov - 10.0
        jum = jum - 10.0
    elif thirst < 60.0:
        mov = mov - 1.0
        jum = jum - 1.0

    if hunger > 800.0:
        h_rate = h_rate + 1.0
        r_rate = r_rate + 2.0
        mov = mov + 1.0
        jum = jum + 1.0
    elif hunger < 1.0:
        h_rate = h_rate - 12.0
        r_rate = r_rate - 10.0
        mov = mov - 30.0
        jum = jum - 30.0
    elif hunger < 200.0:
        h_rate = h_rate - 2.0
        r_rate = r_rate - 2.0
        mov = mov - 20.0
        jum = jum - 20.0
    elif hunger < 400.0:
        h_rate = h_rate - 1.0
        r_rate = r_rate - 1.0
        mov = mov - 10.0
        jum = jum - 10.0
    elif hunger < 600.0:
        mov = mov - 1.0
        jum = jum - 1.0

    is_lethal = int(0)
    if body_temp >= 100.0 or body_temp <= 0.0:
        is_lethal = 1
    elif body_temp > 47.0 or body_temp < 27.0:
        h_rate = h_rate - 16.0
        r_rate = r_rate - 64.0
        mov = mov - 80.0
        jum = jum - 80.0
    elif body_temp > 43.0 or body_temp < 32.0:
        h_rate = h_rate - 8.0
        r_rate = r_rate - 32.0
        mov = mov - 40.0
        jum = jum - 40.0
    elif body_temp > 38.0 or body_temp < 37.0:
        h_rate = h_rate - 4.0
        r_rate = r_rate - 8.0
        mov = mov - 20.0
        jum = jum - 20.0

    # Water slows movement by 80 points (floor -90).
    if in_water != 0:
        mov = wp.max(mov - 80.0, wp.min(mov, -90.0))

    # ── Pack into StatModifiers ───────────────────────────────────────
    # Speed/jump multipliers are 1 + percent/100, clamped to >= 0 so
    # accumulated -120% caps at zero (player frozen) instead of going
    # negative.
    speed_multiplier = wp.max(0.0, 1.0 + mov / 100.0)
    jump_multiplier = wp.max(0.0, 1.0 + jum / 100.0)
    # Keep rates signed so negative heal/recovery modifiers damage health and
    # drain energy directly on the 60 s tick.
    heal_per_second = h_rate / 60.0
    energy_per_second = r_rate / 60.0
    thirst_drain_per_second = wp.max(0.0, -t_rate / 60.0)
    hunger_drain_per_second = wp.max(0.0, -hun_rate / 60.0)

    mods = StatModifiers()
    mods.speed_multiplier = speed_multiplier
    mods.jump_multiplier = jump_multiplier
    mods.heal_per_second = heal_per_second
    mods.energy_per_second = energy_per_second
    mods.thirst_drain_per_second = thirst_drain_per_second
    mods.hunger_drain_per_second = hunger_drain_per_second
    mods.is_lethal = is_lethal
    return mods


@wp.func
def perform_globo_pickup_interaction(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    world: int,
    interact: int,
    state: StepState,
    food: FoodRulesTable,
    submerged_flora_overlay: WindowVoxelView,
) -> GloboPickupResult:
    result = GloboPickupResult()
    result.valid = 0
    result.food_index = -1
    result.target_block = BLOCK_AIR
    result.target_x = 0
    result.target_y = 0
    result.target_z = 0
    result.raycast_block = BLOCK_AIR
    result.is_flora = 0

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

    # Submerged flora (sea_lettuce, seagrass, kelp, …) are stored in a
    # separate overlay window.  World-gen replaces those cells with BLOCK_WATER
    # in the main window, so the main DDA skips right past them and hits the
    # seabed instead.  A second raycast on the overlay finds the plant directly.
    # Only use the overlay hit when it is closer than (or in place of) the main
    # hit — a solid block in front of the plant must still win.
    #
    # Fast path: skip the flora raycast entirely when the main hit is a
    # non-water solid block.  Submerged flora only matters when the main
    # cone of voxels in front of the player is air / water (otherwise
    # the solid in front blocks any flora behind it).  This avoids the
    # full DDA pass on every land BREAK_BLOCK, which is the dominant
    # cost of the food-pickup system on a random-agent benchmark.
    need_flora_check = int(1)
    main_hit_block = BLOCK_AIR
    if hit.valid != 0:
        main_hit_block = get_block_by_window_coords(
            window, world, grid_coord(hit.bx, hit.by, hit.bz), shape,
        )
        if main_hit_block != BLOCK_WATER and main_hit_block != BLOCK_FRESHWATER:
            need_flora_check = int(0)

    if need_flora_check != 0:
        flora_hit = raycast_for_interaction(
            submerged_flora_overlay, world, eye, direction, movement.max_interact_distance,
            shape, materials.drawtype, materials.aabb_min, materials.aabb_max,
        )
        use_flora = flora_hit.valid != 0 and (
            hit.valid == 0 or flora_hit.distance <= hit.distance
        )
        if use_flora:
            flora_coord = grid_coord(flora_hit.bx, flora_hit.by, flora_hit.bz)
            flora_block = get_block_by_window_coords(submerged_flora_overlay, world, flora_coord, shape)
            flora_food_idx = int(-1)
            for i in range(food.num_items):
                if food.block_ids[i] == flora_block:
                    flora_food_idx = i
                    break
            if flora_food_idx >= 0:
                result.valid = 1
                result.food_index = flora_food_idx
                result.target_block = flora_block
                result.raycast_block = flora_block
                result.target_x = flora_hit.bx
                result.target_y = flora_hit.by
                result.target_z = flora_hit.bz
                result.is_flora = 1
                return result

    if hit.valid == 0:
        return result

    hit_coord = grid_coord(hit.bx, hit.by, hit.bz)
    target_block = get_block_by_window_coords(window, world, hit_coord, shape)
    result.raycast_block = target_block

    food_idx = int(-1)
    for i in range(food.num_items):
        if food.block_ids[i] == target_block:
            food_idx = i
            break
    if food_idx < 0:
        return result

    result.valid = 1
    result.food_index = food_idx
    result.target_block = target_block
    result.target_x = hit.bx
    result.target_y = hit.by
    result.target_z = hit.bz
    return result


@wp.func
def apply_globo_pickup_effects(
    player: PlayerState,
    world: int,
    globo: GloboComponent,
    food: FoodRulesTable,
    pickup: GloboPickupResult,
) -> None:
    idx = pickup.food_index
    player.hunger[world] = _clamp_meter(
        player.hunger[world] + food.hunger_delta[idx], globo.survival.hunger_max
    )
    player.thirst[world] = _clamp_meter(
        player.thirst[world] + food.thirst_delta[idx], globo.survival.thirst_max
    )
    player.energy[world] = _clamp_meter(
        player.energy[world] + food.energy_delta[idx], globo.survival.energy_max
    )
    player.health[world] = _clamp_meter(
        player.health[world] + food.hp_delta[idx], globo.survival.health_max
    )
    player.body_temp[world] = player.body_temp[world] + food.body_temp_delta[idx]


@wp.func
def _consume_threshold(food_index: int, food: FoodRulesTable) -> float:
    return food.despawn_chance[food_index]


@wp.func
def _should_consume_pickup(
    world: int,
    state: StepState,
    pickup: GloboPickupResult,
    globo: GloboComponent,
    food: FoodRulesTable,
) -> int:
    threshold = _consume_threshold(pickup.food_index, food)
    if threshold <= 0.0:
        return 0
    if threshold >= 1.0:
        return 1
    rng = pickup_event_rng(globo.survival.random_seed, PICKUP_DESPAWN_STREAM, world, state.step_count, pickup.target_x, pickup.target_y, pickup.target_block)
    return 1 if wp.randf(rng) < threshold else 0


@wp.func
def _try_respawn_pickup(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    state: StepState,
    pickup: GloboPickupResult,
    globo: GloboComponent,
) -> int:
    if globo.survival.respawn_hunger == 0:
        return 0
    rng = pickup_event_rng(globo.survival.random_seed, PICKUP_RESPAWN_STREAM, world, state.step_count, pickup.target_x, pickup.target_y, pickup.target_block)
    return respawn_pickup_in_window(
        storage, sliding, geometry, world, rng,
        pickup.target_x, pickup.target_y, globo.survival.pickup_local_z, pickup.target_block,
    )


@wp.func
def apply_globo_pickup_consumption(
    storage: WorldStorage,
    episode: EpisodeState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    state: StepState,
    globo: GloboComponent,
    food: FoodRulesTable,
    pickup: GloboPickupResult,
    submerged_flora_overlay: WindowVoxelView,
    light_edits: PendingLightEdits,
) -> None:
    if pickup.valid == 0:
        return
    if _should_consume_pickup(world, state, pickup, globo, food) == 0:
        return

    coord = grid_coord(pickup.target_x, pickup.target_y, pickup.target_z)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    replacement = food.pickup_replacement_block[pickup.food_index]
    if pickup.is_flora != 0:
        set_block_by_window_coords(submerged_flora_overlay, world, coord, shape, BLOCK_AIR)
    else:
        apply_window_edit(storage, sliding, geometry, world, coord, replacement, 0)
        record_light_edit(light_edits, world, coord, pickup.target_block, replacement)
    _try_respawn_pickup(storage, sliding, geometry, world, state, pickup, globo)
    episode.render_dirty[world] = 1


@wp.func
def _head_block(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    world: int,
    state: StepState,
) -> int:
    # Sample the block at the player's eye level to test if the head is submerged.
    head_x = int(wp.floor(state.pos_x))
    head_y = int(wp.floor(state.pos_y))
    head_z = int(wp.floor(state.pos_z + movement.eye_height))
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    return get_block_by_window_coords(window, world, grid_coord(head_x, head_y, head_z), shape)


@wp.func
def _feet_block(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    state: StepState,
) -> int:
    # Sample the block at the player's feet to test if the body is in liquid.
    feet_x = int(wp.floor(state.pos_x))
    feet_y = int(wp.floor(state.pos_y))
    feet_z = int(wp.floor(state.pos_z))
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    return get_block_by_window_coords(window, world, grid_coord(feet_x, feet_y, feet_z), shape)


@wp.func
def apply_globo_breath_and_water(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    world: int,
    state: StepState,
    globo: GloboComponent,
) -> None:
    # Breath mechanic: drain air when head is submerged in a drownable liquid,
    # recover when in open air.  When air reaches 0, apply drowning damage.
    head = _head_block(storage, sliding, geometry, movement, world, state)
    if materials.is_drownable[head] != wp.uint8(0):
        # Head is submerged — drain breath.
        player.air[world] = _clamp_meter(
            player.air[world] - globo.breathing.air_drain_per_step, globo.breathing.air_max,
        )
        if player.air[world] <= 0.0:
            player.health[world] = _clamp_meter(
                player.health[world] - globo.breathing.drowning_damage_per_step, globo.survival.health_max,
            )
            if player.health[world] <= 0.0 and episode.done[world] == 0:
                player.score[world] = player.score[world] + globo.survival.death_reward
                episode.reward[world] = episode.reward[world] + globo.survival.death_reward
                episode.done[world] = 1
                episode.time_limit[world] = 0
    else:
        # Head is above water — recover breath.
        if player.air[world] < globo.breathing.air_max:
            player.air[world] = _clamp_meter(
                player.air[world] + globo.breathing.air_recover_per_step, globo.breathing.air_max,
            )

    # Water movement penalty: extra energy drain when body is in liquid.
    feet = _feet_block(storage, sliding, geometry, world, state)
    if materials.is_drownable[feet] != wp.uint8(0):
        player.energy[world] = _clamp_meter(
            player.energy[world] - globo.breathing.water_energy_drain_per_step, globo.survival.energy_max,
        )


@wp.func
def apply_globo_survival_rules(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    world: int,
    state: StepState,
    globo: GloboComponent,
    mods: StatModifiers,
    max_episode_steps: int,
    external_temp: wp.array(dtype=wp.float32),
    sky_light: int,
    in_water: int,
) -> None:
    exposed = int(0)
    if sky_light >= 15 and state.pos_z >= globo.climate.body_sea_level_z - 30.0:
        exposed = 1
    weather = current_weather(globo.weather)

    if state.step_count % globo.survival.survival_tick_interval == 0:
        player.hunger[world] = _clamp_meter(
            player.hunger[world] - (mods.hunger_drain_per_second * globo.survival.survival_step_seconds),
            globo.survival.hunger_max,
        )
        player.thirst[world] = _clamp_meter(
            player.thirst[world] - (mods.thirst_drain_per_second * globo.survival.survival_step_seconds),
            globo.survival.thirst_max,
        )
        # Apply signed heal and energy recovery directly on the 60 s tick.
        player.health[world] = _clamp_meter(
            player.health[world] + (mods.heal_per_second * globo.survival.survival_step_seconds),
            globo.survival.health_max,
        )
        player.energy[world] = _clamp_meter(
            player.energy[world] + (mods.energy_per_second * globo.survival.survival_step_seconds),
            globo.survival.energy_max,
        )

        damage_per_second = 0.0
        if player.hunger[world] <= 0.0:
            damage_per_second = damage_per_second + globo.survival.survival_damage_per_second
        if player.thirst[world] <= 0.0:
            damage_per_second = damage_per_second + globo.survival.survival_damage_per_second
        # Extreme body-temperature damage uses strict bounds < 27 or > 47,
        # matching calc_health_mods.
        body_temp_now = player.body_temp[world]
        if (
            body_temp_now < globo.body_temperature.body_temp_extreme_low
            or body_temp_now > globo.body_temperature.body_temp_extreme_high
        ):
            damage_per_second = damage_per_second + globo.body_temperature.body_extreme_damage_per_second

        if damage_per_second > 0.0:
            player.health[world] = _clamp_meter(
                player.health[world] - (damage_per_second * globo.survival.survival_step_seconds),
                globo.survival.health_max,
            )
        if player.health[world] <= 0.0 and episode.done[world] == 0:
            player.score[world] = player.score[world] + globo.survival.death_reward
            episode.reward[world] = episode.reward[world] + globo.survival.death_reward
            episode.done[world] = 1
            episode.time_limit[world] = 0

    # Contact damage from `damage_per_second` flora lands in 1-second chunks.
    if state.step_count % 60 == 0:
        contact_window = window_voxel_view(
            storage.voxels,
            sliding.sliding_enabled,
            sliding.ring_base_px,
            sliding.ring_base_py,
        )
        contact_shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
        contact_dps = _max_contact_damage_per_second(
            contact_window,
            materials,
            world,
            contact_shape,
            state.pos_x,
            state.pos_y,
            state.pos_z,
            movement.player_half_width,
            movement.player_height,
        )
        if contact_dps > 0.0:
            player.health[world] = _clamp_meter(
                player.health[world] - contact_dps,
                globo.survival.health_max,
            )
            if player.health[world] <= 0.0 and episode.done[world] == 0:
                player.score[world] = player.score[world] + globo.survival.death_reward
                episode.reward[world] = episode.reward[world] + globo.survival.death_reward
                episode.done[world] = 1
                episode.time_limit[world] = 0

    ambient = external_temp[world]
    body = player.body_temp[world]

    # Fast 4-second tick: activity costs, ambient temperature costs & tissue
    # damage, exhausted body-temp drift, rain drinking, heat thirst, and
    # exposed weather damage/fatigue.
    if state.step_count % 240 == 0:
        locomotion = episode.action[world, int(ActionChannel.LOCOMOTION)]
        interact = episode.action[world, int(ActionChannel.INTERACT)]
        # Directional keys are checked before jump, so sprint and jump-forward
        # fall into the walk cost class (-3 energy).
        is_walk_loc = (
            locomotion == int(LocomotionAction.FORWARD)
            or locomotion == int(LocomotionAction.BACKWARD)
            or locomotion == int(LocomotionAction.STRAFE_LEFT)
            or locomotion == int(LocomotionAction.STRAFE_RIGHT)
            or locomotion == int(LocomotionAction.JUMP_FORWARD)
            or locomotion == int(LocomotionAction.JUMP_BACKWARD)
            or locomotion == int(LocomotionAction.SPRINT_FORWARD)
            or locomotion == int(LocomotionAction.SPRINT_JUMP_FORWARD)
        )
        is_walk_int = interact == int(InteractAction.PLACE_BLOCK)
        is_action_loc = locomotion == int(LocomotionAction.JUMP)
        is_action_int = interact == int(InteractAction.BREAK_BLOCK)

        energy_drain = float(0.0)
        hunger_burst = float(0.0)
        thirst_burst = float(0.0)
        is_acting = int(0)
        if is_walk_loc or is_walk_int:
            energy_drain = globo.motion_energy.energy_walk_cost_per_step
            hunger_burst = globo.motion_energy.hunger_walk_burst
            thirst_burst = globo.motion_energy.thirst_walk_burst
            is_acting = 1
        elif is_action_loc or is_action_int:
            energy_drain = globo.motion_energy.energy_action_cost_per_step
            hunger_burst = globo.motion_energy.hunger_action_burst
            thirst_burst = globo.motion_energy.thirst_action_burst
            is_acting = 1

        if is_acting != 0:
            player.energy[world] = _clamp_meter(
                player.energy[world] - energy_drain, globo.survival.energy_max,
            )
            burst_seed = (
                globo.survival.random_seed
                + world * 73856093
                + state.step_count * 19349663
                + 374761393
            )
            burst_rng = wp.rand_init(burst_seed)
            roll = wp.randf(burst_rng)
            if roll < globo.motion_energy.action_burst_chance:
                player.hunger[world] = _clamp_meter(
                    player.hunger[world] - hunger_burst, globo.survival.hunger_max,
                )
                player.thirst[world] = _clamp_meter(
                    player.thirst[world] - thirst_burst, globo.survival.thirst_max,
                )

        # Ambient climate energy costs + tissue damage beyond danger band.
        # Water increases costs to 13 / 8 / 4.
        cost_ex = globo.body_temperature.body_energy_cost_extreme_per_step * 240.0
        cost_d = globo.body_temperature.body_energy_cost_danger_per_step * 240.0
        cost_s = globo.body_temperature.body_energy_cost_stress_per_step * 240.0
        if in_water != 0:
            cost_ex = 13.0
            cost_d = 8.0
            cost_s = 4.0

        if ambient < globo.body_temperature.body_danger_temp_low or ambient > globo.body_temperature.body_danger_temp_high:
            player.health[world] = _clamp_meter(player.health[world] - 1.0, globo.survival.health_max)
            player.energy[world] = _clamp_meter(player.energy[world] - cost_ex, globo.survival.energy_max)
        elif player.energy[world] > 0.0:
            if ambient < globo.body_temperature.body_comfort_temp_low or ambient > globo.body_temperature.body_comfort_temp_high:
                if ambient < globo.body_temperature.body_stress_temp_low or ambient > globo.body_temperature.body_stress_temp_high:
                    player.energy[world] = _clamp_meter(player.energy[world] - cost_d, globo.survival.energy_max)
                else:
                    player.energy[world] = _clamp_meter(player.energy[world] - cost_s, globo.survival.energy_max)

        # Exhausted body-temperature drift: 5% toward ambient per 4 s tick.
        if player.energy[world] <= 0.0:
            outside_stress = (
                ambient < globo.body_temperature.body_stress_temp_low
                or ambient > globo.body_temperature.body_stress_temp_high
            )
            if outside_stress:
                body = body * 0.95 + ambient * 0.05

        # Drinking rain: 20% chance of +10 thirst per 4 s only in heavy rain
        # while exposed to open sky.
        if exposed != 0 and weather.is_rain != 0 and player.thirst[world] < globo.survival.thirst_max:
            rain_seed = (
                globo.survival.random_seed
                + world * 73856093
                + state.step_count * 83492791
                + 2654435761
            )
            rain_rng = wp.rand_init(rain_seed)
            if wp.randf(rain_rng) < 0.2:
                player.thirst[world] = _clamp_meter(
                    player.thirst[world] + 10.0, globo.survival.thirst_max,
                )

        # Thirst in heat.
        if ambient > globo.body_temperature.body_stress_temp_high:
            player.thirst[world] = _clamp_meter(player.thirst[world] - 2.0, globo.survival.thirst_max)
        elif ambient > globo.body_temperature.body_comfort_temp_high:
            player.thirst[world] = _clamp_meter(player.thirst[world] - 1.0, globo.survival.thirst_max)

        # Exposed damaging weather (-25 HP, -7 energy) and rain/snow fatigue (-1 energy).
        if exposed != 0 and weather.is_damage_weather != 0:
            player.health[world] = _clamp_meter(player.health[world] - 25.0, globo.survival.health_max)
            player.energy[world] = _clamp_meter(player.energy[world] - 7.0, globo.survival.energy_max)
        elif exposed != 0 and (weather.is_rain != 0 or weather.is_snow != 0):
            player.energy[world] = _clamp_meter(player.energy[world] - 1.0, globo.survival.energy_max)

        if player.health[world] <= 0.0 and episode.done[world] == 0:
            player.score[world] = player.score[world] + globo.survival.death_reward
            episode.reward[world] = episode.reward[world] + globo.survival.death_reward
            episode.done[world] = 1
            episode.time_limit[world] = 0

    # Homeostasis — always pulls body back toward 37 °C at 1 °C/min.
    if body > 37.0:
        body = body - globo.body_temperature.body_temp_recovery_per_step
        if body < 37.0:
            body = 37.0
    elif body < 37.0:
        body = body + globo.body_temperature.body_temp_recovery_per_step
        if body > 37.0:
            body = 37.0
    if body <= 0.0:
        body = 0.0
        player.health[world] = 0.0
    elif body >= 100.0:
        body = 100.0
        player.health[world] = 0.0
    player.body_temp[world] = body

    if state.pos_z < FALL_OUT_Z:
        episode.reward[world] = episode.reward[world] + REWARD_FALL_OUT
        episode.done[world] = 1

    # Zero means no episode limit.
    if max_episode_steps > 0 and state.step_count >= max_episode_steps and episode.done[world] == 0:
        episode.done[world] = 1
        episode.time_limit[world] = 1


@wp.func
def globo_hazard_flora_drop(block_id: int) -> int:
    if (
        block_id == BLOCK_PULSE_BLOSSOM
        or block_id == BLOCK_PULSE_BLOSSOM_ON
        or block_id == BLOCK_SUN_BERRY
        or block_id == BLOCK_MOON_BERRY
    ):
        return block_id
    return BLOCK_AIR


# Dropping a loot item throws one into the world, as the DROP_ITEM interact
# action does, so the agent can pick it up again. The craft-channel drops
# used to only decrement the slot and the item vanished.
@wp.func
def _drop_one_loot_item(
    slot: int,
    world: int,
    player: PlayerState,
    loot_block_id: wp.array2d(dtype=wp.int32),
    loot_count: wp.array2d(dtype=wp.int32),
    items: DroppedItemWarpView,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
) -> None:
    bid = loot_block_id[world, slot]
    if bid <= 0 or loot_count[world, slot] <= 0:
        return
    loot_count[world, slot] = loot_count[world, slot] - 1
    if loot_count[world, slot] == 0:
        loot_block_id[world, slot] = 0
    throw_and_land_item(world, bid, items, storage, materials, sliding, geometry, player)


@wp.func
def apply_globo_inventory_action(
    player:               PlayerState,
    selected_hotbar_slot: wp.array(dtype=wp.int32),
    loot_block_id:        wp.array2d(dtype=wp.int32),
    loot_count:           wp.array2d(dtype=wp.int32),
    items:                DroppedItemWarpView,
    storage:              WorldStorage,
    materials:            BlockRules,
    sliding:              SlidingWindowState,
    geometry:             WorldLayout,
    world:                int,
    craft_action:         int,
) -> None:
    if craft_action == int(GloboInventoryAction.SELECT_EGG):
        selected_hotbar_slot[world] = HOTBAR_SLOT_EGG
        # Keep the equipped-block value for generic observations and telemetry.
        # Globo dispatches actions and draws its highlight from the slot index.
        player.selected_block[world] = BLOCK_EGG
        return
    if craft_action == int(GloboInventoryAction.SELECT_SLEEP):
        selected_hotbar_slot[world] = HOTBAR_SLOT_SLEEP
        player.selected_block[world] = BLOCK_SLEEP
        return
    if craft_action == int(GloboInventoryAction.SELECT_LOOT_SLOT_0):
        selected_hotbar_slot[world] = 0
        bid = loot_block_id[world, 0]
        if bid > 0 and loot_count[world, 0] > 0:
            player.selected_block[world] = bid
        return
    if craft_action == int(GloboInventoryAction.SELECT_LOOT_SLOT_1):
        selected_hotbar_slot[world] = 1
        bid = loot_block_id[world, 1]
        if bid > 0 and loot_count[world, 1] > 0:
            player.selected_block[world] = bid
        return
    if craft_action == int(GloboInventoryAction.DROP_LOOT_SLOT_0):
        _drop_one_loot_item(0, world, player, loot_block_id, loot_count, items, storage, materials, sliding, geometry)
        return
    if craft_action == int(GloboInventoryAction.DROP_LOOT_SLOT_1):
        _drop_one_loot_item(1, world, player, loot_block_id, loot_count, items, storage, materials, sliding, geometry)
        return


@wp.func
def perform_globo_block_inventory_interaction(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    world: int,
    interact: int,
    state: StepState,
    loot_block_id: wp.array2d(dtype=wp.int32),
    loot_count: wp.array2d(dtype=wp.int32),
    selected_hotbar_slot: wp.array(dtype=wp.int32),
    dropped_items: DroppedItemWarpView,
    step_count: wp.array(dtype=wp.int32),  # shared spawn_item reads the live per-world step-count array
    break_x: wp.array(dtype=wp.int32),
    break_y: wp.array(dtype=wp.int32),
    break_z: wp.array(dtype=wp.int32),
    break_ticks: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
) -> InteractionResult:
    result = InteractionResult()
    result.dirty = 0
    result.did_break = 0
    result.did_place = 0
    result.broken_block = BLOCK_AIR
    result.broken_was_placed = 0
    result.broken_x = 0
    result.broken_y = 0
    result.broken_z = 0

    if interact == int(InteractAction.NOOP):
        break_x[world] = wp.int32(-1)
        break_y[world] = wp.int32(-1)
        break_z[world] = wp.int32(-1)
        break_ticks[world] = wp.int32(0)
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
    if hit.valid == 0 or interact != int(InteractAction.BREAK_BLOCK):
        break_x[world] = wp.int32(-1)
        break_y[world] = wp.int32(-1)
        break_z[world] = wp.int32(-1)
        break_ticks[world] = wp.int32(0)
    if hit.valid == 0:
        return result

    if interact == int(InteractAction.BREAK_BLOCK):
        hit_coord = grid_coord(hit.bx, hit.by, hit.bz)
        target_block = get_block_by_window_coords(window, world, hit_coord, shape)
        if (
            materials.mine_level[target_block] == wp.uint8(0)
            and globo_hazard_flora_drop(target_block) == BLOCK_AIR
        ):
            break_x[world] = wp.int32(-1)
            break_y[world] = wp.int32(-1)
            break_z[world] = wp.int32(-1)
            break_ticks[world] = wp.int32(0)
            return result

        # Accumulate break ticks only while the player keeps looking at the
        # same block.  Switching targets resets progress.
        if (
            break_x[world] == wp.int32(hit.bx)
            and break_y[world] == wp.int32(hit.by)
            and break_z[world] == wp.int32(hit.bz)
        ):
            break_ticks[world] = break_ticks[world] + wp.int32(1)
        else:
            break_x[world] = wp.int32(hit.bx)
            break_y[world] = wp.int32(hit.by)
            break_z[world] = wp.int32(hit.bz)
            break_ticks[world] = wp.int32(1)

        # Mark dirty so the crack overlay re-renders each tick.
        result.dirty = 1

        needed = int(materials.break_ticks_needed[target_block])
        if break_ticks[world] < wp.int32(needed):
            return result

        # Break complete — clear progress and apply the edit.
        break_x[world] = wp.int32(-1)
        break_y[world] = wp.int32(-1)
        break_z[world] = wp.int32(-1)
        break_ticks[world] = wp.int32(0)

        result.did_break = 1
        result.broken_block = target_block
        result.broken_x = hit.bx
        result.broken_y = hit.by
        result.broken_z = hit.bz
        apply_window_edit(storage, sliding, geometry, world, hit_coord, BLOCK_AIR, 0)
        record_light_edit(light_edits, world, hit_coord, target_block, BLOCK_AIR)
        # Remove floor-attached blocks stacked above the just-broken cell
        # (Luanti `attached_node=1` behaviour: grass, flowers, canes, etc. drop
        # when their floor disappears).  Loop upward so a full cane column
        # collapses in one go — each successive cane block is itself
        # floor_attached and would be left floating otherwise.
        above_bz = hit.bz + 1
        for _ in range(geometry.window_z):
            if above_bz >= geometry.window_z:
                break
            above_coord = grid_coord(hit.bx, hit.by, above_bz)
            above_block = get_block_by_window_coords(window, world, above_coord, shape)
            if materials.floor_attached[above_block] == wp.uint8(0):
                break
            apply_window_edit(storage, sliding, geometry, world, above_coord, BLOCK_AIR, 0)
            record_light_edit(light_edits, world, above_coord, above_block, BLOCK_AIR)
            drop_id = int(materials.drop_item_id[above_block])
            if drop_id > 0:
                ox = wp.float(sliding.window_origin_x[world])
                oy = wp.float(sliding.window_origin_y[world])
                oz = wp.float(geometry.window_origin_z)
                spawn_item(
                    world, drop_id, 1,
                    wp.float(hit.bx) + ox + 0.5,
                    wp.float(hit.by) + oy + 0.5,
                    wp.float(above_bz) + oz,
                    dropped_items, step_count,
                )
            above_bz = above_bz + 1
        return result

    if interact != int(InteractAction.PLACE_BLOCK):
        return result

    # Consume from the active loot slot; the player chose it explicitly.
    active_slot = selected_hotbar_slot[world]
    if active_slot >= HOTBAR_NUM_LOOT_SLOTS or loot_count[world, active_slot] <= 0:
        return result
    place_block_id = loot_block_id[world, active_slot]

    place_target = choose_relaxed_place_target(
        window, materials, world, grid_coord(hit.bx, hit.by, hit.bz), shape, state, movement,
        eye, direction, hit.distance, hit.nx, hit.ny, hit.nz,
    )
    if place_target.valid == 0:
        return result

    placed_coord = place_target.coord
    result.dirty = 1
    result.did_place = 1
    result.broken_x = placed_coord.x
    result.broken_y = placed_coord.y
    result.broken_z = placed_coord.z
    replaced_block = get_block_by_window_coords(window, world, placed_coord, shape)
    apply_window_edit(storage, sliding, geometry, world, placed_coord, place_block_id, 1)
    record_light_edit(light_edits, world, placed_coord, replaced_block, place_block_id)
    loot_count[world, active_slot] = loot_count[world, active_slot] - 1
    if loot_count[world, active_slot] == 0:
        loot_block_id[world, active_slot] = 0
    return result


# ─── Egg placement + despawn ────────────────────────────────────────────────
#
# Eggs are placed by the player via PLACE_BLOCK interaction. Each placed egg
# is tracked in a fixed-size per-world slot array (coords + countdown timer).
# Every step, timers tick down. When a timer reaches 0 the egg despawns from
# the world and the player receives egg_reward points.


@wp.func
def _try_place_egg(
    storage: WorldStorage,
    materials: BlockRules,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    world: int,
    interact: int,
    state: StepState,
    globo: GloboComponent,
    egg_x: wp.array2d(dtype=wp.int32),
    egg_y: wp.array2d(dtype=wp.int32),
    egg_z: wp.array2d(dtype=wp.int32),
    egg_timer: wp.array2d(dtype=wp.int32),
    light_edits: PendingLightEdits,
) -> int:
    if interact != int(InteractAction.PLACE_BLOCK):
        return 0
    if (
        player.hunger[world] <= globo.eggs.egg_hunger_min
        or player.energy[world] <= globo.eggs.egg_energy_min
    ):
        return -1

    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    # Lay the egg in the player's own cell (+0.5 z) when that cell is air.
    c = grid_coord(
        int(wp.floor(state.pos_x)),
        int(wp.floor(state.pos_y)),
        int(wp.floor(state.pos_z + 0.5)),
    )
    if is_coord_in_world_bounds(c, shape) == 0:
        return 0
    replaced_block = get_block_by_window_coords(window, world, c, shape)
    if replaced_block != BLOCK_AIR:
        return 0

    slot = int(-1)
    for i in range(globo.eggs.max_eggs_per_world):
        if egg_timer[world, i] <= 0 and slot < 0:
            slot = i
    if slot < 0:
        return 0

    apply_window_edit(storage, sliding, geometry, world, c, BLOCK_EGG, 1)
    record_light_edit(light_edits, world, c, replaced_block, BLOCK_EGG)
    egg_x[world, slot] = sliding.window_origin_x[world] + c.x
    egg_y[world, slot] = sliding.window_origin_y[world] + c.y
    egg_z[world, slot] = c.z
    egg_timer[world, slot] = globo.eggs.egg_despawn_steps
    return 1


@wp.func
def _tick_egg_timers(
    storage: WorldStorage,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    globo: GloboComponent,
    egg_x: wp.array2d(dtype=wp.int32),
    egg_y: wp.array2d(dtype=wp.int32),
    egg_z: wp.array2d(dtype=wp.int32),
    egg_timer: wp.array2d(dtype=wp.int32),
    light_edits: PendingLightEdits,
) -> None:
    """Decrement egg timers. Despawn expired eggs and grant reward."""
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    for i in range(globo.eggs.max_eggs_per_world):
        t = egg_timer[world, i]
        if t <= 0:
            continue
        t = t - 1
        egg_timer[world, i] = t
        if t == 0:
            # Egg hatched — remove from world and grant reward. An egg the
            # window has scrolled past still holds its overlay entry, which
            # turns to air so the egg is gone when its page returns.
            c = grid_coord(egg_x[world, i] - sliding.window_origin_x[world],
                           egg_y[world, i] - sliding.window_origin_y[world], egg_z[world, i])
            if is_coord_in_world_bounds(c, shape) != 0:
                block = get_block_by_window_coords(window, world, c, shape)
                if block == BLOCK_EGG:
                    apply_window_edit(storage, sliding, geometry, world, c, BLOCK_AIR, 0)
                    record_light_edit(light_edits, world, c, BLOCK_EGG, BLOCK_AIR)
            else:
                source_x = egg_x[world, i] - geometry.source_origin_x
                source_y = egg_y[world, i] - geometry.source_origin_y
                source_z = geometry.source_window_z_start + egg_z[world, i]
                edit = lookup_persistent_edit(storage.edits, world, source_x, source_y, source_z)
                if edit.found != 0 and int(storage.edits.value[world, edit.index]) == BLOCK_EGG:
                    record_persistent_edit(storage.edits, world, source_x, source_y, source_z, BLOCK_AIR, 0)
            player.score[world] = player.score[world] + globo.eggs.egg_reward
            episode.reward[world] = episode.reward[world] + globo.eggs.egg_reward
            episode.render_dirty[world] = 1


@wp.func
def _has_sleep_space(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    materials: BlockRules,
    player: PlayerState,
    world: int,
) -> int:
    # Allow sleep whenever the cell at feet + 0.5 is air.
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    px = int(wp.floor(player.pos[world, 0]))
    py = int(wp.floor(player.pos[world, 1]))
    pz = int(wp.floor(player.pos[world, 2] + 0.5))
    cell = get_block_by_window_coords(window, world, grid_coord(px, py, pz), shape)
    if cell == BLOCK_AIR:
        return 1
    return 0


@wp.func
def _pick_sleep_energy_gain_per_step(
    globo: GloboComponent,
    ambient_c: float,
    sky_light: int,
    pos_z: float,
) -> float:
    exposed = int(0)
    if sky_light >= 15 and pos_z >= globo.climate.body_sea_level_z - 30.0:
        exposed = 1
    weather = current_weather(globo.weather)
    if (
        (exposed != 0 and (weather.is_rain != 0 or weather.is_snow != 0 or weather.is_damage_weather != 0))
        or ambient_c < globo.body_temperature.body_stress_temp_low
        or ambient_c > globo.body_temperature.body_stress_temp_high
    ):
        return globo.sleep.sleep_energy_gain_per_step_worst
    if (
        sky_light >= globo.shelter.body_shelter_high_light_threshold
        or ambient_c < globo.body_temperature.body_comfort_temp_low
        or ambient_c > globo.body_temperature.body_comfort_temp_high
    ):
        return globo.sleep.sleep_energy_gain_per_step_medium
    return globo.sleep.sleep_energy_gain_per_step


@wp.func
def _apply_sleep_toggle(
    is_sleeping: wp.array(dtype=wp.int32),
    player: PlayerState,
    world: int,
    interact: int,
    globo: GloboComponent,
    sleep_energy_gain_per_step: float,
) -> None:
    # Toggle sleep on SLEEP action. While sleeping, regenerate energy.
    if interact == int(InteractAction.SLEEP):
        if is_sleeping[world] == SLEEP_AWAKE:
            is_sleeping[world] = SLEEP_SLEEPING
        else:
            is_sleeping[world] = SLEEP_AWAKE
    if is_sleeping[world] == SLEEP_SLEEPING:
        player.energy[world] = _clamp_meter(
            player.energy[world] + sleep_energy_gain_per_step,
            globo.survival.energy_max,
        )
        player.health[world] = _clamp_meter(
            player.health[world] + globo.sleep.sleep_health_gain_per_step,
            globo.survival.health_max,
        )
        if player.energy[world] >= globo.survival.energy_max:
            is_sleeping[world] = SLEEP_AWAKE


@wp.func
def apply_inventory_hazards(
    player: PlayerState,
    episode: EpisodeState,
    world: int,
    globo: GloboComponent,
    state: StepState,
    inv_damage_block_ids: wp.array(dtype=wp.int32),
    inv_autoconsume_block_ids: wp.array(dtype=wp.int32),
    loot_block_id: wp.array2d(dtype=wp.int32),
    loot_count: wp.array2d(dtype=wp.int32),
) -> None:
    if state.step_count % 60 != 0:
        return

    # Scan the live 2 loot inventory slots so dropping or placing a hazardous
    # item immediately stops its damage and sun/moon berry decay removes items
    # directly from the held stack.
    n_dmg = inv_damage_block_ids.shape[0]
    n_auto = inv_autoconsume_block_ids.shape[0]
    for slot in range(HOTBAR_NUM_LOOT_SLOTS):
        bid = loot_block_id[world, slot]
        cnt = loot_count[world, slot]
        if bid <= 0 or cnt <= 0:
            continue
        for i in range(n_dmg):
            if inv_damage_block_ids[i] == bid:
                new_hp = player.health[world] - globo.inventory.inventory_damage_hp_per_second
                if new_hp < 0.0:
                    new_hp = 0.0
                player.health[world] = new_hp
                break
        for i in range(n_auto):
            if inv_autoconsume_block_ids[i] == bid:
                seed = (
                    wp.int32(world) * 2654435761
                    + state.step_count * 19349663
                    + slot * 374761393
                    + 2166136261
                )
                rng = wp.rand_init(seed)
                if wp.randf(rng) < globo.inventory.inventory_autoconsume_chance_per_second:
                    cnt = cnt - 1
                    loot_count[world, slot] = cnt
                    if cnt <= 0:
                        loot_block_id[world, slot] = 0
                break

    if player.health[world] <= 0.0 and episode.done[world] == 0:
        player.score[world] = player.score[world] + globo.survival.death_reward
        episode.reward[world] = episode.reward[world] + globo.survival.death_reward
        episode.done[world] = 1
        episode.time_limit[world] = 0


# Task-specific views group state by ownership at the step boundary.
@wp.struct
class GloboClockInputs:
    max_episode_steps: int
    time_of_day: wp.array(dtype=wp.float32)
    step_count: wp.array(dtype=wp.int32)


# Eggs remember their block in global x/y (window origin plus window cell)
# and window z, so a window slide does not move them.
@wp.struct
class GloboEggState:
    egg_x: wp.array2d(dtype=wp.int32)
    egg_y: wp.array2d(dtype=wp.int32)
    egg_z: wp.array2d(dtype=wp.int32)
    egg_timer: wp.array2d(dtype=wp.int32)


@wp.struct
class GloboSurvivalOutputs:
    is_sleeping: wp.array(dtype=wp.int32)
    damage_flash: wp.array(dtype=wp.float32)
    punch_timer: wp.array(dtype=wp.float32)
    heal_rate: wp.array(dtype=wp.float32)
    hunger_rate: wp.array(dtype=wp.float32)
    thirst_rate: wp.array(dtype=wp.float32)
    energy_rate: wp.array(dtype=wp.float32)
    external_temp: wp.array(dtype=wp.float32)


@wp.struct
class GloboInventoryState:
    selected_hotbar_slot: wp.array(dtype=wp.int32)
    inv_damage_block_ids: wp.array(dtype=wp.int32)
    inv_autoconsume_block_ids: wp.array(dtype=wp.int32)
    loot_block_id: wp.array2d(dtype=wp.int32)
    loot_count: wp.array2d(dtype=wp.int32)


@wp.struct
class GloboMobInputs:
    mobs: MobStorage
    species: MobSpeciesTable
    active_count: wp.array(dtype=wp.int32)


@wp.kernel(enable_backward=False)
def step_globo_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    globo: GloboComponent,
    clock: GloboClockInputs,
    eggs: GloboEggState,
    survival: GloboSurvivalOutputs,
    inventory: GloboInventoryState,
    mob_contact: GloboMobInputs,
    food: FoodRulesTable,
    submerged_flora_overlay: WindowVoxelView,
    temperature: GloboTemperatureInputs,
    fire: GloboFireState,
    dropped_items: DroppedItemWarpView,
    breaking: BlockBreakProgress,
    flood: FluidFloodRequests,
    light_edits: PendingLightEdits,
) -> None:
    world = wp.tid()
    flood.z[world] = wp.int32(-1)

    begin_standard_step(episode, world)
    if episode_reset_requested(episode, world) != 0:
        return

    # Snapshot HP at the top of the tick so any damage applied below
    # (mob hit, fall, drown, hunger, thirst, weather, body temperature,
    # …) surfaces in a single post-step compare and raises the red
    # vignette uniformly.  No need to remember to call a flash setter
    # at every damage site — the diff catches them all.
    hp_at_step_start = player.health[world]

    # Tick down the damage flash timer each frame.
    flash = survival.damage_flash[world]
    if flash > 0.0:
        flash = wp.max(0.0, flash - SIMULATION_DT)
        survival.damage_flash[world] = flash

    # Check if player feet are in water before computing health modifiers
    # (water applies a movement malus).
    feet_window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    feet_shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    feet_cell = get_block_by_window_coords(
        feet_window, world,
        grid_coord(
            int(wp.floor(player.pos[world, 0])),
            int(wp.floor(player.pos[world, 1])),
            int(wp.floor(player.pos[world, 2])),
        ),
        feet_shape,
    )
    in_water = int(0)
    if feet_cell == BLOCK_WATER or feet_cell == BLOCK_FRESHWATER:
        in_water = 1

    mods = calc_health_mods(player, globo.survival, world, in_water)

    survival.heal_rate[world] = mods.heal_per_second * 60.0
    survival.hunger_rate[world] = -mods.hunger_drain_per_second * 60.0
    survival.thirst_rate[world] = -mods.thirst_drain_per_second * 60.0
    survival.energy_rate[world] = mods.energy_per_second * 60.0

    survival.external_temp[world] = _compute_globo_ambient_temp(
        storage, sliding, geometry,
        player, mob_contact.mobs, wp.min(mob_contact.active_count[world],mob_contact.mobs.max_mobs), globo, movement, world,
        temperature, fire,
    )

    # Lethal body temperature (>= 100 °C or <= 0 °C): the Lua mod
    # subtracts 10000 from every rate which is effectively instant
    # death.  We collapse it to a direct HP wipe + episode termination
    # before any other physics fires this tick.
    if mods.is_lethal != 0 and episode.done[world] == 0:
        player.health[world] = 0.0
        player.score[world] = player.score[world] + globo.survival.death_reward
        episode.reward[world] = episode.reward[world] + globo.survival.death_reward
        episode.done[world] = 1
        episode.time_limit[world] = 0
        return

    interact = episode.action[world, int(ActionChannel.INTERACT)]
    craft_action = episode.action[world, int(ActionChannel.CRAFT)]
    apply_globo_inventory_action(
        player, inventory.selected_hotbar_slot, inventory.loot_block_id, inventory.loot_count,
        dropped_items, storage, materials, sliding, geometry, world, craft_action,
    )

    # Clear the one-step "no room" signal written last step.
    if survival.is_sleeping[world] == SLEEP_BLOCKED:
        survival.is_sleeping[world] = SLEEP_AWAKE

    # PLACE_BLOCK with the sleep slot selected acts as a sleep toggle.
    if interact == int(InteractAction.PLACE_BLOCK) and inventory.selected_hotbar_slot[world] == HOTBAR_SLOT_SLEEP:
        interact = int(InteractAction.SLEEP)

    # Pressing forward or jump wakes the player, and sleep also ends if the
    # cell at feet + 0.5 is no longer air.
    if survival.is_sleeping[world] == SLEEP_SLEEPING:
        loc_now = episode.action[world, int(ActionChannel.LOCOMOTION)]
        if (
            loc_now == int(LocomotionAction.FORWARD)
            or loc_now == int(LocomotionAction.JUMP)
            or loc_now == int(LocomotionAction.JUMP_FORWARD)
            or loc_now == int(LocomotionAction.JUMP_BACKWARD)
            or loc_now == int(LocomotionAction.SPRINT_FORWARD)
            or loc_now == int(LocomotionAction.SPRINT_JUMP_FORWARD)
            or _has_sleep_space(storage, sliding, geometry, materials, player, world) == 0
        ):
            survival.is_sleeping[world] = SLEEP_AWAKE

    # Block sleep if the cell at feet + 0.5 is not air.
    if interact == int(InteractAction.SLEEP) and survival.is_sleeping[world] == SLEEP_AWAKE:
        if _has_sleep_space(storage, sliding, geometry, materials, player, world) == 0:
            survival.is_sleeping[world] = SLEEP_BLOCKED
            interact = int(InteractAction.NOOP)

    sleep_window = feet_window
    sleep_shape = feet_shape
    sleep_head_x = int(wp.floor(player.pos[world, 0]))
    sleep_head_y = int(wp.floor(player.pos[world, 1]))
    sleep_head_z = int(wp.floor(player.pos[world, 2] + movement.eye_height))
    sleep_sky_light = globo_noon_light(
        temperature.light_level, temperature.collision_solid, sleep_window, world,
        sleep_head_x, sleep_head_y, sleep_head_z + 1, sleep_shape,
    )
    sleep_energy_gain = _pick_sleep_energy_gain_per_step(
        globo, survival.external_temp[world], int(sleep_sky_light), player.pos[world, 2],
    )

    # Process sleep toggle before movement — sleeping players do not move.
    _apply_sleep_toggle(survival.is_sleeping, player, world, interact, globo, sleep_energy_gain)

    # While sleeping, suppress locomotion and non-sleep interactions so the
    # engine's standard mechanics treat the player as idle.
    if survival.is_sleeping[world] == SLEEP_SLEEPING:
        episode.action[world, int(ActionChannel.LOCOMOTION)] = int(LocomotionAction.NOOP)
        episode.action[world, int(ActionChannel.INTERACT)] = int(InteractAction.NOOP)

    # Gumboline launch pad: touching gumboline boosts horizontal speed x2
    # (applied before movement so both inertia=0 and inertia=1 modes scale
    # cleanly) and launches vertical velocity to 5 b/s.
    pre_feet_cell = get_block_by_window_coords(
        feet_window, world,
        grid_coord(int(wp.floor(player.pos[world, 0])), int(wp.floor(player.pos[world, 1])), int(wp.floor(player.pos[world, 2]))),
        feet_shape,
    )
    gumboline_speed_mult = float(1.0)
    if pre_feet_cell == BLOCK_GUMBOLINE:
        gumboline_speed_mult = 2.0

    effective_movement = movement
    effective_movement.move_speed = movement.move_speed * mods.speed_multiplier * gumboline_speed_mult
    effective_movement.swim_speed = movement.swim_speed * mods.speed_multiplier
    effective_movement.lava_speed = movement.lava_speed * mods.speed_multiplier
    effective_movement.jump_speed = movement.jump_speed * mods.jump_multiplier
    state = advance_standard_mechanics(
        storage,
        materials,
        episode,
        player,
        sliding,
        geometry,
        effective_movement,
        world,
    )

    post_feet_cell = get_block_by_window_coords(
        feet_window, world,
        grid_coord(int(wp.floor(state.pos_x)), int(wp.floor(state.pos_y)), int(wp.floor(state.pos_z))),
        feet_shape,
    )
    if post_feet_cell == BLOCK_GUMBOLINE and (state.on_ground != 0 or state.vel_z <= 0.0):
        state.vel_z = 5.0
        state.on_ground = 0
        player.fall_distance[world] = 0.0

    # Luanti-style fall damage: linear in impact speed above 14 blocks/s,
    # scaled by `MovementConfig.fall_damage_hp_scale`
    apply_fall_damage(movement, player, episode, world, state)

    # ── Player-mob collision + damage in a single pass ──
    # Merges push-out, charge-damage, knockback into one loop to halve
    # array reads and avoid redundant grid_shape / window_voxel_view calls.
    if wp.min(mob_contact.active_count[world],mob_contact.mobs.max_mobs) > 0:
        push_x = float(0.0)
        push_y = float(0.0)
        kb_x = float(0.0)
        kb_y = float(0.0)
        got_hit = int(0)

        for m in range(wp.min(mob_contact.active_count[world],mob_contact.mobs.max_mobs)):
            if mob_contact.mobs.alive[world, m] == 0:
                continue
            # Corpses don't collide with the player and can't damage
            # — MOB_AI_DEAD is the mob-side equivalent of a despawn
            # scheduled a few seconds ahead, but rendered in the
            # meantime.  Walking through a dying cow is fine.
            if mob_contact.mobs.ai_state[world, m] == MOB_AI_DEAD:
                continue

            mx = mob_contact.mobs.pos[world, m, 0]
            my = mob_contact.mobs.pos[world, m, 1]
            mz = mob_contact.mobs.pos[world, m, 2]

            # Z overlap: player [pz, pz+h] vs mob [mz, mz+MOB_HEIGHT]
            if state.pos_z >= mz + MOB_HEIGHT or state.pos_z + movement.player_height <= mz:
                continue

            dx = state.pos_x + push_x - mx
            dy = state.pos_y + push_y - my
            dist_sq = dx * dx + dy * dy

            # ── Collision push-out (cylinder vs cylinder) ──
            min_dist = movement.player_half_width + MOB_COLLISION_RADIUS
            if dist_sq < min_dist * min_dist:
                dist = wp.sqrt(dist_sq)
                if dist < 1.0e-4:
                    push_x = push_x + min_dist
                else:
                    pen = min_dist - dist
                    push_x = push_x + dx / dist * pen
                    push_y = push_y + dy / dist * pen

            # ── Charge damage (any mob mid-CHARGE, once per charge) ──
            # Damage is read from the species table — a species with
            # `attack.damage_groups["fleshy"] > 0` can hurt the player,
            # regardless of sex or which `logic` the species uses.
            # Reaching the CHARGE state is already gated by the AI
            # kernel on `MOB_LOGIC_*` + sex, so we don't double-check
            # eligibility here.
            #
            # Luanti's `attack.range` is edge-to-edge.  The AI's
            # melee-trigger already adds the attacker + target radii
            # on top of `sqrt(melee_sq)` (see the WINDUP transition in
            # `step_mobs_kernel`), and the damage check has to match
            # that expansion — otherwise the wolf's centre has to get
            # within `sqrt(melee_sq)=0.8` blocks of the player, which
            # the mob-player collision block prevents (they stop at
            # contact distance ≈ 1.4 blocks), so the CHARGE would
            # lunge straight through without ever triggering a hit.
            sp_id = mob_contact.mobs.species_id[world, m]
            hit_damage = mob_contact.species.attack_damage_fleshy[sp_id]
            melee_sq = mob_contact.species.attack_range_sq[sp_id]
            hit_threshold = (
                wp.sqrt(melee_sq)
                + MOB_COLLISION_RADIUS
                + movement.player_half_width
            )
            hit_threshold_sq = hit_threshold * hit_threshold
            if hit_damage > 0.0 and mob_contact.mobs.ai_state[world, m] == MOB_AI_CHARGE:
                dz_m = state.pos_z - mz
                if dist_sq < hit_threshold_sq and dz_m < MOB_HEIGHT and dz_m > -movement.player_height:
                    player.health[world] = player.health[world] - hit_damage
                    # Note: damage_flash is set automatically at the
                    # bottom of the step kernel via the HP diff check
                    # — see hp_at_step_start.  No explicit setter here.
                    mob_contact.mobs.ai_state[world, m] = MOB_AI_RETREAT
                    mob_contact.mobs.ai_timer[world, m] = MOB_RETREAT_DURATION
                    mob_contact.mobs.attack_timer[world, m] = mob_contact.species.attack_cooldown[sp_id]
                    # Remember knockback direction (last hit wins).
                    if dist_sq > 0.001:
                        inv_d = 1.0 / wp.sqrt(dist_sq)
                        kb_x = dx * inv_d * MOB_KNOCKBACK_DIST
                        kb_y = dy * inv_d * MOB_KNOCKBACK_DIST
                        got_hit = 1

        # ── Clamp push-out against solid walls ──
        # Before this clamp the accumulated `push_x` / `push_y` could
        # cheerfully shove the player into a wall: a charging mob on
        # one side and a cliff on the other would penetrate the
        # player through the cliff because the push-out used to
        # apply unconditionally.  We now run the same axis-separated
        # collision resolve that `resolve_movement_collisions` uses
        # for ordinary movement — try X first, keep the accepted X
        # while trying Y — so the player stops at the wall instead
        # of teleporting into it.  Both axes use the full AABB check
        # (not just a single voxel sample) so the fix also handles
        # the 3x3 footprint leak described in the spawn comment.
        push_shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
        push_window = window_voxel_view(
            storage.voxels,
            sliding.sliding_enabled,
            sliding.ring_base_px,
            sliding.ring_base_py,
        )
        candidate_px = state.pos_x + push_x
        candidate_py = state.pos_y + push_y
        if push_x != 0.0:
            bx_bounds = pack_player_bounds(
                candidate_px, state.pos_y, state.pos_z,
                movement.player_half_width, movement.player_height,
            )
            if is_aabb_overlapping_solid_voxels(
                push_window, materials.collision_solid, world, push_shape, bx_bounds,
            ) != 0:
                candidate_px = state.pos_x
        if push_y != 0.0:
            by_bounds = pack_player_bounds(
                candidate_px, candidate_py, state.pos_z,
                movement.player_half_width, movement.player_height,
            )
            if is_aabb_overlapping_solid_voxels(
                push_window, materials.collision_solid, world, push_shape, by_bounds,
            ) != 0:
                candidate_py = state.pos_y
        state.pos_x = candidate_px
        state.pos_y = candidate_py

        # ── Knockback wall check (once, outside the loop) ──
        # Uses the same full-AABB solid test as the push-out clamp
        # above; the old single-voxel sample missed the 3x3 AABB
        # footprint and could knock the player through a corner.
        if got_hit == 1:
            new_px = state.pos_x + kb_x
            new_py = state.pos_y + kb_y
            kb_bounds = pack_player_bounds(
                new_px, new_py, state.pos_z,
                movement.player_half_width, movement.player_height,
            )
            if is_aabb_overlapping_solid_voxels(
                push_window, materials.collision_solid, world, push_shape, kb_bounds,
            ) == 0:
                state.pos_x = new_px
                state.pos_y = new_py

        # ── Death from mob damage ──
        if player.health[world] <= 0.0 and episode.done[world] == 0:
            player.score[world] = player.score[world] + globo.survival.death_reward
            episode.reward[world] = episode.reward[world] + globo.survival.death_reward
            episode.done[world] = 1
            episode.time_limit[world] = 0

        # ── Mob-on-mob damage pass ─────────────────────────────────
        # Mob-on-mob melee checks the compact active list for eligible prey,
        # using species masks and overlapping attack cylinders. A lethal hit
        # starts the corpse timer and enters MOB_AI_DEAD; the actor stays visible
        # until the later AI tick clears its alive flag. Each charging predator
        # returns to RETREAT after a hit.
        if wp.min(mob_contact.active_count[world],mob_contact.mobs.max_mobs) > 0:
            for attacker in range(wp.min(mob_contact.active_count[world],mob_contact.mobs.max_mobs)):
                if mob_contact.mobs.alive[world, attacker] == 0:
                    continue
                if mob_contact.mobs.ai_state[world, attacker] != MOB_AI_CHARGE:
                    continue
                attacker_species = mob_contact.mobs.species_id[world, attacker]
                attacker_prey_mask = (
                    mob_contact.species.prey_mask[attacker_species]
                    | mob_contact.species.predator_mask[attacker_species]
                )
                if attacker_prey_mask == 0:
                    continue
                atk_damage = mob_contact.species.attack_damage_fleshy[attacker_species]
                if atk_damage <= 0.0:
                    continue
                atk_melee_sq = mob_contact.species.attack_range_sq[attacker_species]
                # Same edge-to-edge expansion as the player hit pass:
                # the attacker is blocked at contact distance by the
                # mob-mob collision, so `attack_range_sq` has to be
                # expanded by the two bodies' collision radii (both
                # MOB_COLLISION_RADIUS here — mobs-only pass) for the
                # CHARGE to actually register a hit.
                atk_hit_threshold = (
                    wp.sqrt(atk_melee_sq)
                    + MOB_COLLISION_RADIUS
                    + MOB_COLLISION_RADIUS
                )
                atk_hit_threshold_sq = atk_hit_threshold * atk_hit_threshold
                ax = mob_contact.mobs.pos[world, attacker, 0]
                ay = mob_contact.mobs.pos[world, attacker, 1]
                az = mob_contact.mobs.pos[world, attacker, 2]
                landed = int(0)
                for target in range(wp.min(mob_contact.active_count[world],mob_contact.mobs.max_mobs)):
                    if landed != 0:
                        break
                    if target == attacker:
                        continue
                    if mob_contact.mobs.alive[world, target] == 0:
                        continue
                    # Skip corpses — the step kernel has already
                    # flipped their AI state and is decrementing the
                    # despawn timer; hitting a dying cow again would
                    # freeze the predator on a target that will
                    # vanish in a second anyway.
                    if mob_contact.mobs.ai_state[world, target] == MOB_AI_DEAD:
                        continue
                    target_species = mob_contact.mobs.species_id[world, target]
                    if (attacker_prey_mask & (wp.int32(1) << target_species)) == 0:
                        continue
                    tx = mob_contact.mobs.pos[world, target, 0]
                    ty = mob_contact.mobs.pos[world, target, 1]
                    tz = mob_contact.mobs.pos[world, target, 2]
                    dx_t = tx - ax
                    dy_t = ty - ay
                    dz_t = tz - az
                    dsq = dx_t * dx_t + dy_t * dy_t
                    if dsq >= atk_hit_threshold_sq:
                        continue
                    # Z overlap check mirrors the player pass: both
                    # bodies share the same MOB_HEIGHT tall cylinder,
                    # so a pair overlaps when |dz| < MOB_HEIGHT.
                    if dz_t >= MOB_HEIGHT or dz_t <= -MOB_HEIGHT:
                        continue
                    new_hp = mob_contact.mobs.hp[world, target] - atk_damage
                    mob_contact.mobs.hp[world, target] = new_hp
                    if new_hp <= 0.0:
                        # Start the corpse countdown instead of
                        # despawning immediately.  Keeping `alive=1`
                        # lets the renderer keep drawing the body;
                        # `MOB_AI_DEAD` short-circuits every AI /
                        # targeting / collision path; the step
                        # kernel sinks the body and flips `alive=0`
                        # when `ai_timer` expires.
                        mob_contact.mobs.ai_state[world, target] = MOB_AI_DEAD
                        mob_contact.mobs.ai_timer[world, target] = globo.mob_hazards.corpse_duration_seconds
                    mob_contact.mobs.ai_state[world, attacker] = MOB_AI_RETREAT
                    mob_contact.mobs.ai_timer[world, attacker] = MOB_RETREAT_DURATION
                    mob_contact.mobs.attack_timer[world, attacker] = mob_contact.species.attack_cooldown[attacker_species]
                    landed = 1

    # Breath and water mechanics: drain air when submerged, slow + drain energy
    # when body is in liquid.
    apply_globo_breath_and_water(
        storage, materials, episode, player, sliding, geometry, movement,
        world, state, globo,
    )

    # Re-read interact after potential suppression — only process egg/pickup
    # when awake.
    interact = episode.action[world, int(ActionChannel.INTERACT)]

    punch_t = survival.punch_timer[world]
    if punch_t > 0.0:
        punch_t = punch_t - SIMULATION_DT
        if punch_t < 0.0:
            punch_t = 0.0
        survival.punch_timer[world] = punch_t
    if interact == int(InteractAction.BREAK_BLOCK) and punch_t <= 0.0 and wp.min(mob_contact.active_count[world],mob_contact.mobs.max_mobs) > 0:
        a_eye = interaction_eye(state, movement)
        a_dir = interaction_direction(state)
        a_eye_x = a_eye[0]
        a_eye_y = a_eye[1]
        a_eye_z = a_eye[2]
        a_dx = a_dir[0]
        a_dy = a_dir[1]
        a_dz = a_dir[2]
        best_mob_t = movement.max_interact_distance
        best_mob_idx = int(-1)
        radius_sq = (MOB_COLLISION_RADIUS) * (MOB_COLLISION_RADIUS)
        for m in range(wp.min(mob_contact.active_count[world],mob_contact.mobs.max_mobs)):
            if mob_contact.mobs.alive[world, m] == 0:
                continue
            if mob_contact.mobs.ai_state[world, m] == MOB_AI_DEAD:
                continue
            mxw = mob_contact.mobs.pos[world, m, 0] - a_eye_x
            myw = mob_contact.mobs.pos[world, m, 1] - a_eye_y
            mzw = (mob_contact.mobs.pos[world, m, 2] + MOB_HEIGHT * 0.5) - a_eye_z
            along = mxw * a_dx + myw * a_dy + mzw * a_dz
            if along <= 0.0 or along > best_mob_t:
                continue
            px2 = mxw - along * a_dx
            py2 = myw - along * a_dy
            pz2 = mzw - along * a_dz
            perp_sq = px2 * px2 + py2 * py2 + pz2 * pz2
            if perp_sq > radius_sq:
                continue
            best_mob_t = along
            best_mob_idx = m
        if best_mob_idx >= 0:
            sp_punched = mob_contact.mobs.species_id[world, best_mob_idx]
            # Non-physical hover species (e.g. firepuffin) do not die from punches.
            if mob_contact.species.non_physical[sp_punched] == 0:
                new_hp = mob_contact.mobs.hp[world, best_mob_idx] - PLAYER_PUNCH_DAMAGE
                if new_hp <= 0.0:
                    mob_contact.mobs.hp[world, best_mob_idx] = 0.0
                    mob_contact.mobs.ai_state[world, best_mob_idx] = MOB_AI_DEAD
                    mob_contact.mobs.ai_timer[world, best_mob_idx] = globo.mob_hazards.corpse_duration_seconds
                else:
                    mob_contact.mobs.hp[world, best_mob_idx] = new_hp
                    # Flee if hp < max/10 or hp <= 2 * damage; else fight-or-flight
                    # by species attack_chance.
                    max_hp_m = mob_contact.species.max_hp[sp_punched]
                    if new_hp < max_hp_m * 0.1 or new_hp <= 2.0 * PLAYER_PUNCH_DAMAGE:
                        mob_contact.mobs.ai_state[world, best_mob_idx] = MOB_AI_FLEE
                        mob_contact.mobs.ai_timer[world, best_mob_idx] = 4.0
                    else:
                        p_rng = wp.rand_init(
                            globo.survival.random_seed
                            + world * 73856093
                            + state.step_count * 19349663
                            + best_mob_idx * 83492791
                        )
                        if wp.randf(p_rng) < mob_contact.species.attack_chance[sp_punched]:
                            mob_contact.mobs.ai_state[world, best_mob_idx] = MOB_AI_ATTACK
                            mob_contact.mobs.ai_timer[world, best_mob_idx] = 4.0
                        else:
                            mob_contact.mobs.ai_state[world, best_mob_idx] = MOB_AI_FLEE
                            mob_contact.mobs.ai_timer[world, best_mob_idx] = 4.0
            survival.punch_timer[world] = PLAYER_PUNCH_COOLDOWN_SECONDS
            interact = int(InteractAction.NOOP)

    inventory_interaction = perform_globo_block_inventory_interaction(
        storage, materials, sliding, geometry, movement,
        world, interact, state, inventory.loot_block_id, inventory.loot_count, inventory.selected_hotbar_slot,
        dropped_items, clock.step_count,
        breaking.x, breaking.y, breaking.z, breaking.ticks, light_edits,
    )
    if inventory_interaction.did_break != 0:
        drop_id = int(materials.drop_item_id[inventory_interaction.broken_block])
        if drop_id > 0:
            cap = int(materials.loot_stack_max[drop_id])
            # Prefer an existing slot for the same block with room, then an
            # empty slot; fall back to a visual drop when all slots are full.
            placed = int(0)
            for i in range(2):
                if inventory.loot_block_id[world, i] == drop_id and inventory.loot_count[world, i] < cap:
                    inventory.loot_count[world, i] = inventory.loot_count[world, i] + 1
                    placed = 1
                    break
            if placed == 0:
                for i in range(2):
                    if inventory.loot_block_id[world, i] == 0:
                        inventory.loot_block_id[world, i] = drop_id
                        inventory.loot_count[world, i] = 1
                        placed = 1
                        break
            if placed == 0:
                ox = wp.float(sliding.window_origin_x[world])
                oy = wp.float(sliding.window_origin_y[world])
                oz = wp.float(geometry.window_origin_z)
                spawn_item(
                    world, drop_id, 1,
                    wp.float(inventory_interaction.broken_x) + ox + 0.5,
                    wp.float(inventory_interaction.broken_y) + oy + 0.5,
                    wp.float(inventory_interaction.broken_z) + oz,
                    dropped_items, clock.step_count,
                )
        broken_coord = grid_coord(
            inventory_interaction.broken_x,
            inventory_interaction.broken_y,
            inventory_interaction.broken_z,
        )
        vacated_z = settle_gravity_affected_blocks_above_coord(
            storage, materials, sliding, geometry, world, broken_coord,
        )
        if vacated_z >= 0:
            inventory_interaction.dirty = 1
            # The blocks left cells above the break and landed anywhere below
            # their old place: under the broken cell too when it overhung a
            # drop. Either way they stayed in the broken cell's column.
            widen_light_edit_box(light_edits, world, grid_coord(broken_coord.x, broken_coord.y, 0),
                                 grid_coord(broken_coord.x, broken_coord.y, geometry.window_z - 1))
        flood.x[world] = inventory_interaction.broken_x
        flood.y[world] = inventory_interaction.broken_y
        flood.z[world] = inventory_interaction.broken_z
        flood.top_z[world] = wp.max(vacated_z, inventory_interaction.broken_z)
    if inventory_interaction.dirty != 0:
        episode.render_dirty[world] = 1

    egg_placed = 0
    if interact == int(InteractAction.PLACE_BLOCK) and inventory.selected_hotbar_slot[world] == HOTBAR_SLOT_EGG:
        egg_placed = _try_place_egg(
            storage, materials, player, sliding, geometry, movement,
            world, interact, state, globo,
            eggs.egg_x, eggs.egg_y, eggs.egg_z, eggs.egg_timer, light_edits,
        )
        if egg_placed > 0:
            episode.render_dirty[world] = 1
            player.hunger[world] = _clamp_meter(
                player.hunger[world] - globo.eggs.egg_hunger_cost, globo.survival.hunger_max,
            )
            player.energy[world] = _clamp_meter(
                player.energy[world] - globo.eggs.egg_energy_cost, globo.survival.energy_max,
            )

    pickup = perform_globo_pickup_interaction(
        storage,
        materials,
        sliding,
        geometry,
        movement,
        world,
        interact,
        state,
        food,
        submerged_flora_overlay,
    )
    if pickup.valid != 0:
        # Non-despawning hazardous plants (sumac, dawn_cactus) sting once per
        # punch attempt instead of every 60 Hz hold tick (or on tick 0 when a
        # foreground block finishes breaking on the same tick).
        allow_pickup = int(1)
        if food.despawn_chance[pickup.food_index] == 0.0 and food.hp_delta[pickup.food_index] < 0.0:
            if breaking.ticks[world] != 1:
                allow_pickup = 0
        if allow_pickup != 0:
            apply_globo_pickup_effects(player, world, globo, food, pickup)
            if player.health[world] <= 0.0 and episode.done[world] == 0:
                player.score[world] = player.score[world] + globo.survival.death_reward
                episode.reward[world] = episode.reward[world] + globo.survival.death_reward
                episode.done[world] = 1
                episode.time_limit[world] = 0
            apply_globo_pickup_consumption(storage, episode, sliding, geometry, world, state, globo, food, pickup,
                                           submerged_flora_overlay, light_edits)

    _tick_egg_timers(
        storage, episode, player, sliding, geometry,
        world, globo,
        eggs.egg_x, eggs.egg_y, eggs.egg_z, eggs.egg_timer, light_edits,
    )

    apply_globo_survival_rules(
        storage, materials, episode, player, sliding, geometry, movement,
        world, state, globo, mods, clock.max_episode_steps,
        survival.external_temp, int(sleep_sky_light), in_water,
    )
    apply_inventory_hazards(
        player, episode, world, globo, state,
        inventory.inv_damage_block_ids,
        inventory.inv_autoconsume_block_ids,
        inventory.loot_block_id, inventory.loot_count,
    )

    if player.health[world] < hp_at_step_start:
        survival.damage_flash[world] = DAMAGE_FLASH_DURATION
        survival.is_sleeping[world] = SLEEP_AWAKE

    advance_day_night_clock(clock.time_of_day, world, globo.clock.day_length_steps)
    if globo.clock.day_night_render_interval <= 1 or state.step_count % globo.clock.day_night_render_interval == 0:
        episode.render_dirty[world] = 1
    finalize_step_with_task_debug(
        player, sliding, world, state,
        make_env_debug_values(float(pickup.raycast_block), -1.0, 0.0, -1.0),
    )


__all__ = [
    "GloboComponent",
    "MAX_EGGS_PER_WORLD",
    "shift_mobs_for_window_slide_kernel",
    "step_globo_kernel",
]
