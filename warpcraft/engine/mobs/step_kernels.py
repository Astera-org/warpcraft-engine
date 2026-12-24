from __future__ import annotations

# GPU mob simulation kernels for WarpCraft environments.
#
# Big picture:
#   Mobs are dynamic entities (e.g. cows) that wander the world independently.
#   They are NOT stored in the voxel grid. Instead they live as SoA tensors
#   (MobStorage) and are rendered by the actor overlay after voxel raycasting.
#
# This file provides the simulation-side mob kernel families:
#
#   1. step_mobs_kernel             — AI state machine + physics (gravity, collision)
#   2. shift_mobs_for_window_slide_kernel
#   3. apply_mob_melee_attacks_kernel
#   4. projectile firing and flight kernels
#   Environments own spawning and activation; Diamond and Globo keep their
#   live window/population bookkeeping on device.

import warp as wp
from ..device_random import spatial_hash_rng

from .tick_state import MobTickSnapshot

from .constants import (
    ARROW_LIFETIME,
    ARROW_VISUAL_RADIUS,
    HOVER_DEADBAND,
    HOVER_DRIFT_SPEED,
    HOVER_GROUND_SEARCH_DEPTH,
    MOB_COLLISION_RADIUS,
    MOB_EYE_HEIGHT_FRACTION,
    MOB_GRAVITY,
    MOB_HALF_WIDTH,
    MOB_HEIGHT,
    MOB_VERTICAL_VIEW_LIMIT,
    MOB_WALK_SPEED,
    PROJECTILE_TARGET_AIM_HEIGHT,
    RANGED_INACCURACY,
    RANGED_KEEP_MAX_DIST,
    RANGED_KEEP_MIN_DIST,
)
from ..constants import (
    BLOCK_AIR,
    BLOCK_SPAWN_NODE,
    FALL_OUT_Z,
    MAX_MOBS,
    MOB_AI_ATTACK,
    MOB_AI_CHARGE,
    MOB_AI_DEAD,
    MOB_AI_FLEE,
    MOB_AI_IDLE,
    MOB_AI_RETREAT,
    MOB_AI_TURN,
    MOB_AI_WALK,
    MOB_AI_WINDUP,
    MOB_MAX_TURN_RATE_PER_SECOND,
    MOB_CHARGE_DURATION,
    MOB_CHARGE_SPEED_MULT,
    MOB_RETREAT_DURATION,
    MOB_RETREAT_SPEED_MULT,
    MOB_WINDUP_DURATION,
    PLAYER_HALF_WIDTH,
    PLAYER_HEIGHT,
    SIMULATION_DT,
)
from ..grid_access import get_block_by_window_coords, set_block_by_window_coords
from ..grid_types import GridShape, WindowVoxelView, grid_coord, grid_shape, window_voxel_view
from ..kernel_components import (
    BlockRules,
    EpisodeState,
    MobStorage,
    PlayerState,
    ProjectileStorage,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from ..mob_specs import (
    MOB_LOGIC_AGGRESSIVE,
    MOB_LOGIC_PREDATOR,
    MobSpeciesTable,
)


@wp.struct
class MobConfig:
    max_mobs: int
    walk_speed: float
    gravity: float
    dt: float
    random_seed: int
    mob_half_width: float
    mob_height: float


def make_mob_config(
    *,
    max_mobs: int = MAX_MOBS,
    walk_speed: float = MOB_WALK_SPEED,
    gravity: float = MOB_GRAVITY,
    dt: float = SIMULATION_DT,
    random_seed: int = 42,
) -> MobConfig:
    c = MobConfig()
    c.max_mobs = int(max_mobs)
    c.walk_speed = float(walk_speed)
    c.gravity = float(gravity)
    c.dt = float(dt)
    c.random_seed = int(random_seed)
    c.mob_half_width = float(MOB_HALF_WIDTH)
    c.mob_height = float(MOB_HEIGHT)
    return c


@wp.struct
class MobLifeStepResult:
    energy: float
    age: float
    hp: float
    survives: int
    wants_birth: int


@wp.func
def evaluate_mob_life_step(
    mobs: MobStorage,
    species: MobSpeciesTable,
    config: MobConfig,
    world: int,
    mob: int,
    current_step: int,
) -> MobLifeStepResult:
    result = MobLifeStepResult()
    result.energy = mobs.energy[world, mob]
    result.age = mobs.age[world, mob]
    result.hp = mobs.hp[world, mob]
    result.survives = 1
    result.wants_birth = 0
    species_id = mobs.species_id[world, mob]
    drain = species.energy_drain_per_second[species_id]
    lifespan = species.lifespan_seconds[species_id]
    if drain > 0.0 or lifespan > 0.0:
        effective_drain = drain
        if drain > 0.0:
            if species.hibernates[species_id] != wp.uint8(0):
                if result.energy <= species.hibernate_energy_threshold[species_id]:
                    effective_drain = drain * species.hibernate_drain_factor[species_id]
            result.energy = result.energy - effective_drain * config.dt
        if lifespan > 0.0:
            result.age = result.age + config.dt
        if (drain > 0.0 and result.energy <= 0.0) or (lifespan > 0.0 and result.age >= lifespan):
            result.survives = 0
            return result
        max_hp = species.max_hp[species_id]
        heal_rate = species.heal_rate_per_second[species_id]
        if heal_rate > 0.0 and result.energy > 10.0 and result.hp < max_hp:
            result.hp = wp.min(max_hp, result.hp + heal_rate * config.dt)
        birth_chance = species.birth_chance_per_second[species_id]
        if (
            species.egg_block_id[species_id] > 0
            and birth_chance > 0.0
            and result.hp >= max_hp
            and result.energy >= species.energy_max[species_id] - 100.0
        ):
            rng_birth = spatial_hash_rng(config.random_seed, world, mob, current_step, 80)
            if wp.randf(rng_birth) < birth_chance * config.dt:
                result.wants_birth = 1
    return result


# One thread owns each world's preparation. The compact list has a stable actor
# order; reserving its births here removes contention for the population tail.
# No live actor is advanced until every world's snapshot has been completed.
@wp.kernel
def capture_mob_tick_kernel(
    mobs: MobStorage,
    snapshot: MobTickSnapshot,
    species: MobSpeciesTable,
    config: MobConfig,
    step_count: wp.array(dtype=wp.int32),
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    mob_active_count: wp.array(dtype=wp.int32),
):
    world = wp.tid()
    population_tail = mob_active_count[world]
    for k in range(in_window_count[world]):
        mob = in_window_indices[world, k]
        for axis in range(3):
            snapshot.pos[world, mob, axis] = mobs.pos[world, mob, axis]
        snapshot.alive[world, mob] = mobs.alive[world, mob]
        snapshot.ai_state[world, mob] = mobs.ai_state[world, mob]
        snapshot.species_id[world, mob] = mobs.species_id[world, mob]
        snapshot.birth_slot[world, mob] = -1
        if (mobs.alive[world, mob] != 0
                and mobs.ai_state[world, mob] != MOB_AI_DEAD
                and species.birth_chance_per_second[mobs.species_id[world, mob]] > 0.0):
            life_step = evaluate_mob_life_step(mobs, species, config, world, mob, step_count[world])
            if life_step.wants_birth != 0 and population_tail < mobs.max_mobs:
                # Cap breeding at 30 live same-species mobs within radius 40,
                # counting births reserved by earlier mothers during this tick.
                sp = mobs.species_id[world, mob]
                offspring_sp = species.offspring_species_id[sp]
                mx = mobs.pos[world, mob, 0]
                my = mobs.pos[world, mob, 1]
                mz = mobs.pos[world, mob, 2]
                nearby_same = int(0)
                n_in_win = in_window_count[world]
                for j in range(n_in_win):
                    other = in_window_indices[world, j]
                    if (
                        mobs.alive[world, other] != 0
                        and mobs.ai_state[world, other] != MOB_AI_DEAD
                        and (
                            mobs.species_id[world, other] == sp
                            or mobs.species_id[world, other] == offspring_sp
                        )
                    ):
                        ddx = mobs.pos[world, other, 0] - mx
                        ddy = mobs.pos[world, other, 1] - my
                        ddz = mobs.pos[world, other, 2] - mz
                        if ddx * ddx + ddy * ddy + ddz * ddz <= 1600.0:
                            nearby_same = nearby_same + 1
                            if j < k and snapshot.birth_slot[world, other] >= 0:
                                other_litter = species.birth_litter_size[mobs.species_id[world, other]]
                                if other_litter < 1:
                                    other_litter = 1
                                nearby_same = nearby_same + other_litter
                            if nearby_same >= 30:
                                break
                if nearby_same < 30:
                    litter = species.birth_litter_size[sp]
                    if litter < 1:
                        litter = 1
                    room = mobs.max_mobs - population_tail
                    if litter <= room:
                        snapshot.birth_slot[world, mob] = population_tail
                        population_tail = population_tail + litter
    mob_active_count[world] = population_tail


# Turn at most `max_delta` the short way round, and keep the stored yaw in
# [-pi, pi). The result used to be left unwrapped: after about one and a half
# turns in one direction the single +-2pi correction of the difference no
# longer reached the short way, and the mob spun a full circle instead.
@wp.func
def _step_yaw_toward(current: float, target: float, max_delta: float) -> float:
    two_pi = 6.2831853
    pi = 3.1415927
    diff = target - current
    diff = diff - two_pi * wp.floor((diff + pi) / two_pi)
    if diff > max_delta:
        diff = max_delta
    elif diff < -max_delta:
        diff = -max_delta
    turned = current + diff
    return turned - two_pi * wp.floor((turned + pi) / two_pi)


@wp.func
def _is_solid_at_window(
    window: WindowVoxelView,
    world: int,
    shape: GridShape,
    materials: BlockRules,
    wx: int,
    wy: int,
    wz: int,
) -> int:
    if wx < 0 or wx >= shape.x or wy < 0 or wy >= shape.y or wz < 0 or wz >= shape.z:
        return 1
    block = get_block_by_window_coords(window, world, grid_coord(wx, wy, wz), shape)
    if block == BLOCK_AIR:
        return 0
    if block == BLOCK_SPAWN_NODE:
        return 0
    if int(materials.collision_solid[block]) == 0:
        return 0
    return 1


@wp.func
def _mob_blocked_by_player(
    from_x: float,
    from_y: float,
    cx: float,
    cy: float,
    cz: float,
    collision_radius: float,
    player_x: float,
    player_y: float,
    player_z: float,
    player_half_width: float,
    player_height: float,
) -> int:
    # Only a move that ends inside the player's reach and closer to them than
    # it started: a mob already that close may still walk away or alongside.
    # Blocking every move that ended inside the reach pinned it in place.
    if cz >= player_z + player_height or cz + MOB_HEIGHT <= player_z:
        return 0
    dx = cx - player_x
    dy = cy - player_y
    dist_sq = dx * dx + dy * dy
    min_dist = collision_radius + player_half_width
    if dist_sq >= min_dist * min_dist:
        return 0
    from_dx = from_x - player_x
    from_dy = from_y - player_y
    if dist_sq < from_dx * from_dx + from_dy * from_dy:
        return 1
    return 0


@wp.func
def _mob_aabb_blocked_solid(
    window: WindowVoxelView,
    world: int,
    shape: GridShape,
    materials: BlockRules,
    cx: float,
    cy: float,
    cz: float,
    hw: float,
    mob_height: float,
) -> int:
    body_z = int(wp.floor(cz + 0.5))
    head_z = int(wp.floor(cz + mob_height - 0.1))
    x_lo = int(wp.floor(cx - hw))
    x_hi = int(wp.floor(cx + hw))
    y_lo = int(wp.floor(cy - hw))
    y_hi = int(wp.floor(cy + hw))
    if _is_solid_at_window(window, world, shape, materials, x_lo, y_lo, body_z) != 0:
        return 1
    if _is_solid_at_window(window, world, shape, materials, x_hi, y_lo, body_z) != 0:
        return 1
    if _is_solid_at_window(window, world, shape, materials, x_lo, y_hi, body_z) != 0:
        return 1
    if _is_solid_at_window(window, world, shape, materials, x_hi, y_hi, body_z) != 0:
        return 1
    if _is_solid_at_window(window, world, shape, materials, x_lo, y_lo, head_z) != 0:
        return 1
    if _is_solid_at_window(window, world, shape, materials, x_hi, y_lo, head_z) != 0:
        return 1
    if _is_solid_at_window(window, world, shape, materials, x_lo, y_hi, head_z) != 0:
        return 1
    if _is_solid_at_window(window, world, shape, materials, x_hi, y_hi, head_z) != 0:
        return 1
    return 0


@wp.func
def _mob_dest_blocked_liquid(
    window: WindowVoxelView,
    world: int,
    shape: GridShape,
    materials: BlockRules,
    cx: float,
    cy: float,
    cz: float,
    hw: float,
) -> int:
    x_lo = int(wp.floor(cx - hw))
    x_hi = int(wp.floor(cx + hw))
    y_lo = int(wp.floor(cy - hw))
    y_hi = int(wp.floor(cy + hw))
    dest_foot_z = int(wp.floor(cz)) - 1
    b0 = get_block_by_window_coords(
        window, world, grid_coord(x_lo, y_lo, dest_foot_z), shape,
    )
    if materials.is_drownable[b0] != wp.uint8(0):
        return 1
    b1 = get_block_by_window_coords(
        window, world, grid_coord(x_hi, y_lo, dest_foot_z), shape,
    )
    if materials.is_drownable[b1] != wp.uint8(0):
        return 1
    b2 = get_block_by_window_coords(
        window, world, grid_coord(x_lo, y_hi, dest_foot_z), shape,
    )
    if materials.is_drownable[b2] != wp.uint8(0):
        return 1
    b3 = get_block_by_window_coords(
        window, world, grid_coord(x_hi, y_hi, dest_foot_z), shape,
    )
    if materials.is_drownable[b3] != wp.uint8(0):
        return 1
    feet_level_z = int(wp.floor(cz))
    b_feet = get_block_by_window_coords(
        window, world, grid_coord(int(wp.floor(cx)), int(wp.floor(cy)), feet_level_z), shape,
    )
    if materials.is_drownable[b_feet] != wp.uint8(0):
        return 1
    return 0


@wp.func
def _has_line_of_sight(
    window: WindowVoxelView,
    world: int,
    shape: GridShape,
    materials: BlockRules,
    ox: float,
    oy: float,
    oz: float,
    tx: float,
    ty: float,
    tz: float,
) -> int:
    """Voxel DDA from an origin (mob eye) to a target (player chest).

    Returns 1 if no collision-solid block lies strictly between the two
    endpoints, 0 if the sightline is occluded.  The origin and target
    voxels are intentionally skipped so a mob standing in or right next to
    a block can still see out — matching how MC's entity ray-trace ignores
    the shooter's own cell.  The loop is bounded by the segment length, so
    it stays cheap and warp-divergence-friendly (a handful of aggroed
    hostiles per world ever pay for it).
    """
    dx = tx - ox
    dy = ty - oy
    dz = tz - oz
    dist = wp.sqrt(dx * dx + dy * dy + dz * dz)
    if dist < 1.0e-4:
        return 1
    inv = 1.0 / dist
    dir_x = dx * inv
    dir_y = dy * inv
    dir_z = dz * inv

    vx = int(wp.floor(ox))
    vy = int(wp.floor(oy))
    vz = int(wp.floor(oz))
    target_vx = int(wp.floor(tx))
    target_vy = int(wp.floor(ty))
    target_vz = int(wp.floor(tz))

    step_x = 1
    if dir_x < 0.0:
        step_x = -1
    step_y = 1
    if dir_y < 0.0:
        step_y = -1
    step_z = 1
    if dir_z < 0.0:
        step_z = -1

    big = float(1.0e30)
    eps = float(1.0e-9)

    t_max_x = big
    t_delta_x = big
    if dir_x > eps:
        t_max_x = (wp.float(vx + 1) - ox) / dir_x
        t_delta_x = 1.0 / dir_x
    elif dir_x < -eps:
        t_max_x = (wp.float(vx) - ox) / dir_x
        t_delta_x = -1.0 / dir_x

    t_max_y = big
    t_delta_y = big
    if dir_y > eps:
        t_max_y = (wp.float(vy + 1) - oy) / dir_y
        t_delta_y = 1.0 / dir_y
    elif dir_y < -eps:
        t_max_y = (wp.float(vy) - oy) / dir_y
        t_delta_y = -1.0 / dir_y

    t_max_z = big
    t_delta_z = big
    if dir_z > eps:
        t_max_z = (wp.float(vz + 1) - oz) / dir_z
        t_delta_z = 1.0 / dir_z
    elif dir_z < -eps:
        t_max_z = (wp.float(vz) - oz) / dir_z
        t_delta_z = -1.0 / dir_z

    max_steps = int(dist * 3.0) + 6
    for _ in range(max_steps):
        # Advance into the next voxel along whichever axis boundary is closest.
        t_cur = float(0.0)
        if t_max_x <= t_max_y and t_max_x <= t_max_z:
            vx = vx + step_x
            t_cur = t_max_x
            t_max_x = t_max_x + t_delta_x
        elif t_max_y <= t_max_z:
            vy = vy + step_y
            t_cur = t_max_y
            t_max_y = t_max_y + t_delta_y
        else:
            vz = vz + step_z
            t_cur = t_max_z
            t_max_z = t_max_z + t_delta_z

        if t_cur >= dist:
            return 1  # marched past the target with nothing in the way
        if vx == target_vx and vy == target_vy and vz == target_vz:
            return 1  # entered the target's own cell — clear sightline
        if vx < 0 or vx >= shape.x or vy < 0 or vy >= shape.y or vz < 0 or vz >= shape.z:
            return 0
        block = get_block_by_window_coords(window, world, grid_coord(vx, vy, vz), shape)
        if block != BLOCK_AIR and block != BLOCK_SPAWN_NODE:
            if int(materials.collision_solid[block]) != 0:
                return 0
    return 1


@wp.struct
class PreyScanResult:
    target_dx: float
    target_dy: float
    target_dz: float
    target_dist_sq: float
    nearest_prey_idx: int


@wp.struct
class PredatorScanResult:
    predator_visible: int
    flee_yaw: float
    pred_dx: float
    pred_dy: float
    pred_dist_sq: float


@wp.func
def scan_nearest_prey(
    snapshot: MobTickSnapshot,
    world: int,
    mob: int,
    px: float,
    py: float,
    pz: float,
    dp_x: float,
    dp_y: float,
    dp_z: float,
    dist_sq: float,
    species_view_sq: float,
    species_prey_mask: int,
    species_logic: int,
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
) -> PreyScanResult:
    out = PreyScanResult()
    out.target_dx = dp_x
    out.target_dy = dp_y
    out.target_dz = dp_z
    out.target_dist_sq = dist_sq
    out.nearest_prey_idx = -1

    if species_prey_mask == 0:
        return out

    best_sq = species_view_sq
    n_in_window = in_window_count[world]
    for k_other in range(n_in_window):
        other = in_window_indices[world, k_other]
        if other == mob:
            continue
        if snapshot.alive[world, other] == 0 or snapshot.ai_state[world, other] == MOB_AI_DEAD:
            continue
        other_id = snapshot.species_id[world, other]
        if (species_prey_mask & (wp.int32(1) << other_id)) == 0:
            continue
        ox = snapshot.pos[world, other, 0] - px
        oy = snapshot.pos[world, other, 1] - py
        oz = snapshot.pos[world, other, 2] - pz
        dsq = ox * ox + oy * oy + oz * oz
        if dsq < best_sq:
            best_sq = dsq
            out.target_dx = ox
            out.target_dy = oy
            out.target_dz = oz
            out.target_dist_sq = dsq
            out.nearest_prey_idx = other

    is_aggressor_vs_player = (
        species_logic == MOB_LOGIC_PREDATOR
        or species_logic == MOB_LOGIC_AGGRESSIVE
    )
    if is_aggressor_vs_player != 0 and dist_sq < best_sq:
        out.target_dx = dp_x
        out.target_dy = dp_y
        out.target_dz = dp_z
        out.target_dist_sq = dist_sq
        out.nearest_prey_idx = -1

    return out


@wp.func
def scan_nearest_predator(
    snapshot: MobTickSnapshot,
    world: int,
    mob: int,
    px: float,
    py: float,
    pz: float,
    default_yaw: float,
    species_view_sq: float,
    species_predator_mask: int,
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
) -> PredatorScanResult:
    out = PredatorScanResult()
    out.predator_visible = 0
    out.flee_yaw = default_yaw
    out.pred_dx = 0.0
    out.pred_dy = 0.0
    out.pred_dist_sq = 1.0e9

    if species_predator_mask == 0:
        return out

    best_pred_sq = species_view_sq
    n_in_window_p = in_window_count[world]
    for k_other in range(n_in_window_p):
        other = in_window_indices[world, k_other]
        if other == mob:
            continue
        if snapshot.alive[world, other] == 0 or snapshot.ai_state[world, other] == MOB_AI_DEAD:
            continue
        other_id = snapshot.species_id[world, other]
        if (species_predator_mask & (wp.int32(1) << other_id)) == 0:
            continue
        ox = snapshot.pos[world, other, 0] - px
        oy = snapshot.pos[world, other, 1] - py
        oz = snapshot.pos[world, other, 2] - pz
        dsq = ox * ox + oy * oy + oz * oz
        if dsq < best_pred_sq:
            best_pred_sq = dsq
            out.flee_yaw = wp.atan2(ox, -oy)
            out.pred_dx = ox
            out.pred_dy = oy
            out.pred_dist_sq = dsq
            out.predator_visible = 1

    return out


@wp.kernel
def step_mobs_kernel(
    mobs: MobStorage,
    snapshot: MobTickSnapshot,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    config: MobConfig,
    species: MobSpeciesTable,
    step_count: wp.array(dtype=wp.int32),
    player_pos: wp.array2d(dtype=wp.float32),
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    time_of_day: wp.array(dtype=wp.float32),
    home_species: wp.array2d(dtype=wp.int32),
    home_sx: wp.array2d(dtype=wp.int32),
    home_sy: wp.array2d(dtype=wp.int32),
    home_sz: wp.array2d(dtype=wp.int32),
) -> None:
    world, k = wp.tid()
    if k >= in_window_count[world]:
        return
    mob = in_window_indices[world, k]

    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    current_step = step_count[world]

    pl_x = player_pos[world, 0]
    pl_y = player_pos[world, 1]
    pl_z = player_pos[world, 2]

    px = mobs.pos[world, mob, 0]
    py = mobs.pos[world, mob, 1]
    pz = mobs.pos[world, mob, 2]
    vz = mobs.vel[world, mob, 2]
    yaw = mobs.yaw[world, mob]
    target_yaw = mobs.target_yaw[world, mob]
    state = mobs.ai_state[world, mob]
    timer = mobs.ai_timer[world, mob]
    species_id = mobs.species_id[world, mob]

    if state == MOB_AI_DEAD:
        timer = timer - config.dt
        if timer <= 0.0:
            mobs.alive[world, mob] = 0
        mobs.ai_timer[world, mob] = timer
        return

    species_energy_max = species.energy_max[species_id]
    species_drain = species.energy_drain_per_second[species_id]
    species_lifespan = species.lifespan_seconds[species_id]
    if species_drain > 0.0 or species_lifespan > 0.0:
        life_step = evaluate_mob_life_step(mobs, species, config, world, mob, current_step)
        if life_step.survives == 0:
            # Starving or dying of old age is a death like any other: with
            # health left, window maintenance took the mob for one returning
            # to view and revived it, and its next life step killed it again.
            mobs.hp[world, mob] = 0.0
            mobs.alive[world, mob] = 0
            return
        energy = life_step.energy
        mobs.energy[world, mob] = energy
        mobs.age[world, mob] = life_step.age
        mobs.hp[world, mob] = life_step.hp
        species_max_hp = species.max_hp[species_id]

        baby_slot = snapshot.birth_slot[world, mob]
        if baby_slot >= 0:
            cost = species.egg_energy_cost[species_id]
            new_energy = energy - cost
            if new_energy < 0.0:
                new_energy = 0.0
            mobs.energy[world, mob] = new_energy
            energy = new_energy

            offspring_id = species.offspring_species_id[species_id]
            offspring_max_hp = species.max_hp[offspring_id]
            offspring_energy_max = species.energy_max[offspring_id]
            baby_energy = cost
            if offspring_energy_max > 0.0 and baby_energy > offspring_energy_max:
                baby_energy = offspring_energy_max
            litter = species.birth_litter_size[species_id]
            if litter < 1:
                litter = 1
            for b in range(litter):
                slot = baby_slot + b
                if slot >= mobs.max_mobs:
                    break
                mobs.alive[world, slot] = 1
                mobs.species_id[world, slot] = offspring_id
                mobs.hp[world, slot] = offspring_max_hp
                mobs.energy[world, slot] = baby_energy
                mobs.age[world, slot] = 0.0
                mobs.ai_state[world, slot] = MOB_AI_IDLE
                mobs.ai_timer[world, slot] = 2.0
                mobs.attack_timer[world, slot] = 0.0
                mobs.pos[world, slot, 0] = px
                mobs.pos[world, slot, 1] = py
                mobs.pos[world, slot, 2] = pz
                mobs.vel[world, slot, 0] = 0.0
                mobs.vel[world, slot, 1] = 0.0
                mobs.vel[world, slot, 2] = 0.0
                mobs.yaw[world, slot] = 0.0
                mobs.target_yaw[world, slot] = 0.0
                mobs.on_ground[world, slot] = 1
                mobs.fuse_timer[world, slot] = 0.0

                home_species[world, slot] = offspring_id
                home_sx[world, slot] = (
                    int(wp.floor(px)) + sliding.window_origin_x[world]
                )
                home_sy[world, slot] = (
                    int(wp.floor(py)) + sliding.window_origin_y[world]
                )
                home_sz[world, slot] = (
                    int(wp.floor(pz)) + geometry.source_window_z_start
                )

    species_logic = species.logic[species_id]
    species_view_sq = species.view_range_sq[species_id]
    species_melee_sq = species.attack_range_sq[species_id]
    species_walk = species.max_speed[species_id]
    species_prey_mask = species.prey_mask[species_id]
    species_predator_mask = species.predator_mask[species_id]
    species_attack_chance = species.attack_chance[species_id]

    # Hunger-gated hunting: predators with hunt_energy_fraction > 0 only chase
    # prey when energy < hunt_energy_fraction * energy_max (and wolves also
    # ignore the player unless hungry).
    hunt_frac = species.hunt_energy_fraction[species_id]
    is_hungry_to_hunt = int(1)
    if hunt_frac > 0.0 and species_energy_max > 0.0:
        if mobs.energy[world, mob] >= hunt_frac * species_energy_max:
            is_hungry_to_hunt = 0
    active_prey_mask = species_prey_mask
    if is_hungry_to_hunt == 0:
        active_prey_mask = 0
    player_aggressor = int(0)
    if species_logic == MOB_LOGIC_PREDATOR:
        if species.predator_hunger_gates_player[species_id] == wp.uint8(0) or is_hungry_to_hunt != 0:
            player_aggressor = 1
    elif species_logic == MOB_LOGIC_AGGRESSIVE:
        player_aggressor = 1

    atk_timer = mobs.attack_timer[world, mob]
    atk_timer = wp.max(0.0, atk_timer - config.dt)

    dp_x = pl_x - px
    dp_y = pl_y - py
    dp_z = pl_z - pz
    dist_sq = dp_x * dp_x + dp_y * dp_y + dp_z * dp_z

    effective_logic = species_logic
    if player_aggressor == 0:
        effective_logic = 0

    prey = scan_nearest_prey(
        snapshot, world, mob,
        px, py, pz,
        dp_x, dp_y, dp_z, dist_sq,
        species_view_sq, active_prey_mask, effective_logic,
        in_window_indices, in_window_count,
    )
    target_dx = prey.target_dx
    target_dy = prey.target_dy
    target_dz = prey.target_dz
    target_dist_sq = prey.target_dist_sq
    nearest_prey_idx = prey.nearest_prey_idx

    pred = scan_nearest_predator(
        snapshot, world, mob,
        px, py, pz,
        yaw,
        species_view_sq, species_predator_mask,
        in_window_indices, in_window_count,
    )
    predator_visible = pred.predator_visible
    flee_yaw = pred.flee_yaw

    is_combat_anim = (state == MOB_AI_WINDUP or state == MOB_AI_CHARGE
                      or state == MOB_AI_RETREAT)

    is_aggressor = (
        player_aggressor != 0
        or nearest_prey_idx >= 0
    )

    is_ranged = species.attack_is_ranged[species_id]

    # Line of sight to the player.  MC mobs only acquire (and keep swinging at)
    # the player when they can actually see them — a wall, a closed door, or a
    # dirt pillar breaks aggression.  We resolve it with one short voxel ray
    # from the mob's eye to the player's chest, and only for a player-targeting
    # aggressor already inside view range, so idle/wandering mobs and
    # mob-vs-mob hunts (which keep their original LOS-free chase) pay nothing.
    # `player_los` stays 1 for prey targets, so the gates below read uniformly.
    target_is_player = nearest_prey_idx < 0
    retaliating_player = target_is_player and (state == MOB_AI_ATTACK or state == MOB_AI_FLEE) and timer > 0.0
    player_los = int(1)
    if (
        target_is_player
        and (is_aggressor or species.flees_player[species_id] != 0 or retaliating_player)
        and target_dist_sq < species_view_sq
        and wp.abs(target_dz) <= MOB_VERTICAL_VIEW_LIMIT
    ):
        mob_eye_z = pz + config.mob_height * MOB_EYE_HEIGHT_FRACTION
        target_chest_z = pl_z + PROJECTILE_TARGET_AIM_HEIGHT
        player_los = _has_line_of_sight(
            window, world, shape, materials,
            px, py, mob_eye_z,
            pl_x, pl_y, target_chest_z,
        )

    max_yaw_step = MOB_MAX_TURN_RATE_PER_SECOND * config.dt

    if is_combat_anim:
        if nearest_prey_idx >= 0:
            target_yaw = wp.atan2(-target_dx, target_dy)
        elif predator_visible != 0 and not is_aggressor and not retaliating_player:
            target_yaw = wp.atan2(-pred.pred_dx, pred.pred_dy)
        timer = timer - config.dt
        if state == MOB_AI_WINDUP and timer <= 0.0:
            state = MOB_AI_CHARGE
            timer = MOB_CHARGE_DURATION
        elif state == MOB_AI_CHARGE and timer <= 0.0:
            atk_timer = species.attack_cooldown[species_id]
            if is_aggressor or species.flees_player[species_id] != 0 or predator_visible != 0 or nearest_prey_idx >= 0:
                state = MOB_AI_ATTACK
            else:
                state = MOB_AI_IDLE
            timer = 1.0
        elif state == MOB_AI_RETREAT and timer <= 0.0:
            if is_aggressor or species.flees_player[species_id] != 0 or predator_visible != 0 or nearest_prey_idx >= 0:
                state = MOB_AI_ATTACK
            else:
                state = MOB_AI_IDLE
            timer = 1.0

    elif predator_visible != 0:
        # Fight-or-flight against visible predators at species attack_chance
        # (females ~1%, males ~60% fight back).
        was_fleeing = int(0)
        if state == MOB_AI_FLEE:
            was_fleeing = 1
        if state != MOB_AI_ATTACK and state != MOB_AI_FLEE:
            if species_energy_max > 0.0 and species_attack_chance > 0.0:
                rng_pf = spatial_hash_rng(config.random_seed, world, mob, current_step, 11)
                if wp.randf(rng_pf) < species_attack_chance:
                    state = MOB_AI_ATTACK
                    timer = 1.0
                else:
                    state = MOB_AI_FLEE
                    timer = 0.5
            else:
                state = MOB_AI_FLEE
                timer = 0.5

        if state == MOB_AI_ATTACK:
            target_yaw = wp.atan2(-pred.pred_dx, pred.pred_dy)
            timer = 1.0
            melee_threshold = wp.sqrt(species_melee_sq) + MOB_COLLISION_RADIUS + MOB_COLLISION_RADIUS
            if (
                pred.pred_dist_sq < melee_threshold * melee_threshold
                and atk_timer <= 0.0
                and is_ranged == 0
            ):
                state = MOB_AI_WINDUP
                timer = MOB_WINDUP_DURATION
        else:
            state = MOB_AI_FLEE
            timer = 0.5
            probe_fwd = float(1.0)
            flee_probe_hw = config.mob_half_width

            keep_target = int(0)
            if was_fleeing != 0:
                test_dx = -wp.sin(target_yaw) * probe_fwd
                test_dy = wp.cos(target_yaw) * probe_fwd
                if _mob_aabb_blocked_solid(
                    window, world, shape, materials,
                    px + test_dx, py + test_dy, pz,
                    flee_probe_hw, config.mob_height,
                ) == 0:
                    keep_target = 1

            if keep_target == 0:
                chosen_yaw = flee_yaw
                picked = int(0)

                test_dx = -wp.sin(flee_yaw) * probe_fwd
                test_dy = wp.cos(flee_yaw) * probe_fwd
                if _mob_aabb_blocked_solid(
                    window, world, shape, materials,
                    px + test_dx, py + test_dy, pz,
                    flee_probe_hw, config.mob_height,
                ) == 0:
                    chosen_yaw = flee_yaw
                    picked = 1

                if picked == 0:
                    cand_yaw = flee_yaw + 1.5707963
                    test_dx = -wp.sin(cand_yaw) * probe_fwd
                    test_dy = wp.cos(cand_yaw) * probe_fwd
                    if _mob_aabb_blocked_solid(
                        window, world, shape, materials,
                        px + test_dx, py + test_dy, pz,
                        flee_probe_hw, config.mob_height,
                    ) == 0:
                        chosen_yaw = cand_yaw
                        picked = 1

                if picked == 0:
                    cand_yaw = flee_yaw - 1.5707963
                    test_dx = -wp.sin(cand_yaw) * probe_fwd
                    test_dy = wp.cos(cand_yaw) * probe_fwd
                    if _mob_aabb_blocked_solid(
                        window, world, shape, materials,
                        px + test_dx, py + test_dy, pz,
                        flee_probe_hw, config.mob_height,
                    ) == 0:
                        chosen_yaw = cand_yaw
                        picked = 1

                target_yaw = chosen_yaw

    elif (is_aggressor or species.flees_player[species_id] != 0 or retaliating_player) and target_dist_sq < species_view_sq and wp.abs(target_dz) <= MOB_VERTICAL_VIEW_LIMIT and player_los != 0:
        if state != MOB_AI_ATTACK and state != MOB_AI_FLEE:
            if (species_logic == MOB_LOGIC_PREDATOR and player_aggressor != 0) or nearest_prey_idx >= 0:
                state = MOB_AI_ATTACK
                timer = 0.5
            else:
                rng = spatial_hash_rng(config.random_seed, world, mob, current_step, 10)
                roll = wp.randf(rng)
                if (species_logic != MOB_LOGIC_PREDATOR or player_aggressor != 0) and roll < species_attack_chance:
                    state = MOB_AI_ATTACK
                    timer = 0.5
                elif species.flees_player[species_id] != 0:
                    state = MOB_AI_FLEE
                    timer = 0.5

        if state == MOB_AI_FLEE:
            target_yaw = wp.atan2(target_dx, -target_dy)
            if species.flees_player[species_id] != 0:
                timer = 0.5
            else:
                timer = timer - config.dt

        if state == MOB_AI_ATTACK:
            target_yaw = wp.atan2(-target_dx, target_dy)
            if is_aggressor or species.flees_player[species_id] != 0:
                timer = 1.0
            else:
                timer = timer - config.dt
            target_radius = PLAYER_HALF_WIDTH
            if nearest_prey_idx >= 0:
                target_radius = MOB_COLLISION_RADIUS
            melee_threshold = (
                wp.sqrt(species_melee_sq)
                + MOB_COLLISION_RADIUS
                + target_radius
            )
            if (
                target_dist_sq < melee_threshold * melee_threshold
                and atk_timer <= 0.0
                and is_ranged == 0
            ):
                state = MOB_AI_WINDUP
                timer = MOB_WINDUP_DURATION
    else:
        if state == MOB_AI_ATTACK or state == MOB_AI_FLEE or is_combat_anim:
            state = MOB_AI_IDLE
            timer = 1.0

        species_flock_min_dist_sq = species.flock_min_dist_sq[species_id]
        if species_flock_min_dist_sq > 0.0:
            flock_chance = species.flock_chance_per_second[species_id] * config.dt
            rng_flock = spatial_hash_rng(config.random_seed, world, mob, current_step, 30)
            if wp.randf(rng_flock) < flock_chance:
                friend_mask = species.friend_mask[species_id]
                if friend_mask != 0:
                    best_friend_sq = species_view_sq
                    best_friend_dx = float(0.0)
                    best_friend_dy = float(0.0)
                    best_friend_idx = int(-1)
                    n_fr = in_window_count[world]
                    for k_other in range(n_fr):
                        other = in_window_indices[world, k_other]
                        if other == mob:
                            continue
                        if snapshot.alive[world, other] == 0:
                            continue
                        if snapshot.ai_state[world, other] == MOB_AI_DEAD:
                            continue
                        other_id = snapshot.species_id[world, other]
                        if (friend_mask & (wp.int32(1) << other_id)) == 0:
                            continue
                        fdx = snapshot.pos[world, other, 0] - px
                        fdy = snapshot.pos[world, other, 1] - py
                        fdz = snapshot.pos[world, other, 2] - pz
                        fsq = fdx * fdx + fdy * fdy + fdz * fdz
                        if fsq < best_friend_sq:
                            best_friend_sq = fsq
                            best_friend_dx = fdx
                            best_friend_dy = fdy
                            best_friend_idx = other
                    if best_friend_idx >= 0:
                        if best_friend_sq <= species_flock_min_dist_sq:
                            state = MOB_AI_IDLE
                            timer = 1.0 + wp.randf(rng_flock) * 2.0
                        else:
                            state = MOB_AI_WALK
                            target_yaw = wp.atan2(-best_friend_dx, best_friend_dy)
                            timer = 1.0 + wp.randf(rng_flock) * 2.0

        timer = timer - config.dt
        if timer <= 0.0:
            rng = spatial_hash_rng(config.random_seed, world, mob, current_step, 0)
            roll = wp.randf(rng)
            idle_threshold = float(0.5)
            walk_prob = float(0.4)
            species_night_bias = species.night_walk_to_idle_bias[species_id]
            if species_night_bias != 0.0:
                tod = time_of_day[world]
                if tod < 0.2 or tod > 0.8:
                    idle_threshold = idle_threshold + species_night_bias
                    walk_prob = walk_prob - species_night_bias
                    if idle_threshold < 0.0:
                        idle_threshold = 0.0
                    if walk_prob < 0.0:
                        walk_prob = 0.0
                    if idle_threshold > 0.9:
                        idle_threshold = 0.9
                    if walk_prob > 0.9:
                        walk_prob = 0.9
            if roll < idle_threshold:
                state = MOB_AI_IDLE
                timer = 2.0 + wp.randf(rng) * 3.0
            elif roll < idle_threshold + walk_prob:
                state = MOB_AI_WALK
                timer = 1.0 + wp.randf(rng) * 2.0
                rng2 = spatial_hash_rng(config.random_seed, world, mob, current_step, 1)
                target_yaw = wp.randf(rng2) * 2.0 * 3.14159265
            else:
                state = MOB_AI_TURN
                timer = 0.5 + wp.randf(rng) * 1.0
                rng2 = spatial_hash_rng(config.random_seed, world, mob, current_step, 2)
                target_yaw = wp.randf(rng2) * 2.0 * 3.14159265

    mobs.attack_timer[world, mob] = atk_timer

    yaw = _step_yaw_toward(yaw, target_yaw, max_yaw_step)

    speed = float(0.0)
    if is_ranged != 0 and state == MOB_AI_ATTACK:
        # Ranged kiting: hold a comfortable shooting band.  Close in when the
        # player is beyond it, back off when they crowd us, otherwise stand
        # still and let `fire_mob_projectiles_kernel` loose arrows.
        if target_dist_sq > RANGED_KEEP_MAX_DIST * RANGED_KEEP_MAX_DIST:
            speed = 1.0
        elif target_dist_sq < RANGED_KEEP_MIN_DIST * RANGED_KEEP_MIN_DIST:
            speed = -1.0
    elif state == MOB_AI_WALK or state == MOB_AI_FLEE or (state == MOB_AI_ATTACK and atk_timer <= 0.0):
        speed = 1.0
    elif state == MOB_AI_CHARGE:
        speed = MOB_CHARGE_SPEED_MULT
    elif state == MOB_AI_WINDUP:
        speed = -0.8
    elif state == MOB_AI_RETREAT:
        speed = -MOB_RETREAT_SPEED_MULT

    dx = float(0.0)
    dy = float(0.0)
    if speed != 0.0:
        fwd = speed * species_walk * config.dt
        dx = -wp.sin(yaw) * fwd
        dy = wp.cos(yaw) * fwd

    species_orbit = species.idle_orbit_speed[species_id]
    if species_orbit > 0.0:
        orbit_t = wp.float(current_step) * config.dt
        dx = wp.sin(orbit_t) * species_orbit * config.dt
        dy = wp.cos(orbit_t) * species_orbit * config.dt

    species_hover = species.hover_height[species_id]
    if species_hover > 0.0:
        foot_x = int(wp.floor(px))
        foot_y = int(wp.floor(py))
        scan_start_z = int(wp.floor(pz))
        ground_z = float(-1.0e6)
        for dz_search in range(HOVER_GROUND_SEARCH_DEPTH):
            test_z = scan_start_z - dz_search
            if _is_solid_at_window(window, world, shape, materials, foot_x, foot_y, test_z) != 0:
                ground_z = wp.float(test_z + 1)  # mob foot sits on top face of the solid
                break
        target_z = ground_z + species_hover
        if pz > target_z + HOVER_DEADBAND:
            vz = -HOVER_DRIFT_SPEED
        elif pz < target_z - HOVER_DEADBAND:
            vz = HOVER_DRIFT_SPEED
        else:
            vz = 0.0
        dz = vz * config.dt
    else:
        vz = vz + config.gravity * config.dt
        dz = vz * config.dt

    new_px = px + dx
    new_py = py + dy
    new_pz = pz + dz
    hw = config.mob_half_width   # 0.45

    species_non_physical = species.non_physical[species_id]
    if species_non_physical != wp.uint8(0):
        blocked_by_solid = int(0)
        blocked_by_liquid = int(0)
    else:
        blocked_by_solid = _mob_aabb_blocked_solid(
            window, world, shape, materials, new_px, new_py, pz, hw, config.mob_height,
        )
        blocked_by_liquid = int(0)
        if blocked_by_solid == 0:
            blocked_by_liquid = _mob_dest_blocked_liquid(
                window, world, shape, materials, new_px, new_py, pz, hw,
            )

    # A walking mob may not step into the player; a charging one may. The
    # player is not a ledge, so being blocked by them never starts a hop, and
    # the slide below checks them too. Counting the player as a solid block
    # used to hop or slide mobs straight into them.
    combat_lunge = int(0)
    if state == MOB_AI_CHARGE:
        combat_lunge = 1
    wants_xy_motion = (wp.abs(dx) > 1.0e-4) or (wp.abs(dy) > 1.0e-4)
    player_blocks = combat_lunge == 0 and wants_xy_motion
    blocked_by_player = int(0)
    if blocked_by_solid == 0 and blocked_by_liquid == 0 and player_blocks:
        blocked_by_player = _mob_blocked_by_player(
            px, py, new_px, new_py, pz, MOB_COLLISION_RADIUS,
            pl_x, pl_y, pl_z,
            PLAYER_HALF_WIDTH, PLAYER_HEIGHT,
        )

    hoppable = int(0)
    if blocked_by_solid != 0:
        if _mob_aabb_blocked_solid(
            window, world, shape, materials,
            new_px, new_py, pz + 1.0, hw, config.mob_height,
        ) == 0:
            hoppable = 1

    blocked = blocked_by_solid + blocked_by_liquid + blocked_by_player
    did_jump = int(0)
    slid = int(0)
    if blocked != 0:
        if (
            blocked_by_solid != 0
            and hoppable != 0
            and species.jump_height[species_id] > 0.0
            and mobs.on_ground[world, mob] != 0
        ):
            # Rise in place: the forward step waits until the body clears the
            # ledge. Stepping into the ledge's column at foot height made the
            # ground check below take the ledge for floor and lift the mob a
            # whole block in one tick.
            vz = wp.sqrt(
                2.0 * (-config.gravity) * species.jump_height[species_id]
            )
            dz = vz * config.dt
            new_pz = pz + dz
            new_px = px
            new_py = py
            did_jump = 1
        else:
            x_only_solid = int(0)
            x_only_liquid = int(0)
            if dx != 0.0:
                x_only_solid = _mob_aabb_blocked_solid(
                    window, world, shape, materials, new_px, py, pz, hw, config.mob_height,
                )
                if x_only_solid == 0:
                    x_only_liquid = _mob_dest_blocked_liquid(
                        window, world, shape, materials, new_px, py, pz, hw,
                    )
            y_only_solid = int(0)
            y_only_liquid = int(0)
            if dy != 0.0:
                y_only_solid = _mob_aabb_blocked_solid(
                    window, world, shape, materials, px, new_py, pz, hw, config.mob_height,
                )
                if y_only_solid == 0:
                    y_only_liquid = _mob_dest_blocked_liquid(
                        window, world, shape, materials, px, new_py, pz, hw,
                    )
            x_free = int(0)
            if dx != 0.0 and x_only_solid == 0 and x_only_liquid == 0:
                x_free = 1
                if player_blocks and _mob_blocked_by_player(
                    px, py, new_px, py, pz, MOB_COLLISION_RADIUS, pl_x, pl_y, pl_z, PLAYER_HALF_WIDTH, PLAYER_HEIGHT,
                ) != 0:
                    x_free = 0
            y_free = int(0)
            if dy != 0.0 and y_only_solid == 0 and y_only_liquid == 0:
                y_free = 1
                if player_blocks and _mob_blocked_by_player(
                    px, py, px, new_py, pz, MOB_COLLISION_RADIUS, pl_x, pl_y, pl_z, PLAYER_HALF_WIDTH, PLAYER_HEIGHT,
                ) != 0:
                    y_free = 0
            if x_free != 0:
                new_py = py
                slid = 1
            elif y_free != 0:
                new_px = px
                slid = 1
            else:
                new_px = px
                new_py = py
        if (
            did_jump == 0
            and slid == 0
            and state == MOB_AI_WALK
            and mobs.on_ground[world, mob] != 0
        ):
            state = MOB_AI_IDLE
            timer = 1.0

    on_ground = int(0)
    if species_hover <= 0.0:
        foot_z = int(wp.floor(new_pz))
        ground_hit = int(0)
        if _is_solid_at_window(window, world, shape, materials, int(wp.floor(new_px - hw)), int(wp.floor(new_py - hw)), foot_z) != 0:
            ground_hit = 1
        if _is_solid_at_window(window, world, shape, materials, int(wp.floor(new_px + hw)), int(wp.floor(new_py - hw)), foot_z) != 0:
            ground_hit = 1
        if _is_solid_at_window(window, world, shape, materials, int(wp.floor(new_px - hw)), int(wp.floor(new_py + hw)), foot_z) != 0:
            ground_hit = 1
        if _is_solid_at_window(window, world, shape, materials, int(wp.floor(new_px + hw)), int(wp.floor(new_py + hw)), foot_z) != 0:
            ground_hit = 1
        if ground_hit != 0:
            new_pz = wp.float(foot_z + 1)
            vz = 0.0
            on_ground = 1
        elif new_pz < float(FALL_OUT_Z):
            mobs.alive[world, mob] = 0
            return

    mobs.pos[world, mob, 0] = new_px
    mobs.pos[world, mob, 1] = new_py
    mobs.pos[world, mob, 2] = new_pz
    mobs.vel[world, mob, 2] = vz
    mobs.yaw[world, mob] = yaw
    mobs.target_yaw[world, mob] = target_yaw
    mobs.on_ground[world, mob] = on_ground
    mobs.ai_state[world, mob] = state
    mobs.ai_timer[world, mob] = timer



@wp.kernel
def shift_mobs_for_window_slide_kernel(
    mobs: MobStorage,
    sliding: SlidingWindowState,
    prev_origin_x: wp.array(dtype=wp.int32),
    prev_origin_y: wp.array(dtype=wp.int32),
    mob_active_count: wp.array(dtype=wp.int32),
    max_mobs: int,
) -> None:
    world = wp.tid()
    dx = sliding.window_origin_x[world] - prev_origin_x[world]
    dy = sliding.window_origin_y[world] - prev_origin_y[world]
    prev_origin_x[world] = sliding.window_origin_x[world]
    prev_origin_y[world] = sliding.window_origin_y[world]
    if dx == 0 and dy == 0:
        return
    fdx = wp.float(dx)
    fdy = wp.float(dy)
    limit = wp.min(mob_active_count[world], max_mobs)
    for mob in range(limit):
        if mobs.alive[world, mob] != 0:
            mobs.pos[world, mob, 0] = mobs.pos[world, mob, 0] - fdx
            mobs.pos[world, mob, 1] = mobs.pos[world, mob, 1] - fdy


@wp.kernel
def shift_projectiles_for_window_slide_kernel(
    projectiles: ProjectileStorage,
    sliding: SlidingWindowState,
    prev_origin_x: wp.array(dtype=wp.int32),
    prev_origin_y: wp.array(dtype=wp.int32),
    max_projectiles: int,
) -> None:
    """Keep in-flight arrows world-stable when the sliding window pages.

    Arrows live in window-local coordinates just like mobs, so a window
    slide would otherwise teleport them.  This reads the same prev-origin
    delta as the mob shift but does NOT write it back — launch this BEFORE
    `shift_mobs_for_window_slide_kernel`, which owns the prev-origin update.
    """
    world = wp.tid()
    dx = sliding.window_origin_x[world] - prev_origin_x[world]
    dy = sliding.window_origin_y[world] - prev_origin_y[world]
    if dx == 0 and dy == 0:
        return
    fdx = wp.float(dx)
    fdy = wp.float(dy)
    for p in range(max_projectiles):
        if projectiles.alive[world, p] != 0:
            projectiles.pos[world, p, 0] = projectiles.pos[world, p, 0] - fdx
            projectiles.pos[world, p, 1] = projectiles.pos[world, p, 1] - fdy


# Melee and projectile kernels run one thread per mob or projectile, so several
# threads of one world can hit the player in the same launch. The subtraction
# is atomic, so no hit is lost; the thread whose hit takes health to zero ends
# the episode, and every hitter clamps the result at zero. Mobs step after the
# environment's own step, so a world whose episode already ended there (a win
# or a timeout) or whose reset is pending takes no hit: it used to lose health
# and reward on its last step.
@wp.func
def hit_player(player: PlayerState, episode: EpisodeState, world: int, damage: float) -> None:
    if episode.done[world] != 0 or episode.reset[world] != 0:
        return
    previous = wp.atomic_sub(player.health, world, damage)
    if previous - damage <= 0.0:
        wp.atomic_max(player.health, world, 0.0)
        if episode.done[world] == 0:
            episode.done[world] = 1


@wp.kernel
def apply_mob_melee_attacks_kernel(
    mobs: MobStorage,
    species: MobSpeciesTable,
    player: PlayerState,
    episode: EpisodeState,
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    player_half_width: float,
    damage_scale: float,
) -> None:
    world, k = wp.tid()
    if k >= in_window_count[world]:
        return
    mob = in_window_indices[world, k]
    if mobs.alive[world, mob] == 0:
        return
    if mobs.ai_state[world, mob] != MOB_AI_CHARGE:
        return
    sp_id = mobs.species_id[world, mob]
    hit_damage = species.attack_damage_fleshy[sp_id]
    if hit_damage <= 0.0:
        return

    melee_sq = species.attack_range_sq[sp_id]
    hit_threshold = wp.sqrt(melee_sq) + MOB_COLLISION_RADIUS + player_half_width
    hit_threshold_sq = hit_threshold * hit_threshold

    mx = mobs.pos[world, mob, 0]
    my = mobs.pos[world, mob, 1]
    mz = mobs.pos[world, mob, 2]
    px = player.pos[world, 0]
    py = player.pos[world, 1]
    pz = player.pos[world, 2]
    dx = px - mx
    dy = py - my
    dz_m = pz - mz
    dist_sq = dx * dx + dy * dy

    if dist_sq >= hit_threshold_sq:
        return
    if dz_m >= MOB_HEIGHT or dz_m <= -PLAYER_HEIGHT:
        return

    hit_player(player, episode, world, hit_damage * damage_scale)

    mobs.ai_state[world, mob] = MOB_AI_RETREAT
    mobs.ai_timer[world, mob] = MOB_RETREAT_DURATION
    mobs.attack_timer[world, mob] = species.attack_cooldown[sp_id]


# Let an aggroed ranged mob (a skeleton) loose an arrow. Every gate fails
# fast for the common case (not ranged, not aggroed, reloading), so only a
# few mobs per world reach the line-of-sight raycast. A fired arrow takes the
# next slot in the world's ring (`spawn_head`), wrapping round to overwrite
# the oldest arrow once the pool fills.
@wp.func
def _fire_mob_projectile(
    mobs: MobStorage,
    species: MobSpeciesTable,
    projectiles: ProjectileStorage,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    config: MobConfig,
    player_pos: wp.array2d(dtype=wp.float32),
    step_count: wp.array(dtype=wp.int32),
    world: int,
    mob: int,
) -> None:
    if mobs.alive[world, mob] == 0:
        return
    if mobs.ai_state[world, mob] != MOB_AI_ATTACK:
        return
    sp_id = mobs.species_id[world, mob]
    if species.attack_is_ranged[sp_id] == 0:
        return
    if mobs.attack_timer[world, mob] > 0.0:
        return

    mx = mobs.pos[world, mob, 0]
    my = mobs.pos[world, mob, 1]
    mz = mobs.pos[world, mob, 2]
    plx = player_pos[world, 0]
    ply = player_pos[world, 1]
    plz = player_pos[world, 2]

    to_x = plx - mx
    to_y = ply - my
    to_z = plz - mz
    dist_sq = to_x * to_x + to_y * to_y + to_z * to_z
    if dist_sq > species.view_range_sq[sp_id]:
        return
    if wp.abs(to_z) > MOB_VERTICAL_VIEW_LIMIT:
        return

    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)

    eye_z = mz + config.mob_height * MOB_EYE_HEIGHT_FRACTION
    target_chest_z = plz + PROJECTILE_TARGET_AIM_HEIGHT
    if _has_line_of_sight(
        window, world, shape, materials,
        mx, my, eye_z, plx, ply, target_chest_z,
    ) == 0:
        return

    speed = species.projectile_speed[sp_id]
    if speed <= 0.0:
        return

    # Ballistic aim: lead the vertical by the gravity drop over the flight
    # time so a level shot still lands on target (MC adds a similar arc).
    aim_dx = plx - mx
    aim_dy = ply - my
    aim_dz = target_chest_z - eye_z
    horiz = wp.sqrt(aim_dx * aim_dx + aim_dy * aim_dy)
    flight_t = horiz / speed
    drop = 0.5 * (-config.gravity) * flight_t * flight_t
    aim_dz = aim_dz + drop

    aim_len = wp.sqrt(aim_dx * aim_dx + aim_dy * aim_dy + aim_dz * aim_dz)
    if aim_len < 1.0e-4:
        return
    inv = 1.0 / aim_len

    # Per-shot jitter uses the world, mob and tick to keep shots reproducible.
    rng_x = spatial_hash_rng(config.random_seed, world, mob, step_count[world], 90)
    rng_y = spatial_hash_rng(config.random_seed, world, mob, step_count[world], 91)
    rng_z = spatial_hash_rng(config.random_seed, world, mob, step_count[world], 92)
    jx = (wp.randf(rng_x) - 0.5) * RANGED_INACCURACY
    jy = (wp.randf(rng_y) - 0.5) * RANGED_INACCURACY
    jz = (wp.randf(rng_z) - 0.5) * RANGED_INACCURACY

    vx = (aim_dx * inv + jx) * speed
    vy = (aim_dy * inv + jy) * speed
    vz = (aim_dz * inv + jz) * speed

    head = projectiles.spawn_head[world]
    projectiles.spawn_head[world] = head + 1
    slot = head % projectiles.max_projectiles
    projectiles.pos[world, slot, 0] = mx
    projectiles.pos[world, slot, 1] = my
    projectiles.pos[world, slot, 2] = eye_z
    projectiles.vel[world, slot, 0] = vx
    projectiles.vel[world, slot, 1] = vy
    projectiles.vel[world, slot, 2] = vz
    projectiles.alive[world, slot] = 1
    projectiles.life[world, slot] = ARROW_LIFETIME
    projectiles.damage[world, slot] = species.attack_damage_fleshy[sp_id]

    mobs.attack_timer[world, mob] = species.attack_cooldown[sp_id]


# One thread per world fires its mobs' arrows in in-window order, so arrows
# take ring slots in the same order on every run; a thread per mob claimed
# them with an atomic, in thread order.
@wp.kernel
def fire_mob_projectiles_kernel(
    mobs: MobStorage,
    species: MobSpeciesTable,
    projectiles: ProjectileStorage,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    config: MobConfig,
    player_pos: wp.array2d(dtype=wp.float32),
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    step_count: wp.array(dtype=wp.int32),
) -> None:
    world = wp.tid()
    for k in range(in_window_count[world]):
        _fire_mob_projectile(mobs, species, projectiles, storage, materials, sliding, geometry, config,
                             player_pos, step_count, world, in_window_indices[world, k])


@wp.kernel
def step_projectiles_kernel(
    projectiles: ProjectileStorage,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    player: PlayerState,
    episode: EpisodeState,
    config: MobConfig,
    player_half_width: float,
    player_height: float,
    damage_scale: float,
) -> None:
    """Advance one arrow: gravity integrate, hit the player, or hit terrain.

    One thread per (world, slot).  Dead slots return immediately, so a pool
    that is mostly empty is nearly free.  The player-hit test is a fat
    cylinder (player AABB radius + arrow radius) and runs before the terrain
    test so an arrow reaching the player is never swallowed by its own cell.
    """
    world, p = wp.tid()
    if p >= projectiles.max_projectiles:
        return
    if projectiles.alive[world, p] == 0:
        return

    life = projectiles.life[world, p] - config.dt
    if life <= 0.0:
        projectiles.alive[world, p] = 0
        return

    vx = projectiles.vel[world, p, 0]
    vy = projectiles.vel[world, p, 1]
    vz = projectiles.vel[world, p, 2] + config.gravity * config.dt

    nx = projectiles.pos[world, p, 0] + vx * config.dt
    ny = projectiles.pos[world, p, 1] + vy * config.dt
    nz = projectiles.pos[world, p, 2] + vz * config.dt

    # --- Player hit test (fat cylinder around the player AABB). ----------
    plx = player.pos[world, 0]
    ply = player.pos[world, 1]
    plz = player.pos[world, 2]
    ddx = nx - plx
    ddy = ny - ply
    horiz_sq = ddx * ddx + ddy * ddy
    hit_r = player_half_width + ARROW_VISUAL_RADIUS
    if (
        horiz_sq <= hit_r * hit_r
        and nz >= plz - ARROW_VISUAL_RADIUS
        and nz <= plz + player_height + ARROW_VISUAL_RADIUS
    ):
        hit_player(player, episode, world, projectiles.damage[world, p] * damage_scale)
        projectiles.alive[world, p] = 0
        return

    # --- Terrain collision at the destination cell. ----------------------
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    cx = int(wp.floor(nx))
    cy = int(wp.floor(ny))
    cz = int(wp.floor(nz))
    if cx < 0 or cx >= shape.x or cy < 0 or cy >= shape.y or cz < 0 or cz >= shape.z:
        projectiles.alive[world, p] = 0
        return
    block = get_block_by_window_coords(window, world, grid_coord(cx, cy, cz), shape)
    if block != BLOCK_AIR and block != BLOCK_SPAWN_NODE:
        if int(materials.collision_solid[block]) != 0:
            projectiles.alive[world, p] = 0
            return

    projectiles.pos[world, p, 0] = nx
    projectiles.pos[world, p, 1] = ny
    projectiles.pos[world, p, 2] = nz
    projectiles.vel[world, p, 2] = vz
    projectiles.life[world, p] = life


__all__ = [
    "MobConfig",
    "MOB_COLLISION_RADIUS",
    "MOB_HEIGHT",
    "apply_mob_melee_attacks_kernel",
    "fire_mob_projectiles_kernel",
    "make_mob_config",
    "shift_mobs_for_window_slide_kernel",
    "shift_projectiles_for_window_slide_kernel",
    "step_mobs_kernel",
    "step_projectiles_kernel",
]
