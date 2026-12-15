from __future__ import annotations

import warp as wp

from .collision_geometry import (
    feet_sunk_into_footprint,
    is_aabb_overlapping_solid_nodebox_voxels,
    find_landing_surface_z,
    nodebox_overlaps_footprint,
    pack_player_bounds,
    sweep_aabb_free_distance,
)
from .constants import FALL_OUT_Z, REWARD_FALL_OUT, REWARD_SURVIVAL, SIMULATION_DT
from .contracts import ActionChannel, ContactFlag, LocomotionAction, LookAction
from .kernel_components import (
    BlockRules,
    EpisodeState,
    MovementParams,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from .constants import BLOCK_LAVA, BLOCK_WATER
from .grid_access import get_block_by_window_coords
from .grid_types import GridShape, WindowVoxelView, grid_coord, grid_shape, window_voxel_view
from .refill_kernels import maybe_shift_window_and_plan_refill
from .runtime_packets import StepState
from .topology_geometry import move_may_reach_portal, rotate_portal_vector, sweep_topology, TopologyTravel
from .topology_state import TopologyPacket
from .window_page_ring import WINDOW_PAGE_SIZE_XY

DEG_TO_RAD = 0.017453292519943295

NOISE_CHANNEL_MOVE = wp.constant(1)
NOISE_CHANNEL_CAMERA = wp.constant(2)

CONTACT_X_BLOCKED = wp.constant(int(ContactFlag.X_BLOCKED))
CONTACT_Y_BLOCKED = wp.constant(int(ContactFlag.Y_BLOCKED))
CONTACT_STEPPED = wp.constant(int(ContactFlag.STEPPED))
CONTACT_BELOW = wp.constant(int(ContactFlag.BELOW))
CONTACT_ABOVE = wp.constant(int(ContactFlag.ABOVE))


@wp.func
def control_noise_factor(
    noise_identity: int,
    step: int,
    channel: int,
    seed: int,
    lo: float,
    hi: float,
) -> float:
    mixed = (
        wp.uint32(noise_identity) * wp.uint32(73856093)
        + wp.uint32(step) * wp.uint32(83492791)
        + wp.uint32(channel) * wp.uint32(19349663)
        + wp.uint32(seed) * wp.uint32(50331653)
    )
    rng = wp.rand_init(int(mixed))
    return lo + (hi - lo) * wp.randf(rng)


@wp.func
def initialize_step_state(
    player: PlayerState,
    movement: MovementParams,
    world: int,
) -> StepState:
    state = StepState()
    state.planar_clipped = 0
    state.pos_x = player.pos[world, 0]
    state.pos_y = player.pos[world, 1]
    state.pos_z = player.pos[world, 2]
    state.vel_x = 0.0
    state.vel_y = 0.0
    raw_vel_z = player.vel[world, 2] + movement.gravity * SIMULATION_DT
    state.vel_z = wp.max(raw_vel_z, -50.0)
    state.jump_buffer = player.jump_buffer_timer[world]
    state.coyote = player.coyote_timer[world]
    state.on_ground = player.on_ground[world]
    state.step_count = player.step_count[world] + 1
    if player.command.active[world] != 0 and player.command.remaining[world] > 1:
        state.step_count = player.step_count[world]
    state.move_step_x = 0
    state.move_step_y = 0
    state.contact = 0
    state.yaw = player.yaw[world]
    state.pitch = player.pitch[world]
    state.yaw_vel = player.yaw_vel[world]
    state.pitch_vel = player.pitch_vel[world]
    return state


@wp.func
def apply_look_action(
    movement: MovementParams,
    look: int,
    noise_identity: int,
    state: StepState,
) -> StepState:
    yaw_rad = movement.look_delta_deg * DEG_TO_RAD
    pitch_rad = movement.pitch_look_delta_deg * DEG_TO_RAD
    look_yaw_delta = float(0.0)
    look_pitch_delta = float(0.0)
    if look == int(LookAction.LOOK_LEFT):
        look_yaw_delta = -yaw_rad
    elif look == int(LookAction.LOOK_RIGHT):
        look_yaw_delta = yaw_rad
    elif movement.allow_pitch != 0 and look == int(LookAction.LOOK_UP):
        look_pitch_delta = pitch_rad
    elif movement.allow_pitch != 0 and look == int(LookAction.LOOK_DOWN):
        look_pitch_delta = -pitch_rad

    if movement.camera_noise_enabled != 0:
        factor = control_noise_factor(
            noise_identity, state.step_count, NOISE_CHANNEL_CAMERA, movement.noise_seed,
            movement.camera_noise_min, movement.camera_noise_max,
        )
        look_yaw_delta = look_yaw_delta * factor
        look_pitch_delta = look_pitch_delta * factor

    if movement.camera_inertia_enabled == 0:
        state.yaw += look_yaw_delta
        state.pitch += look_pitch_delta
    else:
        retain = movement.camera_inertia_retain
        state.yaw_vel = state.yaw_vel * retain + look_yaw_delta * (1.0 - retain)
        state.pitch_vel = state.pitch_vel * retain + look_pitch_delta * (1.0 - retain)
        state.yaw += state.yaw_vel
        state.pitch += state.pitch_vel

    if movement.allow_pitch != 0:
        pitch_max = movement.pitch_max_deg * DEG_TO_RAD
        if state.pitch < -pitch_max:
            state.pitch = -pitch_max
            state.pitch_vel = 0.0
        if state.pitch > pitch_max:
            state.pitch = pitch_max
            state.pitch_vel = 0.0
    else:
        state.pitch = movement.fixed_pitch_deg * DEG_TO_RAD
    return state


@wp.func
def apply_planar_velocity(
    player: PlayerState,
    movement: MovementParams,
    world: int,
    move_intent: wp.vec2,
    speed: float,
    state: StepState,
) -> StepState:
    target_x = move_intent[0] * speed
    target_y = move_intent[1] * speed
    if movement.move_inertia_enabled == 0:
        state.vel_x = target_x
        state.vel_y = target_y
        return state
    retain = movement.move_inertia_retain
    prev_x = player.vel[world, 0]
    prev_y = player.vel[world, 1]
    state.vel_x = prev_x * retain + target_x * (1.0 - retain)
    state.vel_y = prev_y * retain + target_y * (1.0 - retain)
    return state


@wp.func
def convert_locomotion_to_planar_intent(
    movement: MovementParams,
    locomotion: int,
    yaw: float,
) -> wp.vec2:
    forward_x = wp.sin(yaw)
    forward_y = wp.cos(yaw)
    right_x = wp.cos(yaw)
    right_y = -wp.sin(yaw)

    move_x = 0.0
    move_y = 0.0
    if locomotion == int(LocomotionAction.FORWARD):
        move_x = forward_x
        move_y = forward_y
    elif movement.allow_backward != 0 and locomotion == int(LocomotionAction.BACKWARD):
        move_x = -forward_x
        move_y = -forward_y
    elif movement.allow_strafe != 0 and locomotion == int(LocomotionAction.STRAFE_LEFT):
        move_x = -right_x
        move_y = -right_y
    elif movement.allow_strafe != 0 and locomotion == int(LocomotionAction.STRAFE_RIGHT):
        move_x = right_x
        move_y = right_y
    elif (
        movement.allow_jump != 0
        and locomotion == int(LocomotionAction.JUMP_FORWARD)
    ):
        move_x = forward_x
        move_y = forward_y
    elif (
        movement.allow_jump != 0
        and movement.allow_backward != 0
        and locomotion == int(LocomotionAction.JUMP_BACKWARD)
    ):
        move_x = -forward_x
        move_y = -forward_y
    elif locomotion == int(LocomotionAction.SPRINT_FORWARD):
        move_x = forward_x
        move_y = forward_y
    elif (
        movement.allow_jump != 0
        and locomotion == int(LocomotionAction.SPRINT_JUMP_FORWARD)
    ):
        move_x = forward_x
        move_y = forward_y
    return wp.vec2(move_x, move_y)


@wp.func
def is_jump_locomotion(locomotion: int) -> int:
    if locomotion == int(LocomotionAction.JUMP):
        return 1
    if locomotion == int(LocomotionAction.JUMP_FORWARD):
        return 1
    if locomotion == int(LocomotionAction.JUMP_BACKWARD):
        return 1
    if locomotion == int(LocomotionAction.SPRINT_JUMP_FORWARD):
        return 1
    return 0


@wp.func
def is_sprint_locomotion(locomotion: int) -> int:
    if locomotion == int(LocomotionAction.SPRINT_FORWARD):
        return 1
    if locomotion == int(LocomotionAction.SPRINT_JUMP_FORWARD):
        return 1
    return 0


@wp.func
def apply_jump_window(
    player: PlayerState,
    movement: MovementParams,
    locomotion: int,
    world: int,
    state: StepState,
) -> StepState:
    if movement.allow_jump != 0 and is_jump_locomotion(locomotion) != 0:
        state.jump_buffer = movement.jump_buffer_time_limit
    else:
        state.jump_buffer = wp.max(0.0, state.jump_buffer - SIMULATION_DT)

    if player.on_ground[world] != 0:
        state.coyote = movement.coyote_time_limit
    else:
        state.coyote = wp.max(0.0, state.coyote - SIMULATION_DT)

    if state.jump_buffer > 0.0 and state.coyote > 0.0:
        state.vel_z = movement.jump_speed
        state.jump_buffer = 0.0
        state.coyote = 0.0
    return state


@wp.func
def _is_climbable_at(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    shape: GridShape,
    x: int,
    y: int,
    z: int,
) -> int:
    block = get_block_by_window_coords(
        window, world, grid_coord(x, y, z), shape,
    )
    if materials.climbable[block] != wp.uint8(0):
        return 1
    return 0


@wp.func
def _aabb_overlaps_climbable(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    shape: GridShape,
    pos_x: float,
    pos_y: float,
    pos_z: float,
    player_half_width: float,
    player_height: float,
    horizontal_grab_margin: float,
) -> int:
    grab_half_width = player_half_width + horizontal_grab_margin
    x_lo = int(wp.floor(pos_x - grab_half_width + 1.0e-4))
    x_hi = int(wp.floor(pos_x + grab_half_width - 1.0e-4))
    y_lo = int(wp.floor(pos_y - grab_half_width + 1.0e-4))
    y_hi = int(wp.floor(pos_y + grab_half_width - 1.0e-4))
    x_mid = int(wp.floor(pos_x))
    y_mid = int(wp.floor(pos_y))
    foot_z = int(wp.floor(pos_z + 1.0e-4))
    head_z = int(wp.floor(pos_z + player_height - 1.0e-4))
    if _is_climbable_at(window, materials, world, shape, x_lo, y_lo, foot_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_mid, y_lo, foot_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_hi, y_lo, foot_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_lo, y_mid, foot_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_mid, y_mid, foot_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_hi, y_mid, foot_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_lo, y_hi, foot_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_mid, y_hi, foot_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_hi, y_hi, foot_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_lo, y_lo, head_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_mid, y_lo, head_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_hi, y_lo, head_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_lo, y_mid, head_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_mid, y_mid, head_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_hi, y_mid, head_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_lo, y_hi, head_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_mid, y_hi, head_z) != 0:
        return 1
    if _is_climbable_at(window, materials, world, shape, x_hi, y_hi, head_z) != 0:
        return 1
    return 0


@wp.func
def apply_climbable_vertical_dynamics(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    shape: GridShape,
    movement: MovementParams,
    locomotion: int,
    state: StepState,
) -> StepState:
    overlap_now = _aabb_overlaps_climbable(
        window, materials, world, shape,
        state.pos_x, state.pos_y, state.pos_z,
        movement.player_half_width, movement.player_height, movement.climbable_grab_margin,
    )
    if overlap_now == 0:
        if (
            movement.allow_jump == 0
            or locomotion == int(LocomotionAction.JUMP)
            or movement.climb_speed <= 0.0
        ):
            return state
        overlap_now = _aabb_overlaps_climbable(
            window, materials, world, shape,
            state.pos_x + state.vel_x * SIMULATION_DT,
            state.pos_y + state.vel_y * SIMULATION_DT,
            state.pos_z,
            movement.player_half_width, movement.player_height, movement.climbable_grab_margin,
        )
        if overlap_now == 0:
            return state

    state.vel_z = 0.0

    if (
        movement.allow_jump != 0
        and is_jump_locomotion(locomotion) != 0
        and movement.climb_speed > 0.0
    ):
        state.vel_z = movement.climb_speed

    return state


@wp.func
def apply_water_vertical_dynamics(
    movement: MovementParams,
    materials: BlockRules,
    feet_block: int,
    locomotion: int,
    state: StepState,
) -> StepState:
    drag = materials.liquid_drag[feet_block]
    if drag <= 0.0:
        return state

    drag_per_tick = drag * SIMULATION_DT
    if drag_per_tick > 1.0:
        drag_per_tick = 1.0
    state.vel_z = state.vel_z * (1.0 - drag_per_tick)

    if movement.allow_jump != 0 and is_jump_locomotion(locomotion) != 0:
        state.vel_z = movement.water_swim_up_speed

    return state


@wp.func
def _find_step_surface_z(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    shape: GridShape,
    step_height: float,
    half_width: float,
    pos_x: float,
    pos_y: float,
    intent_x: float,
    intent_y: float,
    current_z: float,
    support_by_cell: int,
) -> float:
    # The swept footprint, and every level a step's top could sit in: standing
    # on a slab, a step a block up has its top in the next cell. Only the foot
    # cell's level used to be searched, and nodebox footprints were ignored, so
    # a post beside the path counted as a step. Support by cell
    # (MovementConfig.nodebox_support_by_cell) keeps that earlier rule for
    # benchmarks recorded with it: the foot level only, any solid cell.
    reach_min_x = wp.min(pos_x, intent_x) - half_width
    reach_max_x = wp.max(pos_x, intent_x) + half_width
    reach_min_y = wp.min(pos_y, intent_y) - half_width
    reach_max_y = wp.max(pos_y, intent_y) + half_width
    min_x = wp.int32(wp.floor(reach_min_x + 1.0e-4))
    max_x = wp.int32(wp.floor(reach_max_x - 1.0e-4))
    min_y = wp.int32(wp.floor(reach_min_y + 1.0e-4))
    max_y = wp.int32(wp.floor(reach_max_y - 1.0e-4))
    min_z = wp.int32(wp.floor(current_z + 1.0e-4))
    max_z = wp.int32(wp.floor(current_z + step_height + 1.0e-4))
    if support_by_cell != 0:
        max_z = min_z

    best_top = current_z
    for bz in range(min_z, max_z + 1):
        for by in range(min_y, max_y + 1):
            for bx in range(min_x, max_x + 1):
                block = get_block_by_window_coords(window, world, grid_coord(bx, by, bz), shape)
                if materials.collision_solid[block] == wp.uint8(0):
                    continue
                if support_by_cell == 0 and nodebox_overlaps_footprint(
                    materials.aabb_min, materials.aabb_max, block, bx, by,
                    reach_min_x, reach_max_x, reach_min_y, reach_max_y,
                ) == 0:
                    continue
                top = float(bz) + materials.aabb_max[block, 2]
                if top > current_z + 1.0e-4 and top <= current_z + step_height + 1.0e-4:
                    if top > best_top:
                        best_top = top
    return best_top


# Free distance for the player box along one axis, signed like `delta`.
@wp.func
def _sweep_player_axis(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    shape: GridShape,
    movement: MovementParams,
    pos: wp.vec3,
    axis: int,
    delta: float,
) -> float:
    if delta == 0.0:
        return 0.0
    hw = movement.player_half_width
    box_min = wp.vec3(pos[0] - hw, pos[1] - hw, pos[2])
    box_max = wp.vec3(pos[0] + hw, pos[1] + hw, pos[2] + movement.player_height)
    direction = wp.vec3(0.0, 0.0, 0.0)
    direction[axis] = wp.sign(delta)
    free = sweep_aabb_free_distance(
        window, materials.collision_solid, materials.aabb_min, materials.aabb_max,
        world, shape, box_min, box_max, direction, wp.abs(delta),
    )
    return free * wp.sign(delta)


# Half width of the footprint the floor-sink snap tests under the body's
# centre: the cell (or the two cells, on a boundary) the centre stands in.
FLOOR_SINK_CENTRE_HALF_WIDTH = 1.0e-3


# Swept collision resolve (MovementConfig.swept_collision).
#
# Same axis order and sliding behaviour as the legacy resolve below (z, then
# x, then y, then auto-step), but each axis travels until contact instead of
# being cancelled when its end pose overlaps terrain. Testing the swept path
# catches intervening walls that an endpoint-only overlap test would miss.
@wp.func
def resolve_movement_collisions_swept(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    shape: GridShape,
    movement: MovementParams,
    state: StepState,
) -> StepState:
    delta_x = state.vel_x * SIMULATION_DT
    delta_y = state.vel_y * SIMULATION_DT
    delta_z = state.vel_z * SIMULATION_DT
    pre_vel_x = state.vel_x
    pre_vel_y = state.vel_y
    start = wp.vec3(state.pos_x, state.pos_y, state.pos_z)

    # A body sunk into a floor (a teleport, pose write, edit or restored
    # snapshot) is first snapped up onto it, as the legacy resolve does;
    # sweeping from inside the floor would pin it there.
    if delta_z <= 0.0:
        start_bounds = pack_player_bounds(
            start[0], start[1], start[2], movement.player_half_width, movement.player_height,
        )
        if is_aabb_overlapping_solid_nodebox_voxels(
            window, materials.collision_solid, materials.aabb_min, materials.aabb_max,
            world, shape, start_bounds,
        ) != 0:
            floor_z = find_landing_surface_z(
                window, materials.collision_solid, materials.aabb_min, materials.aabb_max, world, shape,
                start_bounds, start[2], movement.nodebox_support_by_cell,
            )
            # Only a floor sink, not a body beside a step or embedded sideways
            # in a wall: its feet must be sunk into a block they overlap (not
            # standing on a surface at their height), or the column under its
            # centre must be sunk (a block placed at its feet), and the
            # snapped pose must be clear. Otherwise the wall rules below
            # apply. A body standing on the floor or on slabs that clips the
            # side of a taller block used to be lifted onto it.
            sunk = feet_sunk_into_footprint(
                window, materials.collision_solid, materials.aabb_min, materials.aabb_max, world, shape,
                start_bounds, start[2],
            )
            if sunk == 0 and find_landing_surface_z(
                window, materials.collision_solid, materials.aabb_min, materials.aabb_max, world, shape,
                pack_player_bounds(start[0], start[1], start[2], FLOOR_SINK_CENTRE_HALF_WIDTH, movement.player_height),
                start[2], movement.nodebox_support_by_cell,
            ) > start[2]:
                sunk = 1
            if sunk != 0 and floor_z > start[2] and is_aabb_overlapping_solid_nodebox_voxels(
                window, materials.collision_solid, materials.aabb_min, materials.aabb_max,
                world, shape,
                pack_player_bounds(start[0], start[1], floor_z, movement.player_half_width, movement.player_height),
            ) == 0:
                start = wp.vec3(start[0], start[1], floor_z)
                delta_z = 0.0
                state.vel_z = 0.0
                state.contact = state.contact | CONTACT_BELOW

    moved_z = _sweep_player_axis(window, materials, world, shape, movement, start, 2, delta_z)
    if wp.abs(moved_z - delta_z) > 1.0e-6:
        if delta_z < 0.0:
            state.contact = state.contact | CONTACT_BELOW
        else:
            state.contact = state.contact | CONTACT_ABOVE
        state.vel_z = 0.0
    pos = wp.vec3(start[0], start[1], start[2] + moved_z)

    moved_x = _sweep_player_axis(window, materials, world, shape, movement, pos, 0, delta_x)
    x_blocked = int(wp.abs(moved_x - delta_x) > 1.0e-6)
    if x_blocked != 0:
        state.vel_x = 0.0
        state.contact = state.contact | CONTACT_X_BLOCKED
    pos = wp.vec3(pos[0] + moved_x, pos[1], pos[2])

    moved_y = _sweep_player_axis(window, materials, world, shape, movement, pos, 1, delta_y)
    y_blocked = int(wp.abs(moved_y - delta_y) > 1.0e-6)
    if y_blocked != 0:
        state.vel_y = 0.0
        state.contact = state.contact | CONTACT_Y_BLOCKED
    pos = wp.vec3(pos[0], pos[1] + moved_y, pos[2])

    if (x_blocked != 0 or y_blocked != 0) and state.on_ground != 0 and movement.auto_step_height > 0.0:
        stepped_z = _find_step_surface_z(
            window, materials, world, shape,
            movement.auto_step_height, movement.player_half_width,
            start[0], start[1], start[0] + delta_x, start[1] + delta_y, pos[2],
            movement.nodebox_support_by_cell,
        )
        lift = stepped_z - pos[2]
        # The lift itself is swept: a ceiling too low for the lifted body
        # (a lintel over the start) cancels the step instead of letting the
        # retry start inside it.
        if lift > 1.0e-4 and _sweep_player_axis(
            window, materials, world, shape, movement, wp.vec3(start[0], start[1], pos[2]), 2, lift,
        ) >= lift - 1.0e-6:
            # Retry the full horizontal move from the start, lifted onto the ledge.
            lifted = wp.vec3(start[0], start[1], stepped_z)
            step_x = _sweep_player_axis(window, materials, world, shape, movement, lifted, 0, delta_x)
            lifted = wp.vec3(lifted[0] + step_x, lifted[1], lifted[2])
            step_y = _sweep_player_axis(window, materials, world, shape, movement, lifted, 1, delta_y)
            lifted = wp.vec3(lifted[0], lifted[1] + step_y, lifted[2])
            x_step_advanced = x_blocked != 0 and wp.abs(step_x) > wp.abs(moved_x) + 1.0e-6
            y_step_advanced = y_blocked != 0 and wp.abs(step_y) > wp.abs(moved_y) + 1.0e-6
            if x_step_advanced or y_step_advanced:
                pos = lifted
                state.contact = state.contact | CONTACT_STEPPED
                if movement.move_inertia_enabled != 0:
                    if x_step_advanced:
                        state.vel_x = pre_vel_x
                    if y_step_advanced:
                        state.vel_y = pre_vel_y

    state.planar_clipped = int(wp.abs(pos[0] - (start[0] + delta_x)) > 1.0e-6
                              or wp.abs(pos[1] - (start[1] + delta_y)) > 1.0e-6)
    state.pos_x = pos[0]
    state.pos_y = pos[1]
    state.pos_z = pos[2]
    return state


# The legacy resolver's intended coordinate, position + velocity * dt, rounded
# the way recorded trajectories were made. On CUDA that is one fused
# multiply-add: NVRTC contracted the sum until the swept branch above began
# sharing velocity * dt, after which the compiler rounded the legacy x
# coordinate twice and long walks drifted onto different paths. On CPU it stays
# a multiply and then an add, as the CPU build has always compiled it. Spelling
# the rounding out keeps code around the resolver from moving legacy
# trajectories by a float32 step.
@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(velocity, dt, position);
#else
    float travel = velocity * dt;
    return position + travel;
#endif
"""
)
def legacy_intended_coordinate(position: float, velocity: float, dt: float) -> float: ...


@wp.func
def resolve_movement_collisions(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    shape: GridShape,
    movement: MovementParams,
    state: StepState,
) -> StepState:
    if movement.swept_collision != 0:
        return resolve_movement_collisions_swept(window, materials, world, shape, movement, state)
    intent_x = legacy_intended_coordinate(state.pos_x, state.vel_x, SIMULATION_DT)
    intent_y = legacy_intended_coordinate(state.pos_y, state.vel_y, SIMULATION_DT)
    new_x = intent_x
    new_y = intent_y
    new_z = legacy_intended_coordinate(state.pos_z, state.vel_z, SIMULATION_DT)

    pre_vel_x = state.vel_x
    pre_vel_y = state.vel_y

    vertical_bounds = pack_player_bounds(
        state.pos_x, state.pos_y, new_z,
        movement.player_half_width, movement.player_height,
    )
    if is_aabb_overlapping_solid_nodebox_voxels(
        window, materials.collision_solid, materials.aabb_min, materials.aabb_max,
        world, shape, vertical_bounds,
    ) != 0:
        if state.vel_z < 0.0:
            new_z = find_landing_surface_z(
                window, materials.collision_solid, materials.aabb_min, materials.aabb_max,
                world, shape, vertical_bounds, new_z, movement.nodebox_support_by_cell,
            )
            state.contact = state.contact | CONTACT_BELOW
        else:
            new_z = wp.floor(new_z + movement.player_height) - movement.player_height
            if state.vel_z > 0.0:
                state.contact = state.contact | CONTACT_ABOVE
        state.vel_z = 0.0

    x_bounds = pack_player_bounds(
        new_x, state.pos_y, new_z,
        movement.player_half_width, movement.player_height,
    )
    x_blocked = is_aabb_overlapping_solid_nodebox_voxels(
        window, materials.collision_solid, materials.aabb_min, materials.aabb_max,
        world, shape, x_bounds,
    )
    if x_blocked != 0:
        new_x = state.pos_x
        state.vel_x = 0.0
        state.contact = state.contact | CONTACT_X_BLOCKED

    xy_bounds = pack_player_bounds(
        new_x, new_y, new_z,
        movement.player_half_width, movement.player_height,
    )
    y_blocked = is_aabb_overlapping_solid_nodebox_voxels(
        window, materials.collision_solid, materials.aabb_min, materials.aabb_max,
        world, shape, xy_bounds,
    )
    if y_blocked != 0:
        new_y = state.pos_y
        state.vel_y = 0.0
        state.contact = state.contact | CONTACT_Y_BLOCKED

    if (x_blocked != 0 or y_blocked != 0) and state.on_ground != 0 and movement.auto_step_height > 0.0:
        stepped_z = _find_step_surface_z(
            window, materials, world, shape,
            movement.auto_step_height, movement.player_half_width,
            state.pos_x, state.pos_y, intent_x, intent_y, new_z,
            movement.nodebox_support_by_cell,
        )
        if stepped_z > new_z + 1.0e-4:
            new_x2 = intent_x
            x2_bounds = pack_player_bounds(
                new_x2, state.pos_y, stepped_z,
                movement.player_half_width, movement.player_height,
            )
            if is_aabb_overlapping_solid_nodebox_voxels(
                window, materials.collision_solid, materials.aabb_min, materials.aabb_max,
                world, shape, x2_bounds,
            ) == 0:
                new_x = new_x2

            new_y2 = intent_y
            y2_bounds = pack_player_bounds(
                new_x, new_y2, stepped_z,
                movement.player_half_width, movement.player_height,
            )
            if is_aabb_overlapping_solid_nodebox_voxels(
                window, materials.collision_solid, materials.aabb_min, materials.aabb_max,
                world, shape, y2_bounds,
            ) == 0:
                new_y = new_y2

            x_step_advanced = x_blocked != 0 and new_x != state.pos_x
            y_step_advanced = y_blocked != 0 and new_y != state.pos_y
            if x_step_advanced or y_step_advanced:
                new_z = stepped_z
                state.contact = state.contact | CONTACT_STEPPED
                if movement.move_inertia_enabled != 0:
                    if x_step_advanced:
                        state.vel_x = pre_vel_x
                    if y_step_advanced:
                        state.vel_y = pre_vel_y

    state.planar_clipped = int(wp.abs(new_x - intent_x) > 1.0e-6 or wp.abs(new_y - intent_y) > 1.0e-6)
    state.pos_x = new_x
    state.pos_y = new_y
    state.pos_z = new_z
    return state


@wp.struct
class TopologyMotion:
    state: StepState
    forward: float
    strafe: float
    distance: float


@wp.struct
class TopologyStepResult:
    travel: TopologyTravel
    stepped: int


@wp.func
def _propose_topology_lift(window: WindowVoxelView, materials: BlockRules, world: int,
                          shape: GridShape, movement: MovementParams, state: StepState,
                          direction: wp.vec3, piece: float) -> StepState:
    state.vel_x = direction[0] * piece / SIMULATION_DT
    state.vel_y = direction[1] * piece / SIMULATION_DT
    state.vel_z = 0.0
    return resolve_movement_collisions(window, materials, world, shape, movement, state)


@wp.func
def _sweep_topology_step(topology: TopologyPacket, window: WindowVoxelView,
                         materials: BlockRules, world: int, shape: GridShape,
                         movement: MovementParams, state: StepState,
                         direction: wp.vec3, piece: float) -> TopologyStepResult:
    start = wp.vec3(state.pos_x, state.pos_y, state.pos_z)
    travel = sweep_topology(topology, window, materials, world, shape, start, direction,
                            piece, movement.player_half_width, movement.player_height)
    stepped = int(0)
    if travel.blocked != 0 and movement.auto_step_height > 0.0 and state.on_ground != 0:
        # Reuse the normal resolver's ledge and headroom law to propose a
        # lift. Retry through topology from that height; a destination wall
        # still has to pass the shared seam-clearance sweep.
        lifted = _propose_topology_lift(window, materials, world, shape, movement, state, direction, piece)
        if lifted.pos_z > start[2] + 1.0e-4:
            candidate = sweep_topology(topology, window, materials, world, shape,
                wp.vec3(start[0], start[1], lifted.pos_z), direction, piece,
                movement.player_half_width, movement.player_height)
            if candidate.blocked == 0:
                travel = candidate
                stepped = 1
    out = TopologyStepResult()
    out.travel = travel
    out.stepped = stepped
    return out


# Resolve planar movement through portal charts. When allow_slide is non-zero,
# a blocked diagonal step slides its unfinished displacement along the current
# chart's X then Y axes using a single staged sweep loop (avoiding duplicated
# inlined topology sweeps in CUDA kernels), while keeping straight-line
# semantics for probe_body (allow_slide=0).
@wp.func
def resolve_topology_collisions(topology: TopologyPacket, window: WindowVoxelView,
                                materials: BlockRules, world: int, shape: GridShape,
                                movement: MovementParams, state: StepState,
                                allow_slide: int) -> TopologyMotion:
    cur_vel = wp.vec3(state.vel_x, state.vel_y, 0.0)
    state.vel_x = 0.0
    state.vel_y = 0.0
    state = resolve_movement_collisions(window, materials, world, shape, movement, state)
    limit = wp.length(cur_vel) * SIMULATION_DT
    traveled = float(0.0)
    total_forward = float(0.0)
    total_strafe = float(0.0)
    pieces = int(1)
    if movement.auto_step_height > 0.0:
        pieces = wp.max(1, int(wp.ceil(limit / 0.1)))
    piece_dt = SIMULATION_DT / float(pieces)
    for _ in range(pieces):
        piece_speed = wp.length(cur_vel)
        if piece_speed <= 1.0e-6:
            break
        stage_dir = cur_vel / piece_speed
        stage_dist = piece_speed * piece_dt
        rem_x = float(0.0)
        rem_y_vec = wp.vec3(0.0, 0.0, 0.0)
        aborted = int(0)
        for stage in range(3):
            if stage == 1:
                if wp.abs(rem_x) <= 1.0e-6:
                    continue
                stage_dir = wp.vec3(1.0, 0.0, 0.0) if rem_x > 0.0 else wp.vec3(-1.0, 0.0, 0.0)
                stage_dist = wp.abs(rem_x)
            elif stage == 2:
                rem_y_len = wp.length(rem_y_vec)
                if rem_y_len <= 1.0e-6:
                    break
                stage_dir = rem_y_vec / rem_y_len
                stage_dist = rem_y_len
            seg_yaw = state.yaw
            step = _sweep_topology_step(topology, window, materials, world, shape,
                                        movement, state, stage_dir, stage_dist)
            travel = step.travel
            if step.stepped != 0:
                state.contact = state.contact | CONTACT_STEPPED
            if stage == 0:
                traveled = traveled + travel.distance
            total_forward = total_forward + travel.distance * (
                stage_dir[0] * wp.sin(seg_yaw) + stage_dir[1] * wp.cos(seg_yaw)
            )
            total_strafe = total_strafe + travel.distance * (
                stage_dir[0] * wp.cos(seg_yaw) - stage_dir[1] * wp.sin(seg_yaw)
            )
            state.pos_x = travel.position[0]
            state.pos_y = travel.position[1]
            state.pos_z = travel.position[2]
            state.yaw = state.yaw + travel.yaw_delta
            cur_vel = rotate_portal_vector(cur_vel, travel.yaw_delta)
            if stage == 1:
                rem_y_vec = rotate_portal_vector(rem_y_vec, travel.yaw_delta)
            if stage == 0:
                if travel.blocked == 0:
                    break
                rem = travel.direction * wp.max(0.0, stage_dist - travel.distance)
                rem_x = rem[0]
                rem_y_vec = wp.vec3(0.0, rem[1], 0.0)
                can_slide = int(
                    allow_slide != 0
                    and travel.truncated == 0
                    and (wp.abs(rem_x) > 1.0e-6 or wp.abs(rem[1]) > 1.0e-6)
                )
                if can_slide == 0:
                    state.planar_clipped = 1
                    cur_vel = wp.vec3(0.0, 0.0, 0.0)
                    # Contacts describe unfinished motion in the current chart.
                    # A seam may rotate that motion; numerical axis residue from a
                    # quarter turn must not manufacture a second blocked axis.
                    if wp.abs(travel.direction[0]) > 1.0e-6:
                        state.contact = state.contact | CONTACT_X_BLOCKED
                    if wp.abs(travel.direction[1]) > 1.0e-6:
                        state.contact = state.contact | CONTACT_Y_BLOCKED
                    if travel.truncated != 0:
                        state.contact = state.contact | int(ContactFlag.TOPOLOGY_LIMIT)
                    aborted = 1
                    break
            elif travel.blocked != 0:
                state.planar_clipped = 1
                if wp.abs(travel.direction[0]) > 1.0e-6:
                    state.contact = state.contact | CONTACT_X_BLOCKED
                if wp.abs(travel.direction[1]) > 1.0e-6:
                    state.contact = state.contact | CONTACT_Y_BLOCKED
                if travel.truncated != 0:
                    state.contact = state.contact | int(ContactFlag.TOPOLOGY_LIMIT)
                    cur_vel = wp.vec3(0.0, 0.0, 0.0)
                    aborted = 1
                    break
                cur_vel = cur_vel - wp.dot(cur_vel, travel.direction) * travel.direction
        if aborted != 0:
            break
        bounds = pack_player_bounds(state.pos_x, state.pos_y, state.pos_z - 0.01,
                                    movement.player_half_width, 0.01)
        state.on_ground = is_aabb_overlapping_solid_nodebox_voxels(window, materials.collision_solid,
            materials.aabb_min, materials.aabb_max, world, shape, bounds)
    state.vel_x = cur_vel[0]
    state.vel_y = cur_vel[1]
    result = TopologyMotion()
    result.state = state
    result.forward = total_forward
    result.strafe = total_strafe
    if allow_slide != 0:
        result.distance = wp.sqrt(total_forward * total_forward + total_strafe * total_strafe)
    else:
        result.distance = traveled
    return result


@wp.func
def finalize_step_state(
    window: WindowVoxelView,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    shape: GridShape,
    movement: MovementParams,
    move_intent: wp.vec2,
    state: StepState,
) -> StepState:
    shift_delta = maybe_shift_window_and_plan_refill(
        sliding, geometry, world, wp.vec2(state.pos_x, state.pos_y),
    )
    state.pos_x = state.pos_x - wp.float(shift_delta[0] * WINDOW_PAGE_SIZE_XY)
    state.pos_y = state.pos_y - wp.float(shift_delta[1] * WINDOW_PAGE_SIZE_XY)

    ground_probe_bounds = pack_player_bounds(
        state.pos_x, state.pos_y, state.pos_z - 0.01,
        movement.player_half_width, 0.01,
    )
    state.on_ground = is_aabb_overlapping_solid_nodebox_voxels(
        window, materials.collision_solid, materials.aabb_min, materials.aabb_max,
        world, shape, ground_probe_bounds,
    )

    mx = move_intent[0]
    my = move_intent[1]
    if mx == 0.0 and my == 0.0:
        state.move_step_x = 0
        state.move_step_y = 0
    elif wp.abs(mx) > wp.abs(my):
        state.move_step_x = 1 if mx > 0.0 else -1
        state.move_step_y = 0
    else:
        state.move_step_x = 0
        state.move_step_y = 1 if my > 0.0 else -1
    return state


@wp.func
def advance_standard_state(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    world: int,
) -> StepState:
    locomotion = episode.action[world, int(ActionChannel.LOCOMOTION)]
    look = episode.action[world, int(ActionChannel.LOOK)]
    state = initialize_step_state(player, movement, world)
    if player.command.active[world] == 0:
        state = apply_look_action(movement, look, player.noise_identity[world], state)

    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    move_intent = convert_locomotion_to_planar_intent(movement, locomotion, state.yaw)

    # Viewer-only continuous planar intent: when the human client writes a
    # non-zero body-frame (forward, strafe) vector, it replaces the discrete
    # enum direction so W+A style diagonals move at a true angle. RL leaves this
    # at (0,0), so the discrete path above is byte-identical for training. The
    # same allow_backward / allow_strafe gates as the enum path apply here.
    vi = player.move_intent[world]
    if player.command.active[world] != 0:
        vi = player.command.intent[world]
    vi_forward = vi[0]
    vi_strafe = vi[1]
    if movement.allow_backward == 0 and vi_forward < 0.0:
        vi_forward = 0.0
    if movement.allow_strafe == 0:
        vi_strafe = 0.0
    if vi_forward != 0.0 or vi_strafe != 0.0:
        forward_x = wp.sin(state.yaw)
        forward_y = wp.cos(state.yaw)
        right_x = wp.cos(state.yaw)
        right_y = -wp.sin(state.yaw)
        mx = vi_forward * forward_x + vi_strafe * right_x
        my = vi_forward * forward_y + vi_strafe * right_y
        mag = wp.sqrt(mx * mx + my * my)
        if mag > 1.0 and player.command.active[world] == 0:
            mx = mx / mag
            my = my / mag
        move_intent = wp.vec2(mx, my)

    pos_x_floor = wp.int32(wp.floor(state.pos_x))
    pos_y_floor = wp.int32(wp.floor(state.pos_y))
    feet_z = wp.int32(wp.floor(state.pos_z))
    below_z = feet_z - wp.int32(1)
    eye_z = wp.int32(wp.floor(state.pos_z + movement.eye_height))
    feet_block = get_block_by_window_coords(
        window, world, grid_coord(pos_x_floor, pos_y_floor, feet_z), shape,
    )
    below_block = get_block_by_window_coords(
        window, world, grid_coord(pos_x_floor, pos_y_floor, below_z), shape,
    )
    eye_block = get_block_by_window_coords(
        window, world, grid_coord(pos_x_floor, pos_y_floor, eye_z), shape,
    )
    in_water = (
        feet_block == BLOCK_WATER
        or below_block == BLOCK_WATER
        or eye_block == BLOCK_WATER
    )
    in_lava = (
        feet_block == BLOCK_LAVA
        or below_block == BLOCK_LAVA
        or eye_block == BLOCK_LAVA
    )
    speed = movement.move_speed
    if in_water:
        speed = movement.swim_speed
    elif in_lava:
        speed = movement.lava_speed
    if is_sprint_locomotion(locomotion) != 0 and (not in_water) and (not in_lava):
        speed = speed * movement.sprint_speed_multiplier
    if player.command.active[world] != 0:
        speed = speed * player.command.move_factor[world]
    elif movement.move_noise_enabled != 0:
        speed = speed * control_noise_factor(
            player.noise_identity[world], state.step_count, NOISE_CHANNEL_MOVE, movement.noise_seed,
            movement.move_noise_min, movement.move_noise_max,
        )
    state = apply_planar_velocity(player, movement, world, move_intent, speed, state)
    state = apply_jump_window(player, movement, locomotion, world, state)
    state = apply_climbable_vertical_dynamics(
        window, materials, world, shape, movement, locomotion, state,
    )
    state = apply_water_vertical_dynamics(
        movement, materials, feet_block, locomotion, state,
    )
    motion_start = wp.vec3(state.pos_x, state.pos_y, state.pos_z)
    motion_yaw = state.yaw
    use_topology = int(0)
    if storage.topology.count[0] > 0:
        use_topology = move_may_reach_portal(
            storage.topology,
            motion_start,
            state.vel_x * SIMULATION_DT,
            state.vel_y * SIMULATION_DT,
            state.vel_z * SIMULATION_DT,
            movement.player_half_width,
            movement.player_height,
            movement.auto_step_height,
        )
    if use_topology == 0:
        state = resolve_movement_collisions(window, materials, world, shape, movement, state)
        if player.command.active[world] != 0:
            intrinsic_delta = wp.vec3(state.pos_x, state.pos_y, state.pos_z) - motion_start
            odometry = player.command.odometry[world]
            forward = intrinsic_delta[0] * wp.sin(motion_yaw) + intrinsic_delta[1] * wp.cos(motion_yaw)
            strafe = intrinsic_delta[0] * wp.cos(motion_yaw) - intrinsic_delta[1] * wp.sin(motion_yaw)
            path = wp.length(wp.vec2(intrinsic_delta[0], intrinsic_delta[1]))
            player.command.odometry[world] = odometry + wp.vec4(forward, strafe, 0.0, path)
    else:
        motion = resolve_topology_collisions(
            storage.topology, window, materials, world, shape, movement, state, 1,
        )
        state = motion.state
        if player.command.active[world] != 0:
            odometry = player.command.odometry[world]
            player.command.odometry[world] = odometry + wp.vec4(motion.forward, motion.strafe, 0.0, motion.distance)
    state = finalize_step_state(
        window, materials, sliding, geometry,
        world, shape, movement, move_intent, state,
    )
    return state


@wp.func
def track_fall_distance(
    player: PlayerState,
    state: StepState,
    world: int,
) -> int:
    delta_z = state.pos_z - player.pos[world, 2]
    if state.on_ground == 0:
        if delta_z < 0.0:
            player.fall_distance[world] = player.fall_distance[world] + (-delta_z)
        return 0
    if player.on_ground[world] != 0:
        return 0
    if delta_z < 0.0:
        player.fall_distance[world] = player.fall_distance[world] + (-delta_z)
    return 1


@wp.func
def apply_standard_episode_rules(
    reward: wp.array(dtype=wp.float32),
    done: wp.array(dtype=wp.int32),
    time_limit: wp.array(dtype=wp.int32),
    world: int,
    pos_z: float,
    step_count: int,
    max_episode_steps: int,
    survival_reward: float = REWARD_SURVIVAL,
) -> None:
    reward[world] = reward[world] + survival_reward
    if pos_z < FALL_OUT_Z:
        reward[world] = reward[world] + REWARD_FALL_OUT
        done[world] = 1
    if max_episode_steps > 0 and step_count >= max_episode_steps and done[world] == 0:
        done[world] = 1
        time_limit[world] = 1


@wp.func
def persist_step_state(
    player: PlayerState,
    world: int,
    state: StepState,
) -> None:
    player.pos[world, 0] = state.pos_x
    player.pos[world, 1] = state.pos_y
    player.pos[world, 2] = state.pos_z
    player.vel[world, 0] = state.vel_x
    player.vel[world, 1] = state.vel_y
    player.vel[world, 2] = state.vel_z
    player.yaw[world] = state.yaw
    player.pitch[world] = state.pitch
    player.yaw_vel[world] = state.yaw_vel
    player.pitch_vel[world] = state.pitch_vel
    player.on_ground[world] = state.on_ground
    player.jump_buffer_timer[world] = state.jump_buffer
    player.coyote_timer[world] = state.coyote
    player.step_count[world] = state.step_count
    player.contact[world] = state.contact
    player.command.native_ticks[world] = player.command.native_ticks[world] + 1


@wp.func
def step_visuals_invalidated(
    player: PlayerState,
    sliding: SlidingWindowState,
    world: int,
    state: StepState,
) -> int:
    if player.pos[world, 0] != state.pos_x:
        return 1
    if player.pos[world, 1] != state.pos_y:
        return 1
    if player.pos[world, 2] != state.pos_z:
        return 1
    if player.yaw[world] != state.yaw:
        return 1
    if player.pitch[world] != state.pitch:
        return 1
    if sliding.pending_shift_dx_page[world] != 0:
        return 1
    if sliding.pending_shift_dy_page[world] != 0:
        return 1
    return 0
