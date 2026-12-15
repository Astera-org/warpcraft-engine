from __future__ import annotations

import warp as wp

from .constants import BLOCK_AIR, BLOCK_LAVA, BLOCK_WATER
from .grid_access import get_block_by_window_coords, get_block_by_window_coords_prehoisted
from .grid_types import GridShape, RayClipInterval, RayHit, WindowVoxelView, grid_coord, grid_shape
from .material_tables import (
    DRAWTYPE_NODEBOX,
    DRAWTYPE_TRANSPARENT,
    DRAWTYPE_XCROSS,
)

wp.init()

wp.set_module_options({"fast_math": True})

DDA_DIRECTION_EPS = 1.0e-8
RAY_WORLD_ENTRY_EPS = 1.0e-4
RESUME_ENTRY_FACE_EPS = RAY_WORLD_ENTRY_EPS * 4.0
AXIS_X = 0
AXIS_Y = 1
AXIS_Z = 2


@wp.func
def make_default_world_entry_normal() -> wp.vec3:
    return wp.vec3(0.0, 0.0, 1.0)


@wp.func
def infer_resume_entry_normal(
    trace_origin: wp.vec3,
    direction: wp.vec3,
    vx: int,
    vy: int,
    vz: int,
    fallback_normal: wp.vec3,
) -> wp.vec3:
    local_x = trace_origin[AXIS_X] - wp.float(vx)
    local_y = trace_origin[AXIS_Y] - wp.float(vy)
    local_z = trace_origin[AXIS_Z] - wp.float(vz)
    boundary_eps = RESUME_ENTRY_FACE_EPS
    best_backtrack = 1.0e30
    best_normal = fallback_normal

    if direction[AXIS_X] > DDA_DIRECTION_EPS and local_x <= boundary_eps:
        backtrack_x = local_x / direction[AXIS_X]
        if backtrack_x <= best_backtrack:
            best_backtrack = backtrack_x
            best_normal = wp.vec3(-1.0, 0.0, 0.0)
    if direction[AXIS_X] < -DDA_DIRECTION_EPS and local_x >= (1.0 - boundary_eps):
        backtrack_x = (1.0 - local_x) / -direction[AXIS_X]
        if backtrack_x <= best_backtrack:
            best_backtrack = backtrack_x
            best_normal = wp.vec3(1.0, 0.0, 0.0)

    if direction[AXIS_Y] > DDA_DIRECTION_EPS and local_y <= boundary_eps:
        backtrack_y = local_y / direction[AXIS_Y]
        if backtrack_y <= best_backtrack:
            best_backtrack = backtrack_y
            best_normal = wp.vec3(0.0, -1.0, 0.0)
    if direction[AXIS_Y] < -DDA_DIRECTION_EPS and local_y >= (1.0 - boundary_eps):
        backtrack_y = (1.0 - local_y) / -direction[AXIS_Y]
        if backtrack_y <= best_backtrack:
            best_backtrack = backtrack_y
            best_normal = wp.vec3(0.0, 1.0, 0.0)

    if direction[AXIS_Z] > DDA_DIRECTION_EPS and local_z <= boundary_eps:
        backtrack_z = local_z / direction[AXIS_Z]
        if backtrack_z <= best_backtrack:
            best_backtrack = backtrack_z
            best_normal = wp.vec3(0.0, 0.0, -1.0)
    if direction[AXIS_Z] < -DDA_DIRECTION_EPS and local_z >= (1.0 - boundary_eps):
        backtrack_z = (1.0 - local_z) / -direction[AXIS_Z]
        if backtrack_z <= best_backtrack:
            best_backtrack = backtrack_z
            best_normal = wp.vec3(0.0, 0.0, 1.0)

    return best_normal


@wp.func
def compute_voxel_exit_t(t_max_x: float, t_max_y: float, t_max_z: float) -> float:
    exit_t = t_max_x
    if t_max_y < exit_t:
        exit_t = t_max_y
    if t_max_z < exit_t:
        exit_t = t_max_z
    return exit_t

DDA_STOP_SKIP_TRANSPARENT = 1
DDA_STOP_SKIP_XCROSS = 2


@wp.func
def _dda_march_to_block(
    window: WindowVoxelView,
    world: int,
    origin: wp.vec3,
    direction: wp.vec3,
    shape: GridShape,
    resume_distance: float,
) -> RayHit:
    hit = RayHit()
    hit.valid = 0
    hit.bx = 0
    hit.by = 0
    hit.bz = 0
    hit.block = 0
    hit.distance = 0.0
    hit.exit_distance = 0.0
    hit.nx = 0.0
    hit.ny = 0.0
    hit.nz = 0.0

    if wp.length(direction) < DDA_DIRECTION_EPS:
        return hit

    base_distance = wp.max(0.0, resume_distance)
    # Retain the original eye when resuming. Moving it to a rounded hit
    # point changes corner ties when the same world is viewed in a window.
    resume_origin = origin
    clip = clip_ray_to_world_bounds(resume_origin, direction, wp.float(shape.x + shape.y + shape.z), shape)
    if clip.valid == 0:
        return hit

    trace_start_t = wp.max(0.0, clip.t_enter)
    trace_origin = resume_origin
    if trace_start_t > 0.0:
        trace_start_t = trace_start_t + RAY_WORLD_ENTRY_EPS
        if trace_start_t > clip.t_exit:
            return hit
        trace_origin = resume_origin + direction * trace_start_t

    local_max_distance = clip.t_exit - trace_start_t
    if local_max_distance < 0.0:
        return hit

    axis_limit = local_max_distance + 1.0
    vx = wp.int32(wp.floor(trace_origin[AXIS_X]))
    vy = wp.int32(wp.floor(trace_origin[AXIS_Y]))
    vz = wp.int32(wp.floor(trace_origin[AXIS_Z]))

    step_x = wp.int32(1) if direction[AXIS_X] >= 0.0 else wp.int32(-1)
    step_y = wp.int32(1) if direction[AXIS_Y] >= 0.0 else wp.int32(-1)
    step_z = wp.int32(1) if direction[AXIS_Z] >= 0.0 else wp.int32(-1)

    t_delta_x = compute_dda_axis_t_delta(direction[AXIS_X], axis_limit)
    t_delta_y = compute_dda_axis_t_delta(direction[AXIS_Y], axis_limit)
    t_delta_z = compute_dda_axis_t_delta(direction[AXIS_Z], axis_limit)
    t_max_x = compute_dda_axis_t_max(trace_origin[AXIS_X], vx, direction[AXIS_X], axis_limit)
    t_max_y = compute_dda_axis_t_max(trace_origin[AXIS_Y], vy, direction[AXIS_Y], axis_limit)
    t_max_z = compute_dda_axis_t_max(trace_origin[AXIS_Z], vz, direction[AXIS_Z], axis_limit)

    entered_t = float(0.0)
    entered_normal = wp.vec3(clip.enter_nx, clip.enter_ny, clip.enter_nz)

    max_steps = wp.int32(local_max_distance * 3.0) + wp.int32(10)

    w_sliding = int(window.sliding_enabled[world])
    w_ring_px = int(window.ring_base_px[world])
    w_ring_py = int(window.ring_base_py[world])

    for _ in range(max_steps):
        block = int(BLOCK_AIR)
        if base_distance == 0.0 or trace_start_t + compute_voxel_exit_t(t_max_x, t_max_y, t_max_z) > base_distance:
            block = get_block_by_window_coords_prehoisted(window.voxels, world, vx, vy, vz, shape, w_sliding, w_ring_px, w_ring_py)
        if block != BLOCK_AIR:
            hit.valid = 1
            hit.bx = vx
            hit.by = vy
            hit.bz = vz
            hit.block = block
            hit.distance = wp.max(base_distance, trace_start_t + entered_t)
            hit.exit_distance = trace_start_t + compute_voxel_exit_t(t_max_x, t_max_y, t_max_z)
            hit.nx = entered_normal[AXIS_X]
            hit.ny = entered_normal[AXIS_Y]
            hit.nz = entered_normal[AXIS_Z]
            return hit

        step_z_mask = wp.int32(1) if (t_max_z <= t_max_x and t_max_z <= t_max_y) else wp.int32(0)
        step_y_mask = wp.int32(1) if (step_z_mask == 0 and t_max_y <= t_max_x) else wp.int32(0)
        step_x_mask = wp.int32(1) - step_y_mask - step_z_mask

        next_t = t_max_x
        if step_y_mask != 0:
            next_t = t_max_y
        if step_z_mask != 0:
            next_t = t_max_z
        if next_t > local_max_distance:
            return hit

        entered_t = next_t
        entered_normal = wp.vec3(
            -wp.float(step_x) * wp.float(step_x_mask),
            -wp.float(step_y) * wp.float(step_y_mask),
            -wp.float(step_z) * wp.float(step_z_mask),
        )

        vx += step_x_mask * step_x
        vy += step_y_mask * step_y
        vz += step_z_mask * step_z
        t_max_x += wp.float(step_x_mask) * t_delta_x
        t_max_y += wp.float(step_y_mask) * t_delta_y
        t_max_z += wp.float(step_z_mask) * t_delta_z

    return hit


@wp.func
def _dda_march_to_filtered_block(
    window: WindowVoxelView,
    world: int,
    origin: wp.vec3,
    direction: wp.vec3,
    shape: GridShape,
    drawtype: wp.array(dtype=wp.uint8),
    resume_distance: float,
    stop_mask: int,
) -> RayHit:
    hit = RayHit()
    hit.valid = 0
    hit.bx = 0
    hit.by = 0
    hit.bz = 0
    hit.block = 0
    hit.distance = 0.0
    hit.exit_distance = 0.0
    hit.nx = 0.0
    hit.ny = 0.0
    hit.nz = 0.0

    if wp.length(direction) < DDA_DIRECTION_EPS:
        return hit

    base_distance = wp.max(0.0, resume_distance)
    # Retain the original eye when resuming. Moving it to a rounded hit
    # point changes corner ties when the same world is viewed in a window.
    resume_origin = origin
    clip = clip_ray_to_world_bounds(resume_origin, direction, wp.float(shape.x + shape.y + shape.z), shape)
    if clip.valid == 0:
        return hit

    trace_start_t = wp.max(0.0, clip.t_enter)
    trace_origin = resume_origin
    if trace_start_t > 0.0:
        trace_start_t = trace_start_t + RAY_WORLD_ENTRY_EPS
        if trace_start_t > clip.t_exit:
            return hit
        trace_origin = resume_origin + direction * trace_start_t

    local_max_distance = clip.t_exit - trace_start_t
    if local_max_distance < 0.0:
        return hit

    axis_limit = local_max_distance + 1.0
    vx = wp.int32(wp.floor(trace_origin[AXIS_X]))
    vy = wp.int32(wp.floor(trace_origin[AXIS_Y]))
    vz = wp.int32(wp.floor(trace_origin[AXIS_Z]))

    step_x = wp.int32(1) if direction[AXIS_X] >= 0.0 else wp.int32(-1)
    step_y = wp.int32(1) if direction[AXIS_Y] >= 0.0 else wp.int32(-1)
    step_z = wp.int32(1) if direction[AXIS_Z] >= 0.0 else wp.int32(-1)

    t_delta_x = compute_dda_axis_t_delta(direction[AXIS_X], axis_limit)
    t_delta_y = compute_dda_axis_t_delta(direction[AXIS_Y], axis_limit)
    t_delta_z = compute_dda_axis_t_delta(direction[AXIS_Z], axis_limit)
    t_max_x = compute_dda_axis_t_max(trace_origin[AXIS_X], vx, direction[AXIS_X], axis_limit)
    t_max_y = compute_dda_axis_t_max(trace_origin[AXIS_Y], vy, direction[AXIS_Y], axis_limit)
    t_max_z = compute_dda_axis_t_max(trace_origin[AXIS_Z], vz, direction[AXIS_Z], axis_limit)

    entered_t = float(0.0)
    entered_normal = wp.vec3(clip.enter_nx, clip.enter_ny, clip.enter_nz)

    max_steps = wp.int32(local_max_distance * 3.0) + wp.int32(10)

    w_sliding = int(window.sliding_enabled[world])
    w_ring_px = int(window.ring_base_px[world])
    w_ring_py = int(window.ring_base_py[world])

    for _ in range(max_steps):
        block = int(BLOCK_AIR)
        if base_distance == 0.0 or trace_start_t + compute_voxel_exit_t(t_max_x, t_max_y, t_max_z) > base_distance:
            block = get_block_by_window_coords_prehoisted(window.voxels, world, vx, vy, vz, shape, w_sliding, w_ring_px, w_ring_py)
        if block != BLOCK_AIR:
            dt = wp.int32(drawtype[block])
            see_through = wp.int32(0)
            if (stop_mask & DDA_STOP_SKIP_TRANSPARENT) != 0:
                if dt == DRAWTYPE_TRANSPARENT:
                    see_through = 1
            if (stop_mask & DDA_STOP_SKIP_XCROSS) != 0:
                if dt == DRAWTYPE_XCROSS:
                    see_through = 1
            if see_through == 0:
                hit.valid = 1
                hit.bx = vx
                hit.by = vy
                hit.bz = vz
                hit.block = block
                hit.distance = wp.max(base_distance, trace_start_t + entered_t)
                hit.exit_distance = trace_start_t + compute_voxel_exit_t(t_max_x, t_max_y, t_max_z)
                hit.nx = entered_normal[AXIS_X]
                hit.ny = entered_normal[AXIS_Y]
                hit.nz = entered_normal[AXIS_Z]
                return hit

        step_z_mask = wp.int32(1) if (t_max_z <= t_max_x and t_max_z <= t_max_y) else wp.int32(0)
        step_y_mask = wp.int32(1) if (step_z_mask == 0 and t_max_y <= t_max_x) else wp.int32(0)
        step_x_mask = wp.int32(1) - step_y_mask - step_z_mask

        next_t = t_max_x
        if step_y_mask != 0:
            next_t = t_max_y
        if step_z_mask != 0:
            next_t = t_max_z
        if next_t > local_max_distance:
            return hit

        entered_t = next_t
        entered_normal = wp.vec3(
            -wp.float(step_x) * wp.float(step_x_mask),
            -wp.float(step_y) * wp.float(step_y_mask),
            -wp.float(step_z) * wp.float(step_z_mask),
        )

        vx += step_x_mask * step_x
        vy += step_y_mask * step_y
        vz += step_z_mask * step_z
        t_max_x += wp.float(step_x_mask) * t_delta_x
        t_max_y += wp.float(step_y_mask) * t_delta_y
        t_max_z += wp.float(step_z_mask) * t_delta_z

    return hit


@wp.func
def raycast_for_render(
    window: WindowVoxelView,
    world: int,
    origin: wp.vec3,
    direction: wp.vec3,
    shape: GridShape,
) -> RayHit:
    return _dda_march_to_block(window, world, origin, direction, shape, 0.0)


@wp.func
def make_empty_ray_hit() -> RayHit:
    hit = RayHit()
    hit.valid = 0
    hit.bx = 0
    hit.by = 0
    hit.bz = 0
    hit.block = 0
    hit.distance = 0.0
    hit.exit_distance = 0.0
    hit.nx = 0.0
    hit.ny = 0.0
    hit.nz = 0.0
    return hit


@wp.func
def _raycast_for_interaction_impl(
    window: WindowVoxelView,
    world: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_distance: float,
    shape: GridShape,
    drawtype: wp.array(dtype=wp.uint8),
    aabb_min: wp.array2d(dtype=wp.float32),
    aabb_max: wp.array2d(dtype=wp.float32),
) -> RayHit:
    hit = make_empty_ray_hit()

    clip = clip_ray_to_world_bounds(origin, direction, max_distance, shape)
    if clip.valid == 0:
        return hit

    trace_start_t = wp.max(0.0, clip.t_enter)
    trace_origin = origin
    if trace_start_t > 0.0:
        trace_start_t = trace_start_t + RAY_WORLD_ENTRY_EPS
        if trace_start_t > clip.t_exit:
            return hit
        trace_origin = origin + direction * trace_start_t

    local_max_distance = clip.t_exit - trace_start_t
    if local_max_distance < 0.0:
        return hit

    axis_limit = local_max_distance + 1.0
    vx = wp.int32(wp.floor(trace_origin[AXIS_X]))
    vy = wp.int32(wp.floor(trace_origin[AXIS_Y]))
    vz = wp.int32(wp.floor(trace_origin[AXIS_Z]))

    step_x = wp.int32(1) if direction[AXIS_X] >= 0.0 else wp.int32(-1)
    step_y = wp.int32(1) if direction[AXIS_Y] >= 0.0 else wp.int32(-1)
    step_z = wp.int32(1) if direction[AXIS_Z] >= 0.0 else wp.int32(-1)

    t_delta_x = compute_dda_axis_t_delta(direction[AXIS_X], axis_limit)
    t_delta_y = compute_dda_axis_t_delta(direction[AXIS_Y], axis_limit)
    t_delta_z = compute_dda_axis_t_delta(direction[AXIS_Z], axis_limit)
    t_max_x = compute_dda_axis_t_max(trace_origin[AXIS_X], vx, direction[AXIS_X], axis_limit)
    t_max_y = compute_dda_axis_t_max(trace_origin[AXIS_Y], vy, direction[AXIS_Y], axis_limit)
    t_max_z = compute_dda_axis_t_max(trace_origin[AXIS_Z], vz, direction[AXIS_Z], axis_limit)
    last_axis = wp.int32(-1)

    max_steps = wp.int32(local_max_distance * 3.0) + wp.int32(10)

    for _ in range(max_steps):
        block = get_block_by_window_coords(window, world, grid_coord(vx, vy, vz), shape)
        if is_interactable_block(block) != 0:
            dt = wp.int32(drawtype[block])
            if dt == DRAWTYPE_NODEBOX:
                aabb = intersect_ray_cell_aabb(
                    origin, direction, vx, vy, vz,
                    aabb_min[block, 0], aabb_min[block, 1], aabb_min[block, 2],
                    aabb_max[block, 0], aabb_max[block, 1], aabb_max[block, 2],
                )
                if aabb.valid != 0:
                    # The DDA enters this cell within reach, but the box can
                    # sit deeper in it; any later cell is farther still.
                    if aabb.distance > clip.t_exit:
                        return hit
                    hit.valid = 1
                    hit.bx = vx
                    hit.by = vy
                    hit.bz = vz
                    hit.block = block
                    hit.distance = aabb.distance
                    hit.exit_distance = aabb.exit_distance
                    hit.nx = aabb.nx
                    hit.ny = aabb.ny
                    hit.nz = aabb.nz
                    return hit
            else:
                distance = compute_dda_hit_distance(last_axis, t_max_x, t_max_y, t_max_z, t_delta_x, t_delta_y, t_delta_z)
                if distance > local_max_distance:
                    return hit
                hit.valid = 1
                hit.bx = vx
                hit.by = vy
                hit.bz = vz
                hit.block = block
                hit.distance = trace_start_t + distance
                hit.exit_distance = trace_start_t + compute_voxel_exit_t(t_max_x, t_max_y, t_max_z)
                if last_axis == AXIS_X:
                    hit.nx = -wp.float(step_x)
                elif last_axis == AXIS_Y:
                    hit.ny = -wp.float(step_y)
                elif last_axis == AXIS_Z:
                    hit.nz = -wp.float(step_z)
                else:
                    hit.nx = clip.enter_nx
                    hit.ny = clip.enter_ny
                    hit.nz = clip.enter_nz
                return hit

        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                vx += step_x
                last_axis = AXIS_X
                if t_max_x > local_max_distance:
                    return hit
                t_max_x += t_delta_x
            else:
                vz += step_z
                last_axis = AXIS_Z
                if t_max_z > local_max_distance:
                    return hit
                t_max_z += t_delta_z
        else:
            if t_max_y < t_max_z:
                vy += step_y
                last_axis = AXIS_Y
                if t_max_y > local_max_distance:
                    return hit
                t_max_y += t_delta_y
            else:
                vz += step_z
                last_axis = AXIS_Z
                if t_max_z > local_max_distance:
                    return hit
                t_max_z += t_delta_z

    return hit


@wp.func
def raycast_for_interaction(
    window: WindowVoxelView,
    world: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_distance: float,
    shape: GridShape,
    drawtype: wp.array(dtype=wp.uint8),
    aabb_min: wp.array2d(dtype=wp.float32),
    aabb_max: wp.array2d(dtype=wp.float32),
) -> RayHit:
    direction = normalize3(direction)
    if wp.dot(direction, direction) < (DDA_DIRECTION_EPS * DDA_DIRECTION_EPS):
        return make_empty_ray_hit()
    return _raycast_for_interaction_impl(window, world, origin, direction, max_distance, shape, drawtype, aabb_min, aabb_max)


@wp.func
def raycast_for_interaction_normalized(
    window: WindowVoxelView,
    world: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_distance: float,
    shape: GridShape,
    drawtype: wp.array(dtype=wp.uint8),
    aabb_min: wp.array2d(dtype=wp.float32),
    aabb_max: wp.array2d(dtype=wp.float32),
) -> RayHit:
    if wp.dot(direction, direction) < (DDA_DIRECTION_EPS * DDA_DIRECTION_EPS):
        return make_empty_ray_hit()
    return _raycast_for_interaction_impl(window, world, origin, direction, max_distance, shape, drawtype, aabb_min, aabb_max)


@wp.func
def raycast_resume_next_block(
    window: WindowVoxelView,
    world: int,
    origin: wp.vec3,
    direction: wp.vec3,
    shape: GridShape,
    resume_distance: float,
) -> RayHit:
    return _dda_march_to_block(window, world, origin, direction, shape, resume_distance)


@wp.func
def raycast_resume_next_opaque(
    window: WindowVoxelView,
    world: int,
    origin: wp.vec3,
    direction: wp.vec3,
    shape: GridShape,
    drawtype: wp.array(dtype=wp.uint8),
    resume_distance: float,
) -> RayHit:
    return _dda_march_to_filtered_block(
        window, world, origin, direction, shape, drawtype, resume_distance,
        DDA_STOP_SKIP_XCROSS | DDA_STOP_SKIP_TRANSPARENT,
    )


@wp.func
def raycast_resume_next_nontransparent(
    window: WindowVoxelView,
    world: int,
    origin: wp.vec3,
    direction: wp.vec3,
    shape: GridShape,
    drawtype: wp.array(dtype=wp.uint8),
    resume_distance: float,
) -> RayHit:
    return _dda_march_to_filtered_block(
        window, world, origin, direction, shape, drawtype, resume_distance,
        DDA_STOP_SKIP_TRANSPARENT,
    )


@wp.func
def compute_ray_voxel_exit_distance(origin: wp.vec3, direction: wp.vec3, bx: int, by: int, bz: int) -> float:
    local_origin = wp.vec3(
        origin[AXIS_X] - wp.float(bx),
        origin[AXIS_Y] - wp.float(by),
        origin[AXIS_Z] - wp.float(bz),
    )
    max_dist = wp.length(local_origin) + 2.0
    clip = clip_ray_to_world_bounds(local_origin, direction, max_dist, grid_shape(1, 1, 1))
    if clip.valid == 0:
        return 0.0
    return clip.t_exit


@wp.func
def clip_ray_to_world_bounds(
    origin: wp.vec3,
    direction: wp.vec3,
    max_distance: float,
    shape: GridShape,
) -> RayClipInterval:
    interval = RayClipInterval()
    interval.valid = 1
    interval.t_enter = 0.0
    interval.t_exit = max_distance
    interval.enter_nx = make_default_world_entry_normal()[AXIS_X]
    interval.enter_ny = make_default_world_entry_normal()[AXIS_Y]
    interval.enter_nz = make_default_world_entry_normal()[AXIS_Z]

    interval = clip_ray_axis_to_range(interval, origin[0], direction[0], 0.0, wp.float(shape.x), AXIS_X)
    if interval.valid == 0:
        return interval
    interval = clip_ray_axis_to_range(interval, origin[1], direction[1], 0.0, wp.float(shape.y), AXIS_Y)
    if interval.valid == 0:
        return interval
    interval = clip_ray_axis_to_range(interval, origin[2], direction[2], 0.0, wp.float(shape.z), AXIS_Z)
    if interval.valid == 0:
        return interval

    if interval.t_exit < 0.0:
        interval.valid = 0
    return interval


@wp.func
def clip_ray_axis_to_range(
    interval: RayClipInterval,
    origin_component: float,
    direction_component: float,
    lower: float,
    upper: float,
    axis: int,
) -> RayClipInterval:
    if interval.valid == 0:
        return interval

    if wp.abs(direction_component) < DDA_DIRECTION_EPS:
        if origin_component < lower or origin_component > upper:
            interval.valid = 0
        return interval

    inv_direction = 1.0 / direction_component
    t0 = (lower - origin_component) * inv_direction
    t1 = (upper - origin_component) * inv_direction
    if t0 > t1:
        tmp = t0
        t0 = t1
        t1 = tmp

    if t0 > interval.t_enter:
        interval.t_enter = t0
        interval.enter_nx = 0.0
        interval.enter_ny = 0.0
        interval.enter_nz = 0.0
        if axis == AXIS_X:
            interval.enter_nx = -1.0 if direction_component > 0.0 else 1.0
        elif axis == AXIS_Y:
            interval.enter_ny = -1.0 if direction_component > 0.0 else 1.0
        else:
            interval.enter_nz = -1.0 if direction_component > 0.0 else 1.0
    interval.t_exit = wp.min(interval.t_exit, t1)
    if interval.t_enter > interval.t_exit:
        interval.valid = 0
    return interval


@wp.func
def compute_dda_hit_distance(
    last_axis: int,
    t_max_x: float,
    t_max_y: float,
    t_max_z: float,
    t_delta_x: float,
    t_delta_y: float,
    t_delta_z: float,
) -> float:
    if last_axis == AXIS_X:
        return t_max_x - t_delta_x
    if last_axis == AXIS_Y:
        return t_max_y - t_delta_y
    if last_axis == AXIS_Z:
        return t_max_z - t_delta_z
    return 0.0


# An axis the ray barely moves along is never crossed: it gets the march's
# limit, not a distance. Only an exact zero used to count, so a subnormal
# component made 1/d infinite, and the branchless step update then computed
# 0 * inf = NaN for every later boundary.
@wp.func
def compute_dda_axis_t_max(origin_component: float, voxel_coord: int, direction_component: float, axis_limit: float) -> float:
    if direction_component > DDA_DIRECTION_EPS:
        return (wp.float(voxel_coord + 1) - origin_component) / direction_component
    if direction_component < -DDA_DIRECTION_EPS:
        return (wp.float(voxel_coord) - origin_component) / direction_component
    return axis_limit


@wp.func
def compute_dda_axis_t_delta(direction_component: float, axis_limit: float) -> float:
    if wp.abs(direction_component) <= DDA_DIRECTION_EPS:
        return axis_limit
    return wp.abs(1.0 / direction_component)



@wp.func
def is_visible_block(block: int) -> int:
    return 0 if block == BLOCK_AIR else 1


@wp.func
def is_interactable_block(block: int) -> int:
    if block == BLOCK_AIR:
        return 0
    if block == BLOCK_WATER:
        return 0
    if block == BLOCK_LAVA:
        return 0
    return 1


@wp.func
def normalize3(v: wp.vec3) -> wp.vec3:
    length = wp.length(v)
    if length < DDA_DIRECTION_EPS:
        return wp.vec3(0.0, 0.0, 0.0)
    return v / length


@wp.func
def intersect_ray_cell_aabb(
    origin: wp.vec3,
    direction: wp.vec3,
    bx: int,
    by: int,
    bz: int,
    min_x: float,
    min_y: float,
    min_z: float,
    max_x: float,
    max_y: float,
    max_z: float,
) -> RayHit:
    hit = RayHit()
    hit.valid = 0
    hit.bx = bx
    hit.by = by
    hit.bz = bz
    hit.block = 0
    hit.distance = 0.0
    hit.exit_distance = 0.0
    hit.nx = 0.0
    hit.ny = 0.0
    hit.nz = 0.0

    box_min_x = wp.float(bx) + min_x
    box_max_x = wp.float(bx) + max_x
    box_min_y = wp.float(by) + min_y
    box_max_y = wp.float(by) + max_y
    box_min_z = wp.float(bz) + min_z
    box_max_z = wp.float(bz) + max_z

    eps = wp.float(DDA_DIRECTION_EPS)

    t_min = wp.float(-1.0e30)
    t_max = wp.float(1.0e30)
    enter_axis = wp.int32(-1)

    if wp.abs(direction[AXIS_X]) < eps:
        if origin[AXIS_X] < box_min_x or origin[AXIS_X] > box_max_x:
            return hit
    else:
        inv = 1.0 / direction[AXIS_X]
        t1 = (box_min_x - origin[AXIS_X]) * inv
        t2 = (box_max_x - origin[AXIS_X]) * inv
        t_near = wp.min(t1, t2)
        t_far = wp.max(t1, t2)
        if t_near > t_min:
            t_min = t_near
            enter_axis = AXIS_X
        if t_far < t_max:
            t_max = t_far
        if t_min > t_max:
            return hit

    if wp.abs(direction[AXIS_Y]) < eps:
        if origin[AXIS_Y] < box_min_y or origin[AXIS_Y] > box_max_y:
            return hit
    else:
        inv = 1.0 / direction[AXIS_Y]
        t1 = (box_min_y - origin[AXIS_Y]) * inv
        t2 = (box_max_y - origin[AXIS_Y]) * inv
        t_near = wp.min(t1, t2)
        t_far = wp.max(t1, t2)
        if t_near > t_min:
            t_min = t_near
            enter_axis = AXIS_Y
        if t_far < t_max:
            t_max = t_far
        if t_min > t_max:
            return hit

    if wp.abs(direction[AXIS_Z]) < eps:
        if origin[AXIS_Z] < box_min_z or origin[AXIS_Z] > box_max_z:
            return hit
    else:
        inv = 1.0 / direction[AXIS_Z]
        t1 = (box_min_z - origin[AXIS_Z]) * inv
        t2 = (box_max_z - origin[AXIS_Z]) * inv
        t_near = wp.min(t1, t2)
        t_far = wp.max(t1, t2)
        if t_near > t_min:
            t_min = t_near
            enter_axis = AXIS_Z
        if t_far < t_max:
            t_max = t_far
        if t_min > t_max:
            return hit

    if t_max < 0.0:
        return hit

    hit_t = wp.max(t_min, 0.0)

    if enter_axis == AXIS_X:
        hit.nx = -1.0 if direction[AXIS_X] > 0.0 else 1.0
    elif enter_axis == AXIS_Y:
        hit.ny = -1.0 if direction[AXIS_Y] > 0.0 else 1.0
    elif enter_axis == AXIS_Z:
        hit.nz = -1.0 if direction[AXIS_Z] > 0.0 else 1.0
    else:
        hit.nz = 1.0

    hit.valid = 1
    hit.distance = hit_t
    hit.exit_distance = t_max
    return hit


__all__ = [
    "AXIS_X",
    "AXIS_Y",
    "AXIS_Z",
    "DDA_DIRECTION_EPS",
    "RAY_WORLD_ENTRY_EPS",
    "clip_ray_axis_to_range",
    "clip_ray_to_world_bounds",
    "compute_dda_axis_t_delta",
    "compute_dda_axis_t_max",
    "compute_dda_hit_distance",
    "make_default_world_entry_normal",
    "is_visible_block",
    "normalize3",
    "intersect_ray_cell_aabb",
    "raycast_for_interaction",
    "raycast_for_interaction_normalized",
    "raycast_for_render",
    "raycast_resume_next_block",
    "raycast_resume_next_nontransparent",
    "raycast_resume_next_opaque",
    "compute_ray_voxel_exit_distance",
]
