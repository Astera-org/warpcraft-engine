from __future__ import annotations

import warp as wp

from .kernel_components import (
    CameraBasis,
    FrameTargets,
    MaterialRenderTables,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from .grid_access import get_block_by_source_coords
from .grid_types import GridCoord, GridShape, grid_coord, grid_shape
from .material_tables import DRAWTYPE_NODEBOX, DRAWTYPE_XCROSS
from .persistent_edit_kernels import resolve_source_block_with_overlay
from .raycast_dda import (
    AXIS_X,
    AXIS_Y,
    AXIS_Z,
    DDA_DIRECTION_EPS,
    RAY_WORLD_ENTRY_EPS,
    clip_ray_to_world_bounds,
    compute_dda_axis_t_delta,
    compute_dda_axis_t_max,
    infer_resume_entry_normal,
    intersect_ray_cell_aabb,
    is_visible_block,
)
from .render_kernels import (
    DayNightLighting,
    MISS_DEPTH,
    LIGHTING_MODE_LIT,
    LIGHTING_MODE_UNLIT,
    compute_camera_ray_direction,
    lookup_block_drawtype,
    shade_voxel_hit,
    shade_xcross_hit,
    trace_xcross_surface,
    write_opaque_pixel,
    ray_hit_position_in_cell,
)

# Match camera-ray arithmetic in the near render pass.
wp.set_module_options({"fast_math": True})

FAR_RENDER_BOUNDARY_EPS = 1.0e-3


@wp.struct
class SourceRayHit:
    valid: int
    bx: int
    by: int
    bz: int
    block: int
    distance: float
    exit_distance: float
    nx: float
    ny: float
    nz: float


@wp.func
def make_empty_source_hit() -> SourceRayHit:
    hit = SourceRayHit()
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
def exited_window_on_xy_boundary(exit_point: wp.vec3, window_shape: GridShape) -> int:
    on_x = (
        wp.abs(exit_point[AXIS_X]) <= FAR_RENDER_BOUNDARY_EPS
        or wp.abs(exit_point[AXIS_X] - wp.float(window_shape.x)) <= FAR_RENDER_BOUNDARY_EPS
    )
    on_y = (
        wp.abs(exit_point[AXIS_Y]) <= FAR_RENDER_BOUNDARY_EPS
        or wp.abs(exit_point[AXIS_Y] - wp.float(window_shape.y)) <= FAR_RENDER_BOUNDARY_EPS
    )
    on_z = (
        wp.abs(exit_point[AXIS_Z]) <= FAR_RENDER_BOUNDARY_EPS
        or wp.abs(exit_point[AXIS_Z] - wp.float(window_shape.z)) <= FAR_RENDER_BOUNDARY_EPS
    )
    if on_z:
        return 0
    return 1 if (on_x or on_y) else 0


@wp.func
def should_continue_after_window_exit(
    exit_point: wp.vec3,
    window_shape: GridShape,
    continue_on_xy_boundary_exit_only: int,
) -> int:
    if continue_on_xy_boundary_exit_only != 0:
        return exited_window_on_xy_boundary(exit_point, window_shape)
    return 1


@wp.func
def trace_source_dda(
    storage: WorldStorage,
    world: int,
    origin: wp.vec3,
    direction: wp.vec3,
    window_source_origin: GridCoord,
    window_shape: GridShape,
    max_distance: float,
    source_shape: GridShape,
) -> SourceRayHit:
    hit = make_empty_source_hit()
    if wp.length(direction) < DDA_DIRECTION_EPS:
        return hit

    clip = clip_ray_to_world_bounds(origin, direction, max_distance, source_shape)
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
    entered_t = float(0.0)
    max_steps = wp.int32(local_max_distance * 3.0) + wp.int32(10)

    for _ in range(max_steps):
        distance = entered_t
        block = int(0)
        # Walk from the original eye so accumulated distances and texels agree
        # with a full-world render. The near pass already owns window contents;
        # only sample source cells after the ray has left that window.
        inside_window = (
            vx >= window_source_origin.x and vx < window_source_origin.x + window_shape.x
            and vy >= window_source_origin.y and vy < window_source_origin.y + window_shape.y
            and vz >= window_source_origin.z and vz < window_source_origin.z + window_shape.z
        )
        if not inside_window:
            source_coord = grid_coord(vx, vy, vz)
            sampled_block = get_block_by_source_coords(storage.source_world, source_coord, source_shape)
            resolved = resolve_source_block_with_overlay(storage, world, source_coord, sampled_block)
            block = resolved.block
        if is_visible_block(block) != 0:
            if distance > local_max_distance:
                return hit
            hit.valid = 1
            hit.bx = vx
            hit.by = vy
            hit.bz = vz
            hit.block = block
            hit.distance = trace_start_t + distance
            exit_t = t_max_x
            if t_max_y < exit_t:
                exit_t = t_max_y
            if t_max_z < exit_t:
                exit_t = t_max_z
            hit.exit_distance = trace_start_t + exit_t
            if last_axis == AXIS_X:
                hit.nx = -wp.float(step_x)
            elif last_axis == AXIS_Y:
                hit.ny = -wp.float(step_y)
            elif last_axis == AXIS_Z:
                hit.nz = -wp.float(step_z)
            else:
                # A hit in the first cell: the ray entered the source here,
                # or a resume past a plant or nodebox starts just inside the
                # face it crossed. A fixed upward normal shaded the wall
                # right behind a far plant as a top face.
                entry_normal = wp.vec3(clip.enter_nx, clip.enter_ny, clip.enter_nz)
                if trace_start_t == 0.0:
                    entry_normal = infer_resume_entry_normal(trace_origin, direction, vx, vy, vz, entry_normal)
                hit.nx = entry_normal[AXIS_X]
                hit.ny = entry_normal[AXIS_Y]
                hit.nz = entry_normal[AXIS_Z]
            return hit

        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                vx += step_x
                last_axis = AXIS_X
                entered_t = t_max_x
                if t_max_x > local_max_distance:
                    return hit
                t_max_x += t_delta_x
            else:
                vz += step_z
                last_axis = AXIS_Z
                entered_t = t_max_z
                if t_max_z > local_max_distance:
                    return hit
                t_max_z += t_delta_z
        else:
            if t_max_y < t_max_z:
                vy += step_y
                last_axis = AXIS_Y
                entered_t = t_max_y
                if t_max_y > local_max_distance:
                    return hit
                t_max_y += t_delta_y
            else:
                vz += step_z
                last_axis = AXIS_Z
                entered_t = t_max_z
                if t_max_z > local_max_distance:
                    return hit
                t_max_z += t_delta_z

    return hit


@wp.func
def window_position_to_source_position(
    position: wp.vec3,
    world: int,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
) -> wp.vec3:
    return wp.vec3(
        position[AXIS_X] + wp.float(sliding.window_origin_x[world] - geometry.source_origin_x),
        position[AXIS_Y] + wp.float(sliding.window_origin_y[world] - geometry.source_origin_y),
        position[AXIS_Z] + wp.float(geometry.source_window_z_start),
    )


@wp.func
def fill_far_miss_pixel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    world: int,
    py: int,
    px: int,
    render_width: int,
    render_height: int,
    camera_plane_w: float,
    camera_plane_h: float,
    continue_on_xy_boundary_exit_only: int,
    far_render_max_distance: int,
    brightness: float,
    ambient: float,
    tint_r: float,
    tint_g: float,
    tint_b: float,
    lighting_mode: int,
) -> None:
    if frame.depth[world, py, px, 0] != wp.float32(MISS_DEPTH):
        return

    direction = compute_camera_ray_direction(camera, world, py, px, render_width, render_height, camera_plane_w, camera_plane_h)
    origin = wp.vec3(camera.eye[world, 0], camera.eye[world, 1], camera.eye[world, 2])
    window_shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    source_shape = grid_shape(geometry.source_x, geometry.source_y, geometry.source_z)
    window_clip = clip_ray_to_world_bounds(origin, direction, wp.float(geometry.window_x + geometry.window_y + geometry.window_z), window_shape)
    if window_clip.valid == 0:
        return

    exit_point = origin + direction * window_clip.t_exit
    if should_continue_after_window_exit(exit_point, window_shape, continue_on_xy_boundary_exit_only) == 0:
        return

    source_origin = window_position_to_source_position(origin, world, sliding, geometry)
    window_source_origin = grid_coord(
        sliding.window_origin_x[world] - geometry.source_origin_x,
        sliding.window_origin_y[world] - geometry.source_origin_y,
        geometry.source_window_z_start,
    )
    trace_origin = source_origin
    distance_offset = float(0.0)
    source_reach = geometry.source_x + geometry.source_y + geometry.source_z
    trace_reach = wp.float(source_reach)
    max_retries = source_reach
    if far_render_max_distance > 0:
        trace_reach = wp.min(trace_reach, window_clip.t_exit + wp.float(far_render_max_distance))
        max_retries = far_render_max_distance + 1
    for _ in range(max_retries):
        hit = trace_source_dda(
            storage,
            world,
            trace_origin,
            direction,
            window_source_origin,
            window_shape,
            trace_reach - distance_offset,
            source_shape,
        )
        if hit.valid == 0:
            return

        drawtype = lookup_block_drawtype(mrt.drawtype, hit.block)
        if drawtype == DRAWTYPE_NODEBOX:
            # Same surface rule as the near pass: only the authored box is
            # solid, and a ray through the rest of the cell keeps going.
            a_min_x = mrt.aabb_min[hit.block, 0]
            a_min_y = mrt.aabb_min[hit.block, 1]
            a_min_z = mrt.aabb_min[hit.block, 2]
            a_max_x = mrt.aabb_max[hit.block, 0]
            a_max_y = mrt.aabb_max[hit.block, 1]
            a_max_z = mrt.aabb_max[hit.block, 2]
            box = intersect_ray_cell_aabb(
                trace_origin, direction, hit.bx, hit.by, hit.bz,
                a_min_x, a_min_y, a_min_z,
                a_max_x, a_max_y, a_max_z,
            )
            if box.valid != 0:
                box_point = ray_hit_position_in_cell(trace_origin, direction, box.distance, grid_coord(hit.bx, hit.by, hit.bz))
                color = shade_voxel_hit(
                    mrt.texture_atlas,
                    mrt.face_texture_index,
                    mrt.num_textures,
                    hit.block,
                    box.nx,
                    box.ny,
                    box.nz,
                    (box_point[0] - a_min_x) / (a_max_x - a_min_x),
                    (box_point[1] - a_min_y) / (a_max_y - a_min_y),
                    (box_point[2] - a_min_z) / (a_max_z - a_min_z),
                    brightness,
                    ambient,
                    tint_r,
                    tint_g,
                    tint_b,
                    lighting_mode,
                )
                write_opaque_pixel(frame.rgba, world, py, px, color)
                frame.depth[world, py, px, 0] = wp.float32(distance_offset + box.distance)
                return
        elif drawtype != DRAWTYPE_XCROSS:
            hit_point = ray_hit_position_in_cell(trace_origin, direction, hit.distance, grid_coord(hit.bx, hit.by, hit.bz))
            color = shade_voxel_hit(
                mrt.texture_atlas,
                mrt.face_texture_index,
                mrt.num_textures,
                hit.block,
                hit.nx,
                hit.ny,
                hit.nz,
                hit_point[0],
                hit_point[1],
                hit_point[2],
                brightness,
                ambient,
                tint_r,
                tint_g,
                tint_b,
                lighting_mode,
            )
            write_opaque_pixel(frame.rgba, world, py, px, color)
            frame.depth[world, py, px, 0] = wp.float32(distance_offset + hit.distance)
            return
        else:
            xcross_origin = trace_origin + direction * (hit.distance + RAY_WORLD_ENTRY_EPS)
            flower_hit = trace_xcross_surface(
                xcross_origin,
                direction,
                hit.block,
                hit.bx,
                hit.by,
                hit.bz,
                mrt.xcross_texture_index,
                mrt.xcross_texture_atlas,
                mrt.num_xcross_textures,
            )
            if flower_hit.valid != 0:
                color = shade_xcross_hit(
                    mrt.xcross_texture_atlas,
                    mrt.xcross_texture_index,
                    mrt.num_xcross_textures,
                    hit.block,
                    flower_hit,
                    brightness,
                    tint_r,
                    tint_g,
                    tint_b,
                    0.0,
                    lighting_mode,
                )
                write_opaque_pixel(frame.rgba, world, py, px, color)
                frame.depth[world, py, px, 0] = wp.float32(
                    distance_offset + hit.distance + RAY_WORLD_ENTRY_EPS + flower_hit.distance
                )
                return

        # Resume just past the cell. A ray that only grazes the cell's corner
        # has no length inside it, and used to end here as a sky hole even
        # with geometry behind.
        advance = wp.max(hit.exit_distance, hit.distance + RAY_WORLD_ENTRY_EPS) + RAY_WORLD_ENTRY_EPS
        trace_origin = trace_origin + direction * advance
        distance_offset += advance


@wp.kernel
def fill_far_miss_pixels_kernel(
    world_indices: wp.array(dtype=wp.int32),
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    camera_plane_w: float,
    camera_plane_h: float,
    continue_on_xy_boundary_exit_only: int,
    far_render_max_distance: int,
    lighting: DayNightLighting,
) -> None:
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    fill_far_miss_pixel(
        storage,
        sliding,
        geometry,
        mrt,
        camera,
        frame,
        world,
        py,
        px,
        render_width,
        render_height,
        camera_plane_w,
        camera_plane_h,
        continue_on_xy_boundary_exit_only,
        far_render_max_distance,
        lighting.brightness[world],
        lighting.ambient[world],
        lighting.tint_r[world],
        lighting.tint_g[world],
        lighting.tint_b[world],
        LIGHTING_MODE_LIT,
    )


@wp.kernel
def fill_far_miss_pixels_unlit_kernel(
    world_indices: wp.array(dtype=wp.int32),
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    camera_plane_w: float,
    camera_plane_h: float,
    continue_on_xy_boundary_exit_only: int,
    far_render_max_distance: int,
    lighting: DayNightLighting,
) -> None:
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    fill_far_miss_pixel(
        storage, sliding, geometry, mrt, camera, frame,
        world, py, px,
        render_width, render_height,
        camera_plane_w, camera_plane_h,
        continue_on_xy_boundary_exit_only,
        far_render_max_distance,
        lighting.brightness[world],
        lighting.ambient[world],
        lighting.tint_r[world],
        lighting.tint_g[world],
        lighting.tint_b[world],
        LIGHTING_MODE_UNLIT,
    )
