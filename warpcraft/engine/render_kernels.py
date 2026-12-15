from __future__ import annotations

import math

import warp as wp

from .constants import FACE_NEG_X, FACE_NEG_Y, FACE_NEG_Z, FACE_POS_X, FACE_POS_Y, FACE_POS_Z
from .kernel_components import CameraBasis, FrameTargets, MaterialRenderTables
from .grid_access import get_block_by_window_coords
from .grid_types import GridCoord, GridShape, WindowVoxelView, grid_coord
from .material_tables import (
    DRAWTYPE_NODEBOX,
    DRAWTYPE_TRANSPARENT,
    DRAWTYPE_XCROSS,
)
from .raycast_dda import (
    RAY_WORLD_ENTRY_EPS,
    infer_resume_entry_normal,
    make_default_world_entry_normal,
    normalize3,
    intersect_ray_cell_aabb,
    raycast_for_render,
    raycast_resume_next_block,
    raycast_resume_next_nontransparent,
    raycast_resume_next_opaque,
)
from .texture_atlas import TEXTURE_SIZE
from .window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_xy_to_physical_xy_wp

wp.set_module_options({"fast_math": True})

MISS_DEPTH = float("inf")
# Depth at or below this marks a pixel for the deferred-shape pass. Behind
# water it is this minus the water's distance, which the pass needs if the ray
# then misses every shape; recovering it from the depth spares that pass a
# second ray march in its hot kernel.
DEFERRED_SHAPE_DEPTH_SENTINEL = -1.0
SRGB_8BIT_SCALE = 255.0
OPAQUE_ALPHA = 255
FACE_NORMAL_THRESHOLD = 0.5
FACE_COLOR_TABLE_SIZE = 256
KEY_LIGHT_INTENSITY = 0.85
FILL_LIGHT_INTENSITY = 0.35
AMBIENT_LIGHT_INTENSITY = 0.05
LIGHTING_MODE_LIT = wp.constant(0)
LIGHTING_MODE_UNLIT = wp.constant(1)

MAX_LIGHT_LEVEL = 15
POINT_LIGHT_TINT_R = 1.0
POINT_LIGHT_TINT_G = 0.85
POINT_LIGHT_TINT_B = 0.6


XCROSS_ALPHA_THRESHOLD = 0.5
XCROSS_DISTANCE_EPS = 1.0e-4
XCROSS_INTERSECTION_EPS = 1.0e-3
PLANTLIKE_ROT_A_COS = math.cos(math.radians(46.0))
PLANTLIKE_ROT_A_SIN = math.sin(math.radians(46.0))
PLANTLIKE_ROT_B_COS = math.cos(math.radians(-44.0))
PLANTLIKE_ROT_B_SIN = math.sin(math.radians(-44.0))


def _normalize3_tuple(x: float, y: float, z: float) -> tuple[float, float, float]:
    length = math.sqrt(x * x + y * y + z * z)
    return (x / length, y / length, z / length)


def _srgb_to_linear_channel_py(color: float) -> float:
    if color <= 0.04045:
        return color / 12.92
    return ((color + 0.055) / 1.055) ** 2.4


KEY_LIGHT_DIR_X, KEY_LIGHT_DIR_Y, KEY_LIGHT_DIR_Z = _normalize3_tuple(0.5, 0.3, -0.8)
FILL_LIGHT_DIR_X, FILL_LIGHT_DIR_Y, FILL_LIGHT_DIR_Z = _normalize3_tuple(-0.4, -0.3, -0.6)
KEY_LIGHT_RGB_LINEAR_R, KEY_LIGHT_RGB_LINEAR_G, KEY_LIGHT_RGB_LINEAR_B = (
    _srgb_to_linear_channel_py(c) for c in (1.0, 0.9725490196078431, 0.9411764705882353)
)
FILL_LIGHT_RGB_LINEAR_R, FILL_LIGHT_RGB_LINEAR_G, FILL_LIGHT_RGB_LINEAR_B = (
    _srgb_to_linear_channel_py(c) for c in (0.8784313725490196, 0.9098039215686274, 1.0)
)

DAY_NIGHT_BRIGHTNESS_MIN = 0.0
DAY_NIGHT_BRIGHTNESS_MAX = 1.0
DAY_NIGHT_AMBIENT_MIN = 0.0
DAY_NIGHT_AMBIENT_MAX = 0.05

NIGHT_TINT_R = 0.6
NIGHT_TINT_G = 0.7
NIGHT_TINT_B = 1.0

_sky_day_r, _sky_day_g, _sky_day_b = (_srgb_to_linear_channel_py(c) for c in (0.53, 0.72, 0.92))
_sky_night_r, _sky_night_g, _sky_night_b = (_srgb_to_linear_channel_py(c) for c in (0.02, 0.02, 0.06))
_sky_sunset_r, _sky_sunset_g, _sky_sunset_b = (_srgb_to_linear_channel_py(c) for c in (0.85, 0.45, 0.20))
SKY_DAY_R = _sky_day_r
SKY_DAY_G = _sky_day_g
SKY_DAY_B = _sky_day_b
SKY_NIGHT_R = _sky_night_r
SKY_NIGHT_G = _sky_night_g
SKY_NIGHT_B = _sky_night_b
SKY_SUNSET_R = _sky_sunset_r
SKY_SUNSET_G = _sky_sunset_g
SKY_SUNSET_B = _sky_sunset_b
TWO_PI = 2.0 * math.pi


@wp.func
def compute_day_night_brightness(time_of_day: float) -> float:
    phase = wp.cos(float(TWO_PI) * time_of_day)
    factor = 0.5 - 0.5 * phase
    return float(DAY_NIGHT_BRIGHTNESS_MIN) + factor * float(DAY_NIGHT_BRIGHTNESS_MAX - DAY_NIGHT_BRIGHTNESS_MIN)


@wp.func
def compute_day_night_ambient(time_of_day: float) -> float:
    phase = wp.cos(float(TWO_PI) * time_of_day)
    factor = 0.5 - 0.5 * phase
    return float(DAY_NIGHT_AMBIENT_MIN) + factor * float(DAY_NIGHT_AMBIENT_MAX - DAY_NIGHT_AMBIENT_MIN)


@wp.func
def compute_day_night_tint(time_of_day: float) -> wp.vec3:
    phase = wp.cos(float(TWO_PI) * time_of_day)
    night_factor = 0.5 + 0.5 * phase
    r = 1.0 + night_factor * (float(NIGHT_TINT_R) - 1.0)
    g = 1.0 + night_factor * (float(NIGHT_TINT_G) - 1.0)
    b = 1.0 + night_factor * (float(NIGHT_TINT_B) - 1.0)
    return wp.vec3(r, g, b)


@wp.func
def compute_day_night_sky_color(time_of_day: float) -> wp.vec3:
    phase = wp.cos(float(TWO_PI) * time_of_day)
    day_factor = 0.5 - 0.5 * phase

    sin_phase = wp.sin(float(TWO_PI) * time_of_day)
    sunset_factor = sin_phase * sin_phase
    sunset_factor = sunset_factor * (1.0 - wp.abs(2.0 * day_factor - 1.0))

    r = float(SKY_NIGHT_R) + day_factor * (float(SKY_DAY_R) - float(SKY_NIGHT_R))
    g = float(SKY_NIGHT_G) + day_factor * (float(SKY_DAY_G) - float(SKY_NIGHT_G))
    b = float(SKY_NIGHT_B) + day_factor * (float(SKY_DAY_B) - float(SKY_NIGHT_B))

    r = r + sunset_factor * (float(SKY_SUNSET_R) - r) * 0.7
    g = g + sunset_factor * (float(SKY_SUNSET_G) - g) * 0.7
    b = b + sunset_factor * (float(SKY_SUNSET_B) - b) * 0.7
    return wp.vec3(r, g, b)


@wp.struct
class DayNightLighting:
    brightness: wp.array(dtype=wp.float32)    # [N] directional light multiplier
    ambient: wp.array(dtype=wp.float32)       # [N] ambient light level
    tint_r: wp.array(dtype=wp.float32)        # [N] night color tint RGB
    tint_g: wp.array(dtype=wp.float32)
    tint_b: wp.array(dtype=wp.float32)
    sky_r: wp.array(dtype=wp.float32)         # [N] sky/background color (linear)
    sky_g: wp.array(dtype=wp.float32)
    sky_b: wp.array(dtype=wp.float32)
    sky_srgb_r: wp.array(dtype=wp.uint8)      # [N] sky/background color (display bytes)
    sky_srgb_g: wp.array(dtype=wp.uint8)
    sky_srgb_b: wp.array(dtype=wp.uint8)




# Store one world's sky color: linear for shading and fog, 8-bit sRGB for
# the background pixels written on a miss.
@wp.func
def write_sky_color(lighting: DayNightLighting, world: int, sky: wp.vec3) -> None:
    lighting.sky_r[world] = sky[0]
    lighting.sky_g[world] = sky[1]
    lighting.sky_b[world] = sky[2]
    lighting.sky_srgb_r[world] = wp.uint8(wp.max(0.0, wp.min(linear_to_srgb_channel(sky[0]), 1.0)) * SRGB_8BIT_SCALE)
    lighting.sky_srgb_g[world] = wp.uint8(wp.max(0.0, wp.min(linear_to_srgb_channel(sky[1]), 1.0)) * SRGB_8BIT_SCALE)
    lighting.sky_srgb_b[world] = wp.uint8(wp.max(0.0, wp.min(linear_to_srgb_channel(sky[2]), 1.0)) * SRGB_8BIT_SCALE)


@wp.kernel
def precompute_day_night_lighting_kernel(
    world_indices: wp.array(dtype=wp.int32),
    time_of_day: wp.array(dtype=wp.float32),
    lighting: DayNightLighting,
):
    world_slot = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    tod = time_of_day[world]
    lighting.brightness[world] = compute_day_night_brightness(tod)
    lighting.ambient[world] = compute_day_night_ambient(tod)
    tint = compute_day_night_tint(tod)
    lighting.tint_r[world] = tint[0]
    lighting.tint_g[world] = tint[1]
    lighting.tint_b[world] = tint[2]
    sky = compute_day_night_sky_color(tod)
    write_sky_color(lighting, world, sky)


@wp.kernel
def precompute_sky_color_only_kernel(
    world_indices: wp.array(dtype=wp.int32),
    time_of_day: wp.array(dtype=wp.float32),
    lighting: DayNightLighting,
):
    world_slot = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    tod = time_of_day[world]
    sky = compute_day_night_sky_color(tod)
    write_sky_color(lighting, world, sky)


@wp.struct
class XCrossHit:
    valid: int
    distance: float
    u: float
    v: float
    nx: float
    ny: float
    nz: float






@wp.kernel
def render_window_kernel(
    world_indices: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
):
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    shade_window_pixel(
        world, py, px,
        window, mrt, camera, frame,
        render_width, render_height, shape,
        camera_plane_w, camera_plane_h, lighting, LIGHTING_MODE_LIT,
    )


@wp.kernel
def render_window_unlit_kernel(
    world_indices: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
):
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    shade_window_pixel(
        world, py, px,
        window, mrt, camera, frame,
        render_width, render_height, shape,
        camera_plane_w, camera_plane_h, lighting, LIGHTING_MODE_UNLIT,
    )


@wp.kernel
def render_window_with_hit_face_kernel(
    world_indices: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
):
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    shade_window_pixel_with_hit_face(
        world, py, px,
        window, mrt, camera, frame,
        render_width, render_height, shape,
        camera_plane_w, camera_plane_h, lighting, LIGHTING_MODE_LIT,
    )


@wp.kernel
def render_window_with_hit_face_unlit_kernel(
    world_indices: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
):
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    shade_window_pixel_with_hit_face(
        world, py, px,
        window, mrt, camera, frame,
        render_width, render_height, shape,
        camera_plane_w, camera_plane_h, lighting, LIGHTING_MODE_UNLIT,
    )


@wp.func
def shade_window_pixel_with_submerged_overlay(
    world: int,
    py: int,
    px: int,
    window: WindowVoxelView,
    overlay_window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
    lighting_mode: int,
) -> None:
    direction = compute_camera_ray_direction(camera, world, py, px, render_width, render_height, camera_plane_w, camera_plane_h)
    eye = wp.vec3(camera.eye[world, 0], camera.eye[world, 1], camera.eye[world, 2])
    hit = raycast_for_render(window, world, eye, direction, shape)

    if hit.valid != 0:
        dt = lookup_block_drawtype(mrt.drawtype, hit.block)

        if dt == DRAWTYPE_NODEBOX or dt == DRAWTYPE_XCROSS:
            write_deferred_shape_sentinel_pixel_no_face(
                frame, world, py, px,
                hit.block, hit.bx, hit.by, hit.bz,
                hit.exit_distance,
            )
            return

        if dt == DRAWTYPE_TRANSPARENT:
            alpha = lookup_block_alpha(mrt.block_alpha, hit.block)
            water_hp = ray_hit_position_in_cell(eye, direction, hit.distance, grid_coord(hit.bx, hit.by, hit.bz))
            water_color = shade_voxel_hit(
                mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
                hit.block, hit.nx, hit.ny, hit.nz,
                water_hp[0], water_hp[1], water_hp[2],
                lighting.brightness[world], lighting.ambient[world],
                lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                lighting_mode,
            )
            behind_hit = raycast_resume_next_nontransparent(
                window, world, eye, direction, shape, mrt.drawtype,
                hit.exit_distance + RAY_WORLD_ENTRY_EPS,
            )

            overlay_hit = raycast_for_render(overlay_window, world, eye, direction, shape)
            overlay_valid = int(0)
            overlay_flower_distance = float(1.0e30)
            overlay_block = int(0)
            overlay_bx = int(0)
            overlay_by = int(0)
            overlay_bz = int(0)
            if overlay_hit.valid != 0:
                overlay_dt = lookup_block_drawtype(mrt.drawtype, overlay_hit.block)
                if overlay_dt == DRAWTYPE_XCROSS:
                    flower_hit = trace_xcross_surface(
                        eye, direction,
                        int(overlay_hit.block),
                        int(overlay_hit.bx), int(overlay_hit.by), int(overlay_hit.bz),
                        mrt.xcross_texture_index, mrt.xcross_texture_atlas, mrt.num_xcross_textures,
                    )
                    if flower_hit.valid != 0:
                        overlay_valid = 1
                        overlay_flower_distance = float(flower_hit.distance)
                        overlay_block = int(overlay_hit.block)
                        overlay_bx = int(overlay_hit.bx)
                        overlay_by = int(overlay_hit.by)
                        overlay_bz = int(overlay_hit.bz)

            behind_distance = float(1.0e30)
            if behind_hit.valid != 0:
                behind_distance = float(behind_hit.distance)
            use_overlay = int(0)
            if overlay_valid != 0 and overlay_flower_distance < behind_distance:
                use_overlay = 1

            if use_overlay != 0:
                self_em = wp.float(mrt.light_emission[overlay_block]) / float(MAX_LIGHT_LEVEL)
                flower_hit2 = trace_xcross_surface(
                    eye, direction, overlay_block,
                    overlay_bx, overlay_by, overlay_bz,
                    mrt.xcross_texture_index, mrt.xcross_texture_atlas, mrt.num_xcross_textures,
                )
                flora_color = shade_xcross_hit(
                    mrt.xcross_texture_atlas, mrt.xcross_texture_index, mrt.num_xcross_textures,
                    overlay_block, flower_hit2,
                    lighting.brightness[world],
                    lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                    self_em,
                    lighting_mode,
                )
                final_color = wp.vec3(
                    water_color[0] * alpha + flora_color[0] * (1.0 - alpha),
                    water_color[1] * alpha + flora_color[1] * (1.0 - alpha),
                    water_color[2] * alpha + flora_color[2] * (1.0 - alpha),
                )
                write_opaque_pixel(frame.rgba, world, py, px, final_color)
                frame.depth[world, py, px, 0] = overlay_flower_distance
                write_pixel_hit_coords_no_face(frame, world, py, px, overlay_block, overlay_bx, overlay_by, overlay_bz)
                return

            if behind_hit.valid != 0:
                behind_dt = lookup_block_drawtype(mrt.drawtype, behind_hit.block)
                if behind_dt == DRAWTYPE_XCROSS or behind_dt == DRAWTYPE_NODEBOX:
                    write_deferred_shape_sentinel_over_water_no_face(
                        frame, world, py, px,
                        behind_hit.block, behind_hit.bx, behind_hit.by, behind_hit.bz,
                        behind_hit.exit_distance,
                        water_color,
                        alpha,
                        hit.distance,
                    )
                    return
                hp = ray_hit_position_in_cell(eye, direction, behind_hit.distance, grid_coord(behind_hit.bx, behind_hit.by, behind_hit.bz))
                behind_color = shade_voxel_hit(
                    mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
                    behind_hit.block, behind_hit.nx, behind_hit.ny, behind_hit.nz,
                    hp[0], hp[1], hp[2],
                    lighting.brightness[world], lighting.ambient[world],
                    lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                    lighting_mode,
                )
                final_color = wp.vec3(
                    water_color[0] * alpha + behind_color[0] * (1.0 - alpha),
                    water_color[1] * alpha + behind_color[1] * (1.0 - alpha),
                    water_color[2] * alpha + behind_color[2] * (1.0 - alpha),
                )
                write_opaque_pixel(frame.rgba, world, py, px, final_color)
                frame.depth[world, py, px, 0] = behind_hit.distance
                write_pixel_hit_coords_no_face(frame, world, py, px, behind_hit.block, behind_hit.bx, behind_hit.by, behind_hit.bz)
            else:
                write_opaque_pixel(frame.rgba, world, py, px, water_color)
                frame.depth[world, py, px, 0] = hit.distance
                write_pixel_hit_coords_no_face(frame, world, py, px, hit.block, hit.bx, hit.by, hit.bz)
            return

        hit_point = ray_hit_position_in_cell(eye, direction, hit.distance, grid_coord(hit.bx, hit.by, hit.bz))
        color = shade_voxel_hit(
            mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
            hit.block, hit.nx, hit.ny, hit.nz,
            hit_point[0], hit_point[1], hit_point[2],
            lighting.brightness[world], lighting.ambient[world],
            lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
            lighting_mode,
        )
        write_opaque_pixel(frame.rgba, world, py, px, color)
        frame.depth[world, py, px, 0] = hit.distance
        write_pixel_hit_coords_no_face(frame, world, py, px, hit.block, hit.bx, hit.by, hit.bz)
    else:
        write_background_pixel(frame, world, py, px, lighting.sky_srgb_r[world], lighting.sky_srgb_g[world], lighting.sky_srgb_b[world])




@wp.kernel
def render_window_with_submerged_kernel(
    world_indices: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    overlay_window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
):
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    shade_window_pixel_with_submerged_overlay(
        world, py, px,
        window, overlay_window,
        mrt,
        camera, frame,
        render_width, render_height, shape,
        camera_plane_w, camera_plane_h, lighting, LIGHTING_MODE_LIT,
    )


@wp.kernel
def render_window_with_submerged_unlit_kernel(
    world_indices: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    overlay_window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
):
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    shade_window_pixel_with_submerged_overlay(
        world, py, px,
        window, overlay_window,
        mrt,
        camera, frame,
        render_width, render_height, shape,
        camera_plane_w, camera_plane_h, lighting, LIGHTING_MODE_UNLIT,
    )


@wp.func
def shade_window_pixel(
    world: int,
    py: int,
    px: int,
    window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
    lighting_mode: int,
) -> None:
    direction = compute_camera_ray_direction(camera, world, py, px, render_width, render_height, camera_plane_w, camera_plane_h)
    eye = wp.vec3(camera.eye[world, 0], camera.eye[world, 1], camera.eye[world, 2])
    hit = raycast_for_render(
        window,
        world,
        eye,
        direction,
        shape,
    )

    if hit.valid != 0:
        dt = lookup_block_drawtype(mrt.drawtype, hit.block)

        if dt == DRAWTYPE_NODEBOX or dt == DRAWTYPE_XCROSS:
            if frame.front_transparent_block.shape[0] > 0:
                frame.front_transparent_block[world, py, px] = wp.uint8(0)
            write_deferred_shape_sentinel_pixel_no_face(
                frame, world, py, px,
                hit.block, hit.bx, hit.by, hit.bz,
                hit.exit_distance,
            )
            return

        if dt == DRAWTYPE_TRANSPARENT:
            if frame.front_transparent_block.shape[0] > 0:
                frame.front_transparent_block[world, py, px] = wp.uint8(hit.block)
            alpha = lookup_block_alpha(mrt.block_alpha, hit.block)
            water_hp = ray_hit_position_in_cell(eye, direction, hit.distance, grid_coord(hit.bx, hit.by, hit.bz))
            water_color = shade_voxel_hit(
                mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
                hit.block, hit.nx, hit.ny, hit.nz,
                water_hp[0], water_hp[1], water_hp[2],
                lighting.brightness[world], lighting.ambient[world],
                lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                lighting_mode,
            )
            behind_hit = raycast_resume_next_nontransparent(
                window, world, eye, direction, shape, mrt.drawtype,
                hit.exit_distance + RAY_WORLD_ENTRY_EPS,
            )
            if behind_hit.valid != 0:
                behind_dt = lookup_block_drawtype(mrt.drawtype, behind_hit.block)
                if behind_dt == DRAWTYPE_XCROSS or behind_dt == DRAWTYPE_NODEBOX:
                    write_deferred_shape_sentinel_over_water_no_face(
                        frame, world, py, px,
                        behind_hit.block, behind_hit.bx, behind_hit.by, behind_hit.bz,
                        behind_hit.exit_distance,
                        water_color,
                        alpha,
                        hit.distance,
                    )
                    return
                hp = ray_hit_position_in_cell(eye, direction, behind_hit.distance, grid_coord(behind_hit.bx, behind_hit.by, behind_hit.bz))
                behind_color = shade_voxel_hit(
                    mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
                    behind_hit.block, behind_hit.nx, behind_hit.ny, behind_hit.nz,
                    hp[0], hp[1], hp[2],
                    lighting.brightness[world], lighting.ambient[world],
                    lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                    lighting_mode,
                )
                final_color = wp.vec3(
                    water_color[0] * alpha + behind_color[0] * (1.0 - alpha),
                    water_color[1] * alpha + behind_color[1] * (1.0 - alpha),
                    water_color[2] * alpha + behind_color[2] * (1.0 - alpha),
                )
                write_opaque_pixel(frame.rgba, world, py, px, final_color)
                frame.depth[world, py, px, 0] = behind_hit.distance
                write_pixel_hit_coords_no_face(frame, world, py, px, behind_hit.block, behind_hit.bx, behind_hit.by, behind_hit.bz)
            else:
                write_opaque_pixel(frame.rgba, world, py, px, water_color)
                frame.depth[world, py, px, 0] = hit.distance
                write_pixel_hit_coords_no_face(frame, world, py, px, hit.block, hit.bx, hit.by, hit.bz)
            return

        if frame.front_transparent_block.shape[0] > 0:
            frame.front_transparent_block[world, py, px] = wp.uint8(0)
        hit_point = ray_hit_position_in_cell(eye, direction, hit.distance, grid_coord(hit.bx, hit.by, hit.bz))
        color = shade_voxel_hit(
            mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
            hit.block, hit.nx, hit.ny, hit.nz,
            hit_point[0], hit_point[1], hit_point[2],
            lighting.brightness[world], lighting.ambient[world],
            lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
            lighting_mode,
        )
        write_opaque_pixel(frame.rgba, world, py, px, color)
        frame.depth[world, py, px, 0] = hit.distance
        write_pixel_hit_coords_no_face(frame, world, py, px, hit.block, hit.bx, hit.by, hit.bz)
    else:
        if frame.front_transparent_block.shape[0] > 0:
            frame.front_transparent_block[world, py, px] = wp.uint8(0)
        write_background_pixel(frame, world, py, px, lighting.sky_srgb_r[world], lighting.sky_srgb_g[world], lighting.sky_srgb_b[world])


@wp.func
def shade_window_pixel_with_hit_face(
    world: int,
    py: int,
    px: int,
    window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
    lighting_mode: int,
) -> None:
    direction = compute_camera_ray_direction(camera, world, py, px, render_width, render_height, camera_plane_w, camera_plane_h)
    eye = wp.vec3(camera.eye[world, 0], camera.eye[world, 1], camera.eye[world, 2])
    hit = raycast_for_render(
        window,
        world,
        eye,
        direction,
        shape,
    )

    if hit.valid != 0:
        dt = lookup_block_drawtype(mrt.drawtype, hit.block)

        if dt == DRAWTYPE_NODEBOX or dt == DRAWTYPE_XCROSS:
            if frame.front_transparent_block.shape[0] > 0:
                frame.front_transparent_block[world, py, px] = wp.uint8(0)
            write_deferred_shape_sentinel_pixel(
                frame, world, py, px,
                hit.block, hit.bx, hit.by, hit.bz,
                compute_face_dir(hit.nx, hit.ny, hit.nz),
                hit.exit_distance,
            )
            return

        if dt == DRAWTYPE_TRANSPARENT:
            if frame.front_transparent_block.shape[0] > 0:
                frame.front_transparent_block[world, py, px] = wp.uint8(hit.block)
            alpha = lookup_block_alpha(mrt.block_alpha, hit.block)
            water_hp = ray_hit_position_in_cell(eye, direction, hit.distance, grid_coord(hit.bx, hit.by, hit.bz))
            water_color = shade_voxel_hit(
                mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
                hit.block, hit.nx, hit.ny, hit.nz,
                water_hp[0], water_hp[1], water_hp[2],
                lighting.brightness[world], lighting.ambient[world],
                lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                lighting_mode,
            )
            behind_hit = raycast_resume_next_nontransparent(
                window, world, eye, direction, shape, mrt.drawtype,
                hit.exit_distance + RAY_WORLD_ENTRY_EPS,
            )
            if behind_hit.valid != 0:
                behind_dt = lookup_block_drawtype(mrt.drawtype, behind_hit.block)
                if behind_dt == DRAWTYPE_XCROSS or behind_dt == DRAWTYPE_NODEBOX:
                    write_deferred_shape_sentinel_over_water_no_face(
                        frame, world, py, px,
                        behind_hit.block, behind_hit.bx, behind_hit.by, behind_hit.bz,
                        behind_hit.exit_distance,
                        water_color,
                        alpha,
                        hit.distance,
                    )
                    return
                hp = ray_hit_position_in_cell(eye, direction, behind_hit.distance, grid_coord(behind_hit.bx, behind_hit.by, behind_hit.bz))
                behind_color = shade_voxel_hit(
                    mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
                    behind_hit.block, behind_hit.nx, behind_hit.ny, behind_hit.nz,
                    hp[0], hp[1], hp[2],
                    lighting.brightness[world], lighting.ambient[world],
                    lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                    lighting_mode,
                )
                final_color = wp.vec3(
                    water_color[0] * alpha + behind_color[0] * (1.0 - alpha),
                    water_color[1] * alpha + behind_color[1] * (1.0 - alpha),
                    water_color[2] * alpha + behind_color[2] * (1.0 - alpha),
                )
                write_opaque_pixel(frame.rgba, world, py, px, final_color)
                frame.depth[world, py, px, 0] = behind_hit.distance
                write_pixel_hit_coords(
                    frame, world, py, px,
                    behind_hit.block, behind_hit.bx, behind_hit.by, behind_hit.bz,
                    compute_face_dir(behind_hit.nx, behind_hit.ny, behind_hit.nz),
                )
            else:
                write_opaque_pixel(frame.rgba, world, py, px, water_color)
                frame.depth[world, py, px, 0] = hit.distance
                write_pixel_hit_coords(
                    frame, world, py, px,
                    hit.block, hit.bx, hit.by, hit.bz,
                    compute_face_dir(hit.nx, hit.ny, hit.nz),
                )
            return

        if frame.front_transparent_block.shape[0] > 0:
            frame.front_transparent_block[world, py, px] = wp.uint8(0)
        hit_point = ray_hit_position_in_cell(eye, direction, hit.distance, grid_coord(hit.bx, hit.by, hit.bz))
        color = shade_voxel_hit(
            mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
            hit.block, hit.nx, hit.ny, hit.nz,
            hit_point[0], hit_point[1], hit_point[2],
            lighting.brightness[world], lighting.ambient[world],
            lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
            lighting_mode,
        )
        write_opaque_pixel(frame.rgba, world, py, px, color)
        frame.depth[world, py, px, 0] = hit.distance
        write_pixel_hit_coords(
            frame, world, py, px,
            hit.block, hit.bx, hit.by, hit.bz,
            compute_face_dir(hit.nx, hit.ny, hit.nz),
        )
    else:
        if frame.front_transparent_block.shape[0] > 0:
            frame.front_transparent_block[world, py, px] = wp.uint8(0)
        write_background_pixel(frame, world, py, px, lighting.sky_srgb_r[world], lighting.sky_srgb_g[world], lighting.sky_srgb_b[world])




# Each selected world gets `lanes_per_world` threads that stride over its
# pixels. A world whose main pass wrote no deferred-shape sentinel returns at
# once on the GPU, so cube-only frames need no host-side compaction. The host
# sizes the lanes so one launch keeps about DEFERRED_SHAPE_THREADS_PER_LAUNCH
# threads in flight: few worlds get many lanes, because slab-heavy frames send
# most pixels through long nodebox and see-through chains; many worlds get
# fewer, so frames without shapes do not pay for a full-frame launch.
DEFERRED_SHAPE_THREADS_PER_LAUNCH = 1 << 20


@wp.kernel
def resolve_deferred_shape_pixels_kernel(
    world_indices: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
    lanes_per_world: int,
):
    world_slot, lane = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    if frame.deferred_shape_world[world] == 0:
        return
    for pixel in range(lane, render_width * render_height, lanes_per_world):
        resolve_deferred_shape_pixel(
            window, mrt, camera, frame, world, pixel // render_width, pixel % render_width,
            render_width, render_height, shape, camera_plane_w, camera_plane_h, lighting, LIGHTING_MODE_LIT,
        )


@wp.kernel
def resolve_deferred_shape_pixels_unlit_kernel(
    world_indices: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
    lanes_per_world: int,
):
    world_slot, lane = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    if frame.deferred_shape_world[world] == 0:
        return
    for pixel in range(lane, render_width * render_height, lanes_per_world):
        resolve_deferred_shape_pixel(
            window, mrt, camera, frame, world, pixel // render_width, pixel % render_width,
            render_width, render_height, shape, camera_plane_w, camera_plane_h, lighting, LIGHTING_MODE_UNLIT,
        )


@wp.kernel
def resolve_deferred_shape_pixels_with_hit_face_kernel(
    world_indices: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
    lanes_per_world: int,
):
    world_slot, lane = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    if frame.deferred_shape_world[world] == 0:
        return
    for pixel in range(lane, render_width * render_height, lanes_per_world):
        resolve_deferred_shape_pixel_with_hit_face(
            window, mrt, camera, frame, world, pixel // render_width, pixel % render_width,
            render_width, render_height, shape, camera_plane_w, camera_plane_h, lighting, LIGHTING_MODE_LIT,
        )


@wp.kernel
def resolve_deferred_shape_pixels_with_hit_face_unlit_kernel(
    world_indices: wp.array(dtype=wp.int32),
    window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
    lanes_per_world: int,
):
    world_slot, lane = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    if frame.deferred_shape_world[world] == 0:
        return
    for pixel in range(lane, render_width * render_height, lanes_per_world):
        resolve_deferred_shape_pixel_with_hit_face(
            window, mrt, camera, frame, world, pixel // render_width, pixel % render_width,
            render_width, render_height, shape, camera_plane_w, camera_plane_h, lighting, LIGHTING_MODE_UNLIT,
        )


@wp.func
def deferred_shape_chain_limit(shape: GridShape) -> int:
    # A grid ray crosses at most x + y + z cell boundaries inside the window,
    # so it visits at most that many cells after its first one.
    return shape.x + shape.y + shape.z + 1


@wp.func
def resolve_deferred_shape_pixel(
    window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    world: int,
    py: int,
    px: int,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
    lighting_mode: int,
) -> None:
    sentinel = float(frame.depth[world, py, px, 0])
    if sentinel > DEFERRED_SHAPE_DEPTH_SENTINEL:
        return

    block = int(frame.hit_block[world, py, px, 0])
    bx = int(frame.hit_block[world, py, px, 1])
    by = int(frame.hit_block[world, py, px, 2])
    bz = int(frame.hit_block[world, py, px, 3])
    direction = compute_camera_ray_direction(camera, world, py, px, render_width, render_height, camera_plane_w, camera_plane_h)
    eye = wp.vec3(camera.eye[world, 0], camera.eye[world, 1], camera.eye[world, 2])
    front_alpha = float(frame.rgba[world, py, px, 3]) / 255.0
    has_front_water = 1 if front_alpha > 0.0 else 0
    water_color = wp.vec3(
        float(frame.rgba[world, py, px, 0]) / 255.0,
        float(frame.rgba[world, py, px, 1]) / 255.0,
        float(frame.rgba[world, py, px, 2]) / 255.0,
    )

    cur_block = block
    cur_bx = bx
    cur_by = by
    cur_bz = bz
    resume_dist = frame.exit_distance[world, py, px, 0] + RAY_WORLD_ENTRY_EPS

    # Every pass either finishes the pixel or resumes strictly beyond the
    # current cell, so the chain can visit no more cells than one ray crosses
    # in the window. Leaving the loop therefore means the ray left the window;
    # a smaller fixed budget would drop opaque geometry behind long chains of
    # alpha-cut plants or nodebox misses.
    for _chain in range(deferred_shape_chain_limit(shape)):
        cur_dt = lookup_block_drawtype(mrt.drawtype, cur_block)

        if cur_dt == DRAWTYPE_XCROSS:
            flower_hit = trace_xcross_surface(
                eye, direction,
                cur_block, cur_bx, cur_by, cur_bz,
                mrt.xcross_texture_index, mrt.xcross_texture_atlas, mrt.num_xcross_textures,
            )
            if flower_hit.valid != 0:
                self_em = wp.float(mrt.light_emission[cur_block]) / float(MAX_LIGHT_LEVEL)
                color = shade_xcross_hit(
                    mrt.xcross_texture_atlas, mrt.xcross_texture_index, mrt.num_xcross_textures,
                    cur_block, flower_hit,
                    lighting.brightness[world],
                    lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                    self_em,
                    lighting_mode,
                )
                if has_front_water != 0:
                    color = wp.vec3(
                        water_color[0] * front_alpha + color[0] * (1.0 - front_alpha),
                        water_color[1] * front_alpha + color[1] * (1.0 - front_alpha),
                        water_color[2] * front_alpha + color[2] * (1.0 - front_alpha),
                    )
                write_opaque_pixel(frame.rgba, world, py, px, color)
                frame.depth[world, py, px, 0] = wp.float32(flower_hit.distance)
                write_pixel_hit_coords_no_face(frame, world, py, px, cur_block, cur_bx, cur_by, cur_bz)
                return
        elif cur_dt == DRAWTYPE_NODEBOX:
            a_min_x = mrt.aabb_min[cur_block, 0]
            a_min_y = mrt.aabb_min[cur_block, 1]
            a_min_z = mrt.aabb_min[cur_block, 2]
            a_max_x = mrt.aabb_max[cur_block, 0]
            a_max_y = mrt.aabb_max[cur_block, 1]
            a_max_z = mrt.aabb_max[cur_block, 2]
            aabb = intersect_ray_cell_aabb(
                eye, direction, cur_bx, cur_by, cur_bz,
                a_min_x, a_min_y, a_min_z,
                a_max_x, a_max_y, a_max_z,
            )
            if aabb.valid != 0:
                hp = ray_hit_position_in_cell(eye, direction, aabb.distance, grid_coord(cur_bx, cur_by, cur_bz))
                inv_dx = 1.0 / (a_max_x - a_min_x)
                inv_dy = 1.0 / (a_max_y - a_min_y)
                inv_dz = 1.0 / (a_max_z - a_min_z)
                rx = (hp[0] - a_min_x) * inv_dx
                ry = (hp[1] - a_min_y) * inv_dy
                rz = (hp[2] - a_min_z) * inv_dz
                color = shade_voxel_hit(
                    mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
                    cur_block, aabb.nx, aabb.ny, aabb.nz,
                    rx, ry, rz,
                    lighting.brightness[world], lighting.ambient[world],
                    lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                    lighting_mode,
                )
                if has_front_water != 0:
                    color = wp.vec3(
                        water_color[0] * front_alpha + color[0] * (1.0 - front_alpha),
                        water_color[1] * front_alpha + color[1] * (1.0 - front_alpha),
                        water_color[2] * front_alpha + color[2] * (1.0 - front_alpha),
                    )
                write_opaque_pixel(frame.rgba, world, py, px, color)
                frame.depth[world, py, px, 0] = wp.float32(aabb.distance)
                write_pixel_hit_coords_no_face(frame, world, py, px, cur_block, cur_bx, cur_by, cur_bz)
                return

        next_hit = raycast_resume_next_block(
            window, world, eye, direction, shape,
            resume_dist,
        )
        if next_hit.valid == 0:
            break

        next_dt = lookup_block_drawtype(mrt.drawtype, next_hit.block)
        if next_dt == DRAWTYPE_TRANSPARENT:
            cube_alpha = lookup_block_alpha(mrt.block_alpha, next_hit.block)
            hit_point = ray_hit_position_in_cell(eye, direction, next_hit.distance, grid_coord(next_hit.bx, next_hit.by, next_hit.bz))
            cube_color = shade_voxel_hit(
                mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
                next_hit.block, next_hit.nx, next_hit.ny, next_hit.nz,
                hit_point[0], hit_point[1], hit_point[2],
                lighting.brightness[world], lighting.ambient[world],
                lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                lighting_mode,
            )
            opaque_hit = raycast_resume_next_opaque(
                window, world, eye, direction, shape, mrt.drawtype,
                next_hit.exit_distance + RAY_WORLD_ENTRY_EPS,
            )
            if opaque_hit.valid != 0:
                ohp = ray_hit_position_in_cell(eye, direction, opaque_hit.distance, grid_coord(opaque_hit.bx, opaque_hit.by, opaque_hit.bz))
                behind_color = shade_voxel_hit(
                    mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
                    opaque_hit.block, opaque_hit.nx, opaque_hit.ny, opaque_hit.nz,
                    ohp[0], ohp[1], ohp[2],
                    lighting.brightness[world], lighting.ambient[world],
                    lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                    lighting_mode,
                )
                cube_color = wp.vec3(
                    cube_color[0] * cube_alpha + behind_color[0] * (1.0 - cube_alpha),
                    cube_color[1] * cube_alpha + behind_color[1] * (1.0 - cube_alpha),
                    cube_color[2] * cube_alpha + behind_color[2] * (1.0 - cube_alpha),
                )
                if has_front_water != 0:
                    cube_color = wp.vec3(
                        water_color[0] * front_alpha + cube_color[0] * (1.0 - front_alpha),
                        water_color[1] * front_alpha + cube_color[1] * (1.0 - front_alpha),
                        water_color[2] * front_alpha + cube_color[2] * (1.0 - front_alpha),
                    )
                write_opaque_pixel(frame.rgba, world, py, px, cube_color)
                frame.depth[world, py, px, 0] = wp.float32(opaque_hit.distance)
                write_pixel_hit_coords_no_face(frame, world, py, px, opaque_hit.block, opaque_hit.bx, opaque_hit.by, opaque_hit.bz)
            else:
                if has_front_water != 0:
                    cube_color = wp.vec3(
                        water_color[0] * front_alpha + cube_color[0] * (1.0 - front_alpha),
                        water_color[1] * front_alpha + cube_color[1] * (1.0 - front_alpha),
                        water_color[2] * front_alpha + cube_color[2] * (1.0 - front_alpha),
                    )
                write_opaque_pixel(frame.rgba, world, py, px, cube_color)
                frame.depth[world, py, px, 0] = wp.float32(next_hit.distance)
                write_pixel_hit_coords_no_face(frame, world, py, px, next_hit.block, next_hit.bx, next_hit.by, next_hit.bz)
            return

        if next_dt == DRAWTYPE_XCROSS or next_dt == DRAWTYPE_NODEBOX:
            cur_block = next_hit.block
            cur_bx = next_hit.bx
            cur_by = next_hit.by
            cur_bz = next_hit.bz
            resume_dist = next_hit.exit_distance + RAY_WORLD_ENTRY_EPS
            continue

        hit_point = ray_hit_position_in_cell(eye, direction, next_hit.distance, grid_coord(next_hit.bx, next_hit.by, next_hit.bz))
        color = shade_voxel_hit(
            mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
            next_hit.block, next_hit.nx, next_hit.ny, next_hit.nz,
            hit_point[0], hit_point[1], hit_point[2],
            lighting.brightness[world], lighting.ambient[world],
            lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
            lighting_mode,
        )
        if has_front_water != 0:
            color = wp.vec3(
                water_color[0] * front_alpha + color[0] * (1.0 - front_alpha),
                water_color[1] * front_alpha + color[1] * (1.0 - front_alpha),
                water_color[2] * front_alpha + color[2] * (1.0 - front_alpha),
            )
        write_opaque_pixel(frame.rgba, world, py, px, color)
        frame.depth[world, py, px, 0] = wp.float32(next_hit.distance)
        write_pixel_hit_coords_no_face(frame, world, py, px, next_hit.block, next_hit.bx, next_hit.by, next_hit.bz)
        return

    if has_front_water != 0:
        # Nothing stands behind the water: record the water itself as the
        # surface, as the primary pass does. A miss depth let the sky and far
        # passes paint over it.
        water_distance = DEFERRED_SHAPE_DEPTH_SENTINEL - sentinel
        water = front_water_cell(window, mrt.drawtype, world, shape, eye, direction, water_distance)
        write_opaque_pixel(frame.rgba, world, py, px, water_color)
        frame.depth[world, py, px, 0] = wp.float32(water_distance)
        write_pixel_hit_coords_no_face(frame, world, py, px, water[0], water[1], water[2], water[3])
        return
    write_background_pixel(frame, world, py, px, lighting.sky_srgb_r[world], lighting.sky_srgb_g[world], lighting.sky_srgb_b[world])


@wp.func
def resolve_deferred_shape_pixel_with_hit_face(
    window: WindowVoxelView,
    mrt: MaterialRenderTables,
    camera: CameraBasis,
    frame: FrameTargets,
    world: int,
    py: int,
    px: int,
    render_width: int,
    render_height: int,
    shape: GridShape,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
    lighting_mode: int,
) -> None:
    sentinel = float(frame.depth[world, py, px, 0])
    if sentinel > DEFERRED_SHAPE_DEPTH_SENTINEL:
        return

    block = int(frame.hit_block[world, py, px, 0])
    bx = int(frame.hit_block[world, py, px, 1])
    by = int(frame.hit_block[world, py, px, 2])
    bz = int(frame.hit_block[world, py, px, 3])
    direction = compute_camera_ray_direction(camera, world, py, px, render_width, render_height, camera_plane_w, camera_plane_h)
    eye = wp.vec3(camera.eye[world, 0], camera.eye[world, 1], camera.eye[world, 2])
    front_alpha = float(frame.rgba[world, py, px, 3]) / 255.0
    has_front_water = 1 if front_alpha > 0.0 else 0
    water_color = wp.vec3(
        float(frame.rgba[world, py, px, 0]) / 255.0,
        float(frame.rgba[world, py, px, 1]) / 255.0,
        float(frame.rgba[world, py, px, 2]) / 255.0,
    )

    cur_block = block
    cur_bx = bx
    cur_by = by
    cur_bz = bz
    resume_dist = frame.exit_distance[world, py, px, 0] + RAY_WORLD_ENTRY_EPS

    # Every pass either finishes the pixel or resumes strictly beyond the
    # current cell, so the chain can visit no more cells than one ray crosses
    # in the window. Leaving the loop therefore means the ray left the window;
    # a smaller fixed budget would drop opaque geometry behind long chains of
    # alpha-cut plants or nodebox misses.
    for _chain in range(deferred_shape_chain_limit(shape)):
        cur_dt = lookup_block_drawtype(mrt.drawtype, cur_block)

        if cur_dt == DRAWTYPE_XCROSS:
            flower_hit = trace_xcross_surface(
                eye, direction,
                cur_block, cur_bx, cur_by, cur_bz,
                mrt.xcross_texture_index, mrt.xcross_texture_atlas, mrt.num_xcross_textures,
            )
            if flower_hit.valid != 0:
                self_em = wp.float(mrt.light_emission[cur_block]) / float(MAX_LIGHT_LEVEL)
                color = shade_xcross_hit(
                    mrt.xcross_texture_atlas, mrt.xcross_texture_index, mrt.num_xcross_textures,
                    cur_block, flower_hit,
                    lighting.brightness[world],
                    lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                    self_em,
                    lighting_mode,
                )
                if has_front_water != 0:
                    color = wp.vec3(
                        water_color[0] * front_alpha + color[0] * (1.0 - front_alpha),
                        water_color[1] * front_alpha + color[1] * (1.0 - front_alpha),
                        water_color[2] * front_alpha + color[2] * (1.0 - front_alpha),
                    )
                write_opaque_pixel(frame.rgba, world, py, px, color)
                frame.depth[world, py, px, 0] = wp.float32(flower_hit.distance)
                write_pixel_hit_coords(
                    frame, world, py, px,
                    cur_block, cur_bx, cur_by, cur_bz,
                    compute_face_dir(flower_hit.nx, flower_hit.ny, flower_hit.nz),
                )
                return
        elif cur_dt == DRAWTYPE_NODEBOX:
            a_min_x = mrt.aabb_min[cur_block, 0]
            a_min_y = mrt.aabb_min[cur_block, 1]
            a_min_z = mrt.aabb_min[cur_block, 2]
            a_max_x = mrt.aabb_max[cur_block, 0]
            a_max_y = mrt.aabb_max[cur_block, 1]
            a_max_z = mrt.aabb_max[cur_block, 2]
            aabb = intersect_ray_cell_aabb(
                eye, direction, cur_bx, cur_by, cur_bz,
                a_min_x, a_min_y, a_min_z,
                a_max_x, a_max_y, a_max_z,
            )
            if aabb.valid != 0:
                hp = ray_hit_position_in_cell(eye, direction, aabb.distance, grid_coord(cur_bx, cur_by, cur_bz))
                inv_dx = 1.0 / (a_max_x - a_min_x)
                inv_dy = 1.0 / (a_max_y - a_min_y)
                inv_dz = 1.0 / (a_max_z - a_min_z)
                rx = (hp[0] - a_min_x) * inv_dx
                ry = (hp[1] - a_min_y) * inv_dy
                rz = (hp[2] - a_min_z) * inv_dz
                color = shade_voxel_hit(
                    mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
                    cur_block, aabb.nx, aabb.ny, aabb.nz,
                    rx, ry, rz,
                    lighting.brightness[world], lighting.ambient[world],
                    lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                    lighting_mode,
                )
                if has_front_water != 0:
                    color = wp.vec3(
                        water_color[0] * front_alpha + color[0] * (1.0 - front_alpha),
                        water_color[1] * front_alpha + color[1] * (1.0 - front_alpha),
                        water_color[2] * front_alpha + color[2] * (1.0 - front_alpha),
                    )
                write_opaque_pixel(frame.rgba, world, py, px, color)
                frame.depth[world, py, px, 0] = wp.float32(aabb.distance)
                write_pixel_hit_coords(
                    frame, world, py, px,
                    cur_block, cur_bx, cur_by, cur_bz,
                    compute_face_dir(aabb.nx, aabb.ny, aabb.nz),
                )
                return

        next_hit = raycast_resume_next_block(
            window, world, eye, direction, shape,
            resume_dist,
        )
        if next_hit.valid == 0:
            break

        next_dt = lookup_block_drawtype(mrt.drawtype, next_hit.block)
        if next_dt == DRAWTYPE_TRANSPARENT:
            cube_alpha = lookup_block_alpha(mrt.block_alpha, next_hit.block)
            hit_point = ray_hit_position_in_cell(eye, direction, next_hit.distance, grid_coord(next_hit.bx, next_hit.by, next_hit.bz))
            cube_color = shade_voxel_hit(
                mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
                next_hit.block, next_hit.nx, next_hit.ny, next_hit.nz,
                hit_point[0], hit_point[1], hit_point[2],
                lighting.brightness[world], lighting.ambient[world],
                lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                lighting_mode,
            )
            opaque_hit = raycast_resume_next_opaque(
                window, world, eye, direction, shape, mrt.drawtype,
                next_hit.exit_distance + RAY_WORLD_ENTRY_EPS,
            )
            if opaque_hit.valid != 0:
                ohp = ray_hit_position_in_cell(eye, direction, opaque_hit.distance, grid_coord(opaque_hit.bx, opaque_hit.by, opaque_hit.bz))
                behind_color = shade_voxel_hit(
                    mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
                    opaque_hit.block, opaque_hit.nx, opaque_hit.ny, opaque_hit.nz,
                    ohp[0], ohp[1], ohp[2],
                    lighting.brightness[world], lighting.ambient[world],
                    lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
                    lighting_mode,
                )
                cube_color = wp.vec3(
                    cube_color[0] * cube_alpha + behind_color[0] * (1.0 - cube_alpha),
                    cube_color[1] * cube_alpha + behind_color[1] * (1.0 - cube_alpha),
                    cube_color[2] * cube_alpha + behind_color[2] * (1.0 - cube_alpha),
                )
                if has_front_water != 0:
                    cube_color = wp.vec3(
                        water_color[0] * front_alpha + cube_color[0] * (1.0 - front_alpha),
                        water_color[1] * front_alpha + cube_color[1] * (1.0 - front_alpha),
                        water_color[2] * front_alpha + cube_color[2] * (1.0 - front_alpha),
                    )
                write_opaque_pixel(frame.rgba, world, py, px, cube_color)
                frame.depth[world, py, px, 0] = wp.float32(opaque_hit.distance)
                write_pixel_hit_coords(
                    frame, world, py, px,
                    opaque_hit.block, opaque_hit.bx, opaque_hit.by, opaque_hit.bz,
                    compute_face_dir(opaque_hit.nx, opaque_hit.ny, opaque_hit.nz),
                )
            else:
                if has_front_water != 0:
                    cube_color = wp.vec3(
                        water_color[0] * front_alpha + cube_color[0] * (1.0 - front_alpha),
                        water_color[1] * front_alpha + cube_color[1] * (1.0 - front_alpha),
                        water_color[2] * front_alpha + cube_color[2] * (1.0 - front_alpha),
                    )
                write_opaque_pixel(frame.rgba, world, py, px, cube_color)
                frame.depth[world, py, px, 0] = wp.float32(next_hit.distance)
                write_pixel_hit_coords(
                    frame, world, py, px,
                    next_hit.block, next_hit.bx, next_hit.by, next_hit.bz,
                    compute_face_dir(next_hit.nx, next_hit.ny, next_hit.nz),
                )
            return

        if next_dt == DRAWTYPE_XCROSS or next_dt == DRAWTYPE_NODEBOX:
            cur_block = next_hit.block
            cur_bx = next_hit.bx
            cur_by = next_hit.by
            cur_bz = next_hit.bz
            resume_dist = next_hit.exit_distance + RAY_WORLD_ENTRY_EPS
            continue

        hit_point = ray_hit_position_in_cell(eye, direction, next_hit.distance, grid_coord(next_hit.bx, next_hit.by, next_hit.bz))
        color = shade_voxel_hit(
            mrt.texture_atlas, mrt.face_texture_index, mrt.num_textures,
            next_hit.block, next_hit.nx, next_hit.ny, next_hit.nz,
            hit_point[0], hit_point[1], hit_point[2],
            lighting.brightness[world], lighting.ambient[world],
            lighting.tint_r[world], lighting.tint_g[world], lighting.tint_b[world],
            lighting_mode,
        )
        if has_front_water != 0:
            color = wp.vec3(
                water_color[0] * front_alpha + color[0] * (1.0 - front_alpha),
                water_color[1] * front_alpha + color[1] * (1.0 - front_alpha),
                water_color[2] * front_alpha + color[2] * (1.0 - front_alpha),
            )
        write_opaque_pixel(frame.rgba, world, py, px, color)
        frame.depth[world, py, px, 0] = wp.float32(next_hit.distance)
        write_pixel_hit_coords(
            frame, world, py, px,
            next_hit.block, next_hit.bx, next_hit.by, next_hit.bz,
            compute_face_dir(next_hit.nx, next_hit.ny, next_hit.nz),
        )
        return

    if has_front_water != 0:
        # As above: the water is the surface when nothing stands behind it.
        water_distance = DEFERRED_SHAPE_DEPTH_SENTINEL - sentinel
        water = front_water_cell(window, mrt.drawtype, world, shape, eye, direction, water_distance)
        # The primary pass gives a hit in the eye's own cell the default
        # normal; any other entry is the face just behind the entry point.
        water_normal = make_default_world_entry_normal()
        if water_distance > 0.0:
            water_normal = infer_resume_entry_normal(
                eye + direction * water_distance, direction, water[1], water[2], water[3], water_normal,
            )
        write_opaque_pixel(frame.rgba, world, py, px, water_color)
        frame.depth[world, py, px, 0] = wp.float32(water_distance)
        write_pixel_hit_coords(
            frame, world, py, px, water[0], water[1], water[2], water[3],
            compute_face_dir(water_normal[0], water_normal[1], water_normal[2]),
        )
        return
    write_background_pixel(frame, world, py, px, lighting.sky_srgb_r[world], lighting.sky_srgb_g[world], lighting.sky_srgb_b[world])



# The transparent cell the ray enters at `distance`: block id and cell. A point
# a fixed step past the entry can already lie beyond a cell the ray only
# clips at a corner, so this walks the step down towards the entry and keeps
# the last transparent cell it passes, which is the one the ray entered.
#
# A clip narrower than float32 resolves at the cell's coordinates (under about
# 5e-7 near x = 8) leaves no sample inside the cell: longer steps land in the
# cell after it and shorter ones round onto the entry, in the cell before. The
# cell is then the transparent one nearest the entry point among the eight
# around it.
#
# Below that resolution the entry point cannot tell apart the cells that meet
# at the clipped corner, so a transparent cell beside or just past the water's
# (in a body of water, another water cell) can be reported instead: still
# water, but lit and faced from that cell. Only the primary pass's march knows
# which cell it entered. Marching again would settle it, but a second DDA in
# this kernel cost Globo about 1% of throughput though that path rarely ran.
@wp.func
def front_water_cell(
    window: WindowVoxelView,
    drawtype: wp.array(dtype=wp.uint8),
    world: int,
    shape: GridShape,
    eye: wp.vec3,
    direction: wp.vec3,
    distance: float,
) -> wp.vec4i:
    found = wp.vec4i(0, 0, 0, 0)
    step = float(RAY_WORLD_ENTRY_EPS)
    for _ in range(24):
        point = eye + direction * (distance + step)
        cell = grid_coord(int(wp.floor(point[0])), int(wp.floor(point[1])), int(wp.floor(point[2])))
        block = get_block_by_window_coords(window, world, cell, shape)
        if lookup_block_drawtype(drawtype, block) == DRAWTYPE_TRANSPARENT:
            found = wp.vec4i(block, cell.x, cell.y, cell.z)
        step = step * 0.5
    if found[0] != 0:
        return found

    entry = eye + direction * distance
    reach = float(RAY_WORLD_ENTRY_EPS)
    nearest_gap = float(1.0e30)
    for corner in range(8):
        offset_x = reach
        if corner & 1 == 0:
            offset_x = -reach
        offset_y = reach
        if corner & 2 == 0:
            offset_y = -reach
        offset_z = reach
        if corner & 4 == 0:
            offset_z = -reach
        cell = grid_coord(
            int(wp.floor(entry[0] + offset_x)),
            int(wp.floor(entry[1] + offset_y)),
            int(wp.floor(entry[2] + offset_z)),
        )
        block = get_block_by_window_coords(window, world, cell, shape)
        if lookup_block_drawtype(drawtype, block) == DRAWTYPE_TRANSPARENT:
            # How far the entry point lies outside this cell (0 inside it).
            gap = wp.max(
                wp.max(wp.max(float(cell.x) - entry[0], entry[0] - float(cell.x + 1)),
                       wp.max(float(cell.y) - entry[1], entry[1] - float(cell.y + 1))),
                wp.max(float(cell.z) - entry[2], entry[2] - float(cell.z + 1)),
            )
            if gap < nearest_gap:
                nearest_gap = gap
                found = wp.vec4i(block, cell.x, cell.y, cell.z)
    return found


@wp.func
def shade_voxel_hit(
    texture_atlas: wp.Texture2D,
    face_texture_index: wp.array2d(dtype=wp.int32),
    num_textures: int,
    block: int,
    nx: float,
    ny: float,
    nz: float,
    hit_x: float,
    hit_y: float,
    hit_z: float,
    brightness: float,
    ambient: float,
    tint_r: float,
    tint_g: float,
    tint_b: float,
    lighting_mode: int,
) -> wp.vec3:
    face_dir = compute_face_dir(nx, ny, nz)
    tex_id = lookup_face_texture_id(face_texture_index, block, face_dir)
    uv = compute_hit_uv(hit_x, hit_y, hit_z, face_dir)
    sampled = sample_texture_atlas(texture_atlas, num_textures, tex_id, uv[0], uv[1])
    if lighting_mode == LIGHTING_MODE_UNLIT:
        return wp.vec3(sampled[0], sampled[1], sampled[2])
    base = srgb_to_linear_vec(wp.vec3(sampled[0], sampled[1], sampled[2]))

    normal = wp.vec3(nx, ny, nz)
    key_dir = wp.vec3(KEY_LIGHT_DIR_X, KEY_LIGHT_DIR_Y, KEY_LIGHT_DIR_Z)
    fill_dir = wp.vec3(FILL_LIGHT_DIR_X, FILL_LIGHT_DIR_Y, FILL_LIGHT_DIR_Z)
    key_rgb = wp.vec3(KEY_LIGHT_RGB_LINEAR_R, KEY_LIGHT_RGB_LINEAR_G, KEY_LIGHT_RGB_LINEAR_B)
    fill_rgb = wp.vec3(FILL_LIGHT_RGB_LINEAR_R, FILL_LIGHT_RGB_LINEAR_G, FILL_LIGHT_RGB_LINEAR_B)
    key_ndotl = wp.max(0.0, wp.dot(normal, -key_dir))
    fill_ndotl = wp.max(0.0, wp.dot(normal, -fill_dir))
    total_light = wp.vec3(
        key_rgb[0] * KEY_LIGHT_INTENSITY * key_ndotl + fill_rgb[0] * FILL_LIGHT_INTENSITY * fill_ndotl,
        key_rgb[1] * KEY_LIGHT_INTENSITY * key_ndotl + fill_rgb[1] * FILL_LIGHT_INTENSITY * fill_ndotl,
        key_rgb[2] * KEY_LIGHT_INTENSITY * key_ndotl + fill_rgb[2] * FILL_LIGHT_INTENSITY * fill_ndotl,
    )
    sun_r = base[0] * (total_light[0] * brightness + ambient) * tint_r
    sun_g = base[1] * (total_light[1] * brightness + ambient) * tint_g
    sun_b = base[2] * (total_light[2] * brightness + ambient) * tint_b
    lit = wp.vec3(sun_r, sun_g, sun_b)
    lit = linear_to_srgb_vec(lit)
    return wp.vec3(clamp01(lit[0]), clamp01(lit[1]), clamp01(lit[2]))


@wp.func
def shade_xcross_hit(
    xcross_texture_atlas: wp.Texture2D,
    xcross_texture_index: wp.array(dtype=wp.int32),
    num_xcross_textures: int,
    block: int,
    hit: XCrossHit,
    brightness: float,
    tint_r: float,
    tint_g: float,
    tint_b: float,
    self_emission: float,
    lighting_mode: int,
) -> wp.vec3:
    tex_id = lookup_xcross_texture_id(xcross_texture_index, block)
    sampled = sample_texture_atlas(xcross_texture_atlas, num_xcross_textures, tex_id, hit.u, hit.v)
    if lighting_mode == LIGHTING_MODE_UNLIT:
        return wp.vec3(sampled[0], sampled[1], sampled[2])
    sun_r = sampled[0] * brightness * tint_r
    sun_g = sampled[1] * brightness * tint_g
    sun_b = sampled[2] * brightness * tint_b
    em_r = sampled[0] * self_emission
    em_g = sampled[1] * self_emission
    em_b = sampled[2] * self_emission
    return wp.vec3(clamp01(sun_r + em_r), clamp01(sun_g + em_g), clamp01(sun_b + em_b))


@wp.func
def write_opaque_pixel(
    rgba: wp.array4d(dtype=wp.uint8),
    world: int,
    py: int,
    px: int,
    color: wp.vec3,
) -> None:
    rgba[world, py, px, 0] = wp.uint8(color[0] * SRGB_8BIT_SCALE)
    rgba[world, py, px, 1] = wp.uint8(color[1] * SRGB_8BIT_SCALE)
    rgba[world, py, px, 2] = wp.uint8(color[2] * SRGB_8BIT_SCALE)
    rgba[world, py, px, 3] = wp.uint8(OPAQUE_ALPHA)


@wp.func
def write_background_pixel(frame: FrameTargets, world: int, py: int, px: int, sky_r: wp.uint8, sky_g: wp.uint8, sky_b: wp.uint8) -> None:
    frame.rgba[world, py, px, 0] = sky_r
    frame.rgba[world, py, px, 1] = sky_g
    frame.rgba[world, py, px, 2] = sky_b
    frame.rgba[world, py, px, 3] = wp.uint8(0)
    frame.depth[world, py, px, 0] = wp.float32(MISS_DEPTH)
    frame.hit_block[world, py, px, 0] = 0


@wp.func
def write_deferred_shape_sentinel_pixel(
    frame: FrameTargets,
    world: int,
    py: int,
    px: int,
    block: int,
    bx: int,
    by: int,
    bz: int,
    face_dir: int,
    exit_distance: float,
) -> None:
    frame.rgba[world, py, px, 0] = wp.uint8(0)
    frame.rgba[world, py, px, 1] = wp.uint8(0)
    frame.rgba[world, py, px, 2] = wp.uint8(0)
    frame.rgba[world, py, px, 3] = wp.uint8(0)
    frame.depth[world, py, px, 0] = wp.float32(DEFERRED_SHAPE_DEPTH_SENTINEL)
    frame.hit_block[world, py, px, 0] = block
    frame.hit_block[world, py, px, 1] = bx
    frame.hit_block[world, py, px, 2] = by
    frame.hit_block[world, py, px, 3] = bz
    frame.hit_face[world, py, px, 0] = face_dir
    frame.exit_distance[world, py, px, 0] = wp.float32(exit_distance)
    wp.atomic_max(frame.deferred_shape_world, world, 1)


@wp.func
def write_deferred_shape_sentinel_pixel_no_face(
    frame: FrameTargets,
    world: int,
    py: int,
    px: int,
    block: int,
    bx: int,
    by: int,
    bz: int,
    exit_distance: float,
) -> None:
    frame.rgba[world, py, px, 0] = wp.uint8(0)
    frame.rgba[world, py, px, 1] = wp.uint8(0)
    frame.rgba[world, py, px, 2] = wp.uint8(0)
    frame.rgba[world, py, px, 3] = wp.uint8(0)
    frame.depth[world, py, px, 0] = wp.float32(DEFERRED_SHAPE_DEPTH_SENTINEL)
    frame.hit_block[world, py, px, 0] = block
    frame.hit_block[world, py, px, 1] = bx
    frame.hit_block[world, py, px, 2] = by
    frame.hit_block[world, py, px, 3] = bz
    frame.exit_distance[world, py, px, 0] = wp.float32(exit_distance)
    wp.atomic_max(frame.deferred_shape_world, world, 1)


@wp.func
def write_deferred_shape_sentinel_over_water_no_face(
    frame: FrameTargets,
    world: int,
    py: int,
    px: int,
    block: int,
    bx: int,
    by: int,
    bz: int,
    exit_distance: float,
    water_color: wp.vec3,
    water_alpha: float,
    water_distance: float,
) -> None:
    frame.rgba[world, py, px, 0] = wp.uint8(wp.clamp(water_color[0] * 255.0, 0.0, 255.0))
    frame.rgba[world, py, px, 1] = wp.uint8(wp.clamp(water_color[1] * 255.0, 0.0, 255.0))
    frame.rgba[world, py, px, 2] = wp.uint8(wp.clamp(water_color[2] * 255.0, 0.0, 255.0))
    frame.rgba[world, py, px, 3] = wp.uint8(wp.clamp(water_alpha * 255.0, 0.0, 255.0))
    # The sentinel also carries the water's distance (see DEFERRED_SHAPE_DEPTH_SENTINEL).
    frame.depth[world, py, px, 0] = wp.float32(DEFERRED_SHAPE_DEPTH_SENTINEL - water_distance)
    frame.hit_block[world, py, px, 0] = block
    frame.hit_block[world, py, px, 1] = bx
    frame.hit_block[world, py, px, 2] = by
    frame.hit_block[world, py, px, 3] = bz
    frame.exit_distance[world, py, px, 0] = wp.float32(exit_distance)
    wp.atomic_max(frame.deferred_shape_world, world, 1)


@wp.func
def write_pixel_hit_coords(frame: FrameTargets, world: int, py: int, px: int, block: int, bx: int, by: int, bz: int, face_dir: int) -> None:
    frame.hit_block[world, py, px, 0] = block
    frame.hit_block[world, py, px, 1] = bx
    frame.hit_block[world, py, px, 2] = by
    frame.hit_block[world, py, px, 3] = bz
    frame.hit_face[world, py, px, 0] = face_dir


@wp.func
def write_pixel_hit_coords_no_face(frame: FrameTargets, world: int, py: int, px: int, block: int, bx: int, by: int, bz: int) -> None:
    frame.hit_block[world, py, px, 0] = block
    frame.hit_block[world, py, px, 1] = bx
    frame.hit_block[world, py, px, 2] = by
    frame.hit_block[world, py, px, 3] = bz


@wp.func
def linear_to_srgb_vec(color: wp.vec3) -> wp.vec3:
    return wp.vec3(
        linear_to_srgb_channel(color[0]),
        linear_to_srgb_channel(color[1]),
        linear_to_srgb_channel(color[2]),
    )


@wp.func
def srgb_to_linear_vec(color: wp.vec3) -> wp.vec3:
    return wp.vec3(
        srgb_to_linear_channel(color[0]),
        srgb_to_linear_channel(color[1]),
        srgb_to_linear_channel(color[2]),
    )


@wp.func
def linear_to_srgb_channel(color: float) -> float:
    if color <= 0.0031308:
        return 12.92 * color
    return 1.055 * wp.pow(color, 1.0 / 2.4) - 0.055


@wp.func
def srgb_to_linear_channel(color: float) -> float:
    if color <= 0.04045:
        return color / 12.92
    return wp.pow((color + 0.055) / 1.055, 2.4)


@wp.func
def lookup_face_texture_id(face_texture_index: wp.array2d(dtype=wp.int32), block: int, face_dir: int) -> int:
    if block < 0 or block >= FACE_COLOR_TABLE_SIZE:
        return 0
    return int(face_texture_index[block, face_dir])


@wp.func
def lookup_xcross_texture_id(xcross_texture_index: wp.array(dtype=wp.int32), block: int) -> int:
    if block < 0 or block >= FACE_COLOR_TABLE_SIZE:
        return -1
    return int(xcross_texture_index[block])


@wp.func
def lookup_block_drawtype(drawtype: wp.array(dtype=wp.uint8), block: int) -> int:
    if block < 0 or block >= FACE_COLOR_TABLE_SIZE:
        return 0
    return int(drawtype[block])


@wp.func
def lookup_block_alpha(block_alpha: wp.array(dtype=wp.float32), block: int) -> float:
    if block < 0 or block >= FACE_COLOR_TABLE_SIZE:
        return 1.0
    return block_alpha[block]


@wp.func
def sample_texture_atlas(
    texture_atlas: wp.Texture2D,
    num_textures: int,
    texture_id: int,
    u: float,
    v: float,
) -> wp.vec4f:
    clamped_u = clamp01(u)
    half_texel = 0.5 / wp.float(TEXTURE_SIZE)
    clamped_v = wp.max(half_texel, wp.min(clamp01(v), 1.0 - half_texel))
    atlas_v = (wp.float(texture_id) + clamped_v) / wp.float(num_textures)
    return wp.texture_sample(texture_atlas, wp.vec2f(clamped_u, atlas_v), dtype=wp.vec4f)


@wp.func
def compute_camera_ray_direction(
    camera: CameraBasis,
    world: int,
    py: int,
    px: int,
    render_width: int,
    render_height: int,
    camera_plane_w: float,
    camera_plane_h: float,
) -> wp.vec3:
    ndc_x = ((wp.float(px) + 0.5) / wp.float(render_width)) * 2.0 - 1.0
    ndc_y = ((wp.float(py) + 0.5) / wp.float(render_height)) * 2.0 - 1.0
    return normalize3(
        ndc_x * camera_plane_w * wp.vec3(camera.right[world, 0], camera.right[world, 1], camera.right[world, 2])
        + ndc_y * camera_plane_h * wp.vec3(camera.up[world, 0], camera.up[world, 1], camera.up[world, 2])
        + wp.vec3(camera.forward[world, 0], camera.forward[world, 1], camera.forward[world, 2])
    )


# Form texture coordinates inside the hit cell before adding the ray offset.
# Subtracting large world coordinates after forming the hit point loses bits
# and can choose another texel when the same world is viewed through a window.
@wp.func
def ray_hit_position_in_cell(origin: wp.vec3, direction: wp.vec3, distance: float, cell: GridCoord) -> wp.vec3:
    relative_origin = origin - wp.vec3(float(cell.x), float(cell.y), float(cell.z))
    return relative_origin + direction * distance


@wp.func
def compute_hit_uv(local_x: float, local_y: float, local_z: float, face_dir: int) -> wp.vec2:
    if face_dir == FACE_POS_Z or face_dir == FACE_NEG_Z:
        return wp.vec2(local_x, local_y)
    if face_dir == FACE_POS_X or face_dir == FACE_NEG_X:
        return wp.vec2(local_y, 1.0 - local_z)
    return wp.vec2(local_x, 1.0 - local_z)


@wp.func
def make_empty_xcross_hit() -> XCrossHit:
    hit = XCrossHit()
    hit.valid = 0
    hit.distance = 0.0
    hit.u = 0.0
    hit.v = 0.0
    hit.nx = 0.0
    hit.ny = 0.0
    hit.nz = 0.0
    return hit


@wp.func
def trace_xcross_surface(
    origin: wp.vec3,
    direction: wp.vec3,
    block: int,
    bx: int,
    by: int,
    bz: int,
    xcross_texture_index: wp.array(dtype=wp.int32),
    xcross_texture_atlas: wp.Texture2D,
    num_xcross_textures: int,
) -> XCrossHit:
    hit = make_empty_xcross_hit()
    texture_id = lookup_xcross_texture_id(xcross_texture_index, block)
    if texture_id < 0:
        return hit

    cx = wp.float(bx) + 0.5
    cy = wp.float(by) + 0.5
    bottom_z = wp.float(bz)
    half_w = 0.5
    height = 1.0

    candidate_a = intersect_xcross_quad(
        origin,
        direction,
        wp.vec3(cx - half_w * PLANTLIKE_ROT_A_COS, cy - half_w * PLANTLIKE_ROT_A_SIN, bottom_z),
        wp.vec3(2.0 * half_w * PLANTLIKE_ROT_A_COS, 2.0 * half_w * PLANTLIKE_ROT_A_SIN, 0.0),
        wp.vec3(0.0, 0.0, height),
        0.0,
    )
    candidate_b = intersect_xcross_quad(
        origin,
        direction,
        wp.vec3(cx - half_w * PLANTLIKE_ROT_B_COS, cy - half_w * PLANTLIKE_ROT_B_SIN, bottom_z),
        wp.vec3(2.0 * half_w * PLANTLIKE_ROT_B_COS, 2.0 * half_w * PLANTLIKE_ROT_B_SIN, 0.0),
        wp.vec3(0.0, 0.0, height),
        0.0,
    )

    first = candidate_a
    second = candidate_b
    if candidate_a.valid == 0:
        first = candidate_b
        second = make_empty_xcross_hit()
    elif candidate_b.valid != 0 and candidate_b.distance < candidate_a.distance:
        first = candidate_b
        second = candidate_a

    if first.valid != 0:
        sampled = sample_texture_atlas(xcross_texture_atlas, num_xcross_textures, texture_id, first.u, first.v)
        if sampled[3] > XCROSS_ALPHA_THRESHOLD:
            return first
        if second.valid == 0:
            return hit

    if second.valid != 0:
        sampled = sample_texture_atlas(xcross_texture_atlas, num_xcross_textures, texture_id, second.u, second.v)
        if sampled[3] > XCROSS_ALPHA_THRESHOLD:
            return second

    return hit


@wp.func
def intersect_xcross_quad(
    origin: wp.vec3,
    direction: wp.vec3,
    quad_origin: wp.vec3,
    quad_u: wp.vec3,
    quad_v: wp.vec3,
    min_distance: float,
) -> XCrossHit:
    hit = make_empty_xcross_hit()
    normal = normalize3(wp.cross(quad_u, quad_v))
    denom = wp.dot(direction, normal)
    if wp.abs(denom) < XCROSS_INTERSECTION_EPS:
        return hit

    local_origin = origin - quad_origin
    distance = -wp.dot(local_origin, normal) / denom
    if distance < (min_distance - XCROSS_DISTANCE_EPS):
        return hit

    rel = local_origin + direction * distance
    quad_u_len_sq = wp.dot(quad_u, quad_u)
    quad_v_len_sq = wp.dot(quad_v, quad_v)
    if quad_u_len_sq <= 0.0 or quad_v_len_sq <= 0.0:
        return hit

    u = wp.dot(rel, quad_u) / quad_u_len_sq
    v = 1.0 - (wp.dot(rel, quad_v) / quad_v_len_sq)
    if u < -XCROSS_INTERSECTION_EPS or u > (1.0 + XCROSS_INTERSECTION_EPS):
        return hit
    if v < -XCROSS_INTERSECTION_EPS or v > (1.0 + XCROSS_INTERSECTION_EPS):
        return hit

    if wp.dot(normal, direction) > 0.0:
        normal = -normal
    hit.valid = 1
    hit.distance = distance
    hit.u = clamp01(u)
    hit.v = clamp01(v)
    hit.nx = normal[0]
    hit.ny = normal[1]
    hit.nz = normal[2]
    return hit


@wp.func
def compute_face_dir(nx: float, ny: float, nz: float) -> int:
    if nx > FACE_NORMAL_THRESHOLD:
        return FACE_POS_X
    if nx < -FACE_NORMAL_THRESHOLD:
        return FACE_NEG_X
    if ny > FACE_NORMAL_THRESHOLD:
        return FACE_POS_Y
    if ny < -FACE_NORMAL_THRESHOLD:
        return FACE_NEG_Y
    if nz > FACE_NORMAL_THRESHOLD:
        return FACE_POS_Z
    return FACE_NEG_Z


@wp.func
def clamp01(x: float) -> float:
    return wp.max(0.0, wp.min(1.0, x))


POINT_LIGHT_ADD_SCALE = 60.0


@wp.func
def _apply_point_light_to_pixel(
    frame: FrameTargets,
    light_level: wp.array4d(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    world: int,
    py: int,
    px: int,
) -> None:
    d = frame.depth[world, py, px, 0]
    if d <= 0.0 or d >= 1.0e30:
        return
    bx = frame.hit_block[world, py, px, 1]
    by = frame.hit_block[world, py, px, 2]
    bz = frame.hit_block[world, py, px, 3]
    phys_bx = bx
    phys_by = by
    if window.sliding_enabled[world] != 0:
        p = page_ring_local_xy_to_physical_xy_wp(
            bx, by,
            window.ring_base_px[world], window.ring_base_py[world],
            window.voxels.shape[1], window.voxels.shape[2],
            WINDOW_PAGE_SIZE_XY,
        )
        phys_bx = p[0]
        phys_by = p[1]
    ll = int(light_level[world, phys_bx, phys_by, bz])
    if ll == 0:
        return
    pl = wp.float(ll) / float(MAX_LIGHT_LEVEL)
    scale = pl * float(POINT_LIGHT_ADD_SCALE)
    r = wp.min(255.0, wp.float(frame.rgba[world, py, px, 0]) + scale * float(POINT_LIGHT_TINT_R))
    g = wp.min(255.0, wp.float(frame.rgba[world, py, px, 1]) + scale * float(POINT_LIGHT_TINT_G))
    b = wp.min(255.0, wp.float(frame.rgba[world, py, px, 2]) + scale * float(POINT_LIGHT_TINT_B))
    frame.rgba[world, py, px, 0] = wp.uint8(r)
    frame.rgba[world, py, px, 1] = wp.uint8(g)
    frame.rgba[world, py, px, 2] = wp.uint8(b)




@wp.kernel
def apply_point_light_kernel(
    world_indices: wp.array(dtype=wp.int32),
    frame: FrameTargets,
    light_level: wp.array4d(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
):
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    _apply_point_light_to_pixel(frame, light_level, window, shape, world, py, px)


@wp.kernel
def apply_render_gamma_kernel(
    world_indices: wp.array(dtype=wp.int32),
    frame: FrameTargets,
    inv_gamma: float,
):
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    r = float(frame.rgba[world, py, px, 0]) / 255.0
    g = float(frame.rgba[world, py, px, 1]) / 255.0
    b = float(frame.rgba[world, py, px, 2]) / 255.0
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if lum > 1.0e-6:
        scale = wp.pow(lum, inv_gamma) / lum
        r = clamp01(r * scale)
        g = clamp01(g * scale)
        b = clamp01(b * scale)
    frame.rgba[world, py, px, 0] = wp.uint8(r * 255.0 + 0.5)
    frame.rgba[world, py, px, 1] = wp.uint8(g * 255.0 + 0.5)
    frame.rgba[world, py, px, 2] = wp.uint8(b * 255.0 + 0.5)
