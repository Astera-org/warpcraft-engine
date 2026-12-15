from __future__ import annotations

# Submerged-flora render/refill kernels.
#
# These passes are separate from Globo's survival step.  Keeping them out of
# `warpcraft.env.globo.kernels` lets Warp compile the render/refill overlay module
# independently from the large step module.

import warp as wp

from warpcraft.engine.grid_access import set_block_by_window_coords
from warpcraft.engine.grid_types import GridShape, WindowVoxelView, grid_coord
from warpcraft.engine.kernel_components import CameraBasis, FrameTargets, WorldLayout
from warpcraft.engine.material_tables import DRAWTYPE_XCROSS
from warpcraft.engine.render_kernels import (
    DayNightLighting,
    MAX_LIGHT_LEVEL,
    compute_camera_ray_direction,
    lookup_block_alpha,
    lookup_block_drawtype,
    shade_xcross_hit,
    trace_xcross_surface,
    write_opaque_pixel,
    write_pixel_hit_coords_no_face,
)
from warpcraft.engine.raycast_dda import AXIS_X, raycast_for_render
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY


@wp.kernel
def apply_submerged_flora_overlay_kernel(
    overlay_window: WindowVoxelView,
    shape: GridShape,
    camera: CameraBasis,
    frame: FrameTargets,
    lighting: DayNightLighting,
    xcross_texture_atlas: wp.Texture2D,
    xcross_texture_index: wp.array(dtype=wp.int32),
    num_xcross_textures: int,
    light_emission: wp.array(dtype=wp.uint8),
    drawtype: wp.array(dtype=wp.uint8),
    block_alpha: wp.array(dtype=wp.float32),
    render_width: int,
    render_height: int,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting_mode: int,
) -> None:
    world, py, px = wp.tid()

    # The primary render pass already recorded the first transparent block hit
    # (0 when the primary ray hit sky or any non-transparent block), avoiding a
    # duplicate full-window DDA raycast across every pixel.
    front_block = int(frame.front_transparent_block[world, py, px])
    if front_block == 0:
        return

    water_alpha = lookup_block_alpha(block_alpha, front_block)
    direction = compute_camera_ray_direction(camera, world, py, px, render_width, render_height, camera_plane_w, camera_plane_h)
    eye = wp.vec3(camera.eye[world, 0], camera.eye[world, 1], camera.eye[world, 2])

    ray_hit = raycast_for_render(overlay_window, world, eye, direction, shape)
    if ray_hit.valid == 0:
        return
    block = int(ray_hit.block)
    if lookup_block_drawtype(drawtype, block) != DRAWTYPE_XCROSS:
        return

    flower_hit = trace_xcross_surface(
        eye,
        direction,
        block,
        int(ray_hit.bx),
        int(ray_hit.by),
        int(ray_hit.bz),
        xcross_texture_index,
        xcross_texture_atlas,
        num_xcross_textures,
    )
    if flower_hit.valid == 0:
        return
    if flower_hit.distance >= frame.depth[world, py, px, 0]:
        return

    self_em = wp.float(light_emission[block]) / float(MAX_LIGHT_LEVEL)
    color = shade_xcross_hit(
        xcross_texture_atlas,
        xcross_texture_index,
        num_xcross_textures,
        block,
        flower_hit,
        lighting.brightness[world],
        lighting.tint_r[world],
        lighting.tint_g[world],
        lighting.tint_b[world],
        self_em,
        lighting_mode,
    )
    base_color = wp.vec3(
        float(frame.rgba[world, py, px, 0]) / 255.0,
        float(frame.rgba[world, py, px, 1]) / 255.0,
        float(frame.rgba[world, py, px, 2]) / 255.0,
    )
    color = wp.vec3(
        base_color[0] * water_alpha + color[0] * (1.0 - water_alpha),
        base_color[1] * water_alpha + color[1] * (1.0 - water_alpha),
        base_color[2] * water_alpha + color[2] * (1.0 - water_alpha),
    )
    write_opaque_pixel(frame.rgba, world, py, px, color)
    frame.depth[world, py, px, 0] = wp.float32(flower_hit.distance)
    write_pixel_hit_coords_no_face(frame, world, py, px, block, int(ray_hit.bx), int(ray_hit.by), int(ray_hit.bz))


@wp.kernel
def write_strip_into_overlay_window_batched_kernel(
    overlay: wp.array4d(dtype=wp.uint8),
    halo: int,
    world_idx: wp.array(dtype=wp.int32),
    axis: int,
    dx_page: wp.array(dtype=wp.int32),
    dy_page: wp.array(dtype=wp.int32),
    overlay_window: WindowVoxelView,
    shape: GridShape,
    geometry: WorldLayout,
) -> None:
    k, su, sv, z = wp.tid()
    world = int(world_idx[k])
    if world < 0:
        return
    local_x = su
    local_y = sv
    if axis == AXIS_X:
        if dx_page[k] > 0:
            local_x = geometry.window_x - WINDOW_PAGE_SIZE_XY + su
    else:
        if dy_page[k] > 0:
            local_y = geometry.window_y - WINDOW_PAGE_SIZE_XY + sv
    set_block_by_window_coords(
        overlay_window,
        world,
        grid_coord(local_x, local_y, z),
        shape,
        int(overlay[k, halo + su, halo + sv, z]),
    )


__all__ = [
    "apply_submerged_flora_overlay_kernel",
    "write_strip_into_overlay_window_batched_kernel",
]
