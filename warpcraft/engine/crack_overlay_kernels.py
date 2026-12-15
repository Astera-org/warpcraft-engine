from __future__ import annotations

# Block-breaking crack overlay.
#
# The crack pass is render-only and runs after the main world render.  Keeping
# its own engine module avoids pulling this per-pixel raycast
# overlay into the large step module's compilation unit.

import warp as wp

from warpcraft.engine.grid_types import GridShape, WindowVoxelView
from warpcraft.engine.kernel_components import CameraBasis
from warpcraft.engine.raycast_dda import raycast_for_interaction
from warpcraft.engine.render_kernels import compute_camera_ray_direction


@wp.kernel
def apply_crack_overlay_kernel(
    rgba:        wp.array4d(dtype=wp.uint8),
    window:      WindowVoxelView,
    shape:       GridShape,
    camera:      CameraBasis,
    break_x:     wp.array(dtype=wp.int32),
    break_y:     wp.array(dtype=wp.int32),
    break_z:     wp.array(dtype=wp.int32),
    break_ticks: wp.array(dtype=wp.int32),
    crack_atlas:  wp.array(dtype=wp.uint8, ndim=3),
    crack_stages: int,
    crack_tile:   int,
    break_ticks_needed: wp.array(dtype=wp.uint8),
    render_width:  int,
    render_height: int,
    camera_plane_w: float,
    camera_plane_h: float,
    drawtype: wp.array(dtype=wp.uint8),
    aabb_min: wp.array2d(dtype=wp.float32),
    aabb_max: wp.array2d(dtype=wp.float32),
) -> None:
    # One thread per pixel.  Re-cast an interaction ray to find the first
    # interactable block; if it matches the active break target, blend the
    # crack texture over the existing pixel colour.
    # raycast_for_interaction is used (not raycast_for_render) because it
    # handles DRAWTYPE_NODEBOX blocks correctly via AABB intersection —
    # raycast_for_render hits the full voxel bounding box which gives wrong
    # hit points and normals for half-blocks.
    world, py, px = wp.tid()

    bx = break_x[world]
    if bx < 0:
        return  # no active break in this world

    ray_dir = compute_camera_ray_direction(camera, world, py, px, render_width, render_height, camera_plane_w, camera_plane_h)
    origin  = wp.vec3(camera.eye[world, 0], camera.eye[world, 1], camera.eye[world, 2])
    hit = raycast_for_interaction(
        window, world, origin, ray_dir,
        wp.float(shape.x) + wp.float(shape.y) + wp.float(shape.z),
        shape, drawtype, aabb_min, aabb_max,
    )
    if hit.valid == 0:
        return
    if hit.bx != bx or hit.by != break_y[world] or hit.bz != break_z[world]:
        return

    # Determine crack stage from break progress.
    target_block = hit.block
    ticks  = wp.float(break_ticks[world])
    needed = wp.float(int(break_ticks_needed[target_block]))
    if needed <= 0.0:
        return
    progress = wp.min(ticks / needed, 1.0)
    stage = wp.min(int(wp.floor(progress * wp.float(crack_stages))), crack_stages - 1)

    # UV from the hit normal: use the two axes perpendicular to the face normal,
    # relative to the block origin, so the texture is fixed in world space.
    hit_pt = origin + ray_dir * hit.distance
    anx = wp.abs(hit.nx)
    any_ = wp.abs(hit.ny)
    anz = wp.abs(hit.nz)
    if anz >= anx and anz >= any_:   # top or bottom face
        u = hit_pt.x - wp.float(bx)
        v = hit_pt.y - wp.float(break_y[world])
    elif anx >= any_:                # left or right face
        u = hit_pt.y - wp.float(break_y[world])
        v = hit_pt.z - wp.float(break_z[world])
    else:                            # front or back face
        u = hit_pt.x - wp.float(bx)
        v = hit_pt.z - wp.float(break_z[world])
    tx = int((u - wp.floor(u)) * wp.float(crack_tile)) % crack_tile
    ty = int((v - wp.floor(v)) * wp.float(crack_tile)) % crack_tile

    atlas_y = stage * crack_tile + ty
    crack_alpha = wp.float(int(crack_atlas[atlas_y, tx, 3])) / 255.0
    if crack_alpha <= 0.0:
        return

    # Alpha-blend the crack colour (from atlas RGB) over the existing pixel.
    crack_r = wp.float(int(crack_atlas[atlas_y, tx, 0]))
    crack_g = wp.float(int(crack_atlas[atlas_y, tx, 1]))
    crack_b = wp.float(int(crack_atlas[atlas_y, tx, 2]))
    inv = 1.0 - crack_alpha
    rgba[world, py, px, 0] = wp.uint8(int(wp.float(int(rgba[world, py, px, 0])) * inv + crack_r * crack_alpha))
    rgba[world, py, px, 1] = wp.uint8(int(wp.float(int(rgba[world, py, px, 1])) * inv + crack_g * crack_alpha))
    rgba[world, py, px, 2] = wp.uint8(int(wp.float(int(rgba[world, py, px, 2])) * inv + crack_b * crack_alpha))


def apply_crack_overlay(env, progress, crack_texture) -> None:
    # Blend crack texture onto pixels of the active break target.
    # Uses an independent per-pixel raycast — no hit_block buffer needed.
    import warp as wp
    # Each pixel rejects an inactive target on device before ray casting.
    from warpcraft.engine.grid_types import make_window_voxel_view, make_grid_shape
    window = make_window_voxel_view(
        voxels=env.bindings.world.voxels,
        sliding_enabled=env.bindings.sliding.sliding_enabled,
        ring_base_px=env.bindings.sliding.ring_base_px,
        ring_base_py=env.bindings.sliding.ring_base_py,
    )
    shape = make_grid_shape(env.window_x, env.window_y, env.window_z)
    from .kernel_components import make_frame_targets, make_camera_basis, make_material_render_tables
    frame = make_frame_targets(env.bindings.frame)
    materials = make_material_render_tables(env.bindings.materials)
    wp.launch(
        apply_crack_overlay_kernel,
        dim=(env.num_worlds, env.render_height, env.render_width),
        inputs=[
            frame.rgba,
            window,
            shape,
            make_camera_basis(env.bindings.camera),
            progress.wp.x,
            progress.wp.y,
            progress.wp.z,
            progress.wp.ticks,
            crack_texture.atlas,
            crack_texture.stages,
            crack_texture.tile,
            env.bindings.materials.break_ticks_needed,
            env.render_width,
            env.render_height,
            float(env.camera_plane_w),
            float(env.camera_plane_h),
            materials.drawtype,
            materials.aabb_min,
            materials.aabb_max,
        ],
        device=env.device,
    )


__all__ = ["apply_crack_overlay", "apply_crack_overlay_kernel"]
