from __future__ import annotations

# Render orchestration for one live env-owned world object.
#
# Big picture:
#   The pixel work lives in kernels, but the runtime still has to decide which
#   worlds need rendering, which kernel variant to launch, whether rays should
#   continue into the readonly source world, and when render-dirty state can be
#   cleared.
#
#   Point light (voxel glow) is handled as a separate compositing pass AFTER
#   the main render + deferred-shape resolve. This keeps the per-voxel light array
#   out of the ray-marching working set. The later pass samples propagated
#   light at the resolved hit rather than during every ray step.
#
# The state this file cares about:
#   render-dirty flags  = which worlds actually need new frames
#   camera basis        = per-world eye/forward/right/up used by the raycaster
#   main frame targets  = rgba and depth buffers for the active world render
#   light_level         = per-voxel propagated glow (see light_propagation.py)
#   source continuation = optional second pass for envs that want distant context
#
# Lecture outline:
#   choose dirty worlds
#         |
#         v
#   refresh derived point light for selected dirty worlds
#         |
#         v
#   build camera basis
#         |
#         v
#   raycast active world  (writes rgba, depth, hit_block)
#         |
#         v
#   deferred-shape resolve  (updates rgba, depth for flower pixels)
#         |
#         v
#   point light compositing  (reads hit_block + light_level, tints rgba)
#         |
#         v
#   optionally continue misses into source world
#         |
#         v
#   env post-render hook + clear dirty flags
from dataclasses import dataclass

import torch
import warp as wp

from .kernel_components import (
    MaterialRenderTables,
    make_camera_basis,
    make_camera_input,
    make_frame_targets,
    make_material_render_tables,
)
from .camera_kernels import build_camera_basis_kernel
from .render_kernels import (
    DAY_NIGHT_AMBIENT_MAX,
    DEFERRED_SHAPE_THREADS_PER_LAUNCH,
    DayNightLighting,
    SKY_DAY_B,
    SKY_DAY_G,
    SKY_DAY_R,
    apply_point_light_kernel,
    apply_render_gamma_kernel,
    precompute_day_night_lighting_kernel,
    precompute_sky_color_only_kernel,
    resolve_deferred_shape_pixels_with_hit_face_kernel,
    resolve_deferred_shape_pixels_with_hit_face_unlit_kernel,
    resolve_deferred_shape_pixels_kernel,
    resolve_deferred_shape_pixels_unlit_kernel,
    render_window_kernel,
    render_window_unlit_kernel,
    render_window_with_hit_face_kernel,
    render_window_with_hit_face_unlit_kernel,
    render_window_with_submerged_kernel,
    render_window_with_submerged_unlit_kernel,
)
from .light_propagation import (
    LIGHT_UPDATE_FLOOD,
    LIGHT_UPDATE_HEIGHT_TILE,
    LIGHT_UPDATE_SEED,
    LIGHT_UPDATE_SHADE,
    update_full_point_light_kernel,
)
from .far_render_kernels import fill_far_miss_pixels_kernel, fill_far_miss_pixels_unlit_kernel
from .contracts import RenderDirtyState
from .grid_types import make_grid_shape, make_window_voxel_view
from .runtime_policy import LightingMode
from .execution_stream import on_execution_stream
from .world_selection import world_mask, clear_selected_counts_kernel

@on_execution_stream
def render_worlds(world, *, force: bool = False) -> None:
    world._require_open()
    dirty_worlds = _select_dirty_worlds(world, force=force)
    if dirty_worlds is None:
        return
    _render_from_cameras(
        world,
        dirty_worlds,
        world.player_camera_input(dirty_worlds),
        eye_height=float(world.movement.eye_height),
        forward_offset=float(world.movement.camera_forward_offset),
        update_light=True,
        overlay=world.render_overlay,
    )
    world.episode.render_dirty.masked_fill_(world.render_selection.mask, 0)


# The pixel side of `camera_views.render_views` (see that module for the
# contract). Cameras arrive in global coordinates and are written into the
# window-local view table; the shared camera basis is restored afterwards so
# a temporary view does not replace the player's cached camera state.
@on_execution_stream
def render_camera_views(world, cameras, world_indices) -> None:
    from .player_position import _broadcast, _normalize_world_indices, _window_origin_xyz

    world._require_open()
    idx = _normalize_world_indices(world, world_indices)
    count = int(idx.numel())
    if count == 0:
        return
    if int(torch.unique(idx).numel()) != count:
        raise ValueError("render_views: each world can take only one camera per call")
    eye = torch.as_tensor(cameras.eye, dtype=torch.float32, device=world.torch_device).reshape(-1, 3)
    if int(eye.shape[0]) == 1:
        eye = eye.expand(count, 3)
    if int(eye.shape[0]) != count:
        raise ValueError(f"render_views: expected {count} eyes, got {int(eye.shape[0])}")
    if not bool(torch.isfinite(eye).all()):
        raise ValueError("render_views: eyes must be finite")
    yaw = _broadcast(cameras.yaw, count, world.torch_device).contiguous()
    pitch = _broadcast(cameras.pitch, count, world.torch_device).contiguous()
    world.view_camera.pos.index_copy_(0, idx, (eye - _window_origin_xyz(world, idx)).contiguous())
    world.view_camera.yaw.index_copy_(0, idx, yaw)
    world.view_camera.pitch.index_copy_(0, idx, pitch)

    basis = (world.camera.eye, world.camera.forward, world.camera.right, world.camera.up)
    player_basis = [rows.index_select(0, idx) for rows in basis]
    try:
        _render_from_cameras(
            world,
            idx.to(dtype=torch.int32),
            make_camera_input(world.bindings.view_camera),
            eye_height=0.0,
            forward_offset=0.0,
            update_light=False,
            overlay=world.render_view_overlay,
        )
    finally:
        for rows, saved in zip(basis, player_basis):
            rows.index_copy_(0, idx, saved)
    world.episode.render_dirty.index_fill_(0, idx, int(RenderDirtyState.VISUALS_INVALIDATED))


# `update_light` permits a player render to refresh derived point light
# after content edits. Simulation steps refresh gameplay light independently;
# Diamond sky-light cadence belongs to simulation ticks. Views only shade.
def _render_from_cameras(world, dirty_worlds: torch.Tensor, camera_input, *, eye_height: float, forward_offset: float, update_light: bool, overlay) -> None:
    window = make_window_voxel_view(
        voxels=world.bindings.world.voxels,
        sliding_enabled=world.bindings.sliding.sliding_enabled,
        ring_base_px=world.bindings.sliding.ring_base_px,
        ring_base_py=world.bindings.sliding.ring_base_py,
    )
    shape = make_grid_shape(world.window_x, world.window_y, world.window_z)
    camera = make_camera_basis(world.bindings.camera)
    frame = make_frame_targets(world.bindings.frame)
    mrt = make_material_render_tables(world.bindings.materials)
    time_of_day_wp = _get_time_of_day_wp(world)
    dirty_worlds_wp = wp.from_torch(dirty_worlds, dtype=wp.int32)
    lighting = get_day_night_lighting(world)
    unlit = world.lighting_mode == LightingMode.UNLIT
    if unlit and world.time_of_day is not None:
        wp.launch(
            precompute_sky_color_only_kernel,
            dim=(int(dirty_worlds.numel()),),
            inputs=[dirty_worlds_wp, time_of_day_wp, lighting],
            device=world.device,
        )
    elif not unlit and not world.enable_cave_lighting:
        _launch_precompute_lighting(world, time_of_day_wp, lighting, dirty_worlds, dirty_worlds_wp)
    elif not unlit:
        wp.launch(
            precompute_sky_color_only_kernel,
            dim=(int(dirty_worlds.numel()),),
            inputs=[dirty_worlds_wp, time_of_day_wp, lighting],
            device=world.device,
        )
    light_level_wp = _get_light_level_wp(world)
    if light_level_wp is not None and not unlit and update_light:
        _maybe_propagate_light(world, window, shape, light_level_wp, dirty_worlds, dirty_worlds_wp)
    _launch_camera_basis(world, camera_input, camera, dirty_worlds, dirty_worlds_wp, eye_height, forward_offset)
    _reset_deferred_shape_world_flags(world, dirty_worlds)
    store_hit_face = int(bool(world.enable_cave_lighting) and not unlit)
    _launch_main_world_render(world, window, shape, camera, frame, dirty_worlds, dirty_worlds_wp, lighting, mrt, store_hit_face)
    # The resolver rejects pixels without a deferred sentinel on the device.
    # Compacting its world flags with torch.nonzero here synchronizes the CPU
    # with the entire main render, even when there are no deferred shapes.
    _launch_deferred_shape_resolve(world, window, shape, camera, frame, dirty_worlds, dirty_worlds_wp, lighting, mrt, store_hit_face)
    if store_hit_face != 0:
        world.apply_cave_lighting(window, shape, frame, dirty_worlds, dirty_worlds_wp, update_light)
    if light_level_wp is not None and not unlit:
        _launch_point_light_compositing(world, window, shape, frame, dirty_worlds, dirty_worlds_wp, light_level_wp)
    apply_source_render_continuation(world, camera, frame, dirty_worlds, dirty_worlds_wp, lighting, mrt)
    render_gamma = float(world.render_gamma)
    if abs(render_gamma - 1.0) > 1e-3:
        _launch_render_gamma(world, frame, dirty_worlds, dirty_worlds_wp, render_gamma)
    world.apply_sky_render(camera, frame, time_of_day_wp, dirty_worlds, dirty_worlds_wp)
    overlay(dirty_worlds)


@dataclass
class RenderLightingState:
    default_time_of_day: torch.Tensor
    default_time_of_day_wp: wp.array
    lighting: DayNightLighting


def _get_time_of_day_wp(world) -> object:
    if world.time_of_day is None:
        return world.render_lighting.default_time_of_day_wp
    return wp.from_torch(world.time_of_day, dtype=wp.float32)


def _linear_to_srgb_u8_py(color: float) -> int:
    if color <= 0.0031308:
        srgb = 12.92 * color
    else:
        srgb = 1.055 * (color ** (1.0 / 2.4)) - 0.055
    srgb = max(0.0, min(srgb, 1.0))
    return int(srgb * 255.0)


def get_day_night_lighting(world) -> DayNightLighting:
    return world.render_lighting.lighting


# Keep the former name for downstream renderers that use this lighting packet.
_get_day_night_lighting = get_day_night_lighting


def initialize_render_lighting(world) -> None:
    # Mutable shading scratch belongs to one environment, even when two
    # environments use the same device and batch size.
    n = world.num_worlds
    dev = world.torch_device
    lighting = DayNightLighting()
    lighting.brightness = wp.from_torch(torch.full((n,), 1.0, dtype=torch.float32, device=dev), dtype=wp.float32)
    lighting.ambient = wp.from_torch(torch.full((n,), DAY_NIGHT_AMBIENT_MAX, dtype=torch.float32, device=dev), dtype=wp.float32)
    lighting.tint_r = wp.from_torch(torch.ones(n, dtype=torch.float32, device=dev), dtype=wp.float32)
    lighting.tint_g = wp.from_torch(torch.ones(n, dtype=torch.float32, device=dev), dtype=wp.float32)
    lighting.tint_b = wp.from_torch(torch.ones(n, dtype=torch.float32, device=dev), dtype=wp.float32)
    lighting.sky_r = wp.from_torch(torch.full((n,), SKY_DAY_R, dtype=torch.float32, device=dev), dtype=wp.float32)
    lighting.sky_g = wp.from_torch(torch.full((n,), SKY_DAY_G, dtype=torch.float32, device=dev), dtype=wp.float32)
    lighting.sky_b = wp.from_torch(torch.full((n,), SKY_DAY_B, dtype=torch.float32, device=dev), dtype=wp.float32)
    lighting.sky_srgb_r = wp.from_torch(
        torch.full((n,), _linear_to_srgb_u8_py(SKY_DAY_R), dtype=torch.uint8, device=dev),
        dtype=wp.uint8,
    )
    lighting.sky_srgb_g = wp.from_torch(
        torch.full((n,), _linear_to_srgb_u8_py(SKY_DAY_G), dtype=torch.uint8, device=dev),
        dtype=wp.uint8,
    )
    lighting.sky_srgb_b = wp.from_torch(
        torch.full((n,), _linear_to_srgb_u8_py(SKY_DAY_B), dtype=torch.uint8, device=dev),
        dtype=wp.uint8,
    )
    default_time = torch.full((n,), 0.5, dtype=torch.float32, device=dev)
    world.render_lighting = RenderLightingState(
        default_time, wp.from_torch(default_time, dtype=wp.float32), lighting,
    )


def _get_light_level_wp(world) -> object | None:
    return world.point_light.level_wp if world.point_light is not None else None


def _maybe_propagate_light(world, window, shape, light_level_wp, dirty_worlds: torch.Tensor, dirty_worlds_wp) -> None:
    mask = world.point_light.dirty
    selection = world.light_selection
    selection.select((mask != 0) & world_mask(dirty_worlds, world.num_worlds))
    selection.launch(lambda: _launch_light_propagation(
        world, window, shape, light_level_wp, selection.indices, selection.indices_wp))
    mask.masked_fill_(selection.mask, 0)


def _launch_light_propagation(world, window, shape, light_level_wp, dirty_worlds: torch.Tensor, dirty_worlds_wp) -> None:
    light_emission_wp = world.bindings.materials.light_emission
    collision_solid_wp = world.bindings.materials.collision_solid
    max_emission = int(world.max_light_emission)
    cells = world.light_cells
    cells.select(dirty_worlds_wp)
    tile_shape = (world.window_x, world.window_y, min(world.window_z, LIGHT_UPDATE_HEIGHT_TILE))

    frontier = world.point_light.frontier_packet()
    world.point_light.frontier_counts_wp.zero_()

    def launch(stage: int, level: int = 0) -> None:
        cells.launch(
            update_full_point_light_kernel,
            tile_shape,
            [max_emission, stage, level, window, shape, light_emission_wp, collision_solid_wp, light_level_wp, frontier],
        )

    launch(LIGHT_UPDATE_SEED)
    for level in range(max_emission, 1, -1):
        launch(LIGHT_UPDATE_FLOOD, level)
    launch(LIGHT_UPDATE_SHADE)


def _launch_precompute_lighting(world, time_of_day_wp, lighting: DayNightLighting, dirty_worlds: torch.Tensor, dirty_worlds_wp) -> None:
    if world.time_of_day is None:
        _apply_lighting_post_hook(world, lighting, dirty_worlds, dirty_worlds_wp)
        return

    wp.launch(
        precompute_day_night_lighting_kernel,
        dim=int(dirty_worlds.numel()),
        inputs=[dirty_worlds_wp, time_of_day_wp, lighting],
        device=world.device,
        block_dim=128,
    )
    _apply_lighting_post_hook(world, lighting, dirty_worlds, dirty_worlds_wp)


def _apply_lighting_post_hook(world, lighting: DayNightLighting, dirty_worlds: torch.Tensor, dirty_worlds_wp) -> None:
    """Give envs a chance to mutate the per-world lighting table.

    The day/night precompute writes deterministic noon-to-midnight
    defaults into `lighting.sky_*`, `brightness`, `ambient`, and
    `tint_*`.  Envs with their own ambient effects (globo's weather
    system, specifically) override or blend those values here — the
    hook runs after that precompute path so any subsequent
    kernel that reads `lighting.*` sees the env's version.

    Envs that don't install a hook get the day/night defaults
    unchanged.
    """
    world.apply_weather_to_lighting(lighting, dirty_worlds, dirty_worlds_wp)


def _select_dirty_worlds(world, *, force: bool) -> torch.Tensor | None:
    selection = world.render_selection
    selection.select(torch.ones_like(selection.mask) if force else world.episode.render_dirty != 0)
    return selection.indices


def _reset_deferred_shape_world_flags(world, dirty_worlds: torch.Tensor) -> None:
    wp.launch(clear_selected_counts_kernel,dim=dirty_worlds.numel(),
              inputs=[wp.from_torch(dirty_worlds),world.bindings.frame.deferred_shape_world],
              device=world.device)


def _launch_camera_basis(world, camera_input, camera, dirty_worlds: torch.Tensor, dirty_worlds_wp, eye_height: float, forward_offset: float) -> None:
    wp.launch(
        build_camera_basis_kernel,
        dim=int(dirty_worlds.numel()),
        inputs=[
            dirty_worlds_wp,
            camera_input,
            camera,
            float(eye_height),
            float(forward_offset),
        ],
        device=world.device,
        block_dim=128,
    )


def _launch_main_world_render(world, window, shape, camera, frame, dirty_worlds: torch.Tensor, dirty_worlds_wp, lighting: DayNightLighting, mrt: MaterialRenderTables, store_hit_face: int = 0) -> None:
    unlit = world.lighting_mode == LightingMode.UNLIT
    overlay_window = world.submerged_overlay_window_wp
    if overlay_window is not None and store_hit_face == 0:
        wp.launch(
            render_window_with_submerged_unlit_kernel if unlit else render_window_with_submerged_kernel,
            dim=(int(dirty_worlds.numel()), world.render_height, world.render_width),
            inputs=[
                dirty_worlds_wp,
                window,
                overlay_window,
                mrt,
                camera,
                frame,
                world.render_width,
                world.render_height,
                shape,
                world.camera_plane_w,
                world.camera_plane_h,
                lighting,
            ],
            device=world.device,
            block_dim=128,
        )
        return

    if store_hit_face != 0:
        kernel = render_window_with_hit_face_unlit_kernel if unlit else render_window_with_hit_face_kernel
    else:
        kernel = render_window_unlit_kernel if unlit else render_window_kernel
    wp.launch(
        kernel,
        dim=(int(dirty_worlds.numel()), world.render_height, world.render_width),
        inputs=[
            dirty_worlds_wp,
            window,
            mrt,
            camera,
            frame,
            world.render_width,
            world.render_height,
            shape,
            world.camera_plane_w,
            world.camera_plane_h,
            lighting,
        ],
        device=world.device,
        block_dim=128,
    )


def _launch_deferred_shape_resolve(world, window, shape, camera, frame, dirty_worlds: torch.Tensor, dirty_worlds_wp, lighting: DayNightLighting, mrt: MaterialRenderTables, store_hit_face: int = 0) -> None:
    unlit = world.lighting_mode == LightingMode.UNLIT
    if store_hit_face != 0:
        kernel = resolve_deferred_shape_pixels_with_hit_face_unlit_kernel if unlit else resolve_deferred_shape_pixels_with_hit_face_kernel
    else:
        kernel = resolve_deferred_shape_pixels_unlit_kernel if unlit else resolve_deferred_shape_pixels_kernel
    world_count = int(dirty_worlds.numel())
    pixels = world.render_height * world.render_width
    # About DEFERRED_SHAPE_THREADS_PER_LAUNCH threads in all, at most one per pixel.
    lanes_per_world = min(pixels, -(-DEFERRED_SHAPE_THREADS_PER_LAUNCH // max(world_count, 1)))
    wp.launch(
        kernel,
        dim=(world_count, lanes_per_world),
        inputs=[
            dirty_worlds_wp,
            window,
            mrt,
            camera,
            frame,
            world.render_width,
            world.render_height,
            shape,
            world.camera_plane_w,
            world.camera_plane_h,
            lighting,
            lanes_per_world,
        ],
        device=world.device,
        block_dim=128,
    )


def _launch_point_light_compositing(world, window, shape, frame, dirty_worlds: torch.Tensor, dirty_worlds_wp, light_level_wp) -> None:
    wp.launch(
        apply_point_light_kernel,
        dim=(int(dirty_worlds.numel()), world.render_height, world.render_width),
        inputs=[dirty_worlds_wp, frame, light_level_wp, window, shape],
        device=world.device,
        block_dim=128,
    )


def _launch_render_gamma(world, frame, dirty_worlds: torch.Tensor, dirty_worlds_wp, gamma: float) -> None:
    wp.launch(
        apply_render_gamma_kernel,
        dim=(int(dirty_worlds.numel()), world.render_height, world.render_width),
        inputs=[dirty_worlds_wp, frame, float(1.0 / gamma)],
        device=world.device,
        block_dim=128,
    )


def apply_source_render_continuation(world, camera, frame, dirty_worlds: torch.Tensor, dirty_worlds_wp, lighting: DayNightLighting, mrt: MaterialRenderTables) -> None:
    import warpcraft.engine.runtime_api as engine

    policy = world.source_render_policy()
    if policy is None or not policy.enabled:
        return
    if dirty_worlds_wp is None:
        dirty_worlds_wp = wp.from_torch(dirty_worlds, dtype=wp.int32)
    storage = engine.build_runtime_world_storage_component(world)
    sliding = engine.build_runtime_sliding_component(world)
    geometry = engine.build_runtime_world_geometry_component(world)
    continue_on_xy_boundary_exit_only = int(policy.continue_on_xy_boundary_exit_only)
    far_render_max_distance = int(policy.far_render_max_distance)
    wp.launch(
        fill_far_miss_pixels_unlit_kernel if world.lighting_mode == LightingMode.UNLIT else fill_far_miss_pixels_kernel,
        dim=(int(dirty_worlds.numel()), world.render_height, world.render_width),
        inputs=[
            dirty_worlds_wp,
            storage,
            sliding,
            geometry,
            mrt,
            camera,
            frame,
            world.render_width,
            world.render_height,
            world.camera_plane_w,
            world.camera_plane_h,
            continue_on_xy_boundary_exit_only,
            far_render_max_distance,
            lighting,
        ],
        device=world.device,
        block_dim=128,
    )
