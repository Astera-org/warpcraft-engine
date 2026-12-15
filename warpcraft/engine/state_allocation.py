# Allocate the authoritative Torch state and render targets on the chosen device.
# Extents are checked before allocation; Warp bindings share these buffers.

from __future__ import annotations

from typing import TYPE_CHECKING

from .contracts import RenderDirtyState
from .render_state import CameraState, FrameState, ViewCameraState
from .runtime_state import EpisodeState, PlayerState, SlidingWindowState, WorldState

if TYPE_CHECKING:
    import numpy as np


def allocate_runtime_state(
    environment: object,
    source_world_np: "np.ndarray",
    *,
    active_window_shape: tuple[int, int, int],
) -> None:
    environment.source_x = int(source_world_np.shape[0])
    environment.source_y = int(source_world_np.shape[1])
    environment.source_z = int(source_world_np.shape[2])
    environment.source_shape = (environment.source_x, environment.source_y, environment.source_z)

    environment.window_x = int(active_window_shape[0])
    environment.window_y = int(active_window_shape[1])
    environment.window_z = int(active_window_shape[2])
    environment.window_shape = (environment.window_x, environment.window_y, environment.window_z)

    environment.world = WorldState.allocate(
        source_world_np=source_world_np,
        active_window_shape=active_window_shape,
        edit_capacity=environment.edit_capacity,
        num_worlds=environment.num_worlds,
        device=environment.torch_device,
        halo=int(environment.window_halo),
    )
    environment.sliding = SlidingWindowState.allocate(
        num_worlds=environment.num_worlds,
        device=environment.torch_device,
        window_origin_x=environment.initial_window_origin_x,
        window_origin_y=environment.initial_window_origin_y,
        sliding_enabled=environment.sliding_enabled_default,
    )
    environment.episode = EpisodeState.allocate(
        num_worlds=environment.num_worlds,
        device=environment.torch_device,
        render_dirty_value=int(RenderDirtyState.VISUALS_INVALIDATED),
    )
    environment.player = PlayerState.allocate(
        num_worlds=environment.num_worlds,
        device=environment.torch_device,
    )
    environment.camera = CameraState.allocate(
        num_worlds=environment.num_worlds,
        device=environment.torch_device,
    )
    environment.view_camera = ViewCameraState.allocate(
        num_worlds=environment.num_worlds,
        device=environment.torch_device,
    )
    environment.frame = FrameState.allocate(
        num_worlds=environment.num_worlds,
        render_height=environment.render_height,
        render_width=environment.render_width,
        device=environment.torch_device,
        include_hit_face=bool(environment.enable_cave_lighting),
        include_front_transparent=bool(environment.include_front_transparent),
    )
