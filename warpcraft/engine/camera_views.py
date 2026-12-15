from __future__ import annotations

# Cameras that are not the player's eye.
#
# Big picture:
#   `Environment.render()` draws each world from its player's eye. Research
#   figures and tools also need other views of the same live world: a
#   follow camera behind the agent, a top-down arena view, the same pose
#   rendered in a canonical copy of a room. This module is the public API for
#   those views:
#
#     player_camera_poses(world)      the cameras render() uses, in global coordinates
#     render_views(world, cameras)    draw each chosen world from its given camera
#
#   A caller usually starts from `player_camera_poses`, edits the poses, and
#   renders them.
#
# The contract of a view:
#
#   - Player, RNG and the player's camera basis are untouched, so stepping
#     after a view gives the trajectory stepping without it would have given.
#   - A view propagates no light. Simulation ticks refresh lighting used
#     by gameplay; views leave that simulation cadence untouched.
#   - The view is written into `frame` of each viewed world, and those worlds
#     are marked `render_dirty`; the next `render()` redraws the player view.
#     Read or copy `frame` right after the call; the next player render
#     refreshes those worlds from the player camera.
#   - The env's `render_view_overlay` hook runs. Its default uses `render_overlay`,
#     so scene overlays drawn there (Diamond
#     mobs, the memory-maze target border, portal walls) appear in views.
#     Passes that an env runs after `render()` itself (Globo's mobs, clouds and
#     HUD) do not.
#   - A view ray-marches the voxel window, plus far continuation for rays
#     that leave it through its x/y sides. Place cameras inside or directly
#     above the window; a camera beside the window does not see the terrain
#     between itself and the window.
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .execution_stream import on_execution_stream

if TYPE_CHECKING:
    import torch
    from .player_position import WorldIndices


@dataclass(frozen=True)
class CameraPoses:
    eye: torch.Tensor     # [K, 3] float32 camera position, global block coordinates
    yaw: torch.Tensor     # [K] float32 radians, 0 = facing +Y
    pitch: torch.Tensor   # [K] float32 radians, positive looks up


@dataclass(frozen=True)
class CameraFrames:
    """Owned view images and the camera/world mapping that produced them."""

    rgba: torch.Tensor          # [V, H, W, 4] uint8
    depth: torch.Tensor         # [V, H, W, 1] float32
    cameras: CameraPoses
    world_indices: torch.Tensor # [V] int64; repeated worlds are allowed


@on_execution_stream
def player_camera_poses(world, world_indices: WorldIndices = None) -> CameraPoses:
    import torch

    from .player_position import _normalize_world_indices, _window_origin_xyz

    idx = _normalize_world_indices(world, world_indices)
    yaw = world.player.yaw.index_select(0, idx)
    pitch = world.player.pitch.index_select(0, idx)
    forward_offset = float(world.movement.camera_forward_offset)
    eye_offset = torch.stack(
        (
            torch.sin(yaw) * forward_offset,
            torch.cos(yaw) * forward_offset,
            torch.full_like(yaw, float(world.movement.eye_height)),
        ),
        dim=1,
    )
    eye = world.player.pos.index_select(0, idx) + _window_origin_xyz(world, idx) + eye_offset
    return CameraPoses(eye=eye, yaw=yaw, pitch=pitch)


def render_views(world, cameras: CameraPoses, world_indices: WorldIndices = None) -> None:
    """Render world `world_indices[k]` from `cameras[k]` into `world.frame`.

    One camera per world per call; a single camera row is broadcast to every
    listed world. See the module header for what a view does and does not
    change.
    """
    from .render_pipeline import render_camera_views

    render_camera_views(world, cameras, world_indices)


@on_execution_stream
def render_camera_frames(world, cameras: CameraPoses, world_indices: WorldIndices = None) -> CameraFrames:
    """Return independent images, preserving the player's frame and dirty flags.

    Views may repeat a world. Each view uses the existing render/overlay path,
    then copies into its owned output row on the execution stream. This keeps
    simulation rendering unchanged. Scene overlays use `render_view_overlay`;
    player presentation applied outside that hook, such as Globo's HUD and
    weather composition, is excluded just as it is from `render_views`.
    """
    from dataclasses import fields
    import torch
    from .player_position import _broadcast, _normalize_world_indices

    idx = _normalize_world_indices(world, world_indices)
    count = int(idx.numel())
    if not bool(((idx >= 0) & (idx < world.num_worlds)).all()):
        raise ValueError("camera world indices are outside the world batch")
    eye = torch.as_tensor(cameras.eye, device=world.torch_device, dtype=torch.float32).reshape(-1, 3)
    if int(eye.shape[0]) == 1:
        eye = eye.expand(count, 3)
    if int(eye.shape[0]) != count:
        raise ValueError(f"expected {count} camera eyes")
    yaw = _broadcast(cameras.yaw, count, world.torch_device)
    pitch = _broadcast(cameras.pitch, count, world.torch_device)
    poses = CameraPoses(eye=eye.clone(), yaw=yaw.clone(), pitch=pitch.clone())
    rgba = torch.empty((count, world.render_height, world.render_width, 4), dtype=torch.uint8,
                       device=world.torch_device)
    depth = torch.empty((count, world.render_height, world.render_width, 1), dtype=torch.float32,
                        device=world.torch_device)
    selected = torch.unique(idx)
    # Optional hit-face storage is a one-cell placeholder when disabled. It is
    # never written by that rendering specialization, so only save per-world
    # targets. Array objects stay bound to the same Warp views throughout.
    saved = [(getattr(world.frame, field.name), getattr(world.frame, field.name).index_select(0, selected))
             for field in fields(world.frame)
             if int(getattr(world.frame, field.name).shape[0]) == world.num_worlds]
    dirty = world.episode.render_dirty.index_select(0, selected)
    try:
        for view in range(count):
            slot = idx[view:view + 1]
            render_views(world, CameraPoses(eye[view:view + 1], yaw[view:view + 1],
                                           pitch[view:view + 1]), slot)
            rgba[view:view + 1].copy_(world.frame.rgba.index_select(0, slot))
            depth[view:view + 1].copy_(world.frame.depth.index_select(0, slot))
    finally:
        for target, original in saved:
            target.index_copy_(0, selected, original)
        world.episode.render_dirty.index_copy_(0, selected, dirty)
    return CameraFrames(rgba=rgba, depth=depth, cameras=poses, world_indices=idx.clone())


__all__ = ["CameraFrames", "CameraPoses", "player_camera_poses", "render_camera_frames", "render_views"]
