from __future__ import annotations

from warpcraft.engine.execution_stream import on_execution_stream

# Player pose in global block coordinates.
#
# `player.pos` is window-local: on sliding worlds it is relative to each
# world's current window origin, which moves as the player walks. Code outside
# the engine should never do that bookkeeping itself. These helpers are the one
# place that converts between the two frames:
#
#   read_player_pose     live state  -> global (pos, yaw, pitch)
#   set_player_position  global pose -> live state (recenters windows if needed)
#   offset_player_position  relative move, built on the two above
import math
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, TypeAlias

import torch

from .contracts import PlayerDebugField, RenderDirtyState


if TYPE_CHECKING:
    import numpy.typing as npt

    from .runtime_api import Environment

# World selection: None = every world, else world slots.
WorldIndices: TypeAlias = "Sequence[int] | npt.NDArray[Any] | torch.Tensor | None"
# Positions: one (x, y, z) for every selected world, or one row per world.
PositionsLike: TypeAlias = "Sequence[float] | Sequence[Sequence[float]] | npt.NDArray[Any] | torch.Tensor"
# Angles in radians: one value for every selected world, or one per world.
AnglesLike: TypeAlias = "float | Sequence[float] | npt.NDArray[Any] | torch.Tensor"

PITCH_LIMIT_RAD = math.radians(89.0)
_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class PlayerPose:
    pos: torch.Tensor     # [K, 3] float32 global block coordinates, feet height
    yaw: torch.Tensor     # [K] float32 radians, 0 = facing +Y
    pitch: torch.Tensor   # [K] float32 radians


@dataclass(frozen=True)
class ResetState:
    """Explicit episode start for the selected worlds, in global coordinates.

    Every field has one row per selected world. Noise identities belong to
    the caller and remain stable when worlds move between batch slots.
    """

    pose: PlayerPose
    noise_identity: torch.Tensor   # [K] int32


@on_execution_stream
def read_player_pose(environment: Environment, *, world_indices: WorldIndices = None) -> PlayerPose:
    if world_indices is None:
        pos = environment.player.pos.clone()
        pos[:, 0].add_(environment.sliding.window_origin_x)
        pos[:, 1].add_(environment.sliding.window_origin_y)
        if environment.window_origin_z != 0:
            pos[:, 2].add_(float(environment.window_origin_z))
        return PlayerPose(
            pos=pos,
            yaw=environment.player.yaw.clone(),
            pitch=environment.player.pitch.clone(),
        )
    idx = _normalize_world_indices(environment, world_indices)
    return PlayerPose(
        pos=_local_positions_to_global(environment, idx),
        yaw=environment.player.yaw.index_select(0, idx),
        pitch=environment.player.pitch.index_select(0, idx),
    )


@on_execution_stream
def set_player_position(
    environment: Environment,
    *,
    world_indices: WorldIndices = None,
    pos: PositionsLike | None = None,
    yaw: AnglesLike | None = None,
    pitch: AnglesLike | None = None,
    zero_velocity: bool = True,
) -> None:
    if pos is None and yaw is None and pitch is None:
        return

    device = environment.torch_device
    idx = _normalize_world_indices(environment, world_indices)
    count = int(idx.numel())
    if count == 0:
        return
    # A world named twice would get two poses with no rule for which wins,
    # and a far placement would rebuild its window twice.
    if int(torch.unique(idx).numel()) != count:
        raise ValueError("world indices for a pose write must not repeat")

    # Validate the whole pose before a recenter or any player write. A rejected
    # angle must not leave a successfully written position behind.
    yaw_values = _broadcast(yaw, count, device) if yaw is not None else None
    pitch_values = _broadcast(pitch, count, device) if pitch is not None else None

    if pos is not None:
        pos_global = torch.as_tensor(pos, dtype=torch.float32, device=device)
        if pos_global.ndim == 1:
            if pos_global.shape != (3,):
                raise ValueError("position must contain three coordinates")
            pos_global = pos_global.unsqueeze(0).expand(count, 3)
        if pos_global.shape != (count, 3) or not bool(torch.isfinite(pos_global).all()):
            raise ValueError("position must contain finite coordinates with shape [selected worlds, 3]")
        pos_local = _resolve_global_positions_to_local(environment, idx, pos_global.contiguous())
        environment.player.pos.index_copy_(0, idx, pos_local)
        if zero_velocity:
            environment.player.vel.index_fill_(0, idx, 0.0)

        environment.player.on_ground.index_fill_(0, idx, 0)

    # `zero_velocity` means the placed body starts at rest on every axis it
    # sets: a written yaw or pitch also drops the turn rate carried over from
    # camera inertia.
    if yaw is not None:
        yaw_wrapped = torch.remainder(yaw_values + math.pi, _TWO_PI) - math.pi
        environment.player.yaw.index_copy_(0, idx, yaw_wrapped.contiguous())
        if zero_velocity:
            environment.player.yaw_vel.index_fill_(0, idx, 0.0)

    if pitch is not None:
        pitch_clamped = pitch_values.clamp(-PITCH_LIMIT_RAD, PITCH_LIMIT_RAD)
        environment.player.pitch.index_copy_(0, idx, pitch_clamped.contiguous())
        if zero_velocity:
            environment.player.pitch_vel.index_fill_(0, idx, 0.0)

    environment.episode.render_dirty.index_fill_(0, idx, int(RenderDirtyState.VISUALS_INVALIDATED))
    _refresh_pose_debug(environment, idx)


@on_execution_stream
def offset_player_position(
    environment: Environment,
    *,
    world_indices: WorldIndices = None,
    d_pos: PositionsLike | None = None,
    d_yaw: AnglesLike | None = None,
    d_pitch: AnglesLike | None = None,
    local: bool = False,
    zero_velocity: bool = True,
) -> None:
    if d_pos is None and d_yaw is None and d_pitch is None:
        return

    device = environment.torch_device
    idx = _normalize_world_indices(environment, world_indices)
    count = int(idx.numel())
    if count == 0:
        return

    current_yaw = environment.player.yaw.index_select(0, idx)
    current_pitch = environment.player.pitch.index_select(0, idx)

    new_pos = None
    if d_pos is not None:
        delta = torch.as_tensor(d_pos, dtype=torch.float32, device=device)
        if delta.ndim == 1:
            delta = delta.unsqueeze(0).expand(count, 3)
        delta = delta.contiguous()
        if local:
            delta = _rotate_offset_into_facing_frame(delta, current_yaw, current_pitch)
        current_global = _local_positions_to_global(environment, idx)
        new_pos = current_global + delta

    new_yaw = None if d_yaw is None else current_yaw + _broadcast(d_yaw, count, device)
    new_pitch = None if d_pitch is None else current_pitch + _broadcast(d_pitch, count, device)

    set_player_position(
        environment,
        world_indices=idx,
        pos=new_pos,
        yaw=new_yaw,
        pitch=new_pitch,
        zero_velocity=zero_velocity,
    )


# ---------------------------------------------------
#                       Helpers
# ---------------------------------------------------
# Mirror a pose write into the public debug snapshot.
#
# A pose write owns position, velocity, orientation, ground contact and the
# window origin (a far placement recenters the window). Only those columns
# change. Health, air, energy, score, step count and task columns keep the
# values the last step or reset published, because no simulation transition
# happened in between.
def _refresh_pose_debug(environment, idx):
    debug = environment.player.debug
    player = environment.player
    pos = player.pos.index_select(0, idx)
    vel = player.vel.index_select(0, idx)
    columns = {
        PlayerDebugField.POS_X: pos[:, 0],
        PlayerDebugField.POS_Y: pos[:, 1],
        PlayerDebugField.POS_Z: pos[:, 2],
        PlayerDebugField.VEL_X: vel[:, 0],
        PlayerDebugField.VEL_Y: vel[:, 1],
        PlayerDebugField.VEL_Z: vel[:, 2],
        PlayerDebugField.YAW: player.yaw.index_select(0, idx),
        PlayerDebugField.PITCH: player.pitch.index_select(0, idx),
        PlayerDebugField.ON_GROUND: player.on_ground.index_select(0, idx),
        PlayerDebugField.WORLD_ORIGIN_X: environment.sliding.window_origin_x.index_select(0, idx),
        PlayerDebugField.WORLD_ORIGIN_Y: environment.sliding.window_origin_y.index_select(0, idx),
    }
    for field, values in columns.items():
        debug[idx, int(field)] = values.to(debug.dtype)


def _window_origin_xyz(environment, idx):
    device = environment.torch_device
    count = int(idx.numel())
    origin_x = environment.sliding.window_origin_x.index_select(0, idx).to(torch.float32)
    origin_y = environment.sliding.window_origin_y.index_select(0, idx).to(torch.float32)
    origin_z = torch.full((count,), float(environment.window_origin_z), device=device)
    return torch.stack((origin_x, origin_y, origin_z), dim=1)


def _local_positions_to_global(environment, idx):
    return environment.player.pos.index_select(0, idx) + _window_origin_xyz(environment, idx)


def _resolve_global_positions_to_local(environment, idx, pos_global):
    window_x = int(environment.window_x)
    window_y = int(environment.window_y)
    origin = _window_origin_xyz(environment, idx)
    local = pos_global - origin

    if int(environment.sliding_enabled_default):
        outside = (
            (local[:, 0] < 0.0) | (local[:, 0] >= window_x)
            | (local[:, 1] < 0.0) | (local[:, 1] >= window_y)
        )
        if bool(outside.any()):
            new_origin_x = _recentered_origin(
                pos_global[:, 0], window_x, environment.source_origin_x, environment.source_x,
                environment.initial_window_origin_x)
            new_origin_y = _recentered_origin(
                pos_global[:, 1], window_y, environment.source_origin_y, environment.source_y,
                environment.initial_window_origin_y)
            recenter_idx = idx[outside]
            environment.sliding.window_origin_x[recenter_idx] = new_origin_x[outside].to(torch.int32)
            environment.sliding.window_origin_y[recenter_idx] = new_origin_y[outside].to(torch.int32)
            environment.sliding.ring_base_px[recenter_idx] = 0
            environment.sliding.ring_base_py[recenter_idx] = 0
            environment.sliding.pending_shift_dx_page[recenter_idx] = 0
            environment.sliding.pending_shift_dy_page[recenter_idx] = 0
            local[:, 0] = torch.where(outside, pos_global[:, 0] - new_origin_x, local[:, 0])
            local[:, 1] = torch.where(outside, pos_global[:, 1] - new_origin_y, local[:, 1])
            _rebuild_windows_at_new_origin(environment, recenter_idx)

    local[:, 0] = local[:, 0].clamp(0.0, float(window_x) - 1e-3)
    local[:, 1] = local[:, 1].clamp(0.0, float(window_y) - 1e-3)
    local[:, 2] = local[:, 2].clamp(0.0, float(int(environment.window_z)) - 1e-3)
    return local.contiguous()


# The window origin a far placement moves to, per axis. A sliding axis centres
# on the placement and stays inside the source; an axis that does not slide
# (the source is no wider than the window) keeps its fixed placement, as
# compute_runtime_window_layout sets it. That placement centres a narrower
# source in the window, which the source's own origin would not.
def _recentered_origin(global_component, window_extent, source_origin, source_extent, fixed_origin):
    if source_extent <= window_extent:
        return torch.full_like(global_component, float(fixed_origin))
    min_origin = float(source_origin)
    max_origin = float(source_origin) + float(source_extent) - float(window_extent)
    target = torch.round(global_component - window_extent / 2.0)
    return target.clamp(min_origin, max_origin)


def _rebuild_windows_at_new_origin(environment, recenter_idx):
    environment.terrain.fill_windows(environment, recenter_idx)
    environment.world.placed_mask[recenter_idx] = 0
    # The rebuild copies terrain only; this episode's edits live in the
    # persistent overlay and are written back into the new window.
    if int(environment.edit_capacity) > 0:
        _reapply_overlay(environment, recenter_idx)
    from .world_content import _mark_light_dirty
    _mark_light_dirty(environment, recenter_idx)
    environment.after_window_recenter(recenter_idx)


def _reapply_overlay(environment, world_indices):
    import warp as wp

    from .content_edit_kernels import reapply_overlay_to_window_kernel
    from .runtime_api import (
        build_runtime_sliding_component,
        build_runtime_world_geometry_component,
        build_runtime_world_storage_component,
    )

    wp.launch(
        reapply_overlay_to_window_kernel,
        dim=(int(world_indices.numel()), int(environment.edit_capacity)),
        inputs=[
            build_runtime_world_storage_component(environment),
            build_runtime_sliding_component(environment),
            build_runtime_world_geometry_component(environment),
            wp.from_torch(world_indices.to(torch.int32), dtype=wp.int32),
        ],
        device=environment.device,
    )


def _rotate_offset_into_facing_frame(delta, yaw, pitch):
    sin_yaw = torch.sin(yaw)
    cos_yaw = torch.cos(yaw)
    sin_pitch = torch.sin(pitch)
    cos_pitch = torch.cos(pitch)

    forward = torch.stack((sin_yaw * cos_pitch, cos_yaw * cos_pitch, sin_pitch), dim=1)
    up = torch.stack((-sin_yaw * sin_pitch, -cos_yaw * sin_pitch, cos_pitch), dim=1)
    left = torch.stack((-cos_yaw, sin_yaw, torch.zeros_like(yaw)), dim=1)

    return (
        left * delta[:, 0:1]
        + up * delta[:, 1:2]
        + forward * delta[:, 2:3]
    )


def _normalize_world_indices(environment, world_indices):
    environment._require_open()
    device = environment.torch_device
    if world_indices is None:
        return torch.arange(int(environment.num_worlds), dtype=torch.long, device=device)
    if isinstance(world_indices, torch.Tensor):
        indices = world_indices.to(device=device, dtype=torch.long).reshape(-1)
    else:
        indices = torch.as_tensor(list(world_indices), dtype=torch.long, device=device)
    if bool(((indices < 0) | (indices >= environment.num_worlds)).any()):
        raise ValueError("world indices are outside the environment batch")
    return indices


def _broadcast(value, count, device):
    tensor = torch.as_tensor(value, dtype=torch.float32, device=device).reshape(-1)
    if tensor.numel() == 1:
        tensor = tensor.expand(count)
    if int(tensor.numel()) != count:
        raise ValueError(f"expected scalar or length-{count} value, got length {int(tensor.numel())}")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("pose angles must be finite")
    return tensor
