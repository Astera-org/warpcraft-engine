from __future__ import annotations

from warpcraft.engine.execution_stream import on_execution_stream

# Changing world content while an environment is live.
#
# Big picture:
#   Experiments change the world between trials: a barrier appears, a goal is
#   hidden, a cue block is swapped, a portal wall stops colliding. Doing that
#   by hand meant writing voxels and material tensors directly, keeping the
#   CPU and device material tables in sync, and re-applying the change after
#   every reset. This module offers three operations, each with one lifetime:
#
#     edit_voxels          chosen worlds, this episode   (the next reset restores the world)
#     edit_source_voxels   every world, permanently      (replayed after every reset)
#     update_materials     every world, permanently      (per-block rules such as collision)
#
#   Coordinates are global block coordinates, the same frame as
#   `set_player_position` and `SourceWorld.spawn`. Every operation marks the
#   affected frames dirty so the next `render()` shows the change.
#
#   Permanent edits are kept as one list on the env. After any reset, whatever
#   rebuilt the world (the dense source, a maze bank), the engine replays the
#   list into the reset worlds; source-backed window refills read the edited
#   dense source. Worlds whose terrain is generated on the fly (Globo, Diamond
#   streaming) have no stored world to edit, and reject permanent edits.
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import torch


# Material tables that stay per-block rules on the device and so can change
# at runtime: every block-indexed tensor of `world.materials` except the ones
# that feed render structures built once (texture indices into the atlases,
# draw type and nodebox extents, which also shape the item-icon atlas).
_BUILD_TIME_MATERIAL_FIELDS = frozenset(
    {"face_texture_index", "xcross_texture_index", "drawtype", "aabb_min", "aabb_max"}
)


@dataclass
class PermanentVoxelEdits:
    coords: torch.Tensor    # [M, 3] int32 global block coordinates, one entry per cell
    blocks: torch.Tensor    # [M] uint8
    # Launch inputs for the per-reset replay, built once per edit list so the
    # step path does no packet building and no host round trip.
    replay_inputs: list | None = None
    reset_mask: torch.Tensor | None = None   # [N] int32 scratch the replay reads

    @property
    def count(self) -> int:
        return int(self.coords.shape[0])


def empty_permanent_edits(device) -> PermanentVoxelEdits:
    import torch

    return PermanentVoxelEdits(
        coords=torch.zeros((0, 3), dtype=torch.int32, device=device),
        blocks=torch.zeros((0,), dtype=torch.uint8, device=device),
    )


@on_execution_stream
def edit_voxels(world, coords: np.ndarray | torch.Tensor, blocks, *, world_indices=None) -> None:
    """Set blocks in the chosen worlds for the rest of this episode.

    Every coordinate must lie inside the source world and inside the window's
    fixed z range. On sliding worlds the edit is recorded in the persistent
    overlay, so it holds wherever the window is: cells outside the current
    window appear when their page is filled, and window slides or far
    teleports keep it. The overlay holds `edit_capacity` cells per world,
    shared with gameplay edits; an edit list that could overflow it raises
    (once gameplay has filled the overlay, which then evicts its oldest
    entries, every further `edit_voxels` raises until the next reset). On
    non-sliding worlds every cell must lie inside the window. A reset
    restores the world.
    """
    import torch

    from .player_position import _normalize_world_indices

    idx = torch.unique(_normalize_world_indices(world, world_indices))
    coords_t, blocks_t = _edit_list(world, coords, blocks)
    if int(idx.numel()) == 0 or int(coords_t.shape[0]) == 0:
        return
    _require_inside_window_z(world, coords_t)
    if int(world.sliding_enabled_default) != 0:
        used = int(world.world.edit_count.index_select(0, idx).max())
        if used + int(coords_t.shape[0]) > int(world.edit_capacity):
            raise ValueError(
                f"edit_voxels: {int(coords_t.shape[0])} cells on top of {used} recorded edits exceed "
                f"the overlay capacity ({int(world.edit_capacity)} per world)"
            )
    else:
        _require_inside_fixed_window(world, coords_t)
    _launch_window_edits(world, idx, coords_t, blocks_t, episode_edit=True)
    _mark_light_dirty(world, idx)


@on_execution_stream
def edit_source_voxels(world, coords: np.ndarray | torch.Tensor, blocks) -> None:
    """Set blocks in every world, permanently.

    Every world sees the change now, and the engine replays it after every
    reset; refills of source-backed sliding windows read it from the edited
    source. Later edits of the same cell win.
    """
    import torch

    if world.terrain.is_generated:
        raise ValueError("edit_source_voxels: this world generates terrain on the fly and has no stored world to edit")
    coords_t, blocks_t = _edit_list(world, coords, blocks)
    if int(coords_t.shape[0]) == 0:
        return
    source = world.world.source_world
    source_local = coords_t.to(torch.long) - _source_origin(world)
    source[source_local[:, 0], source_local[:, 1], source_local[:, 2]] = blocks_t

    merged = world.permanent_voxel_edits
    world.permanent_voxel_edits = _with_replay_inputs(
        world,
        *_last_write_wins(torch.cat((merged.coords, coords_t)), torch.cat((merged.blocks, blocks_t))),
    )
    all_worlds = torch.arange(world.num_worlds, dtype=torch.long, device=world.torch_device)
    _launch_window_edits(world, all_worlds, coords_t, blocks_t, episode_edit=False)
    _mark_light_dirty(world, all_worlds)


def replay_permanent_edits(world, reset_mask) -> None:
    """Re-apply the permanent edit list to the worlds flagged in `reset_mask`.

    Runs on the step path whenever permanent edits exist: device work only,
    no host round trip, launch inputs prepared when the list changed.
    """
    import warp as wp

    from .content_edit_kernels import replay_permanent_edits_kernel

    edits = world.permanent_voxel_edits
    edits.reset_mask.copy_(reset_mask)
    wp.launch(replay_permanent_edits_kernel, dim=int(world.num_worlds), inputs=edits.replay_inputs, device=world.device)
    if world.point_light is not None:
        world.point_light.dirty.copy_(world.point_light.dirty.logical_or(reset_mask).to(world.point_light.dirty.dtype))
        world.point_light.needs_update = True
    # Environments with their own light caches refresh the replayed worlds.
    world.invalidate_env_light(reset_mask)


def _with_replay_inputs(world, coords_t, blocks_t) -> PermanentVoxelEdits:
    import torch
    import warp as wp

    from .kernel_components import make_episode_state
    from .runtime_api import (
        build_runtime_sliding_component,
        build_runtime_world_geometry_component,
        build_runtime_world_storage_component,
    )

    reset_mask = torch.zeros((world.num_worlds,), dtype=torch.int32, device=world.torch_device)
    edits = PermanentVoxelEdits(coords=coords_t, blocks=blocks_t, reset_mask=reset_mask)
    edits.replay_inputs = [
        build_runtime_world_storage_component(world),
        build_runtime_sliding_component(world),
        build_runtime_world_geometry_component(world),
        make_episode_state(world.bindings.episode),
        wp.from_torch(reset_mask, dtype=wp.int32),
        wp.from_torch(edits.coords, dtype=wp.int32),
        wp.from_torch(edits.blocks, dtype=wp.uint8),
    ]
    return edits


@on_execution_stream
def update_materials(world, block_ids, **tables) -> None:
    """Change per-block material rules for every world, CPU and device together.

    `update_materials(env, [wall_id], collision_solid=0)` makes a wall
    walk-through. Accepted names are the block-indexed tables of
    `world.materials` except those that feed render structures built once
    (texture indices, `drawtype`, `aabb_min/max`). `block_alpha` only affects
    blocks drawn as transparent.
    """
    world.light_selection.graph = None
    import dataclasses

    import numpy as np
    import torch

    runtime_fields = {
        field.name
        for field in dataclasses.fields(world.materials)
        if isinstance(getattr(world.materials, field.name), torch.Tensor)
    } - _BUILD_TIME_MATERIAL_FIELDS
    unknown = sorted(set(tables) - runtime_fields)
    if unknown:
        raise ValueError(f"update_materials: unknown or build-time material tables {unknown}")
    ids = np.asarray(block_ids, dtype=np.int64).reshape(-1)
    converted = {}
    for name, value in tables.items():
        cpu_table = getattr(world.material_tables, name)
        if ids.size and (ids.min() < 0 or ids.max() >= cpu_table.shape[0]):
            raise ValueError(f"update_materials: block ids must lie in [0, {cpu_table.shape[0]})")
        converted[name] = np.broadcast_to(np.asarray(value, dtype=cpu_table.dtype), cpu_table[ids].shape)
    device_ids = torch.as_tensor(ids, device=world.torch_device)
    for name, values in converted.items():
        getattr(world.material_tables, name)[ids] = values
        getattr(world.materials, name)[device_ids] = torch.as_tensor(np.array(values), device=world.torch_device)
    world.invalidate_render()
    _mark_light_dirty(world, torch.arange(world.num_worlds, dtype=torch.long, device=world.torch_device))


def _source_origin(world):
    import torch

    return torch.tensor(
        [world.source_origin_x, world.source_origin_y, world.source_origin_z],
        dtype=torch.long,
        device=world.torch_device,
    )


def _edit_list(world, coords, blocks):
    import torch

    coords_t = torch.as_tensor(coords, dtype=torch.int32, device=world.torch_device).reshape(-1, 3).contiguous()
    blocks_t = torch.as_tensor(blocks, dtype=torch.uint8, device=world.torch_device).reshape(-1)
    if int(blocks_t.numel()) == 1:
        blocks_t = blocks_t.expand(int(coords_t.shape[0]))
    if int(blocks_t.numel()) != int(coords_t.shape[0]):
        raise ValueError(f"expected one block per coordinate ({int(coords_t.shape[0])}), got {int(blocks_t.numel())}")
    source_local = coords_t.to(torch.long) - _source_origin(world)
    # Streaming generators declare logical bounds larger than their bootstrap
    # source tensor. Edits address that logical terrain, just like movement and
    # refill; the bootstrap allocation is not the generated world's extent.
    bounds = torch.tensor((world.source_x,world.source_y,world.source_z),
                          dtype=torch.long,device=world.torch_device)
    if not bool(((source_local >= 0) & (source_local < bounds)).all()):
        raise ValueError("every edited coordinate must lie inside the source world")
    return _last_write_wins(coords_t, blocks_t.contiguous())


def _last_write_wins(coords_t, blocks_t):
    # One entry per cell, keeping the last write: the kernel and a tensor
    # scatter must agree on what a repeated cell ends up holding.
    import torch

    count = int(coords_t.shape[0])
    if count == 0:
        return coords_t, blocks_t
    unique, inverse = torch.unique(coords_t, dim=0, return_inverse=True)
    last = torch.full((int(unique.shape[0]),), -1, dtype=torch.long, device=coords_t.device)
    last.scatter_reduce_(0, inverse, torch.arange(count, device=coords_t.device), reduce="amax")
    return coords_t[last].contiguous(), blocks_t[last].contiguous()


def _require_inside_window_z(world, coords_t) -> None:
    local_z = coords_t[:, 2].to(dtype=coords_t.dtype) - int(world.window_origin_z)
    if not bool(((local_z >= 0) & (local_z < int(world.window_z))).all()):
        raise ValueError("edit_voxels: every cell must lie inside the window's z range")


def _require_inside_fixed_window(world, coords_t) -> None:
    import torch

    origin = torch.tensor(
        [int(world.sliding.window_origin_x[0]), int(world.sliding.window_origin_y[0]), int(world.window_origin_z)],
        dtype=torch.long,
        device=world.torch_device,
    )
    local = coords_t.to(torch.long) - origin
    shape = torch.tensor([world.window_x, world.window_y, world.window_z], dtype=torch.long, device=world.torch_device)
    if not bool(((local >= 0) & (local < shape)).all()):
        raise ValueError("edit_voxels: on a world without sliding windows every cell must lie inside the window")


def _launch_window_edits(world, idx, coords_t, blocks_t, *, episode_edit: bool) -> None:
    import torch
    import warp as wp

    from .content_edit_kernels import apply_global_voxel_edits_kernel
    from .kernel_components import make_episode_state
    from .runtime_api import (
        build_runtime_sliding_component,
        build_runtime_world_geometry_component,
        build_runtime_world_storage_component,
    )

    wp.launch(
        apply_global_voxel_edits_kernel,
        dim=int(idx.numel()),
        inputs=[
            build_runtime_world_storage_component(world),
            build_runtime_sliding_component(world),
            build_runtime_world_geometry_component(world),
            make_episode_state(world.bindings.episode),
            wp.from_torch(idx.to(torch.int32), dtype=wp.int32),
            wp.from_torch(coords_t, dtype=wp.int32),
            wp.from_torch(blocks_t, dtype=wp.uint8),
            int(episode_edit),
        ],
        device=world.device,
    )


def _mark_light_dirty(world, idx) -> None:
    import torch

    if world.point_light is not None:
        world.point_light.dirty[idx] = 1
        world.point_light.needs_update = True
    # Envs with flood-fill light re-propagate only worlds flagged here
    # (point light; Diamond also keeps a sky-light cache).
    edited = torch.zeros(world.num_worlds, dtype=torch.bool, device=world.torch_device)
    world.invalidate_env_light(edited.index_fill_(0, idx, True))


__all__ = [
    "PermanentVoxelEdits",
    "edit_source_voxels",
    "edit_voxels",
    "replay_permanent_edits",
    "update_materials",
]
