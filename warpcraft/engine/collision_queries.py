from __future__ import annotations

# Batched collision queries for sensing and planning.
#
# Big picture:
#   Agents and controllers ask "how far could the body move this way before
#   touching a wall?" (whisker sensors, wall-safe step planning, forward
#   probes). Answering it outside the engine meant marching the movement
#   resolver in small pieces and bisecting, which is slow and only as exact as
#   the piece size. This query uses the same swept-box test as the swept
#   movement resolve. For a move along one horizontal axis without auto-step
#   they agree exactly; motion resolves z, x, then y separately and slides
#   along walls, so a diagonal query stops at a wall the body would slide
#   along.
#
#   sweep_body(world, start, direction, max_distance)
#       start      [K, 3] GLOBAL feet position of the player-sized box
#                  (player.pos is window-local; use read_player_pose)
#       direction  [K, 3] travel direction, non-zero (normalized here)
#       max_distance  finite, non-negative range, scalar or [K]
#       returns    [K] free distance, at most max_distance
#
#   Cost grows with the volume of the swept box, so it suits sensor ranges of
#   a few blocks, not long probes.
import torch
import warp as wp

from .execution_stream import on_execution_stream
from .collision_geometry import sweep_aabb_free_distance
from .grid_types import GridShape, WindowVoxelView, make_grid_shape, make_window_voxel_view
from .kernel_components import BlockRules, make_block_rules
from .topology_state import TopologyPacket
from .topology_geometry import sweep_topology


@wp.kernel(enable_backward=False)
def sweep_body_kernel(
    topology: TopologyPacket,
    window: WindowVoxelView,
    rules: BlockRules,
    shape: GridShape,
    world_indices: wp.array(dtype=wp.int32),
    start_local: wp.array(dtype=wp.vec3),
    direction: wp.array(dtype=wp.vec3),
    max_distance: wp.array(dtype=wp.float32),
    half_width: float,
    height: float,
    free_distance: wp.array(dtype=wp.float32),
):
    query = wp.tid()
    feet = start_local[query]
    box_min = wp.vec3(feet[0] - half_width, feet[1] - half_width, feet[2])
    box_max = wp.vec3(feet[0] + half_width, feet[1] + half_width, feet[2] + height)
    if topology.count[0] > 0:
        travel = sweep_topology(topology, window, rules, int(world_indices[query]), shape, feet,
            wp.normalize(direction[query]), max_distance[query], half_width, height)
        free_distance[query] = travel.distance
        return
    free_distance[query] = sweep_aabb_free_distance(
        window, rules.collision_solid, rules.aabb_min, rules.aabb_max,
        int(world_indices[query]), shape, box_min, box_max,
        wp.normalize(direction[query]), max_distance[query],
    )


@on_execution_stream
def sweep_body(world, start, direction, max_distance, *, world_indices=None) -> torch.Tensor:
    from .player_position import _normalize_world_indices, _window_origin_xyz

    idx = _normalize_world_indices(world, world_indices)
    count = int(idx.numel())
    device = world.torch_device
    start_t = torch.as_tensor(start, dtype=torch.float32, device=device).reshape(-1, 3)
    direction_t = torch.as_tensor(direction, dtype=torch.float32, device=device).reshape(-1, 3)
    distance_t = torch.as_tensor(max_distance, dtype=torch.float32, device=device).reshape(-1)
    if int(distance_t.numel()) == 1:
        distance_t = distance_t.expand(count)
    if not (int(start_t.shape[0]) == int(direction_t.shape[0]) == int(distance_t.numel()) == count):
        raise ValueError(f"sweep_body: expected {count} starts, directions and distances")
    # A non-finite start would floor to arbitrary cell bounds in the kernel's
    # cell walk, as probe_body's checks already rule out for its queries.
    if not bool(torch.isfinite(start_t).all()):
        raise ValueError("sweep_body: every start must be finite")
    direction_norm = direction_t.norm(dim=1)
    if not bool((torch.isfinite(direction_norm) & (direction_norm > 0)).all()):
        raise ValueError("sweep_body: every direction must be finite and non-zero")
    if not bool((torch.isfinite(distance_t) & (distance_t >= 0)).all()):
        raise ValueError("sweep_body: every max_distance must be finite and non-negative")
    start_local = (start_t - _window_origin_xyz(world, idx)).contiguous()
    free = torch.empty((count,), dtype=torch.float32, device=device)
    if count == 0:
        return free
    wp.launch(
        sweep_body_kernel,
        dim=count,
        inputs=[
            world.bindings.world.topology,
            make_window_voxel_view(
                voxels=world.bindings.world.voxels,
                sliding_enabled=world.bindings.sliding.sliding_enabled,
                ring_base_px=world.bindings.sliding.ring_base_px,
                ring_base_py=world.bindings.sliding.ring_base_py,
            ),
            make_block_rules(world.bindings.materials),
            make_grid_shape(world.window_x, world.window_y, world.window_z),
            wp.from_torch(idx.to(torch.int32), dtype=wp.int32),
            wp.from_torch(start_local, dtype=wp.vec3),
            wp.from_torch(direction_t.contiguous(), dtype=wp.vec3),
            wp.from_torch(distance_t.contiguous(), dtype=wp.float32),
            float(world.movement.player_half_width),
            float(world.movement.player_height),
            wp.from_torch(free, dtype=wp.float32),
        ],
        device=world.device,
    )
    return free


__all__ = ["sweep_body"]
