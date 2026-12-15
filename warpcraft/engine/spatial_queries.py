from __future__ import annotations

# Spatial sensing reads the live page ring and material rules without stepping
# the simulation. Rays report point intersections; probes advance a body through
# the actual collision resolver, including auto-step. Sensor layouts and bump
# thresholds remain the caller's policy.
from dataclasses import dataclass
import torch
import warp as wp

from .constants import SIMULATION_DT
from .contracts import RayMask
from .execution_stream import on_execution_stream
from .grid_types import GridShape, RayHit, WindowVoxelView, make_grid_shape, make_window_voxel_view
from .kernel_components import BlockRules, MovementParams, PlayerState, make_block_rules, make_movement_params, make_player_state
from .movement_kernels import initialize_step_state, resolve_movement_collisions, resolve_topology_collisions
from .raycast_dda import clip_ray_to_world_bounds, intersect_ray_cell_aabb, make_empty_ray_hit, raycast_resume_next_block
from .material_tables import DRAWTYPE_TRANSPARENT
from .topology_state import TopologyPacket, MAX_PORTAL_CROSSINGS
from .topology_geometry import map_portal_point, nearest_portal, rotate_portal_vector


@dataclass(frozen=True)
class RaycastResult:
    distance: torch.Tensor  # [K] path distance; max_distance when unobstructed and not truncated
    position: torch.Tensor  # [K, 3] global coordinates
    normal: torch.Tensor    # [K, 3], zero when no hit
    block: torch.Tensor     # [K] int32, air when no hit
    valid: torch.Tensor     # [K] bool
    truncated: torch.Tensor # [K] bool, transition budget exhausted


@wp.struct
class SpatialQueryInputs:
    worlds: wp.array(dtype=wp.int32)
    origin: wp.array(dtype=wp.vec3)
    offset: wp.array(dtype=wp.vec3)
    direction: wp.array(dtype=wp.vec3)
    distance: wp.array(dtype=wp.float32)


@wp.struct
class QueryScene:
    topology: TopologyPacket
    window: WindowVoxelView
    rules: BlockRules
    shape: GridShape
    drawtype: wp.array(dtype=wp.uint8)
    alpha: wp.array(dtype=wp.float32)


@wp.struct
class RaycastOutputs:
    distance: wp.array(dtype=wp.float32)
    position: wp.array(dtype=wp.vec3)
    normal: wp.array(dtype=wp.vec3)
    block: wp.array(dtype=wp.int32)
    valid: wp.array(dtype=wp.bool)
    truncated: wp.array(dtype=wp.bool)


@wp.func
def raycast_scene(scene: QueryScene, world: int, origin: wp.vec3,
                  direction: wp.vec3, max_distance: float, mask: int) -> RayHit:
    result = make_empty_ray_hit()
    clip = clip_ray_to_world_bounds(origin, direction, max_distance, scene.shape)
    if clip.valid == 0:
        return result
    entry = wp.max(0.0, clip.t_enter)
    shift = entry
    if entry > 0.0:
        shift = entry + 1.0e-4
    inside = origin + direction * shift
    resume = float(0.0)
    for _ in range(scene.shape.x + scene.shape.y + scene.shape.z + 3):
        candidate = raycast_resume_next_block(scene.window, world, inside, direction, scene.shape, resume)
        if candidate.valid == 0 or shift + candidate.distance > max_distance:
            break
        block = candidate.block
        solid = (mask & int(RayMask.SOLID)) != 0 and scene.rules.collision_solid[block] != wp.uint8(0)
        visible = (mask & int(RayMask.VISIBLE)) != 0
        if scene.drawtype[block] == wp.uint8(DRAWTYPE_TRANSPARENT) and scene.alpha[block] <= 0.0:
            visible = False
        if solid or visible:
            hit = intersect_ray_cell_aabb(inside, direction, candidate.bx, candidate.by, candidate.bz,
                scene.rules.aabb_min[block, 0], scene.rules.aabb_min[block, 1], scene.rules.aabb_min[block, 2],
                scene.rules.aabb_max[block, 0], scene.rules.aabb_max[block, 1], scene.rules.aabb_max[block, 2])
            if hit.valid != 0 and shift + hit.distance <= max_distance:
                result = candidate
                result.distance = shift + hit.distance
                result.nx = hit.nx
                result.ny = hit.ny
                result.nz = hit.nz
                if entry > 0.0 and hit.distance <= 1.0e-4:
                    result.distance = entry
                    result.nx = clip.enter_nx
                    result.ny = clip.enter_ny
                    result.nz = clip.enter_nz
                return result
        resume = candidate.exit_distance + 1.0e-4
    return result


@wp.kernel(enable_backward=False)
def raycast_kernel(scene: QueryScene, queries: SpatialQueryInputs, mask: int, output: RaycastOutputs):
    row = wp.tid()
    origin = queries.origin[row]
    direction = queries.direction[row]
    remaining = queries.distance[row]
    distance = float(0.0)
    normal = wp.vec3(0.0, 0.0, 0.0)
    block = int(0)
    valid = bool(False)
    truncated = bool(False)
    for crossing in range(MAX_PORTAL_CROSSINGS):
        seam = nearest_portal(scene.topology, origin, direction, remaining, 0.0, 0.0)
        segment = remaining
        if seam.index >= 0:
            segment = wp.min(segment, seam.distance)
        hit = raycast_scene(scene, queries.worlds[row], origin, direction, segment, mask)
        if hit.valid != 0:
            distance = distance + hit.distance
            origin = origin + direction * hit.distance
            normal = wp.vec3(hit.nx, hit.ny, hit.nz)
            block = hit.block
            valid = True
            break
        origin = origin + direction * segment
        distance = distance + segment
        remaining = remaining - segment
        if remaining <= 1.0e-6 or seam.index < 0:
            break
        if seam.passable == 0:
            truncated = True
            break
        origin = map_portal_point(scene.topology, seam.index, origin)
        direction = rotate_portal_vector(direction, scene.topology.rotation[seam.index])
        if crossing == MAX_PORTAL_CROSSINGS - 1:
            truncated = True
    output.distance[row] = distance
    output.position[row] = origin + queries.offset[row]
    output.normal[row] = normal
    output.block[row] = block
    output.valid[row] = valid
    output.truncated[row] = truncated


@wp.func
def probe_piece(scene: QueryScene, player: PlayerState, movement: MovementParams,
                world: int, position: wp.vec3, delta: wp.vec2) -> wp.vec4:
    state = initialize_step_state(player, movement, world)
    state.pos_x = position[0]
    state.pos_y = position[1]
    state.pos_z = position[2]
    state.vel_x = delta[0] / SIMULATION_DT
    state.vel_y = delta[1] / SIMULATION_DT
    target_x = state.pos_x + state.vel_x * SIMULATION_DT
    target_y = state.pos_y + state.vel_y * SIMULATION_DT
    state = resolve_movement_collisions(scene.window, scene.rules, world, scene.shape, movement, state)
    blocked = float(0.0)
    if state.pos_x != target_x or state.pos_y != target_y:
        blocked = 1.0
    return wp.vec4(blocked, state.pos_x, state.pos_y, state.pos_z)


@wp.kernel(enable_backward=False)
def probe_kernel(scene: QueryScene, player: PlayerState, movement: MovementParams,
                 queries: SpatialQueryInputs, output: wp.array(dtype=wp.float32)):
    row = wp.tid()
    world = queries.worlds[row]
    position = queries.origin[row]
    direction = queries.direction[row]
    limit = queries.distance[row]
    if scene.topology.count[0] > 0:
        state = initialize_step_state(player, movement, world)
        state.pos_x = position[0]
        state.pos_y = position[1]
        state.pos_z = position[2]
        state.vel_x = direction[0] * limit / SIMULATION_DT
        state.vel_y = direction[1] * limit / SIMULATION_DT
        motion = resolve_topology_collisions(
            scene.topology, scene.window, scene.rules, world, scene.shape, movement, state, 0,
        )
        output[row] = motion.distance
        return
    traveled = float(0.0)
    for _ in range(int(wp.ceil(limit / 0.1))):
        piece_length = wp.min(0.1, limit - traveled)
        delta = wp.vec2(direction[0], direction[1]) * piece_length
        piece = probe_piece(scene, player, movement, world, position, delta)
        if piece[0] != 0.0:
            low, high = float(0.0), piece_length
            for _bisect in range(20):
                middle = 0.5 * (low + high)
                probe = probe_piece(scene, player, movement, world, position,
                                    wp.vec2(direction[0], direction[1]) * middle)
                if probe[0] != 0.0:
                    high = middle
                else:
                    low = middle
            traveled = traveled + low
            break
        position = wp.vec3(piece[1], piece[2], piece[3])
        traveled = traveled + piece_length
    output[row] = wp.min(traveled, limit)


def _prepare_query(world, start, direction, max_distance, world_indices):
    from .player_position import _normalize_world_indices, _window_origin_xyz
    indices = _normalize_world_indices(world, world_indices)
    count = int(indices.numel())
    device = world.torch_device
    origin = torch.as_tensor(start, dtype=torch.float32, device=device).reshape(-1, 3)
    heading = torch.as_tensor(direction, dtype=torch.float32, device=device).reshape(-1, 3)
    distance = torch.as_tensor(max_distance, dtype=torch.float32, device=device).reshape(-1)
    if int(distance.numel()) == 1:
        distance = distance.expand(count)
    if origin.shape != (count, 3) or heading.shape != (count, 3) or distance.shape != (count,):
        raise ValueError(f"expected {count} query origins, directions and ranges")
    if not bool(((indices >= 0) & (indices < world.num_worlds)).all()):
        raise ValueError("query world indices are outside the world batch")
    norm = heading.norm(dim=1)
    if not bool(torch.isfinite(origin).all() & torch.isfinite(norm).all() & (norm > 0).all()
                & torch.isfinite(distance).all() & (distance >= 0).all()):
        raise ValueError("queries require finite origins, non-zero directions and finite non-negative ranges")
    offset = _window_origin_xyz(world, indices).contiguous()
    inputs = SpatialQueryInputs()
    inputs.worlds = wp.from_torch(indices.to(torch.int32))
    inputs.origin = wp.from_torch((origin - offset).contiguous(), dtype=wp.vec3)
    inputs.offset = wp.from_torch(offset, dtype=wp.vec3)
    inputs.direction = wp.from_torch((heading / norm[:, None]).contiguous(), dtype=wp.vec3)
    inputs.distance = wp.from_torch(distance.contiguous())
    return inputs, count


def _query_scene(world) -> QueryScene:
    scene = QueryScene()
    scene.topology = world.bindings.world.topology
    scene.window = make_window_voxel_view(voxels=world.bindings.world.voxels,
        sliding_enabled=world.bindings.sliding.sliding_enabled,
        ring_base_px=world.bindings.sliding.ring_base_px, ring_base_py=world.bindings.sliding.ring_base_py)
    scene.rules = make_block_rules(world.bindings.materials)
    scene.shape = make_grid_shape(world.window_x, world.window_y, world.window_z)
    scene.drawtype = world.bindings.materials.drawtype
    scene.alpha = world.bindings.materials.block_alpha
    return scene


@on_execution_stream
def raycast(world, origin, direction, max_distance, *, world_indices=None, mask: RayMask = RayMask.SOLID) -> RaycastResult:
    """Batched global-coordinate point rays against live voxels and nodeboxes.

    VISIBLE tests occupied geometry, with zero-alpha transparent cells omitted;
    it does not sample texture alpha. SOLID uses the collision material table.
    Position and normal are in the final chart. A vertex ambiguity or 64-seam
    budget exhaustion sets truncated; callers must not treat that as free space.
    """
    if int(mask) <= 0 or int(mask) & ~int(RayMask.SOLID | RayMask.VISIBLE):
        raise ValueError("unknown ray mask")
    queries, count = _prepare_query(world, origin, direction, max_distance, world_indices)
    device = world.torch_device
    result = RaycastResult(torch.empty(count, dtype=torch.float32, device=device), torch.empty((count, 3), dtype=torch.float32, device=device),
        torch.empty((count, 3), dtype=torch.float32, device=device), torch.empty(count, dtype=torch.int32, device=device),
        torch.empty(count, dtype=torch.bool, device=device), torch.empty(count, dtype=torch.bool, device=device))
    outputs = RaycastOutputs()
    outputs.distance = wp.from_torch(result.distance)
    outputs.position = wp.from_torch(result.position, dtype=wp.vec3)
    outputs.normal = wp.from_torch(result.normal, dtype=wp.vec3)
    outputs.block = wp.from_torch(result.block)
    outputs.valid = wp.from_torch(result.valid)
    outputs.truncated = wp.from_torch(result.truncated)
    if count:
        wp.launch(raycast_kernel, dim=count, inputs=[_query_scene(world), queries, int(mask), outputs], device=world.device)
    return result


@on_execution_stream
def probe_body(world, start, direction, max_distance, *, world_indices=None) -> torch.Tensor:
    """Horizontal body travel with the current actor's grounded/vertical state.

    The resolver, 0.1-unit march and 20 bisections retain the existing research
    whisker's auto-step semantics. This query changes no simulation tensors.
    """
    if not bool((torch.as_tensor(direction, device=world.torch_device).reshape(-1, 3)[:, 2] == 0).all()):
        raise ValueError("body probes require horizontal directions")
    queries, count = _prepare_query(world, start, direction, max_distance, world_indices)
    output = torch.empty(count, dtype=torch.float32, device=world.torch_device)
    if count:
        wp.launch(probe_kernel, dim=count, inputs=[_query_scene(world), make_player_state(world.bindings.player),
            make_movement_params(world.movement), queries, wp.from_torch(output)], device=world.device)
    return output
