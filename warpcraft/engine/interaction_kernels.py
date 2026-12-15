from __future__ import annotations

import warp as wp

from .constants import BLOCK_AIR, BLOCK_DOOR, INVENTORY_SIZE
from .contracts import InteractAction
from .kernel_components import (
    BlockRules,
    MovementParams,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from .push_gravity_kernels import block_is_gravity_affected, resolve_settled_block_coord
from .grid_access import get_block_by_window_coords, get_placed_by_window_coords, is_coord_in_world_bounds
from .grid_types import (
    GridCoord,
    GridShape,
    WindowVoxelView,
    grid_coord,
    grid_shape,
    window_placed_view,
    window_voxel_view,
)
from .persistent_edit_kernels import apply_window_edit
from .raycast_dda import AXIS_X, AXIS_Y, AXIS_Z, raycast_for_interaction
from .runtime_packets import InteractionResult, StepState

PLACEMENT_SURFACE_NUDGE = 0.501


@wp.struct
class PlacementTarget:
    valid: int
    coord: GridCoord


@wp.func
def _player_overlaps_cell(
    c: GridCoord,
    state: StepState,
    movement: MovementParams,
) -> int:
    if (
        wp.float(c.x) < state.pos_x + movement.player_half_width
        and wp.float(c.x + 1) > state.pos_x - movement.player_half_width
        and wp.float(c.y) < state.pos_y + movement.player_half_width
        and wp.float(c.y + 1) > state.pos_y - movement.player_half_width
        and wp.float(c.z) < state.pos_z + movement.player_height
        and wp.float(c.z + 1) > state.pos_z
    ):
        return 1
    return 0


@wp.func
def choose_relaxed_place_target(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    anchor_coord: GridCoord,
    shape: GridShape,
    state: StepState,
    movement: MovementParams,
    eye: wp.vec3,
    direction: wp.vec3,
    hit_distance: float,
    hit_nx: float,
    hit_ny: float,
    hit_nz: float,
) -> PlacementTarget:
    result = PlacementTarget()
    result.valid = 0
    result.coord = anchor_coord

    if is_coord_in_world_bounds(anchor_coord, shape) != 0:
        anchor_block = get_block_by_window_coords(window, world, anchor_coord, shape)
        if anchor_block != BLOCK_AIR and int(materials.replaceable[anchor_block]) != 0:
            if _player_overlaps_cell(anchor_coord, state, movement) != 0:
                return result
            result.valid = 1
            result.coord = anchor_coord
            return result

    hit_point = eye + direction * hit_distance
    target_point = hit_point + PLACEMENT_SURFACE_NUDGE * wp.vec3(hit_nx, hit_ny, hit_nz)
    if (
        target_point[AXIS_X] < 0.0
        or target_point[AXIS_X] >= wp.float(shape.x)
        or target_point[AXIS_Y] < 0.0
        or target_point[AXIS_Y] >= wp.float(shape.y)
        or target_point[AXIS_Z] < 0.0
        or target_point[AXIS_Z] >= wp.float(shape.z)
    ):
        return result

    c = grid_coord(
        wp.int32(wp.floor(target_point[AXIS_X])),
        wp.int32(wp.floor(target_point[AXIS_Y])),
        wp.int32(wp.floor(target_point[AXIS_Z])),
    )
    if is_coord_in_world_bounds(c, shape) == 0:
        return result
    target_block = get_block_by_window_coords(window, world, c, shape)

    if target_block != BLOCK_AIR and int(materials.replaceable[target_block]) == 0:
        return result
    if _player_overlaps_cell(c, state, movement) != 0:
        return result

    result.valid = 1
    result.coord = c

    return result


# Interaction rays start at the player's eyes: the feet position this step
# plus the configured eye height.
@wp.func
def interaction_eye(state: StepState, movement: MovementParams) -> wp.vec3:
    return wp.vec3(state.pos_x, state.pos_y, state.pos_z + movement.eye_height)


# Unit look direction for this step: yaw turns from +y toward +x, pitch
# tilts up from the horizontal plane.
@wp.func
def interaction_direction(state: StepState) -> wp.vec3:
    cos_pitch = wp.cos(state.pitch)
    return wp.vec3(
        wp.sin(state.yaw) * cos_pitch,
        wp.cos(state.yaw) * cos_pitch,
        wp.sin(state.pitch),
    )


@wp.func
def perform_block_interaction(
    storage: WorldStorage,
    materials: BlockRules,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    world: int,
    interact: int,
    state: StepState,
    protected_block: int,
) -> InteractionResult:
    result = InteractionResult()
    result.dirty = 0
    result.did_break = 0
    result.did_place = 0
    result.broken_block = BLOCK_AIR
    result.broken_was_placed = 0
    result.broken_x = 0
    result.broken_y = 0
    result.broken_z = 0

    if interact == int(InteractAction.NOOP):
        return result

    window = window_voxel_view(
        storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py,
    )
    placed_view = window_placed_view(
        storage.placed_mask, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)

    eye = interaction_eye(state, movement)
    direction = interaction_direction(state)
    hit = raycast_for_interaction(window, world, eye, direction, movement.max_interact_distance, shape, materials.drawtype, materials.aabb_min, materials.aabb_max)
    if hit.valid == 0:
        return result

    if interact == int(InteractAction.BREAK_BLOCK):
        hit_coord = grid_coord(hit.bx, hit.by, hit.bz)
        target_block = get_block_by_window_coords(window, world, hit_coord, shape)
        if protected_block >= 0 and target_block == protected_block:
            return result
        result.dirty = 1
        result.did_break = 1
        result.broken_block = target_block
        result.broken_was_placed = get_placed_by_window_coords(placed_view, world, hit_coord, shape)
        result.broken_x = hit.bx
        result.broken_y = hit.by
        result.broken_z = hit.bz
        apply_window_edit(storage, sliding, geometry, world, hit_coord, BLOCK_AIR, 0)
        return result

    if interact != int(InteractAction.PLACE_BLOCK):
        return result

    place_target = choose_relaxed_place_target(
        window, materials, world, grid_coord(hit.bx, hit.by, hit.bz), shape, state, movement,
        eye, direction, hit.distance, hit.nx, hit.ny, hit.nz,
    )
    if place_target.valid == 0:
        return result
    selected = player.selected_block[world]
    if selected <= 0 or selected >= INVENTORY_SIZE:
        return result
    if protected_block >= 0 and selected == protected_block:
        return result
    if player.inventory[world, selected] <= 0:
        return result

    placed_coord = place_target.coord
    if block_is_gravity_affected(materials, selected) != 0:
        placed_coord = resolve_settled_block_coord(
            window, materials, world, placed_coord, shape,
        )
        if (
            wp.float(placed_coord.x) < state.pos_x + movement.player_half_width
            and wp.float(placed_coord.x + 1) > state.pos_x - movement.player_half_width
            and wp.float(placed_coord.y) < state.pos_y + movement.player_half_width
            and wp.float(placed_coord.y + 1) > state.pos_y - movement.player_half_width
            and wp.float(placed_coord.z) < state.pos_z + movement.player_height
            and wp.float(placed_coord.z + 1) > state.pos_z
        ):
            return result

    result.dirty = 1
    result.did_place = 1
    apply_window_edit(storage, sliding, geometry, world, placed_coord, selected, 1)
    player.inventory[world, selected] = player.inventory[world, selected] - 1
    return result


DOOR_SCAN_RADIUS = 2
DOOR_CLUSTER_RADIUS_XY = 4
DOOR_CLUSTER_RADIUS_Z = 2
DOOR_VOXEL_CENTER_OFFSET = 0.5


@wp.func
def clear_door_cluster(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    center_x: int,
    center_y: int,
    center_z: int,
) -> int:
    opened = wp.int32(0)
    window = window_voxel_view(storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    for dz in range(-DOOR_CLUSTER_RADIUS_Z, DOOR_CLUSTER_RADIUS_Z + 1):
        local_z = center_z + dz
        for dy in range(-DOOR_CLUSTER_RADIUS_XY, DOOR_CLUSTER_RADIUS_XY + 1):
            local_y = center_y + dy
            for dx in range(-DOOR_CLUSTER_RADIUS_XY, DOOR_CLUSTER_RADIUS_XY + 1):
                local_x = center_x + dx
                if (
                    get_block_by_window_coords(
                        window, world, grid_coord(local_x, local_y, local_z), shape,
                    )
                    != BLOCK_DOOR
                ):
                    continue
                apply_window_edit(storage, sliding, geometry, world, grid_coord(local_x, local_y, local_z), BLOCK_AIR, 0)
                opened += 1
    return opened


@wp.func
def try_open_nearby_door(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    pos_x: float,
    pos_y: float,
    door_z_min: int,
    door_z_max: int,
    door_proximity_sq: float,
) -> int:
    window = window_voxel_view(storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    center_x = wp.int32(wp.floor(pos_x))
    center_y = wp.int32(wp.floor(pos_y))
    for dy in range(-DOOR_SCAN_RADIUS, DOOR_SCAN_RADIUS + 1):
        local_y = center_y + dy
        for dx in range(-DOOR_SCAN_RADIUS, DOOR_SCAN_RADIUS + 1):
            local_x = center_x + dx
            for local_z in range(door_z_min, door_z_max + 1):
                if (
                    get_block_by_window_coords(
                        window, world, grid_coord(local_x, local_y, local_z), shape,
                    )
                    != BLOCK_DOOR
                ):
                    continue
                dx_center = (wp.float(local_x) + DOOR_VOXEL_CENTER_OFFSET) - pos_x
                dy_center = (wp.float(local_y) + DOOR_VOXEL_CENTER_OFFSET) - pos_y
                if dx_center * dx_center + dy_center * dy_center > door_proximity_sq:
                    continue
                return clear_door_cluster(storage, sliding, geometry, world, local_x, local_y, local_z)
    return 0


@wp.func
def check_source_boundary_escape(
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    pos_x: float,
    pos_y: float,
) -> int:
    abs_x = wp.float(sliding.window_origin_x[world]) + pos_x
    abs_y = wp.float(sliding.window_origin_y[world]) + pos_y
    if (
        abs_x < wp.float(geometry.source_origin_x)
        or abs_y < wp.float(geometry.source_origin_y)
        or abs_x >= wp.float(geometry.source_origin_x + geometry.source_x)
        or abs_y >= wp.float(geometry.source_origin_y + geometry.source_y)
    ):
        return 1
    return 0
