from __future__ import annotations

# Shared push and gravity-settling mutations over live voxel storage.
#
# Big picture:
#   Some block changes are caused by the player physically moving through the
#   world instead of pressing the interact button. Pushable blocks slide when
#   the player walks into them, and gravity-affected blocks drop when their
#   support disappears.
#
# The state this file cares about:
#   voxels / placed_mask  = current mutable world state
#   materials             = which block ids are pushable / gravity-affected
#   player position       = which block the player is trying to move through
#
# Why this file exists:
#   The runtime has two different reasons for mutating blocks:
#
#     raycast interaction  -> break / place at a target cell
#     movement physics     -> shove blocks and settle columns
#
#   Keeping these mutations together lets locomotion push blocks and lets a
#   block-break interaction settle the unsupported column with the same rules.
#
# Lecture outline:
#   attempted player move
#         |
#         +--> front cell has pushable block
#         |         |
#         |         v
#         |     move block one step
#         |         |
#         |         v
#         |     let it fall to its resting z
#         |
#         `--> some supporting block was removed
#                   |
#                   v
#              scan upward through that column
#                   |
#                   v
#              drop each unsupported gravity block
import warp as wp

from .collision_geometry import collision_block_is_solid
from .constants import BLOCK_AIR, BLOCK_ID_TABLE_SIZE
from .kernel_components import (
    BlockRules,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from .grid_access import get_block_by_window_coords, get_placed_by_window_coords, is_coord_in_world_bounds
from .grid_types import (
    GridCoord,
    GridShape,
    WindowPlacedView,
    WindowVoxelView,
    grid_coord,
    grid_shape,
    window_placed_view,
    window_voxel_view,
)
from .persistent_edit_kernels import apply_window_edit


@wp.func
def _push_gravity_window_voxel_view(
    storage: WorldStorage,
    sliding: SlidingWindowState,
) -> WindowVoxelView:
    # Bind movement physics to the logical window view rather than raw tensor
    # indices, so page-ring rotation is invisible to the callers below.
    return window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )


@wp.func
def _push_gravity_window_placed_view(
    storage: WorldStorage,
    sliding: SlidingWindowState,
) -> WindowPlacedView:
    # Mirror the voxel view for the placed-mask sidecar so moved blocks preserve
    # whether they were player-placed.
    return window_placed_view(
        storage.placed_mask,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )


@wp.func
def _push_gravity_world_shape(geometry: WorldLayout) -> GridShape:
    # Materialize the current live-window bounds once so helpers below can talk
    # in GridCoord/GridShape terms instead of raw dimension triples.
    return grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)


@wp.func
def block_is_pushable(materials: BlockRules, block: int) -> int:
    # Keep the "can movement shove this?" rule centralized in the material table
    # instead of hard-coding block ids throughout movement logic.
    if block < 0 or block >= BLOCK_ID_TABLE_SIZE:
        return 0
    return int(materials.pushable[block])


@wp.func
def block_is_gravity_affected(materials: BlockRules, block: int) -> int:
    # Same idea for falling behavior: the movement code asks the material table
    # rather than baking policy into the kernel.
    if block < 0 or block >= BLOCK_ID_TABLE_SIZE:
        return 0
    return int(materials.gravity_affected[block])


@wp.func
def resolve_settled_block_coord(
    window: WindowVoxelView,
    materials: BlockRules,
    world: int,
    start_coord: GridCoord,
    shape: GridShape,
) -> GridCoord:
    # Find the resting place for one falling block in its current column.
    #
    # This is the common "where would gravity stop this block?" query used by
    # both pushing and post-break settling, so the actual mutation paths can
    # share one definition of "supported".
    settled_z = start_coord.z
    while settled_z > 0:
        below_coord = grid_coord(start_coord.x, start_coord.y, settled_z - 1)
        below_block = get_block_by_window_coords(window, world, below_coord, shape)
        if collision_block_is_solid(materials.collision_solid, below_block) != 0:
            break
        settled_z -= 1
    return grid_coord(start_coord.x, start_coord.y, settled_z)


@wp.func
def maybe_push_block_in_move_direction(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    pos_x: float,
    pos_y: float,
    pos_z: float,
    move_step_x: int,
    move_step_y: int,
) -> int:
    # Convert "player tried to step forward" into a push-block world edit.
    #
    # The movement solver does not directly move blocks. It asks this helper
    # whether the attempted step should shove the block in front of the player,
    # and if so where that block should come to rest after gravity.
    #
    #   player -> pushable block -> empty cell
    #                  |
    #                  v
    #             move one step
    #                  |
    #                  v
    #             settle straight down
    if move_step_x == 0 and move_step_y == 0:
        return 0
    window = _push_gravity_window_voxel_view(storage, sliding)
    placed_view = _push_gravity_window_placed_view(storage, sliding)
    shape = _push_gravity_world_shape(geometry)

    px = wp.int32(wp.floor(pos_x))
    py = wp.int32(wp.floor(pos_y))
    pz = wp.int32(wp.floor(pos_z))

    moved_coord = grid_coord(px + move_step_x, py + move_step_y, pz)
    moved_block = get_block_by_window_coords(window, world, moved_coord, shape)
    if block_is_pushable(materials, moved_block) == 0:
        return 0

    dest_coord = grid_coord(moved_coord.x + move_step_x, moved_coord.y + move_step_y, moved_coord.z)
    if is_coord_in_world_bounds(dest_coord, shape) == 0:
        return 0
    if get_block_by_window_coords(window, world, dest_coord, shape) != BLOCK_AIR:
        return 0

    moved_placed = get_placed_by_window_coords(placed_view, world, moved_coord, shape)
    settled_dest = resolve_settled_block_coord(window, materials, world, dest_coord, shape)
    apply_window_edit(storage, sliding, geometry, world, moved_coord, BLOCK_AIR, 0)
    apply_window_edit(storage, sliding, geometry, world, settled_dest, moved_block, moved_placed)
    return 1


@wp.func
def settle_gravity_affected_blocks_above_coord(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    broken_coord: GridCoord,
) -> int:
    # Repair one vertical column after support disappeared.
    #
    # Breaking a block can invalidate every gravity-affected block above it.
    # This helper walks upward through exactly that column and re-drops each
    # unsupported block until it reaches either:
    #
    #   - air, which can be skipped, or
    #   - a non-gravity block, which becomes the new shelf.
    #
    # Returns the z of the highest cell a block left (the column's one newly
    # open cell besides the broken one), or -1 when nothing fell. The fluid
    # flood checks it: sand that settles into the broken cell leaves that
    # cell open instead.
    vacated_z = wp.int32(-1)
    window = _push_gravity_window_voxel_view(storage, sliding)
    placed_view = _push_gravity_window_placed_view(storage, sliding)
    shape = _push_gravity_world_shape(geometry)

    for local_z in range(broken_coord.z + 1, geometry.window_z):
        coord = grid_coord(broken_coord.x, broken_coord.y, local_z)
        block = get_block_by_window_coords(window, world, coord, shape)
        if block == BLOCK_AIR:
            continue
        if block_is_gravity_affected(materials, block) == 0:
            break
        moved_placed = get_placed_by_window_coords(placed_view, world, coord, shape)
        settled_dest = resolve_settled_block_coord(window, materials, world, coord, shape)
        if settled_dest.z == coord.z:
            continue
        apply_window_edit(storage, sliding, geometry, world, coord, BLOCK_AIR, 0)
        apply_window_edit(storage, sliding, geometry, world, settled_dest, block, moved_placed)
        vacated_z = local_z
    return vacated_z
