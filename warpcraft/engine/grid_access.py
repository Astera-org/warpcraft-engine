from __future__ import annotations

# Read and write window-local voxel coordinates through dense or page-ring
# storage. Bounds checks and physical-index translation live here so movement,
# interaction and rendering use the same coordinate convention.

import warp as wp

from .constants import BLOCK_AIR
from .grid_types import GridCoord, GridShape, WindowPlacedView, WindowVoxelView
from .window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_xy_to_physical_xy_wp

wp.init()


@wp.func
def is_coord_in_world_bounds(coord: GridCoord, shape: GridShape) -> int:
    if coord.x < 0 or coord.x >= shape.x:
        return 0
    if coord.y < 0 or coord.y >= shape.y:
        return 0
    if coord.z < 0 or coord.z >= shape.z:
        return 0
    return 1


@wp.func
def is_in_world_bounds(x: int, y: int, z: int, shape: GridShape) -> int:
    if x < 0 or x >= shape.x:
        return 0
    if y < 0 or y >= shape.y:
        return 0
    if z < 0 or z >= shape.z:
        return 0
    return 1


@wp.func
def get_block_by_source_coords(source_world: wp.array3d(dtype=wp.uint8), coord: GridCoord, shape: GridShape) -> int:
    if is_coord_in_world_bounds(coord, shape) == 0:
        return BLOCK_AIR
    return int(source_world[coord.x, coord.y, coord.z])


@wp.func
def get_placed_by_physical_coords(
    placed_mask: wp.array4d(dtype=wp.uint8),
    world: int,
    coord: GridCoord,
    shape: GridShape,
) -> int:
    if is_coord_in_world_bounds(coord, shape) == 0:
        return 0
    return int(placed_mask[world, coord.x, coord.y, coord.z])


@wp.func
def get_block_by_physical_coords(
    voxels: wp.array4d(dtype=wp.uint8),
    world: int,
    coord: GridCoord,
    shape: GridShape,
) -> int:
    if is_coord_in_world_bounds(coord, shape) == 0:
        return BLOCK_AIR
    return int(voxels[world, coord.x, coord.y, coord.z])


@wp.func
def get_placed_by_window_coords(
    window: WindowPlacedView,
    world: int,
    coord: GridCoord,
    shape: GridShape,
) -> int:
    if is_coord_in_world_bounds(coord, shape) == 0:
        return 0

    physical_x = coord.x
    physical_y = coord.y
    if window.sliding_enabled[world] != 0:
        physical_xy = page_ring_local_xy_to_physical_xy_wp(
            coord.x,
            coord.y,
            window.ring_base_px[world],
            window.ring_base_py[world],
            window.placed_mask.shape[1],
            window.placed_mask.shape[2],
            WINDOW_PAGE_SIZE_XY,
        )
        physical_x = physical_xy[0]
        physical_y = physical_xy[1]
    return int(window.placed_mask[world, physical_x, physical_y, coord.z])


@wp.func
def set_placed_by_window_coords(
    window: WindowPlacedView,
    world: int,
    coord: GridCoord,
    shape: GridShape,
    value: int,
) -> None:
    if is_coord_in_world_bounds(coord, shape) == 0:
        return

    physical_x = coord.x
    physical_y = coord.y
    if window.sliding_enabled[world] != 0:
        physical_xy = page_ring_local_xy_to_physical_xy_wp(
            coord.x,
            coord.y,
            window.ring_base_px[world],
            window.ring_base_py[world],
            window.placed_mask.shape[1],
            window.placed_mask.shape[2],
            WINDOW_PAGE_SIZE_XY,
        )
        physical_x = physical_xy[0]
        physical_y = physical_xy[1]
    window.placed_mask[world, physical_x, physical_y, coord.z] = wp.uint8(value)


@wp.func
def get_block_by_window_coords(
    window: WindowVoxelView,
    world: int,
    coord: GridCoord,
    shape: GridShape,
) -> int:
    if is_coord_in_world_bounds(coord, shape) == 0:
        return BLOCK_AIR

    physical_x = coord.x
    physical_y = coord.y
    if window.sliding_enabled[world] != 0:
        physical_xy = page_ring_local_xy_to_physical_xy_wp(
            coord.x,
            coord.y,
            window.ring_base_px[world],
            window.ring_base_py[world],
            window.voxels.shape[1],
            window.voxels.shape[2],
            WINDOW_PAGE_SIZE_XY,
        )
        physical_x = physical_xy[0]
        physical_y = physical_xy[1]
    return int(window.voxels[world, physical_x, physical_y, coord.z])


@wp.func
def get_block_by_window_coords_prehoisted(
    voxels: wp.array4d(dtype=wp.uint8),
    world: int,
    x: int,
    y: int,
    z: int,
    shape: GridShape,
    sliding_enabled: int,
    ring_base_px: int,
    ring_base_py: int,
) -> int:
    if is_in_world_bounds(x, y, z, shape) == 0:
        return BLOCK_AIR

    physical_x = x
    physical_y = y
    if sliding_enabled != 0:
        physical_xy = page_ring_local_xy_to_physical_xy_wp(
            x,
            y,
            ring_base_px,
            ring_base_py,
            voxels.shape[1],
            voxels.shape[2],
            WINDOW_PAGE_SIZE_XY,
        )
        physical_x = physical_xy[0]
        physical_y = physical_xy[1]
    return int(voxels[world, physical_x, physical_y, z])


@wp.func
def set_block_by_window_coords(
    window: WindowVoxelView,
    world: int,
    coord: GridCoord,
    shape: GridShape,
    value: int,
) -> None:
    if is_coord_in_world_bounds(coord, shape) == 0:
        return

    physical_x = coord.x
    physical_y = coord.y
    if window.sliding_enabled[world] != 0:
        physical_xy = page_ring_local_xy_to_physical_xy_wp(
            coord.x,
            coord.y,
            window.ring_base_px[world],
            window.ring_base_py[world],
            window.voxels.shape[1],
            window.voxels.shape[2],
            WINDOW_PAGE_SIZE_XY,
        )
        physical_x = physical_xy[0]
        physical_y = physical_xy[1]
    window.voxels[world, physical_x, physical_y, coord.z] = wp.uint8(value)


__all__ = [
    "get_block_by_source_coords",
    "get_block_by_physical_coords",
    "get_placed_by_physical_coords",
    "get_block_by_window_coords",
    "get_block_by_window_coords_prehoisted",
    "get_placed_by_window_coords",
    "is_coord_in_world_bounds",
    "is_in_world_bounds",
    "set_block_by_window_coords",
    "set_placed_by_window_coords",
]
