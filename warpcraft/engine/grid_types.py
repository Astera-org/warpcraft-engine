from __future__ import annotations

# Typed geometry and non-owning array views shared by device kernels.
# Coordinates and logical grid shapes describe queries; window views carry
# the arrays and page-ring metadata needed to resolve those queries in storage.

from typing import Any

import warp as wp


@wp.struct
class RayHit:
    valid: int
    bx: int
    by: int
    bz: int
    block: int
    distance: float
    exit_distance: float
    nx: float
    ny: float
    nz: float


@wp.struct
class RayClipInterval:
    valid: int
    t_enter: float
    t_exit: float
    enter_nx: float
    enter_ny: float
    enter_nz: float


@wp.struct
class GridShape:
    x: int
    y: int
    z: int


@wp.struct
class GridCoord:
    x: int
    y: int
    z: int


@wp.struct
class AabbBounds:
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float


@wp.struct
class WindowVoxelView:
    voxels: wp.array4d(dtype=wp.uint8)
    sliding_enabled: wp.array(dtype=wp.int32)
    ring_base_px: wp.array(dtype=wp.int32)
    ring_base_py: wp.array(dtype=wp.int32)


@wp.struct
class WindowPlacedView:
    placed_mask: wp.array4d(dtype=wp.uint8)
    sliding_enabled: wp.array(dtype=wp.int32)
    ring_base_px: wp.array(dtype=wp.int32)
    ring_base_py: wp.array(dtype=wp.int32)


def make_grid_shape(x: int, y: int, z: int) -> GridShape:
    shape = GridShape()
    shape.x = int(x)
    shape.y = int(y)
    shape.z = int(z)
    return shape


@wp.func
def grid_coord(x: int, y: int, z: int) -> GridCoord:
    coord = GridCoord()
    coord.x = x
    coord.y = y
    coord.z = z
    return coord


@wp.func
def grid_shape(x: int, y: int, z: int) -> GridShape:
    shape = GridShape()
    shape.x = x
    shape.y = y
    shape.z = z
    return shape


def make_window_voxel_view(
    *,
    voxels: Any,
    sliding_enabled: Any,
    ring_base_px: Any,
    ring_base_py: Any,
) -> WindowVoxelView:
    view = WindowVoxelView()
    view.voxels = voxels
    view.sliding_enabled = sliding_enabled
    view.ring_base_px = ring_base_px
    view.ring_base_py = ring_base_py
    return view


@wp.func
def window_voxel_view(
    voxels: wp.array4d(dtype=wp.uint8),
    sliding_enabled: wp.array(dtype=wp.int32),
    ring_base_px: wp.array(dtype=wp.int32),
    ring_base_py: wp.array(dtype=wp.int32),
) -> WindowVoxelView:
    view = WindowVoxelView()
    view.voxels = voxels
    view.sliding_enabled = sliding_enabled
    view.ring_base_px = ring_base_px
    view.ring_base_py = ring_base_py
    return view


@wp.func
def window_placed_view(
    placed_mask: wp.array4d(dtype=wp.uint8),
    sliding_enabled: wp.array(dtype=wp.int32),
    ring_base_px: wp.array(dtype=wp.int32),
    ring_base_py: wp.array(dtype=wp.int32),
) -> WindowPlacedView:
    view = WindowPlacedView()
    view.placed_mask = placed_mask
    view.sliding_enabled = sliding_enabled
    view.ring_base_px = ring_base_px
    view.ring_base_py = ring_base_py
    return view


__all__ = [
    "AabbBounds",
    "GridCoord",
    "GridShape",
    "RayClipInterval",
    "RayHit",
    "WindowPlacedView",
    "WindowVoxelView",
    "grid_coord",
    "grid_shape",
    "make_grid_shape",
    "make_window_voxel_view",
    "window_placed_view",
    "window_voxel_view",
]
