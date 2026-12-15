from __future__ import annotations

# Sliding-window shift planning and refill mechanics.
#
# Big picture:
#   Movement decides when a shift should happen, and `window_refill.py` decides how
#   to batch the work. This file owns the actual per-cell rules that make a
#   shift safe: when to request one, how to clamp it to source bounds, how to
#   rotate the page ring, and how to rebuild newly exposed cells from source
#   plus persistent edits.
#
# The state this file cares about:
#   player position      = decides when the window should shift
#   sliding metadata     = origin, ring bases, pending shift flags
#   source world         = immutable backing terrain
#   edit overlay         = player changes that must survive refills
#
# Lecture outline:
#   player leaves center band
#         |
#         v
#   bounded one-page shift request
#         |
#         v
#   ring rotates
#         |
#         v
#   newly exposed slab refilled from source + overlay
import warp as wp

from .grid_access import get_block_by_source_coords
from .grid_types import grid_coord, grid_shape
from .kernel_components import SlidingWindowState, WorldLayout, WorldStorage
from .persistent_edit_kernels import positive_mod, resolve_source_block_with_overlay, write_resolved_window_sample
from .window_frontier import frontier_exposed_local_xy
from .window_page_ring import WINDOW_PAGE_SIZE_XY


@wp.kernel
def refill_full_windows_kernel(
    world_indices: wp.array(dtype=wp.int32),
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
) -> None:
    # Reset and recenter clear ring bases before reconstruction. Write only
    # the logical window, leaving any generator-owned halo untouched.
    slot, x, y, z = wp.tid()
    world = world_indices[slot]
    if world < 0:
        return
    source_coord = grid_coord(
        sliding.window_origin_x[world] - geometry.source_origin_x + x,
        sliding.window_origin_y[world] - geometry.source_origin_y + y,
        geometry.source_window_z_start + z,
    )
    source_shape = grid_shape(geometry.source_x, geometry.source_y, geometry.source_z)
    storage.voxels[world, x, y, z] = wp.uint8(get_block_by_source_coords(storage.source_world, source_coord, source_shape))
    storage.placed_mask[world, x, y, z] = wp.uint8(0)


# Decide whether one position component has left the no-shift center band.
#
# The player can move freely inside a one-page-wide band around the middle of
# the window. Only leaving that band requests a page shift, which keeps shifts
# infrequent and amortized.
@wp.func
def center_band_shift_delta(pos_component: float, world_extent: int) -> int:
    if world_extent <= WINDOW_PAGE_SIZE_XY:
        return 0

    half_extent = world_extent // 2
    lower = wp.float(half_extent - WINDOW_PAGE_SIZE_XY // 2)
    upper = lower + wp.float(WINDOW_PAGE_SIZE_XY)
    if pos_component < lower:
        return -1
    if pos_component >= upper:
        return 1
    return 0


# Clamp a requested one-page shift so the window never leaves source bounds.
#
# Near the edges of the source world, the sliding window simply stops moving in
# the blocked direction instead of wrapping or reading out of bounds.
@wp.func
def bounded_page_shift_delta(
    requested_page_delta: int,
    current_origin: int,
    source_origin: int,
    source_extent: int,
    world_extent: int,
) -> int:
    if requested_page_delta == 0:
        return 0
    if source_extent <= world_extent:
        return 0

    candidate_origin = current_origin + requested_page_delta * WINDOW_PAGE_SIZE_XY
    min_origin = source_origin
    max_origin = source_origin + source_extent - world_extent
    if candidate_origin < min_origin or candidate_origin > max_origin:
        return 0
    return requested_page_delta


# Maybe rotate the page ring and record which slab must be refilled next.
#
# This is the bridge between movement and refill:
#
#   local player position
#         |
#         v
#   page-shift decision bounded by source limits
#         |
#         v
#   update logical origin + ring bases + pending shift flags
@wp.func
def maybe_shift_window_and_plan_refill(
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    pos_xy: wp.vec2,
) -> wp.vec2i:
    sliding.pending_shift_dx_page[world] = 0
    sliding.pending_shift_dy_page[world] = 0
    if sliding.sliding_enabled[world] == 0:
        return wp.vec2i(0, 0)

    dx_page = bounded_page_shift_delta(
        center_band_shift_delta(pos_xy[0], geometry.window_x),
        sliding.window_origin_x[world],
        geometry.source_origin_x,
        geometry.source_x,
        geometry.window_x,
    )
    dy_page = bounded_page_shift_delta(
        center_band_shift_delta(pos_xy[1], geometry.window_y),
        sliding.window_origin_y[world],
        geometry.source_origin_y,
        geometry.source_y,
        geometry.window_y,
    )
    if dx_page == 0 and dy_page == 0:
        return wp.vec2i(0, 0)

    # Page counts are rounded up because the ring bookkeeping operates in pages
    # even when the final page is only partially filled by the world extent.
    page_count_x = (geometry.window_x + 2 * geometry.halo + WINDOW_PAGE_SIZE_XY - 1) // WINDOW_PAGE_SIZE_XY
    page_count_y = (geometry.window_y + 2 * geometry.halo + WINDOW_PAGE_SIZE_XY - 1) // WINDOW_PAGE_SIZE_XY
    sliding.window_origin_x[world] = sliding.window_origin_x[world] + dx_page * WINDOW_PAGE_SIZE_XY
    sliding.window_origin_y[world] = sliding.window_origin_y[world] + dy_page * WINDOW_PAGE_SIZE_XY
    sliding.ring_base_px[world] = positive_mod(sliding.ring_base_px[world] + dx_page, page_count_x)
    sliding.ring_base_py[world] = positive_mod(sliding.ring_base_py[world] + dy_page, page_count_y)
    sliding.pending_shift_dx_page[world] = dx_page
    sliding.pending_shift_dy_page[world] = dy_page
    return wp.vec2i(dx_page, dy_page)


# A bounded grid walks only the selected worlds' slab cells. Launching a full
# voxel grid for sentinel-padded world slots still schedules every empty block;
# compaction keeps sparse page shifts proportional to actual refill work.
# World writes are independent, so compaction order does not affect results.
@wp.kernel
def refill_shifted_worlds_kernel(
    world_indices: wp.array(dtype=wp.int32),
    selected_count: wp.array(dtype=wp.int32),
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    work_stride: int,
    axis: int,
) -> None:
    slab_x = geometry.window_x
    slab_y = geometry.window_y
    if axis == 0:
        slab_x = WINDOW_PAGE_SIZE_XY
    else:
        slab_y = WINDOW_PAGE_SIZE_XY
    # Counted in 64 bits, as selected_cells.py does: thousands of worlds with
    # tall windows pass 2^31 slab cells, and an int32 end wrapped negative
    # and skipped the whole refill.
    slab_cells = wp.int64(slab_x) * wp.int64(slab_y) * wp.int64(geometry.window_z)
    work = wp.int64(wp.tid())
    work_end = wp.int64(selected_count[0]) * slab_cells
    while work < work_end:
        world_slot = int(work // slab_cells)
        cell = int(work % slab_cells)
        local_z = cell % geometry.window_z
        cell = cell // geometry.window_z
        local_v = cell % slab_y
        local_u = cell // slab_y
        world = world_indices[world_slot]
        exposed = frontier_exposed_local_xy(
            axis, sliding.pending_shift_dx_page[world], sliding.pending_shift_dy_page[world],
            geometry.window_x, geometry.window_y, local_u, local_v)
        if exposed[2] != 0:
            local_coord = grid_coord(exposed[0], exposed[1], local_z)
            source_coord = grid_coord(
                sliding.window_origin_x[world] + exposed[0] - geometry.source_origin_x,
                sliding.window_origin_y[world] + exposed[1] - geometry.source_origin_y,
                geometry.source_window_z_start + local_z)
            sampled_block = get_block_by_source_coords(
                storage.source_world, source_coord,
                grid_shape(geometry.source_x, geometry.source_y, geometry.source_z))
            resolved = resolve_source_block_with_overlay(storage, world, source_coord, sampled_block)
            write_resolved_window_sample(storage, sliding, geometry, world, local_coord, resolved)
        work += wp.int64(work_stride)
