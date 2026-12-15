from __future__ import annotations

# Sliding-window page-ring remapping.
#
# Big picture:
#   Gameplay thinks in stable logical window coordinates, but the backing
#   storage rotates by page when the window slides. This file is the tiny shared
#   math layer that translates between those two views.
#
# The state this file cares about:
#   logical coord     = what gameplay/render/refill helpers want to read
#   ring base         = which physical page currently stands in for logical page 0
#   physical coord    = where the data actually lives in the storage tensor
#
# Lecture outline:
#   logical page index
#         |
#         v
#   rotate by ring base
#         |
#         v
#   physical storage page index
try:
    import warp as wp
except Exception:  # pragma: no cover - import-surface fallback for optional Warp installs
    wp = None

from .constants import WINDOW_PAGE_SIZE_XY


# Translate one logical axis coordinate into its current physical storage coordinate.
#
# When the axis is tiled cleanly into full pages, page-ring rotation remaps the
# coordinate. If the axis has a trailing partial page, callers stay unrotated so
# the host and kernel math do not disagree about where cells live.
def page_ring_local_axis_to_physical_axis(
    local_coord: int,
    *,
    ring_base_page: int,
    world_extent: int,
    page_size_xy: int = WINDOW_PAGE_SIZE_XY,
) -> int:
    if world_extent <= 0:
        return 0
    if local_coord >= world_extent:
        return local_coord
    if page_size_xy <= 0 or world_extent % page_size_xy != 0:
        return local_coord

    page_count = world_extent // page_size_xy
    if page_count <= 1:
        return local_coord

    lc = local_coord
    if lc < 0:
        lc = lc + world_extent

    local_page = lc // page_size_xy
    local_offset = lc % page_size_xy
    physical_page = (local_page + int(ring_base_page)) % page_count
    return physical_page * page_size_xy + local_offset


# Apply the same page-ring translation to both horizontal axes.
#
# Most callers care about x/y together, so this helper keeps them on one shared
# remap rule instead of coordinating two separate axis calls by hand.
def page_ring_local_xy_to_physical_xy(
    local_x: int,
    local_y: int,
    *,
    ring_base_px: int,
    ring_base_py: int,
    world_x: int,
    world_y: int,
    page_size_xy: int = WINDOW_PAGE_SIZE_XY,
) -> tuple[int, int]:
    return (
        page_ring_local_axis_to_physical_axis(
            local_x,
            ring_base_page=ring_base_px,
            world_extent=world_x,
            page_size_xy=page_size_xy,
        ),
        page_ring_local_axis_to_physical_axis(
            local_y,
            ring_base_page=ring_base_py,
            world_extent=world_y,
            page_size_xy=page_size_xy,
        ),
    )


if wp is not None:
    @wp.func
    def page_ring_local_axis_to_physical_axis_wp(
        local_coord: int,
        ring_base_page: int,
        world_extent: int,
        page_size_xy: int,
    ) -> int:
        if world_extent <= 0:
            return 0
        if local_coord >= world_extent or page_size_xy <= 0 or world_extent <= page_size_xy:
            return local_coord
        if world_extent % page_size_xy != 0:
            return local_coord

        # Whole-page rotation shifts any coordinate in [0, world_extent) by
        # ring_base_page * page_size_xy modulo world_extent. For normalized
        # ring_base_page in [0, page_count), this resolves with at most one
        # subtraction for any valid extent (including non-power-of-two extents
        # like Globo's 88), avoiding runtime integer divisions/modulos and
        # keeping register pressure below Hopper's 80-reg occupancy cliff.
        p = local_coord + ring_base_page * page_size_xy
        if p >= 0 and p < world_extent:
            return p
        if p >= world_extent and p < world_extent + world_extent:
            return p - world_extent
        p = p % world_extent
        if p < 0:
            p = p + world_extent
        return p


    @wp.func
    def page_ring_local_xy_to_physical_xy_wp(
        local_x: int,
        local_y: int,
        ring_base_px: int,
        ring_base_py: int,
        world_x: int,
        world_y: int,
        page_size_xy: int,
    ) -> wp.vec2i:
        # Kernel-side twin of the host x/y remap helper.
        return wp.vec2i(
            page_ring_local_axis_to_physical_axis_wp(local_x, ring_base_px, world_x, page_size_xy),
            page_ring_local_axis_to_physical_axis_wp(local_y, ring_base_py, world_y, page_size_xy),
        )
else:
    def page_ring_local_axis_to_physical_axis_wp(*args, **kwargs):
        raise RuntimeError("warp is required for page-ring kernel helpers")


    def page_ring_local_xy_to_physical_xy_wp(*args, **kwargs):
        raise RuntimeError("warp is required for page-ring kernel helpers")


__all__ = [
    "WINDOW_PAGE_SIZE_XY",
    "page_ring_local_axis_to_physical_axis",
    "page_ring_local_axis_to_physical_axis_wp",
    "page_ring_local_xy_to_physical_xy",
    "page_ring_local_xy_to_physical_xy_wp",
]
