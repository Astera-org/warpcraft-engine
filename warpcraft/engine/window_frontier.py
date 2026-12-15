# Identify logical x/y cells exposed by a window slide.
# Frontier coordinates precede page-ring mapping into physical storage.

from __future__ import annotations
import warp as wp

from .raycast_dda import AXIS_X
from .window_page_ring import WINDOW_PAGE_SIZE_XY

@wp.func
def frontier_exposed_local_xy(
    axis: int,
    dx_page: int,
    dy_page: int,
    window_x: int,
    window_y: int,
    local_u: int,
    local_v: int,
) -> wp.vec3i:
    local_x = int(0)
    local_y = int(0)
    if axis == AXIS_X:
        if dx_page == 0:
            return wp.vec3i(0, 0, 0)
        local_x = local_u
        if dx_page > 0:
            local_x = window_x - WINDOW_PAGE_SIZE_XY + local_u
        local_y = local_v
    else:
        if dy_page == 0:
            return wp.vec3i(0, 0, 0)
        local_x = local_u
        local_y = local_v
        if dy_page > 0:
            local_y = window_y - WINDOW_PAGE_SIZE_XY + local_v
    return wp.vec3i(local_x, local_y, 1)
