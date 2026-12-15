from __future__ import annotations

# Apply sliding-window refill work after movement requests a page shift.
#
# Big picture:
#   Movement decides when the player has crossed far enough to justify shifting
#   the active window. This file turns those one-page shift requests into the
#   minimum refill work needed to keep the window valid.
#
# The state this file cares about:
#   pending shifts      = one-page x/y requests written during movement
#   world storage       = live voxels that must be repopulated
#   sliding metadata    = origin and ring-base state used to map refill writes
#   render dirty flags  = visuals must rerender after refill
#
# Lecture outline:
#   movement writes pending page shifts
#         |
#         v
#   refill only the newly exposed slab
#         |
#         v
#   let the env catch up with the refilled pages (after_slid_pages_refilled)
#         |
#         v
#   mark visuals dirty and clear one-shot shift flags
#
# The launch capacity is fixed. A device-written selection keeps inactive slots
# at -1, and a CUDA conditional node skips empty work without a host read.
# Dense terrain compacts selected IDs on device before its bounded slab pass.
# Explicit phase profiling retains an opt-in host diagnostic path.
import torch
import warp as wp

from .contracts import RenderDirtyState
from .raycast_dda import AXIS_X, AXIS_Y
from .window_page_ring import WINDOW_PAGE_SIZE_XY


def apply_pending_window_refills(environment) -> None:
    if not environment.sliding_enabled_default:
        return
    from .runtime_api import (build_runtime_world_storage_component,
                             build_runtime_sliding_component,build_runtime_world_geometry_component)
    from .terrain_source import WindowRefillInputs
    storage = build_runtime_world_storage_component(environment)
    sliding = build_runtime_sliding_component(environment)
    geometry = build_runtime_world_geometry_component(environment)
    pending_axes = (environment.sliding.pending_shift_dx_page,environment.sliding.pending_shift_dy_page)
    for axis,pending in enumerate(pending_axes):
        selection = environment.refill_selections[axis]
        selection.select(pending != 0)
        if environment.profile_host_dispatch:
            # Phase instrumentation deliberately synchronizes to report actual
            # selected-world counts. Normal simulation never takes this path.
            indices = torch.nonzero(pending != 0,as_tuple=False).flatten().to(torch.int32)
            if indices.numel() == 0:
                continue
            request = WindowRefillInputs(axis,indices,wp.from_torch(indices),storage,sliding,geometry)
            environment.terrain.refill_slabs(environment,request)
        else:
            request = WindowRefillInputs(axis,selection.indices,selection.indices_wp,storage,sliding,geometry)
            selection.launch(lambda request=request: environment.terrain.refill_slabs(environment,request))
    environment.after_slid_pages_refilled()
    shifted = (pending_axes[0] != 0) | (pending_axes[1] != 0)
    environment.episode.render_dirty.masked_fill_(shifted,int(RenderDirtyState.VISUALS_INVALIDATED))
    for pending in pending_axes:
        pending.masked_fill_(shifted,0)


# Compute the launch shape for exactly one page-thick refill slab.
#
# X shifts refill `[page_size, full_y, full_z]`; Y shifts refill
# `[full_x, page_size, full_z]`. The leading dimension batches over worlds.
def _refill_launch_dim(environment, num_worlds: int, *, axis: int) -> tuple[int, int, int, int]:
    return (
        int(num_worlds),
        WINDOW_PAGE_SIZE_XY if axis == AXIS_X else environment.window_x,
        environment.window_y if axis == AXIS_X else WINDOW_PAGE_SIZE_XY,
        environment.window_z,
    )
