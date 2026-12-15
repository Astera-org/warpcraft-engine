from __future__ import annotations

# Kernel side of runtime voxel edits made by code outside the simulation.
#
# Two kinds of edit, one write routine:
#
#   episode edit    recorded in the persistent overlay (source coordinates),
#                   so it survives the window sliding away and back, and also
#                   when the edited cell is outside the window right now; a
#                   reset clears the overlay
#   permanent edit  written into the live window only; the engine replays the
#                   permanent edit list after every reset, and source-backed
#                   refills read it from the edited dense source. If the
#                   overlay holds an older value for the cell (a player-placed
#                   block), that entry is updated too, so a refill cannot
#                   bring the old value back
#
# One thread per world walks the edit list in order: overlay appends use a
# plain per-world counter, so edits in one world must not run concurrently.
import warp as wp

from .contracts import RenderDirtyState
from .grid_access import is_coord_in_world_bounds, set_block_by_window_coords, set_placed_by_window_coords
from .grid_types import grid_coord, grid_shape, window_placed_view, window_voxel_view
from .kernel_components import EpisodeState, SlidingWindowState, WorldLayout, WorldStorage
from .persistent_edit_kernels import lookup_persistent_edit, record_persistent_edit


@wp.func
def _apply_edit_list(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    episode: EpisodeState,
    world: int,
    coords_global: wp.array2d(dtype=wp.int32),
    blocks: wp.array(dtype=wp.uint8),
    episode_edit: int,
):
    window = window_voxel_view(storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    placed_view = window_placed_view(storage.placed_mask, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    origin_x = sliding.window_origin_x[world]
    origin_y = sliding.window_origin_y[world]
    for edit in range(coords_global.shape[0]):
        block = int(blocks[edit])
        source_x = coords_global[edit, 0] - geometry.source_origin_x
        source_y = coords_global[edit, 1] - geometry.source_origin_y
        source_z = coords_global[edit, 2] - geometry.window_origin_z + geometry.source_window_z_start
        if episode_edit != 0:
            record_persistent_edit(storage.edits, world, source_x, source_y, source_z, block, 0)
        else:
            lookup = lookup_persistent_edit(storage.edits, world, source_x, source_y, source_z)
            if lookup.found != 0:
                storage.edits.value[world, lookup.index] = wp.uint8(block)
                storage.edits.placed[world, lookup.index] = wp.uint8(0)
        local = grid_coord(
            coords_global[edit, 0] - origin_x,
            coords_global[edit, 1] - origin_y,
            coords_global[edit, 2] - geometry.window_origin_z,
        )
        if is_coord_in_world_bounds(local, shape) != 0:
            set_block_by_window_coords(window, world, local, shape, block)
            set_placed_by_window_coords(placed_view, world, local, shape, 0)
    episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)


@wp.kernel
def apply_global_voxel_edits_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    episode: EpisodeState,
    world_indices: wp.array(dtype=wp.int32),
    coords_global: wp.array2d(dtype=wp.int32),
    blocks: wp.array(dtype=wp.uint8),
    episode_edit: int,
):
    world = int(world_indices[wp.tid()])
    _apply_edit_list(storage, sliding, geometry, episode, world, coords_global, blocks, episode_edit)


# Replays the permanent edit list into the worlds a reset just rebuilt. Takes
# a per-world mask so the reset path needs no host round trip.
@wp.kernel
def replay_permanent_edits_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    episode: EpisodeState,
    reset_mask: wp.array(dtype=wp.int32),
    coords_global: wp.array2d(dtype=wp.int32),
    blocks: wp.array(dtype=wp.uint8),
):
    world = wp.tid()
    if reset_mask[world] == 0:
        return
    _apply_edit_list(storage, sliding, geometry, episode, world, coords_global, blocks, 0)


# After a window is rebuilt at a new origin (far teleport), write back every
# overlay entry that falls inside it: the rebuild copies terrain only.
# Overlay entries hold distinct cells, so slots can run in parallel.
@wp.kernel
def reapply_overlay_to_window_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world_indices: wp.array(dtype=wp.int32),
):
    world_slot, entry = wp.tid()
    world = int(world_indices[world_slot])
    if entry >= wp.min(storage.edits.count[world], storage.edits.capacity):
        return
    local = grid_coord(
        storage.edits.source_x[world, entry] + geometry.source_origin_x - sliding.window_origin_x[world],
        storage.edits.source_y[world, entry] + geometry.source_origin_y - sliding.window_origin_y[world],
        storage.edits.source_z[world, entry] - geometry.source_window_z_start,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    if is_coord_in_world_bounds(local, shape) == 0:
        return
    window = window_voxel_view(storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    placed_view = window_placed_view(storage.placed_mask, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    set_block_by_window_coords(window, world, local, shape, int(storage.edits.value[world, entry]))
    set_placed_by_window_coords(placed_view, world, local, shape, int(storage.edits.placed[world, entry]))


__all__ = [
    "apply_global_voxel_edits_kernel",
    "reapply_overlay_to_window_kernel",
    "replay_permanent_edits_kernel",
]
