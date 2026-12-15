from __future__ import annotations

# Propagated voxel light belongs to the runtime, while each environment owns
# its emission rules and sky/weather policy. Both terrain environments use
# the same front/back buffers, dirty worlds and stable Warp views. Allocation
# takes the physical storage shape so a page-ring halo is preserved.
from dataclasses import dataclass

import torch
import warp as wp

from .light_propagation import LIGHT_EDIT_BOX_UNSET
from .world_selection import DeviceWorldSelection


# Gameplay samples the same derived voxel light regardless of render cadence.
# Rendering may also refresh this cache after edits; a step always refreshes
# it before consumers read it.
def update_point_light(environment) -> None:
    if environment.point_light is None:
        return
    from .grid_types import make_grid_shape, make_window_voxel_view
    from .render_pipeline import _maybe_propagate_light
    indices = environment.all_world_indices
    window = make_window_voxel_view(
        voxels=environment.bindings.world.voxels,
        sliding_enabled=environment.bindings.sliding.sliding_enabled,
        ring_base_px=environment.bindings.sliding.ring_base_px,
        ring_base_py=environment.bindings.sliding.ring_base_py,
    )
    shape = make_grid_shape(environment.window_x, environment.window_y, environment.window_z)
    _maybe_propagate_light(environment, window, shape, environment.point_light.level_wp,
                           indices, wp.from_torch(indices, dtype=wp.int32))


# A slide refills one page of the window. Instead of recomputing the whole
# window for every sliding world, update only the cells the light can reach
# from the window's two moving edges (see `update_slide_band_light_kernel`).
# The result equals a full recompute because the update floods light level by
# level from the brightest emitter down. A first pass seeds the new slab
# and keeps the band update to the worlds whose slide can change the light
# (see `mark_slide_light_worlds_kernel`); in the others the light near the
# edges is dark and stays exact.
def update_point_light_after_slide(environment, request) -> None:
    from .grid_types import make_grid_shape, make_window_voxel_view
    from .light_propagation import (
        LIGHT_UPDATE_FLOOD,
        LIGHT_UPDATE_HEIGHT_TILE,
        LIGHT_UPDATE_SEED,
        LIGHT_UPDATE_SHADE,
        mark_slide_light_worlds_kernel,
        update_slide_band_light_kernel,
    )
    from .window_page_ring import WINDOW_PAGE_SIZE_XY
    reach = int(environment.max_light_emission)
    window = make_window_voxel_view(
        voxels=environment.bindings.world.voxels,
        sliding_enabled=environment.bindings.sliding.sliding_enabled,
        ring_base_px=environment.bindings.sliding.ring_base_px,
        ring_base_py=environment.bindings.sliding.ring_base_py,
    )
    shape = make_grid_shape(environment.window_x, environment.window_y, environment.window_z)
    height_tile = min(environment.window_z, LIGHT_UPDATE_HEIGHT_TILE)
    if request.axis == 0:
        band_shape = (min(environment.window_x, WINDOW_PAGE_SIZE_XY + 2 * reach), environment.window_y, height_tile)
    else:
        band_shape = (environment.window_x, min(environment.window_y, WINDOW_PAGE_SIZE_XY + 2 * reach), height_tile)
    materials = environment.bindings.materials
    point_light = environment.point_light
    cells = environment.light_cells
    cells.select(request.world_indices_wp)
    point_light.slide_light_worlds_wp.fill_(-1)
    point_light.slide_light_low_wp.fill_(SLIDE_LIGHT_BOUND_UNSET)
    point_light.slide_light_high_wp.fill_(-1)
    across = environment.window_y if request.axis == 0 else environment.window_x
    cells.launch(mark_slide_light_worlds_kernel, (WINDOW_PAGE_SIZE_XY, across, height_tile), [
        request.sliding, int(request.axis), reach, window, shape, materials.light_emission, point_light.level_wp,
        point_light.slide_light_worlds_wp, point_light.slide_light_low_wp, point_light.slide_light_high_wp,
    ])
    cells.select(point_light.slide_light_worlds_wp)

    frontier = point_light.frontier_packet()
    point_light.frontier_counts_wp.zero_()

    def launch(stage: int, level: int = 0) -> None:
        cells.launch(update_slide_band_light_kernel, band_shape, [
            request.sliding, int(request.axis), reach, stage, level, window, shape,
            materials.light_emission, materials.collision_solid,
            point_light.slide_light_low_wp, point_light.slide_light_high_wp, point_light.level_wp,
            frontier,
        ])

    launch(LIGHT_UPDATE_SEED)
    for level in range(reach, 1, -1):
        launch(LIGHT_UPDATE_FLOOD, level)
    launch(LIGHT_UPDATE_SHADE)


# Gameplay edits record the cells they change in `PendingLightEdits`; this
# update recomputes the light around them (see `update_edited_light_kernel`)
# and empties the boxes. Worlds waiting for a full recompute may run it too;
# the full recompute that follows overwrites their light.
def update_point_light_after_edits(environment) -> None:
    point_light = environment.point_light
    selection = point_light.edit_selection
    selection.select(point_light.edit_high[:, 0] >= 0)
    selection.launch(lambda: _launch_edited_light_update(environment, selection.indices_wp))


def _launch_edited_light_update(environment, indices_wp) -> None:
    from .grid_types import make_grid_shape, make_window_voxel_view
    from .light_propagation import (
        LIGHT_UPDATE_FLOOD,
        LIGHT_UPDATE_HEIGHT_TILE,
        LIGHT_UPDATE_SEED,
        LIGHT_UPDATE_SHADE,
        clear_light_edits_kernel,
        update_edited_light_kernel,
    )
    reach = int(environment.max_light_emission)
    window = make_window_voxel_view(
        voxels=environment.bindings.world.voxels,
        sliding_enabled=environment.bindings.sliding.sliding_enabled,
        ring_base_px=environment.bindings.sliding.ring_base_px,
        ring_base_py=environment.bindings.sliding.ring_base_py,
    )
    shape = make_grid_shape(environment.window_x, environment.window_y, environment.window_z)
    box_shape = (min(environment.window_x, 2 * reach + 1), min(environment.window_y, 2 * reach + 1),
                 min(environment.window_z, LIGHT_UPDATE_HEIGHT_TILE))
    materials = environment.bindings.materials
    point_light = environment.point_light
    cells = environment.light_cells
    cells.select(indices_wp)

    def launch(stage: int, level: int = 0) -> None:
        cells.launch(update_edited_light_kernel, box_shape, [
            reach, stage, level, window, shape, materials.light_emission, materials.collision_solid,
            point_light.edit_low_wp, point_light.edit_high_wp, point_light.level_wp,
        ])

    launch(LIGHT_UPDATE_SEED)
    for level in range(reach, 1, -1):
        launch(LIGHT_UPDATE_FLOOD, level)
    launch(LIGHT_UPDATE_SHADE)
    wp.launch(clear_light_edits_kernel, dim=environment.num_worlds,
              inputs=[indices_wp, pending_light_edits(environment)], device=environment.device)


# The packet edit sites record into: the edit boxes and the material tables
# that tell whether an edit changes light.
def pending_light_edits(environment):
    from .light_propagation import PendingLightEdits
    edits = PendingLightEdits()
    edits.low = environment.point_light.edit_low_wp
    edits.high = environment.point_light.edit_high_wp
    edits.light_emission = environment.bindings.materials.light_emission
    edits.collision_solid = environment.bindings.materials.collision_solid
    return edits


# Larger than any window coordinate: a world with no slide light sources.
SLIDE_LIGHT_BOUND_UNSET = 1 << 30


# The slide update rebuilds three small per-world arrays for each axis:
# `slide_light_worlds` holds the world index where the latest slide changes
# the light and -1 elsewhere, and `slide_light_low` / `slide_light_high` hold
# the extent of that world's light sources at the moving edges, as
# (across the edge, height) pairs. `edit_low` / `edit_high` hold each world's
# box of edited window cells (x, y, z) until the edit update runs.
@dataclass
class PointLightState:
    level: torch.Tensor
    dirty: torch.Tensor
    slide_light_worlds: torch.Tensor
    slide_light_low: torch.Tensor
    slide_light_high: torch.Tensor
    edit_low: torch.Tensor
    edit_high: torch.Tensor
    level_wp: wp.array
    dirty_wp: wp.array
    slide_light_worlds_wp: wp.array
    slide_light_low_wp: wp.array
    slide_light_high_wp: wp.array
    edit_low_wp: wp.array
    edit_high_wp: wp.array
    edit_selection: DeviceWorldSelection
    frontier_counts: torch.Tensor
    frontier_cells: torch.Tensor
    frontier_counts_wp: wp.array
    frontier_cells_wp: wp.array
    needs_update: bool = True

    def frontier_packet(self):
        from .light_propagation import PointLightFrontier
        frontier = PointLightFrontier()
        frontier.counts = self.frontier_counts_wp
        frontier.cells = self.frontier_cells_wp
        return frontier

    @classmethod
    def allocate(cls, *, storage_shape: tuple[int, int, int, int], device) -> PointLightState:
        from .light_propagation import MAX_LIGHT_LEVEL
        num_worlds = storage_shape[0]
        level = torch.zeros(storage_shape, dtype=torch.uint8, device=device)
        dirty = torch.ones(num_worlds, dtype=torch.uint8, device=device)
        slide_light_worlds = torch.full((num_worlds,), -1, dtype=torch.int32, device=device)
        slide_light_low = torch.full((num_worlds, 2), SLIDE_LIGHT_BOUND_UNSET, dtype=torch.int32, device=device)
        slide_light_high = torch.full((num_worlds, 2), -1, dtype=torch.int32, device=device)
        edit_low = torch.full((num_worlds, 3), LIGHT_EDIT_BOX_UNSET, dtype=torch.int32, device=device)
        edit_high = torch.full((num_worlds, 3), -1, dtype=torch.int32, device=device)
        frontier_cap = max(1, min(1 << 20, num_worlds * storage_shape[1] * storage_shape[2]))
        frontier_counts = torch.zeros((MAX_LIGHT_LEVEL + 1,), dtype=torch.int32, device=device)
        frontier_cells = torch.zeros((MAX_LIGHT_LEVEL + 1, frontier_cap), dtype=torch.int64, device=device)
        return cls(
            level, dirty, slide_light_worlds, slide_light_low, slide_light_high, edit_low, edit_high,
            wp.from_torch(level, dtype=wp.uint8),
            wp.from_torch(dirty, dtype=wp.uint8),
            wp.from_torch(slide_light_worlds, dtype=wp.int32),
            wp.from_torch(slide_light_low, dtype=wp.int32),
            wp.from_torch(slide_light_high, dtype=wp.int32),
            wp.from_torch(edit_low, dtype=wp.int32),
            wp.from_torch(edit_high, dtype=wp.int32),
            DeviceWorldSelection.allocate(num_worlds, device),
            frontier_counts,
            frontier_cells,
            wp.from_torch(frontier_counts, dtype=wp.int32),
            wp.from_torch(frontier_cells, dtype=wp.int64),
        )
