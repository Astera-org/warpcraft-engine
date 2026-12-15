from __future__ import annotations

import warp as wp
from .selected_cells import SelectedCellWork, selected_cell, selected_cell_count


@wp.kernel
def copy_light_worlds_kernel(work: SelectedCellWork,
                             source: wp.array4d(dtype=wp.uint8),
                             target: wp.array4d(dtype=wp.uint8)):
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        target[cell[0],cell[1],cell[2],cell[3]] = source[cell[0],cell[1],cell[2],cell[3]]
        index += wp.int64(work.stride)


def copy_light_worlds(work, source, target) -> None:
    work.launch(copy_light_worlds_kernel,source.shape[1:],[source,target])

from .constants import (
    FACE_NEG_X,
    FACE_NEG_Y,
    FACE_NEG_Z,
    FACE_POS_X,
    FACE_POS_Y,
    FACE_POS_Z,
)
from .render_kernels import (
    DAY_NIGHT_AMBIENT_MAX,
    FILL_LIGHT_DIR_X,
    FILL_LIGHT_DIR_Y,
    FILL_LIGHT_DIR_Z,
    FILL_LIGHT_INTENSITY,
    FILL_LIGHT_RGB_LINEAR_B,
    FILL_LIGHT_RGB_LINEAR_G,
    FILL_LIGHT_RGB_LINEAR_R,
    KEY_LIGHT_DIR_X,
    KEY_LIGHT_DIR_Y,
    KEY_LIGHT_DIR_Z,
    KEY_LIGHT_INTENSITY,
    KEY_LIGHT_RGB_LINEAR_B,
    KEY_LIGHT_RGB_LINEAR_G,
    KEY_LIGHT_RGB_LINEAR_R,
    compute_day_night_brightness,
    linear_to_srgb_vec,
    srgb_to_linear_vec,
)


@wp.func
def _minecraft_gamma(light: float, gamma: float) -> float:
    inv = 1.0 - light
    brightened = 1.0 - inv * inv * inv * inv
    return wp.clamp(light * (1.0 - gamma) + gamma * brightened, 0.0, 1.0)

from .constants import BLOCK_AIR
from .fluid_frontier import FluidFloodRequests
from .grid_access import get_block_by_window_coords
from .grid_types import GridCoord, GridShape, WindowVoxelView, grid_coord, grid_shape, window_voxel_view
from .kernel_components import BlockRules, FrameTargets, SlidingWindowState, WorldLayout, WorldStorage
from .window_page_ring import (
    WINDOW_PAGE_SIZE_XY,
    page_ring_local_axis_to_physical_axis_wp,
    page_ring_local_xy_to_physical_xy_wp,
)


MAX_LIGHT_LEVEL = 15
MAX_SKY_LIGHT = 10
CAVE_LIGHT_SMALL_EDIT_RADIUS = 1


@wp.func
def _light_physical_xy(
    window: WindowVoxelView,
    world: int,
    x: int,
    y: int,
    shape: GridShape,
) -> wp.vec2i:
    if window.sliding_enabled[world] != 0:
        return page_ring_local_xy_to_physical_xy_wp(
            x, y,
            window.ring_base_px[world], window.ring_base_py[world],
            window.voxels.shape[1], window.voxels.shape[2],
            WINDOW_PAGE_SIZE_XY,
        )
    return wp.vec2i(x, y)


@wp.func
def read_light_level(
    light_level: wp.array4d(dtype=wp.uint8),
    window: WindowVoxelView,
    world: int,
    x: int,
    y: int,
    z: int,
    shape: GridShape,
) -> int:
    if x < 0 or x >= shape.x or y < 0 or y >= shape.y or z < 0 or z >= shape.z:
        return 0
    p = _light_physical_xy(window, world, x, y, shape)
    return int(light_level[world, p[0], p[1], z])


@wp.func
def _write_light(
    light_level: wp.array4d(dtype=wp.uint8),
    window: WindowVoxelView,
    world: int,
    x: int,
    y: int,
    z: int,
    shape: GridShape,
    value: int,
) -> None:
    p = _light_physical_xy(window, world, x, y, shape)
    light_level[world, p[0], p[1], z] = wp.uint8(value)


@wp.kernel
def copy_source_light_slab_dirty_worlds_kernel(
    world_indices: wp.array(dtype=wp.int32),
    source_light_world: wp.array3d(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    world_slot, local_u, local_v, local_z = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    dx_page = int(sliding.pending_shift_dx_page[world])
    dy_page = int(sliding.pending_shift_dy_page[world])
    local_x = 0
    local_y = 0
    if axis == 0:
        if dx_page == 0:
            return
        local_x = local_u
        if dx_page > 0:
            local_x = geometry.window_x - WINDOW_PAGE_SIZE_XY + local_u
        local_y = local_v
    else:
        if dy_page == 0:
            return
        local_x = local_u
        local_y = local_v
        if dy_page > 0:
            local_y = geometry.window_y - WINDOW_PAGE_SIZE_XY + local_v

    source_local_x = sliding.window_origin_x[world] + local_x - geometry.source_origin_x
    source_local_y = sliding.window_origin_y[world] + local_y - geometry.source_origin_y
    source_local_z = geometry.source_window_z_start + local_z
    value = int(source_light_world[source_local_x, source_local_y, source_local_z])
    _write_light(light_level, window, world, local_x, local_y, local_z, shape, value)


@wp.func
def _get_voxel_block(
    window: WindowVoxelView,
    world: int,
    x: int,
    y: int,
    z: int,
    shape: GridShape,
) -> int:
    if x < 0 or x >= shape.x or y < 0 or y >= shape.y or z < 0 or z >= shape.z:
        return 0
    if window.sliding_enabled[world] != 0:
        physical_xy = page_ring_local_xy_to_physical_xy_wp(
            x, y,
            window.ring_base_px[world], window.ring_base_py[world],
            window.voxels.shape[1], window.voxels.shape[2],
            WINDOW_PAGE_SIZE_XY,
        )
        return int(window.voxels[world, physical_xy[0], physical_xy[1], z])
    return int(window.voxels[world, x, y, z])


@wp.func
def _seed_light_levels_at_cell(
    world: int,
    x: int,
    y: int,
    z: int,
    window: WindowVoxelView,
    shape: GridShape,
    light_emission: wp.array(dtype=wp.uint8),
    max_emission: int,
    light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    block = _get_voxel_block(window, world, x, y, z, shape)
    emission = wp.min(int(light_emission[block]), max_emission)
    _write_light(light_level, window, world, x, y, z, shape, emission)


# Emitters brighter than the environment's light range (lava at 15 in a world
# whose point light spans 10 levels) seed at the top of the range. Every seed
# path caps the same way, so a full recompute, a slide band and an edit update
# agree; the incremental flood starts at the top level and never moved light
# out of a cell seeded above it.
@wp.kernel
def seed_light_levels_kernel(
    work: SelectedCellWork,
    window: WindowVoxelView,
    shape: GridShape,
    light_emission: wp.array(dtype=wp.uint8),
    max_emission: int,
    light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        _seed_light_levels_at_cell(cell[0], cell[1], cell[2], cell[3], window, shape, light_emission,
                                   max_emission, light_level)
        index += wp.int64(work.stride)


@wp.func
def _propagate_light_step_at_cell(
    world: int,
    x: int,
    y: int,
    z: int,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    light_level_out: wp.array4d(dtype=wp.uint8),
) -> None:
    current = read_light_level(light_level, window, world, x, y, z, shape)

    block = _get_voxel_block(window, world, x, y, z, shape)
    is_solid = int(collision_solid[block])

    if is_solid != 0 and current == 0:
        _write_light(light_level_out, window, world, x, y, z, shape, 0)
        return

    best = current
    n = read_light_level(light_level, window, world, x - 1, y, z, shape) - 1
    if n > best:
        best = n
    n = read_light_level(light_level, window, world, x + 1, y, z, shape) - 1
    if n > best:
        best = n
    n = read_light_level(light_level, window, world, x, y - 1, z, shape) - 1
    if n > best:
        best = n
    n = read_light_level(light_level, window, world, x, y + 1, z, shape) - 1
    if n > best:
        best = n
    n = read_light_level(light_level, window, world, x, y, z - 1, shape) - 1
    if n > best:
        best = n
    n = read_light_level(light_level, window, world, x, y, z + 1, shape) - 1
    if n > best:
        best = n

    _write_light(light_level_out, window, world, x, y, z, shape, best)


@wp.kernel
def propagate_light_step_kernel(
    work: SelectedCellWork,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    light_level_out: wp.array4d(dtype=wp.uint8),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        _propagate_light_step_at_cell(cell[0], cell[1], cell[2], cell[3], light_level, collision_solid, window, shape, light_level_out)
        index += wp.int64(work.stride)


@wp.func
def _solid_neighbor_max(
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    world: int,
    x: int,
    y: int,
    z: int,
    shape: GridShape,
) -> int:
    best = 0
    if x > 0:
        nb = _get_voxel_block(window, world, x - 1, y, z, shape)
        if int(collision_solid[nb]) == 0:
            n = read_light_level(light_level, window, world, x - 1, y, z, shape)
            if n > best:
                best = n
    if x < shape.x - 1:
        nb = _get_voxel_block(window, world, x + 1, y, z, shape)
        if int(collision_solid[nb]) == 0:
            n = read_light_level(light_level, window, world, x + 1, y, z, shape)
            if n > best:
                best = n
    if y > 0:
        nb = _get_voxel_block(window, world, x, y - 1, z, shape)
        if int(collision_solid[nb]) == 0:
            n = read_light_level(light_level, window, world, x, y - 1, z, shape)
            if n > best:
                best = n
    if y < shape.y - 1:
        nb = _get_voxel_block(window, world, x, y + 1, z, shape)
        if int(collision_solid[nb]) == 0:
            n = read_light_level(light_level, window, world, x, y + 1, z, shape)
            if n > best:
                best = n
    if z > 0:
        nb = _get_voxel_block(window, world, x, y, z - 1, shape)
        if int(collision_solid[nb]) == 0:
            n = read_light_level(light_level, window, world, x, y, z - 1, shape)
            if n > best:
                best = n
    if z < shape.z - 1:
        nb = _get_voxel_block(window, world, x, y, z + 1, shape)
        if int(collision_solid[nb]) == 0:
            n = read_light_level(light_level, window, world, x, y, z + 1, shape)
            if n > best:
                best = n
    return best


@wp.func
def _fill_solid_surface_light_at_cell(
    world: int,
    x: int,
    y: int,
    z: int,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
) -> None:
    block = _get_voxel_block(window, world, x, y, z, shape)
    if int(collision_solid[block]) == 0:
        return
    cur = read_light_level(light_level, window, world, x, y, z, shape)
    if cur > 0:
        return
    _write_light(
        light_level, window, world, x, y, z, shape,
        _solid_neighbor_max(light_level, collision_solid, window, world, x, y, z, shape),
    )


@wp.kernel
def fill_solid_surface_light_kernel(
    work: SelectedCellWork,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        _fill_solid_surface_light_at_cell(cell[0], cell[1], cell[2], cell[3], light_level, collision_solid, window, shape)
        index += wp.int64(work.stride)


# Point light after a window slide.
#
# A slide scrolls one page of cells out of the window and refills the page on
# the other side. Point light is a max over paths from emitters, so only cells
# within the light's reach of those two edges can change:
#
#   trailing edge                                           new slab
#   | reach cells |        unchanged light        | reach + slab cells |
#
# The update recomputes just these two bands. Cells outside them keep their
# light and act as fixed sources at the band boundary, so the result equals a
# full recompute of the window when `reach` covers the brightest emission.
@wp.func
def _slide_band_axis_coord(shift_page: int, extent: int, band_index: int, reach: int) -> int:
    lead = WINDOW_PAGE_SIZE_XY + reach
    if lead + reach >= extent:
        # The two bands meet, so the pass covers the whole axis.
        return band_index
    if shift_page > 0:
        if band_index < lead:
            return extent - lead + band_index
        return band_index - lead
    if band_index < lead:
        return band_index
    return extent - reach + band_index - lead


@wp.func
def _slide_band_cell(
    sliding: SlidingWindowState,
    shape: GridShape,
    axis: int,
    reach: int,
    world: int,
    band_u: int,
    band_v: int,
) -> wp.vec2i:
    if axis == 0:
        shift = sliding.pending_shift_dx_page[world]
        if shift == 0:
            return wp.vec2i(-1, 0)
        return wp.vec2i(_slide_band_axis_coord(shift, shape.x, band_u, reach), band_v)
    shift = sliding.pending_shift_dy_page[world]
    if shift == 0:
        return wp.vec2i(-1, 0)
    return wp.vec2i(band_u, _slide_band_axis_coord(shift, shape.y, band_v, reach))


# Most slides cannot change the light at all. Light reaches cells only along
# lit paths, so a slide matters only when the new slab holds an emitter, when
# a lit cell borders the new slab (light can flow into it, and a solid slab
# cell takes the shade of a lit neighbor), or when the slab that left the
# window held any light. Otherwise the old light stays exact and the new slab
# is dark. This pass seeds the new slab with its emission for every sliding
# world and lists only the worlds that need the band update; the slab that
# left still holds its light in the storage margin, since nothing writes
# there until it scrolls back in.
#
# Those source cells also bound the update. A changed cell lies on a lit path
# through a source cell, at most `reach - 1` steps away, and the surface shade
# adds one more step, so nothing beyond `reach` cells of every source changes.
# The pass records each world's source extent across the edge and in height.
@wp.func
def _widen_slide_light_bounds(
    slide_light_low: wp.array2d(dtype=wp.int32),
    slide_light_high: wp.array2d(dtype=wp.int32),
    world: int,
    across: int,
    z: int,
) -> None:
    # Read first: most source cells sit inside bounds another thread already set.
    if across < slide_light_low[world, 0]:
        wp.atomic_min(slide_light_low, world, 0, across)
    if across > slide_light_high[world, 0]:
        wp.atomic_max(slide_light_high, world, 0, across)
    if z < slide_light_low[world, 1]:
        wp.atomic_min(slide_light_low, world, 1, z)
    if z > slide_light_high[world, 1]:
        wp.atomic_max(slide_light_high, world, 1, z)


@wp.kernel
def mark_slide_light_worlds_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    axis: int,
    reach: int,
    window: WindowVoxelView,
    shape: GridShape,
    light_emission: wp.array(dtype=wp.uint8),
    light_level: wp.array4d(dtype=wp.uint8),
    slide_light_worlds: wp.array(dtype=wp.int32),
    slide_light_low: wp.array2d(dtype=wp.int32),
    slide_light_high: wp.array2d(dtype=wp.int32),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world = cell[0]
        slab_index = cell[1]
        across = cell[2]
        shift = sliding.pending_shift_dx_page[world]
        extent = shape.x
        storage_extent = window.voxels.shape[1]
        if axis != 0:
            shift = sliding.pending_shift_dy_page[world]
            extent = shape.y
            storage_extent = window.voxels.shape[2]
        if shift != 0:
            new_coord = slab_index
            left_coord = extent + slab_index
            border_coord = WINDOW_PAGE_SIZE_XY
            if shift > 0:
                new_coord = extent - WINDOW_PAGE_SIZE_XY + slab_index
                left_coord = slab_index - WINDOW_PAGE_SIZE_XY
                border_coord = extent - WINDOW_PAGE_SIZE_XY - 1
            if left_coord >= storage_extent:
                # Without a margin the slab that left shares the new slab's cells.
                left_coord = left_coord - storage_extent
            new_cell = wp.vec2i(new_coord, across)
            left_cell = wp.vec2i(left_coord, across)
            border_cell = wp.vec2i(border_coord, across)
            if axis != 0:
                new_cell = wp.vec2i(across, new_coord)
                left_cell = wp.vec2i(across, left_coord)
                border_cell = wp.vec2i(across, border_coord)
            left = _light_physical_xy(window, world, left_cell[0], left_cell[1], shape)
            new = _light_physical_xy(window, world, new_cell[0], new_cell[1], shape)
            border = _light_physical_xy(window, world, border_cell[0], border_cell[1], shape)
            z = cell[3]
            while z < shape.z:
                changes = int(light_level[world, left[0], left[1], z]) > 0
                if slab_index == 0 and int(light_level[world, border[0], border[1], z]) > 0:
                    changes = True
                blk = int(window.voxels[world, new[0], new[1], z])
                emission = wp.min(int(light_emission[blk]), reach) if blk != 0 else 0
                if int(light_level[world, new[0], new[1], z]) != emission:
                    light_level[world, new[0], new[1], z] = wp.uint8(emission)
                if changes or emission > 0:
                    slide_light_worlds[world] = world
                    _widen_slide_light_bounds(slide_light_low, slide_light_high, world, across, z)
                z += work.shape[2]
        index += wp.int64(work.stride)


# Whether a window column belongs to the update: it lies in one of the two
# bands and within the world's source bounds across the edge. Its cells within
# the height bounds are recomputed; every other cell keeps its light.
@wp.func
def _in_slide_update_column(
    sliding: SlidingWindowState,
    shape: GridShape,
    axis: int,
    reach: int,
    world: int,
    slide_light_low: wp.array2d(dtype=wp.int32),
    slide_light_high: wp.array2d(dtype=wp.int32),
    x: int,
    y: int,
) -> bool:
    shift = sliding.pending_shift_dx_page[world]
    extent = shape.x
    along = x
    across = y
    if axis != 0:
        shift = sliding.pending_shift_dy_page[world]
        extent = shape.y
        along = y
        across = x
    lead = WINDOW_PAGE_SIZE_XY + reach
    in_band = lead + reach >= extent
    if shift > 0:
        in_band = in_band or along >= extent - lead or along < reach
    else:
        in_band = in_band or along < lead or along >= extent - reach
    return in_band and across >= slide_light_low[world, 0] - reach and across <= slide_light_high[world, 0] + reach


# The physical storage columns of one window column and its four side
# neighbors, resolved once per column instead of once per cell; a side outside
# the window is (-1, -1).
@wp.struct
class LightUpdateColumn:
    center: wp.vec2i
    west: wp.vec2i
    east: wp.vec2i
    south: wp.vec2i
    north: wp.vec2i


@wp.func
def _window_column(window: WindowVoxelView, world: int, x: int, y: int, shape: GridShape) -> wp.vec2i:
    if x < 0 or x >= shape.x or y < 0 or y >= shape.y:
        return wp.vec2i(-1, -1)
    return _light_physical_xy(window, world, x, y, shape)


@wp.func
def _light_update_column(window: WindowVoxelView, world: int, x: int, y: int, shape: GridShape) -> LightUpdateColumn:
    column = LightUpdateColumn()
    column.center = _window_column(window, world, x, y, shape)
    column.west = _window_column(window, world, x - 1, y, shape)
    column.east = _window_column(window, world, x + 1, y, shape)
    column.south = _window_column(window, world, x, y - 1, shape)
    column.north = _window_column(window, world, x, y + 1, shape)
    return column


# A solid cell that emits nothing blocks light: during propagation it neither
# passes light on nor receives any, as in the full recompute.
@wp.func
def _blocks_light(
    window: WindowVoxelView,
    world: int,
    cell_column: wp.vec2i,
    z: int,
    light_emission: wp.array(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
) -> bool:
    block = int(window.voxels[world, cell_column[0], cell_column[1], z])
    return int(collision_solid[block]) != 0 and int(light_emission[block]) == 0


# Seeding: every updated cell restarts from its own emission, raised by what
# its fixed neighbors (cells the update keeps) pass on. Those neighbors hold
# their final light, so after seeding only light between updated cells is
# missing.
@wp.func
def _fixed_neighbor_light(
    window: WindowVoxelView,
    world: int,
    neighbor_column: wp.vec2i,
    z: int,
    fixed: bool,
    light_emission: wp.array(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    light_level: wp.array4d(dtype=wp.uint8),
) -> int:
    if not fixed or _blocks_light(window, world, neighbor_column, z, light_emission, collision_solid):
        return 0
    return int(light_level[world, neighbor_column[0], neighbor_column[1], z]) - 1


# One level of the flood: a cell at exactly that level passes the level minus
# one to each neighbor that light can enter and that is still darker. Levels
# run from the brightest down, so a cell holds its final light when its level
# comes, and each cell spreads light once. A neighbor the update keeps is
# already at least that bright, so it is never written.
@wp.func
def _pass_light_to(
    window: WindowVoxelView,
    world: int,
    neighbor_column: wp.vec2i,
    z: int,
    value: int,
    light_emission: wp.array(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    if neighbor_column[0] < 0:
        return
    if int(light_level[world, neighbor_column[0], neighbor_column[1], z]) >= value:
        return
    if _blocks_light(window, world, neighbor_column, z, light_emission, collision_solid):
        return
    light_level[world, neighbor_column[0], neighbor_column[1], z] = wp.uint8(value)


# Surface shade: a dark solid cell takes the light of its brightest open
# neighbor, as `fill_solid_surface_light_kernel` does. Light is read first, so
# dark neighbors skip the block lookup.
@wp.func
def _open_neighbor_light(
    window: WindowVoxelView,
    world: int,
    neighbor_column: wp.vec2i,
    z: int,
    best: int,
    collision_solid: wp.array(dtype=wp.uint8),
    light_level: wp.array4d(dtype=wp.uint8),
) -> int:
    if neighbor_column[0] < 0:
        return best
    light = int(light_level[world, neighbor_column[0], neighbor_column[1], z])
    if light <= best:
        return best
    if int(collision_solid[int(window.voxels[world, neighbor_column[0], neighbor_column[1], z])]) != 0:
        return best
    return light


# Both local updates launch one thread per column and height-tile slot; each
# thread walks its column's heights in steps of the tile, so the index decode
# and the column lookup are shared by several cells. Four cells was the
# fastest tile for Globo's benchmark on the H200: 500 steps at 4,096 worlds
# took 10.29 s, against 10.31 s with 8, 10.40 s with 2 and 10.88 s with 32.
LIGHT_UPDATE_HEIGHT_TILE = 4


# The update stages, in launch order: seed, one flood pass per level from the
# brightest down to 2 (level 1 passes nothing on), then the surface shade.
LIGHT_UPDATE_SEED = 0
LIGHT_UPDATE_FLOOD = 1
LIGHT_UPDATE_SHADE = 2


# One stage of a local update for one window column: the column's cells from
# `z_start` to `z_high` in steps of `z_step`. The update keeps every cell
# outside its region: the cells below `z_low` and above `z_high`, and the side
# columns marked fixed. Only the seed reads the fixed flags.
@wp.func
def _update_light_column(
    stage: int,
    level: int,
    reach: int,
    window: WindowVoxelView,
    world: int,
    x: int,
    y: int,
    z_start: int,
    z_step: int,
    z_low: int,
    z_high: int,
    west_fixed: bool,
    east_fixed: bool,
    south_fixed: bool,
    north_fixed: bool,
    shape: GridShape,
    light_emission: wp.array(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    z = z_start
    if stage == LIGHT_UPDATE_FLOOD:
        center = _window_column(window, world, x, y, shape)
        has_column = wp.int32(0)
        column = LightUpdateColumn()
        while z <= z_high:
            if int(light_level[world, center[0], center[1], z]) == level:
                if has_column == 0:
                    column = _light_update_column(window, world, x, y, shape)
                    has_column = wp.int32(1)
                value = level - 1
                _pass_light_to(window, world, column.west, z, value, light_emission, collision_solid, light_level)
                _pass_light_to(window, world, column.east, z, value, light_emission, collision_solid, light_level)
                _pass_light_to(window, world, column.south, z, value, light_emission, collision_solid, light_level)
                _pass_light_to(window, world, column.north, z, value, light_emission, collision_solid, light_level)
                if z > 0:
                    _pass_light_to(window, world, center, z - 1, value, light_emission, collision_solid, light_level)
                if z < shape.z - 1:
                    _pass_light_to(window, world, center, z + 1, value, light_emission, collision_solid, light_level)
            z += z_step
    elif stage == LIGHT_UPDATE_SEED:
        column = _light_update_column(window, world, x, y, shape)
        while z <= z_high:
            value = 0
            if not _blocks_light(window, world, column.center, z, light_emission, collision_solid):
                block = int(window.voxels[world, column.center[0], column.center[1], z])
                value = wp.min(int(light_emission[block]), reach)
                value = wp.max(value, _fixed_neighbor_light(window, world, column.west, z, west_fixed,
                                                            light_emission, collision_solid, light_level))
                value = wp.max(value, _fixed_neighbor_light(window, world, column.east, z, east_fixed,
                                                            light_emission, collision_solid, light_level))
                value = wp.max(value, _fixed_neighbor_light(window, world, column.south, z, south_fixed,
                                                            light_emission, collision_solid, light_level))
                value = wp.max(value, _fixed_neighbor_light(window, world, column.north, z, north_fixed,
                                                            light_emission, collision_solid, light_level))
                if z > 0:
                    value = wp.max(value, _fixed_neighbor_light(window, world, column.center, z - 1, z - 1 < z_low,
                                                                light_emission, collision_solid, light_level))
                if z < shape.z - 1:
                    value = wp.max(value, _fixed_neighbor_light(window, world, column.center, z + 1, z + 1 > z_high,
                                                                light_emission, collision_solid, light_level))
            light_level[world, column.center[0], column.center[1], z] = wp.uint8(value)
            z += z_step
    else:
        column = _light_update_column(window, world, x, y, shape)
        while z <= z_high:
            block = int(window.voxels[world, column.center[0], column.center[1], z])
            if int(collision_solid[block]) != 0 and int(light_level[world, column.center[0], column.center[1], z]) == 0:
                best = 0
                best = _open_neighbor_light(window, world, column.west, z, best, collision_solid, light_level)
                best = _open_neighbor_light(window, world, column.east, z, best, collision_solid, light_level)
                best = _open_neighbor_light(window, world, column.south, z, best, collision_solid, light_level)
                best = _open_neighbor_light(window, world, column.north, z, best, collision_solid, light_level)
                if z > 0:
                    best = _open_neighbor_light(window, world, column.center, z - 1, best, collision_solid, light_level)
                if z < shape.z - 1:
                    best = _open_neighbor_light(window, world, column.center, z + 1, best, collision_solid, light_level)
                if best != 0:
                    light_level[world, column.center[0], column.center[1], z] = wp.uint8(best)
            z += z_step


# Per-level BFS frontier queues for sparse point-light flood passes.
# Most cells in a slide band or full window are dark (>99% in Diamond), so
# queuing newly lit cells per level avoids scanning dark columns during flood
# stages `reach..2`. If a level exceeds `cells.shape[1]`, that level falls back
# seamlessly to the exact column scan while still populating the next level.
@wp.struct
class PointLightFrontier:
    counts: wp.array(dtype=wp.int32)         # [MAX_LIGHT_LEVEL + 1] queued cell counts per level
    cells: wp.array2d(dtype=wp.int64)        # [MAX_LIGHT_LEVEL + 1, cap] packed (world, x, y, z)


@wp.func
def _pack_light_cell(world: int, x: int, y: int, z: int, shape: GridShape) -> wp.int64:
    return ((wp.int64(world) * wp.int64(shape.x) + wp.int64(x)) * wp.int64(shape.y) + wp.int64(y)) * wp.int64(shape.z) + wp.int64(z)


@wp.func
def _push_light_frontier(frontier: PointLightFrontier, level: int, world: int, x: int, y: int, z: int, shape: GridShape) -> None:
    if level < 2 or level >= frontier.counts.shape[0]:
        return
    cap = frontier.cells.shape[1]
    if frontier.counts[level] > cap:
        return
    slot = wp.atomic_add(frontier.counts, level, 1)
    if slot < cap:
        frontier.cells[level, slot] = _pack_light_cell(world, x, y, z, shape)


@wp.func
def _pass_light_to_frontier(
    window: WindowVoxelView,
    world: int,
    neighbor_column: wp.vec2i,
    nx: int,
    ny: int,
    nz: int,
    value: int,
    shape: GridShape,
    light_emission: wp.array(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    light_level: wp.array4d(dtype=wp.uint8),
    frontier: PointLightFrontier,
) -> None:
    if neighbor_column[0] < 0:
        return
    if int(light_level[world, neighbor_column[0], neighbor_column[1], nz]) >= value:
        return
    if _blocks_light(window, world, neighbor_column, nz, light_emission, collision_solid):
        return
    light_level[world, neighbor_column[0], neighbor_column[1], nz] = wp.uint8(value)
    if value >= 2:
        _push_light_frontier(frontier, value, world, nx, ny, nz, shape)


@wp.func
def _flood_light_cell_frontier(
    packed: wp.int64,
    level: int,
    window: WindowVoxelView,
    shape: GridShape,
    light_emission: wp.array(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    light_level: wp.array4d(dtype=wp.uint8),
    frontier: PointLightFrontier,
) -> None:
    sz = wp.int64(shape.z)
    sy = wp.int64(shape.y)
    sx = wp.int64(shape.x)
    z = int(packed % sz)
    rem = packed // sz
    y = int(rem % sy)
    rem = rem // sy
    x = int(rem % sx)
    world = int(rem // sx)
    center = _window_column(window, world, x, y, shape)
    if int(light_level[world, center[0], center[1], z]) != level:
        return
    column = _light_update_column(window, world, x, y, shape)
    value = level - 1
    _pass_light_to_frontier(window, world, column.west, x - 1, y, z, value, shape, light_emission, collision_solid, light_level, frontier)
    _pass_light_to_frontier(window, world, column.east, x + 1, y, z, value, shape, light_emission, collision_solid, light_level, frontier)
    _pass_light_to_frontier(window, world, column.south, x, y - 1, z, value, shape, light_emission, collision_solid, light_level, frontier)
    _pass_light_to_frontier(window, world, column.north, x, y + 1, z, value, shape, light_emission, collision_solid, light_level, frontier)
    if z > 0:
        _pass_light_to_frontier(window, world, center, x, y, z - 1, value, shape, light_emission, collision_solid, light_level, frontier)
    if z < shape.z - 1:
        _pass_light_to_frontier(window, world, center, x, y, z + 1, value, shape, light_emission, collision_solid, light_level, frontier)


@wp.func
def _update_light_column_frontier(
    stage: int,
    level: int,
    reach: int,
    window: WindowVoxelView,
    world: int,
    x: int,
    y: int,
    z_start: int,
    z_step: int,
    z_low: int,
    z_high: int,
    west_fixed: bool,
    east_fixed: bool,
    south_fixed: bool,
    north_fixed: bool,
    shape: GridShape,
    light_emission: wp.array(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    light_level: wp.array4d(dtype=wp.uint8),
    frontier: PointLightFrontier,
) -> None:
    z = z_start
    if stage == LIGHT_UPDATE_FLOOD:
        center = _window_column(window, world, x, y, shape)
        has_column = wp.int32(0)
        column = LightUpdateColumn()
        while z <= z_high:
            if int(light_level[world, center[0], center[1], z]) == level:
                if has_column == 0:
                    column = _light_update_column(window, world, x, y, shape)
                    has_column = wp.int32(1)
                value = level - 1
                _pass_light_to_frontier(window, world, column.west, x - 1, y, z, value, shape, light_emission, collision_solid, light_level, frontier)
                _pass_light_to_frontier(window, world, column.east, x + 1, y, z, value, shape, light_emission, collision_solid, light_level, frontier)
                _pass_light_to_frontier(window, world, column.south, x, y - 1, z, value, shape, light_emission, collision_solid, light_level, frontier)
                _pass_light_to_frontier(window, world, column.north, x, y + 1, z, value, shape, light_emission, collision_solid, light_level, frontier)
                if z > 0:
                    _pass_light_to_frontier(window, world, center, x, y, z - 1, value, shape, light_emission, collision_solid, light_level, frontier)
                if z < shape.z - 1:
                    _pass_light_to_frontier(window, world, center, x, y, z + 1, value, shape, light_emission, collision_solid, light_level, frontier)
            z += z_step
    elif stage == LIGHT_UPDATE_SEED:
        column = _light_update_column(window, world, x, y, shape)
        while z <= z_high:
            value = 0
            if not _blocks_light(window, world, column.center, z, light_emission, collision_solid):
                block = int(window.voxels[world, column.center[0], column.center[1], z])
                value = wp.min(int(light_emission[block]), reach)
                value = wp.max(value, _fixed_neighbor_light(window, world, column.west, z, west_fixed,
                                                            light_emission, collision_solid, light_level))
                value = wp.max(value, _fixed_neighbor_light(window, world, column.east, z, east_fixed,
                                                            light_emission, collision_solid, light_level))
                value = wp.max(value, _fixed_neighbor_light(window, world, column.south, z, south_fixed,
                                                            light_emission, collision_solid, light_level))
                value = wp.max(value, _fixed_neighbor_light(window, world, column.north, z, north_fixed,
                                                            light_emission, collision_solid, light_level))
                if z > 0:
                    value = wp.max(value, _fixed_neighbor_light(window, world, column.center, z - 1, z - 1 < z_low,
                                                                light_emission, collision_solid, light_level))
                if z < shape.z - 1:
                    value = wp.max(value, _fixed_neighbor_light(window, world, column.center, z + 1, z + 1 > z_high,
                                                                light_emission, collision_solid, light_level))
            light_level[world, column.center[0], column.center[1], z] = wp.uint8(value)
            if value >= 2:
                _push_light_frontier(frontier, value, world, x, y, z, shape)
            z += z_step
    else:
        column = _light_update_column(window, world, x, y, shape)
        while z <= z_high:
            block = int(window.voxels[world, column.center[0], column.center[1], z])
            if int(collision_solid[block]) != 0 and int(light_level[world, column.center[0], column.center[1], z]) == 0:
                best = 0
                best = _open_neighbor_light(window, world, column.west, z, best, collision_solid, light_level)
                best = _open_neighbor_light(window, world, column.east, z, best, collision_solid, light_level)
                best = _open_neighbor_light(window, world, column.south, z, best, collision_solid, light_level)
                best = _open_neighbor_light(window, world, column.north, z, best, collision_solid, light_level)
                if z > 0:
                    best = _open_neighbor_light(window, world, column.center, z - 1, best, collision_solid, light_level)
                if z < shape.z - 1:
                    best = _open_neighbor_light(window, world, column.center, z + 1, best, collision_solid, light_level)
                if best != 0:
                    light_level[world, column.center[0], column.center[1], z] = wp.uint8(best)
            z += z_step


# The launch covers the band's two edge strips across the whole window, but
# only one tile of heights; each thread walks its column's heights inside the
# world's source bounds, so the work follows the lit region instead of the
# window's full height.
@wp.kernel
def update_slide_band_light_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    axis: int,
    reach: int,
    stage: int,
    level: int,
    window: WindowVoxelView,
    shape: GridShape,
    light_emission: wp.array(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    slide_light_low: wp.array2d(dtype=wp.int32),
    slide_light_high: wp.array2d(dtype=wp.int32),
    light_level: wp.array4d(dtype=wp.uint8),
    frontier: PointLightFrontier,
) -> None:
    if stage == LIGHT_UPDATE_FLOOD:
        count = frontier.counts[level]
        if count <= frontier.cells.shape[1]:
            idx = wp.tid()
            while idx < count:
                _flood_light_cell_frontier(
                    frontier.cells[level, idx], level, window, shape,
                    light_emission, collision_solid, light_level, frontier,
                )
                idx += work.stride
            return
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world = cell[0]
        pos = _slide_band_cell(sliding, shape, axis, reach, world, cell[1], cell[2])
        x = pos[0]
        y = pos[1]
        if x >= 0 and _in_slide_update_column(sliding, shape, axis, reach, world,
                                              slide_light_low, slide_light_high, x, y):
            z_low = wp.max(slide_light_low[world, 1] - reach, 0)
            z_high = wp.min(slide_light_high[world, 1] + reach, shape.z - 1)
            west_fixed = False
            east_fixed = False
            south_fixed = False
            north_fixed = False
            if stage == LIGHT_UPDATE_SEED:
                west_fixed = x > 0 and not _in_slide_update_column(
                    sliding, shape, axis, reach, world, slide_light_low, slide_light_high, x - 1, y)
                east_fixed = x < shape.x - 1 and not _in_slide_update_column(
                    sliding, shape, axis, reach, world, slide_light_low, slide_light_high, x + 1, y)
                south_fixed = y > 0 and not _in_slide_update_column(
                    sliding, shape, axis, reach, world, slide_light_low, slide_light_high, x, y - 1)
                north_fixed = y < shape.y - 1 and not _in_slide_update_column(
                    sliding, shape, axis, reach, world, slide_light_low, slide_light_high, x, y + 1)
            _update_light_column_frontier(
                stage, level, reach, window, world, x, y, z_low + cell[3], work.shape[2], z_low, z_high,
                west_fixed, east_fixed, south_fixed, north_fixed, shape,
                light_emission, collision_solid, light_level, frontier,
            )
        index += wp.int64(work.stride)


# Point light after gameplay edits.
#
# Breaking, placing, falling blocks, flowing lava and growing plants change
# single cells of the window. A cell's light depends only on its emission and
# whether it is solid, so an edit that keeps both cannot change any light.
# Otherwise light changes only within `reach` cells of the edited cell, by the
# same path argument as for a slide. Each world keeps one box around the cells
# it edited since its light was last brought up to date; the update recomputes
# the box widened by `reach` and keeps every other cell as a fixed source.
# Coordinates are window cells. The step kernel slides the window before any
# interaction and the systems run after it, so every edit of a step is
# recorded in the window the update sees.
#
# `high[world, 0] < 0` marks a world without edits. The material tables come
# along so that each edit site can tell whether its edit matters.
@wp.struct
class PendingLightEdits:
    low: wp.array2d(dtype=wp.int32)
    high: wp.array2d(dtype=wp.int32)
    light_emission: wp.array(dtype=wp.uint8)
    collision_solid: wp.array(dtype=wp.uint8)


# Larger than any window coordinate: the low corner of an empty edit box.
LIGHT_EDIT_BOX_UNSET = 1 << 30


# Grow a world's edit box to cover `low` to `high`. Several threads of a
# world can edit in one launch, so the box grows with atomics; reading first
# skips them when the box already covers the cells.
@wp.func
def widen_light_edit_box(edits: PendingLightEdits, world: int, low: GridCoord, high: GridCoord) -> None:
    if low.x < edits.low[world, 0]:
        wp.atomic_min(edits.low, world, 0, low.x)
    if low.y < edits.low[world, 1]:
        wp.atomic_min(edits.low, world, 1, low.y)
    if low.z < edits.low[world, 2]:
        wp.atomic_min(edits.low, world, 2, low.z)
    if high.x > edits.high[world, 0]:
        wp.atomic_max(edits.high, world, 0, high.x)
    if high.y > edits.high[world, 1]:
        wp.atomic_max(edits.high, world, 1, high.y)
    if high.z > edits.high[world, 2]:
        wp.atomic_max(edits.high, world, 2, high.z)


# Every edit site calls this with the block it replaced and the block it wrote.
@wp.func
def record_light_edit(edits: PendingLightEdits, world: int, coord: GridCoord, old_block: int, new_block: int) -> None:
    if (edits.light_emission[old_block] == edits.light_emission[new_block]
            and edits.collision_solid[old_block] == edits.collision_solid[new_block]):
        return
    widen_light_edit_box(edits, world, coord, coord)


# A fluid flood writes its fluid into the broken cell and then into the air
# cells of its pocket, listed in `fill_list` as packed window coordinates.
# Every write replaces air, so one comparison decides for the whole pocket.
@wp.kernel
def record_flood_light_edits_kernel(
    requests: FluidFloodRequests,
    fluids: wp.array(dtype=wp.int32),
    fill_list: wp.array2d(dtype=wp.int32),
    fill_count: wp.array(dtype=wp.int32),
    shape: GridShape,
    edits: PendingLightEdits,
) -> None:
    world = wp.tid()
    fluid = fluids[world]
    if fluid == 0:
        return
    if (edits.light_emission[fluid] == edits.light_emission[BLOCK_AIR]
            and edits.collision_solid[fluid] == edits.collision_solid[BLOCK_AIR]):
        return
    low_x = requests.x[world]
    low_y = requests.y[world]
    low_z = requests.z[world]
    high_x = low_x
    high_y = low_y
    high_z = low_z
    for entry in range(wp.min(fill_count[world], fill_list.shape[1])):
        packed = fill_list[world, entry]
        z = packed % shape.z
        y = (packed // shape.z) % shape.y
        x = packed // (shape.z * shape.y)
        low_x = wp.min(low_x, x)
        low_y = wp.min(low_y, y)
        low_z = wp.min(low_z, z)
        high_x = wp.max(high_x, x)
        high_y = wp.max(high_y, y)
        high_z = wp.max(high_z, z)
    widen_light_edit_box(edits, world, grid_coord(low_x, low_y, low_z), grid_coord(high_x, high_y, high_z))


# Full-window point light using the same column-tiled in-place wavefront as
# slide and edit updates: resolves physical columns once per tile, skips dark
# cells during flood, and needs no ping-pong back buffer.
@wp.kernel
def update_full_point_light_kernel(
    work: SelectedCellWork,
    reach: int,
    stage: int,
    level: int,
    window: WindowVoxelView,
    shape: GridShape,
    light_emission: wp.array(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    light_level: wp.array4d(dtype=wp.uint8),
    frontier: PointLightFrontier,
) -> None:
    if stage == LIGHT_UPDATE_FLOOD:
        count = frontier.counts[level]
        if count <= frontier.cells.shape[1]:
            idx = wp.tid()
            while idx < count:
                _flood_light_cell_frontier(
                    frontier.cells[level, idx], level, window, shape,
                    light_emission, collision_solid, light_level, frontier,
                )
                idx += work.stride
            return
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        _update_light_column_frontier(
            stage, level, reach, window, cell[0], cell[1], cell[2],
            cell[3], work.shape[2], 0, shape.z - 1,
            False, False, False, False, shape,
            light_emission, collision_solid, light_level, frontier,
        )
        index += wp.int64(work.stride)


# The launch covers `2 * reach + 1` columns on each side and one tile of
# heights; a box wider than one edit walks its columns in steps of the launch.
@wp.kernel
def update_edited_light_kernel(
    work: SelectedCellWork,
    reach: int,
    stage: int,
    level: int,
    window: WindowVoxelView,
    shape: GridShape,
    light_emission: wp.array(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    edit_low: wp.array2d(dtype=wp.int32),
    edit_high: wp.array2d(dtype=wp.int32),
    light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world = cell[0]
        x_low = wp.max(edit_low[world, 0] - reach, 0)
        x_high = wp.min(edit_high[world, 0] + reach, shape.x - 1)
        y_low = wp.max(edit_low[world, 1] - reach, 0)
        y_high = wp.min(edit_high[world, 1] + reach, shape.y - 1)
        z_low = wp.max(edit_low[world, 2] - reach, 0)
        z_high = wp.min(edit_high[world, 2] + reach, shape.z - 1)
        x = x_low + cell[1]
        while x <= x_high:
            y = y_low + cell[2]
            while y <= y_high:
                _update_light_column(stage, level, reach, window, world, x, y, z_low + cell[3], work.shape[2],
                                     z_low, z_high, x == x_low and x > 0, x == x_high and x < shape.x - 1,
                                     y == y_low and y > 0, y == y_high and y < shape.y - 1, shape,
                                     light_emission, collision_solid, light_level)
                y += work.shape[1]
            x += work.shape[0]
        index += wp.int64(work.stride)


# The update brought these worlds up to date: their boxes start empty again.
@wp.kernel
def clear_light_edits_kernel(indices: wp.array(dtype=wp.int32), edits: PendingLightEdits) -> None:
    world = indices[wp.tid()]
    if world < 0:
        return
    for axis in range(3):
        edits.low[world, axis] = LIGHT_EDIT_BOX_UNSET
        edits.high[world, axis] = -1


@wp.func
def _physical_xy(
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    local_x: int,
    local_y: int,
) -> wp.vec2i:
    if sliding.sliding_enabled[world] != 0:
        return page_ring_local_xy_to_physical_xy_wp(
            local_x,
            local_y,
            sliding.ring_base_px[world],
            sliding.ring_base_py[world],
            geometry.window_x + 2 * geometry.halo,
            geometry.window_y + 2 * geometry.halo,
            WINDOW_PAGE_SIZE_XY,
        )
    return wp.vec2i(local_x, local_y)


@wp.func
def _window_physical_xy(
    window: WindowVoxelView,
    shape: GridShape,
    world: int,
    local_x: int,
    local_y: int,
) -> wp.vec2i:
    if window.sliding_enabled[world] != 0:
        return page_ring_local_xy_to_physical_xy_wp(
            local_x,
            local_y,
            window.ring_base_px[world],
            window.ring_base_py[world],
            window.voxels.shape[1],
            window.voxels.shape[2],
            WINDOW_PAGE_SIZE_XY,
        )
    return wp.vec2i(local_x, local_y)


@wp.func
def _in_bounds(c: GridCoord, shape: GridShape) -> int:
    if c.x < 0 or c.x >= shape.x or c.y < 0 or c.y >= shape.y or c.z < 0 or c.z >= shape.z:
        return 0
    return 1


@wp.func
def _face_dx(face_dir: int) -> int:
    if face_dir == FACE_POS_X:
        return 1
    if face_dir == FACE_NEG_X:
        return -1
    return 0


@wp.func
def _face_dy(face_dir: int) -> int:
    if face_dir == FACE_POS_Y:
        return 1
    if face_dir == FACE_NEG_Y:
        return -1
    return 0


@wp.func
def _face_dz(face_dir: int) -> int:
    if face_dir == FACE_POS_Z:
        return 1
    if face_dir == FACE_NEG_Z:
        return -1
    return 0


@wp.func
def _read_sky_top(
    sky_top_z: wp.array3d(dtype=wp.int32),
    window: WindowVoxelView,
    shape: GridShape,
    world: int,
    local_x: int,
    local_y: int,
) -> int:
    p = _window_physical_xy(window, shape, world, local_x, local_y)
    return sky_top_z[world, p[0], p[1]]


@wp.func
def recompute_sky_top_column(
    window: WindowVoxelView,
    collision_solid: wp.array(dtype=wp.uint8),
    shape: GridShape,
    world: int,
    local_x: int,
    local_y: int,
    sky_top_z: wp.array3d(dtype=wp.int32),
) -> None:
    p = _window_physical_xy(window, shape, world, local_x, local_y)
    px = p[0]
    py = p[1]
    top = wp.int32(-1)
    z = shape.z - 1
    while z >= 0:
        block = int(window.voxels[world, px, py, z])
        if int(collision_solid[block]) != 0:
            top = z
            break
        z -= 1
    sky_top_z[world, px, py] = top


@wp.func
def bump_column_epoch(
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    local_x: int,
    local_y: int,
    column_epoch: wp.array3d(dtype=wp.int32),
) -> None:
    if local_x < 0 or local_x >= geometry.window_x or local_y < 0 or local_y >= geometry.window_y:
        return
    p = _physical_xy(sliding, geometry, world, local_x, local_y)
    value = column_epoch[world, p[0], p[1]] + 1
    if value <= 0:
        value = 1
    column_epoch[world, p[0], p[1]] = value


@wp.func
def bump_column_epoch_halo(
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    center_x: int,
    center_y: int,
    radius: int,
    column_epoch: wp.array3d(dtype=wp.int32),
) -> None:
    for dy in range(-16, 17):
        if dy < -radius or dy > radius:
            continue
        for dx in range(-16, 17):
            if dx < -radius or dx > radius:
                continue
            bump_column_epoch(sliding, geometry, world, center_x + dx, center_y + dy, column_epoch)


@wp.func
def recompute_cave_light_for_edit(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    local_x: int,
    local_y: int,
    sky_top_z: wp.array3d(dtype=wp.int32),
) -> None:
    window = window_voxel_view(storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    if local_x < 0 or local_x >= shape.x or local_y < 0 or local_y >= shape.y:
        return
    recompute_sky_top_column(window, materials.collision_solid, shape, world, local_x, local_y, sky_top_z)


_NEIGHBOR_IRRELEVANT = 0
_NEIGHBOR_LIT = 1
_NEIGHBOR_DARK_AIR = 2


@wp.func
def _classify_neighbor_for_break(
    window: WindowVoxelView,
    collision_solid: wp.array(dtype=wp.uint8),
    shape: GridShape,
    sky_light_level: wp.array4d(dtype=wp.uint8),
    world: int,
    x: int,
    y: int,
    z: int,
) -> int:
    c = grid_coord(x, y, z)
    if _in_bounds(c, shape) == 0:
        return _NEIGHBOR_IRRELEVANT
    block = get_block_by_window_coords(window, world, c, shape)
    if int(collision_solid[block]) != 0:
        return _NEIGHBOR_IRRELEVANT
    if _read_sky_light(sky_light_level, window, shape, world, x, y, z) > 0:
        return _NEIGHBOR_LIT
    return _NEIGHBOR_DARK_AIR


@wp.func
def cave_light_radius_for_break(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    local_x: int,
    local_y: int,
    local_z: int,
    sky_light_level: wp.array4d(dtype=wp.uint8),
    full_radius: int,
) -> int:
    window = window_voxel_view(storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    has_lit = 0
    has_dark = 0
    n = _classify_neighbor_for_break(
        window, materials.collision_solid, shape, sky_light_level,
        world, local_x - 1, local_y, local_z,
    )
    if n == _NEIGHBOR_LIT:
        has_lit = 1
    elif n == _NEIGHBOR_DARK_AIR:
        has_dark = 1
    n = _classify_neighbor_for_break(
        window, materials.collision_solid, shape, sky_light_level,
        world, local_x + 1, local_y, local_z,
    )
    if n == _NEIGHBOR_LIT:
        has_lit = 1
    elif n == _NEIGHBOR_DARK_AIR:
        has_dark = 1
    n = _classify_neighbor_for_break(
        window, materials.collision_solid, shape, sky_light_level,
        world, local_x, local_y - 1, local_z,
    )
    if n == _NEIGHBOR_LIT:
        has_lit = 1
    elif n == _NEIGHBOR_DARK_AIR:
        has_dark = 1
    n = _classify_neighbor_for_break(
        window, materials.collision_solid, shape, sky_light_level,
        world, local_x, local_y + 1, local_z,
    )
    if n == _NEIGHBOR_LIT:
        has_lit = 1
    elif n == _NEIGHBOR_DARK_AIR:
        has_dark = 1
    n = _classify_neighbor_for_break(
        window, materials.collision_solid, shape, sky_light_level,
        world, local_x, local_y, local_z - 1,
    )
    if n == _NEIGHBOR_LIT:
        has_lit = 1
    elif n == _NEIGHBOR_DARK_AIR:
        has_dark = 1
    n = _classify_neighbor_for_break(
        window, materials.collision_solid, shape, sky_light_level,
        world, local_x, local_y, local_z + 1,
    )
    if n == _NEIGHBOR_LIT:
        has_lit = 1
    elif n == _NEIGHBOR_DARK_AIR:
        has_dark = 1
    if has_lit != 0 and has_dark != 0:
        return full_radius
    return CAVE_LIGHT_SMALL_EDIT_RADIUS


@wp.kernel
def recompute_sky_top_dirty_worlds_kernel(
    work: SelectedCellWork,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    sky_top_z: wp.array3d(dtype=wp.int32),
) -> None:
    window = window_voxel_view(storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        recompute_sky_top_column(window, materials.collision_solid, shape, cell[0], cell[1], cell[2], sky_top_z)
        index += wp.int64(work.stride)


@wp.kernel
def recompute_sky_top_for_refill_kernel(
    work: SelectedCellWork,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    sky_top_z: wp.array3d(dtype=wp.int32),
) -> None:
    window = window_voxel_view(storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world, local_u, local_v = cell[0], cell[1], cell[2]
        local_x = local_u
        local_y = local_v
        active = True
        if axis == 0:
            dx_page = sliding.pending_shift_dx_page[world]
            if dx_page == 0:
                active = False
            elif dx_page > 0:
                local_x = geometry.window_x - WINDOW_PAGE_SIZE_XY + local_u
        else:
            dy_page = sliding.pending_shift_dy_page[world]
            if dy_page == 0:
                active = False
            elif dy_page > 0:
                local_y = geometry.window_y - WINDOW_PAGE_SIZE_XY + local_v
        if active:
            recompute_sky_top_column(window, materials.collision_solid, shape, world, local_x, local_y, sky_top_z)
        index += wp.int64(work.stride)


@wp.kernel
def bump_refill_halo_epoch_kernel(
    world_indices: wp.array(dtype=wp.int32),
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    radius: int,
    column_epoch: wp.array3d(dtype=wp.int32),
) -> None:
    world_slot, local_u, local_v = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    local_x = local_u
    local_y = local_v
    if axis == 0:
        dx_page = sliding.pending_shift_dx_page[world]
        if dx_page == 0:
            return
        if dx_page > 0:
            local_x = wp.max(0, geometry.window_x - WINDOW_PAGE_SIZE_XY - radius) + local_u
        else:
            local_x = local_u
        local_y = local_v
    else:
        dy_page = sliding.pending_shift_dy_page[world]
        if dy_page == 0:
            return
        local_x = local_u
        if dy_page > 0:
            local_y = wp.max(0, geometry.window_y - WINDOW_PAGE_SIZE_XY - radius) + local_v
        else:
            local_y = local_v
    bump_column_epoch(sliding, geometry, world, local_x, local_y, column_epoch)


@wp.func
def _seed_sky_voxel(
    window: WindowVoxelView,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
    world: int,
    x: int,
    y: int,
    z: int,
) -> None:
    if window.sliding_enabled[world] != 0:
        physical_xy = page_ring_local_xy_to_physical_xy_wp(
            x, y,
            window.ring_base_px[world], window.ring_base_py[world],
            window.voxels.shape[1], window.voxels.shape[2],
            WINDOW_PAGE_SIZE_XY,
        )
        block = int(window.voxels[world, physical_xy[0], physical_xy[1], z])
        top = int(sky_top_z[world, physical_xy[0], physical_xy[1]])
        if int(collision_solid[block]) == 0 and z > top:
            sky_light_level[world, physical_xy[0], physical_xy[1], z] = wp.uint8(MAX_SKY_LIGHT)
        else:
            sky_light_level[world, physical_xy[0], physical_xy[1], z] = wp.uint8(0)
    else:
        block = int(window.voxels[world, x, y, z])
        top = int(sky_top_z[world, x, y])
        if int(collision_solid[block]) == 0 and z > top:
            sky_light_level[world, x, y, z] = wp.uint8(MAX_SKY_LIGHT)
        else:
            sky_light_level[world, x, y, z] = wp.uint8(0)


@wp.func
def _seed_sky_light_dirty_worlds_at_cell(
    world: int,
    x: int,
    y: int,
    z: int,
    window: WindowVoxelView,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    _seed_sky_voxel(window, shape, sky_top_z, collision_solid, sky_light_level, world, x, y, z)


@wp.kernel
def seed_sky_light_dirty_worlds_kernel(
    work: SelectedCellWork,
    window: WindowVoxelView,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        _seed_sky_light_dirty_worlds_at_cell(cell[0], cell[1], cell[2], cell[3], window, shape, sky_top_z, collision_solid, sky_light_level)
        index += wp.int64(work.stride)


@wp.func
def _local_voxel(
    edit_xyz: wp.array2d(dtype=wp.int32),
    radius: int,
    shape: GridShape,
    world: int,
    dx: int,
    dy: int,
    dz: int,
) -> wp.vec4i:
    ex = int(edit_xyz[world, 0])
    ey = int(edit_xyz[world, 1])
    ez = int(edit_xyz[world, 2])
    x = ex + dx - radius
    y = ey + dy - radius
    z = ez + dz - radius
    if x < 0 or x >= shape.x or y < 0 or y >= shape.y or z < 0 or z >= shape.z:
        return wp.vec4i(-1, 0, 0, 0)
    return wp.vec4i(world, x, y, z)


# The surface fill for one cell of a sweep box: a solid cell without light
# takes its brightest air neighbour's. It addresses neighbours as the sweep
# does, mapping the cell through the page ring once and stepping to its
# neighbours inside the page; mapping every neighbour read separately made
# this pass cost as much as the rest of a slide's light update.
@wp.func
def _fill_solid_surface_in_sweep(
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    world: int,
    x: int,
    y: int,
    z: int,
) -> None:
    se = int(window.sliding_enabled[world])
    rbx = int(window.ring_base_px[world])
    rby = int(window.ring_base_py[world])
    cpx = x
    cpy = y
    if se != 0:
        cp = page_ring_local_xy_to_physical_xy_wp(
            x, y, rbx, rby, window.voxels.shape[1], window.voxels.shape[2], WINDOW_PAGE_SIZE_XY,
        )
        cpx = cp[0]
        cpy = cp[1]
    if int(collision_solid[int(window.voxels[world, cpx, cpy, z])]) == 0:
        return
    if int(light_level[world, cpx, cpy, z]) > 0:
        return
    ox = x % WINDOW_PAGE_SIZE_XY
    oy = y % WINDOW_PAGE_SIZE_XY
    best = int(0)
    if x - 1 >= 0:
        npx = cpx - 1
        if se != 0 and ox == 0:
            npx = page_ring_local_axis_to_physical_axis_wp(x - 1, rbx, window.voxels.shape[1], WINDOW_PAGE_SIZE_XY)
        if int(collision_solid[int(window.voxels[world, npx, cpy, z])]) == 0:
            best = wp.max(best, int(light_level[world, npx, cpy, z]))
    if x + 1 < shape.x:
        npx = cpx + 1
        if se != 0 and ox == WINDOW_PAGE_SIZE_XY - 1:
            npx = page_ring_local_axis_to_physical_axis_wp(x + 1, rbx, window.voxels.shape[1], WINDOW_PAGE_SIZE_XY)
        if int(collision_solid[int(window.voxels[world, npx, cpy, z])]) == 0:
            best = wp.max(best, int(light_level[world, npx, cpy, z]))
    if y - 1 >= 0:
        npy = cpy - 1
        if se != 0 and oy == 0:
            npy = page_ring_local_axis_to_physical_axis_wp(y - 1, rby, window.voxels.shape[2], WINDOW_PAGE_SIZE_XY)
        if int(collision_solid[int(window.voxels[world, cpx, npy, z])]) == 0:
            best = wp.max(best, int(light_level[world, cpx, npy, z]))
    if y + 1 < shape.y:
        npy = cpy + 1
        if se != 0 and oy == WINDOW_PAGE_SIZE_XY - 1:
            npy = page_ring_local_axis_to_physical_axis_wp(y + 1, rby, window.voxels.shape[2], WINDOW_PAGE_SIZE_XY)
        if int(collision_solid[int(window.voxels[world, cpx, npy, z])]) == 0:
            best = wp.max(best, int(light_level[world, cpx, npy, z]))
    if z - 1 >= 0:
        if int(collision_solid[int(window.voxels[world, cpx, cpy, z - 1])]) == 0:
            best = wp.max(best, int(light_level[world, cpx, cpy, z - 1]))
    if z + 1 < shape.z:
        if int(collision_solid[int(window.voxels[world, cpx, cpy, z + 1])]) == 0:
            best = wp.max(best, int(light_level[world, cpx, cpy, z + 1]))
    light_level[world, cpx, cpy, z] = wp.uint8(best)


# An incremental sweep (an edit's box, or a slide's) recomputes light from
# the cells it can see, so it must see them as a full recompute does:
#
#   1. before the sweep, solid cells in the box and its one-cell border hold
#      no light. The surface fill gives solid cells the light of their
#      brightest air neighbour after a recompute; left in place, that light
#      flowed back out through the solid block, so sky light leaked through
#      one-block roofs and walls;
#   2. the sweep ping-pongs two buffers and reads each cell's neighbours from
#      the one it is not writing, so both start equal over the box and border;
#   3. after the sweep, the surface fill runs again over the box and border.
@wp.func
def _prepare_sweep_cell(
    front: wp.array4d(dtype=wp.uint8),
    back: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    world: int,
    x: int,
    y: int,
    z: int,
) -> None:
    physical = _window_physical_xy(window, shape, world, x, y)
    if int(collision_solid[int(window.voxels[world, physical[0], physical[1], z])]) != 0:
        front[world, physical[0], physical[1], z] = wp.uint8(0)
        back[world, physical[0], physical[1], z] = wp.uint8(0)
    else:
        back[world, physical[0], physical[1], z] = front[world, physical[0], physical[1], z]


@wp.kernel
def prepare_light_local_box_kernel(
    work: SelectedCellWork,
    edit_xyz: wp.array2d(dtype=wp.int32),
    radius: int,
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    front: wp.array4d(dtype=wp.uint8),
    back: wp.array4d(dtype=wp.uint8),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        pos = _local_voxel(edit_xyz, radius, shape, cell[0], cell[1], cell[2], cell[3])
        if pos[0] >= 0:
            _prepare_sweep_cell(front, back, collision_solid, window, shape, pos[0], pos[1], pos[2], pos[3])
        index += wp.int64(work.stride)


@wp.kernel
def fill_light_local_box_surface_kernel(
    work: SelectedCellWork,
    edit_xyz: wp.array2d(dtype=wp.int32),
    radius: int,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        pos = _local_voxel(edit_xyz, radius, shape, cell[0], cell[1], cell[2], cell[3])
        if pos[0] >= 0:
            _fill_solid_surface_in_sweep(light_level, collision_solid, window, shape, pos[0], pos[1], pos[2], pos[3])
        index += wp.int64(work.stride)


# Place each pending edit's world cell in its world's current window.
@wp.kernel
def sky_edit_world_to_window_kernel(
    world_indices: wp.array(dtype=wp.int32),
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    edit_world_xyz: wp.array2d(dtype=wp.int32),
    edit_local_xyz: wp.array2d(dtype=wp.int32),
) -> None:
    world = world_indices[wp.tid()]
    if world < 0:
        return
    edit_local_xyz[world, 0] = edit_world_xyz[world, 0] - sliding.window_origin_x[world]
    edit_local_xyz[world, 1] = edit_world_xyz[world, 1] - sliding.window_origin_y[world]
    edit_local_xyz[world, 2] = edit_world_xyz[world, 2] - geometry.window_origin_z


@wp.kernel
def seed_sky_light_local_kernel(
    work: SelectedCellWork,
    edit_xyz: wp.array2d(dtype=wp.int32),
    radius: int,
    window: WindowVoxelView,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work,index)
        pos = _local_voxel(edit_xyz,radius,shape,cell[0],cell[1],cell[2],cell[3])
        if pos[0] >= 0:
            _seed_sky_voxel(window,shape,sky_top_z,collision_solid,sky_light_level,
                            pos[0],pos[1],pos[2],pos[3])
        index += wp.int64(work.stride)


@wp.func
def _propagate_pixel_inplace(
    light_level: wp.array4d(dtype=wp.uint8),
    light_level_out: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    world: int,
    x: int,
    y: int,
    z: int,
) -> None:
    se = int(window.sliding_enabled[world])
    rbx = int(window.ring_base_px[world])
    rby = int(window.ring_base_py[world])
    if se != 0:
        cp = page_ring_local_xy_to_physical_xy_wp(
            x, y, rbx, rby, window.voxels.shape[1], window.voxels.shape[2], WINDOW_PAGE_SIZE_XY,
        )
        cpx = cp[0]
        cpy = cp[1]
    else:
        cpx = x
        cpy = y

    current = int(light_level[world, cpx, cpy, z])
    block = int(window.voxels[world, cpx, cpy, z])
    if int(collision_solid[block]) != 0 and current == 0:
        light_level_out[world, cpx, cpy, z] = wp.uint8(0)
        return

    ox = x % WINDOW_PAGE_SIZE_XY
    oy = y % WINDOW_PAGE_SIZE_XY

    best = current
    if x - 1 >= 0:
        if se != 0 and ox == 0:
            npx = page_ring_local_axis_to_physical_axis_wp(x - 1, rbx, window.voxels.shape[1], WINDOW_PAGE_SIZE_XY)
        else:
            npx = cpx - 1
        n = int(light_level[world, npx, cpy, z]) - 1
        if n > best:
            best = n
    if x + 1 < shape.x:
        if se != 0 and ox == WINDOW_PAGE_SIZE_XY - 1:
            npx = page_ring_local_axis_to_physical_axis_wp(x + 1, rbx, window.voxels.shape[1], WINDOW_PAGE_SIZE_XY)
        else:
            npx = cpx + 1
        n = int(light_level[world, npx, cpy, z]) - 1
        if n > best:
            best = n
    if y - 1 >= 0:
        if se != 0 and oy == 0:
            npy = page_ring_local_axis_to_physical_axis_wp(y - 1, rby, window.voxels.shape[2], WINDOW_PAGE_SIZE_XY)
        else:
            npy = cpy - 1
        n = int(light_level[world, cpx, npy, z]) - 1
        if n > best:
            best = n
    if y + 1 < shape.y:
        if se != 0 and oy == WINDOW_PAGE_SIZE_XY - 1:
            npy = page_ring_local_axis_to_physical_axis_wp(y + 1, rby, window.voxels.shape[2], WINDOW_PAGE_SIZE_XY)
        else:
            npy = cpy + 1
        n = int(light_level[world, cpx, npy, z]) - 1
        if n > best:
            best = n
    if z - 1 >= 0:
        n = int(light_level[world, cpx, cpy, z - 1]) - 1
        if n > best:
            best = n
    if z + 1 < shape.z:
        n = int(light_level[world, cpx, cpy, z + 1]) - 1
        if n > best:
            best = n
    light_level_out[world, cpx, cpy, z] = wp.uint8(best)


@wp.kernel
def propagate_sky_light_local_kernel(
    work: SelectedCellWork,
    edit_xyz: wp.array2d(dtype=wp.int32),
    radius: int,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    light_level_out: wp.array4d(dtype=wp.uint8),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work,index)
        pos = _local_voxel(edit_xyz,radius,shape,cell[0],cell[1],cell[2],cell[3])
        if pos[0] >= 0:
            _propagate_pixel_inplace(light_level,light_level_out,collision_solid,window,shape,
                                     pos[0],pos[1],pos[2],pos[3])
        index += wp.int64(work.stride)


@wp.func
def _slab_logical_xy(
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    slab_w: int,
    halo: int,
    world: int,
    local_u: int,
    local_v: int,
) -> wp.vec2i:
    # The box is the new page plus `halo` interior cells beside it. After a
    # positive slide the page is at the far edge, so the box ends there; after
    # a negative slide the page is at the near edge and the interior cells
    # follow it. Offsetting the negative box by -halo, as this did, dropped
    # those interior cells and left their sky light stale. A window narrower
    # than the box is covered whole, from its near edge.
    dx_page = sliding.pending_shift_dx_page[world]
    dy_page = sliding.pending_shift_dy_page[world]
    if axis == 0:
        if dx_page == 0:
            return wp.vec2i(-1, 0)
        if dx_page > 0:
            local_x = wp.max(0, geometry.window_x - slab_w - halo) + local_u
        else:
            local_x = local_u
        local_y = local_v
    else:
        if dy_page == 0:
            return wp.vec2i(-1, 0)
        local_x = local_u
        if dy_page > 0:
            local_y = wp.max(0, geometry.window_y - slab_w - halo) + local_v
        else:
            local_y = local_v
    if local_x < 0 or local_x >= geometry.window_x:
        return wp.vec2i(-1, 0)
    if local_y < 0 or local_y >= geometry.window_y:
        return wp.vec2i(-1, 0)
    return wp.vec2i(local_x, local_y)


@wp.func
def _seed_sky_light_slab_dirty_worlds_at_cell(
    world: int,
    local_u: int,
    local_v: int,
    local_z: int,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    slab_w: int,
    window: WindowVoxelView,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    pos = _slab_logical_xy(sliding, geometry, axis, slab_w, 0, world, local_u, local_v)
    if pos[0] < 0:
        return
    _seed_sky_voxel(window, shape, sky_top_z, collision_solid, sky_light_level,
                    world, pos[0], pos[1], local_z)


@wp.kernel
def seed_sky_light_slab_dirty_worlds_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    slab_w: int,
    window: WindowVoxelView,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    # Column-tiled page seed: resolve physical XY and column top once per tile
    # instead of once per voxel height.
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world = cell[0]
        pos = _slab_logical_xy(sliding, geometry, axis, slab_w, 0, world, cell[1], cell[2])
        if pos[0] >= 0:
            physical = _window_physical_xy(window, shape, world, pos[0], pos[1])
            px = physical[0]
            py = physical[1]
            top = int(sky_top_z[world, px, py])
            z = cell[3]
            while z < shape.z:
                if z > top:
                    block = int(window.voxels[world, px, py, z])
                    val = wp.uint8(MAX_SKY_LIGHT) if int(collision_solid[block]) == 0 else wp.uint8(0)
                else:
                    val = wp.uint8(0)
                sky_light_level[world, px, py, z] = val
                z += work.shape[2]
        index += wp.int64(work.stride)


# Which sliding worlds light one axis's slide box now.
#
# Slides are refilled one axis at a time, x before y, and the x box spans
# every row of the window, the new y page included. A world sliding on both
# axes would sweep its x box while that y page still held the rows that just
# left, and their light leaked into the box for good: a sweep only raises
# light. Such worlds sweep their x box in the y pass instead, once both pages
# are refilled. The kernel keeps the worlds whose slide along the other axis
# is (or is not) pending and marks the rest -1.
@wp.kernel
def select_worlds_by_cross_slide_kernel(
    indices: wp.array(dtype=wp.int32),
    sliding: SlidingWindowState,
    axis: int,
    cross_sliding: int,
    selected: wp.array(dtype=wp.int32),
) -> None:
    slot = wp.tid()
    world = indices[slot]
    selected[slot] = -1
    if world < 0:
        return
    cross = sliding.pending_shift_dy_page[world]
    if axis != 0:
        cross = sliding.pending_shift_dx_page[world]
    if (cross != 0) == (cross_sliding != 0):
        selected[slot] = world


# Which levels a slide's sky-light sweep has to visit.
#
# The sweep box is the new page plus MAX_SKY_LIGHT interior cells, and in a
# 256-level window most of its height is open sky or solid rock where nothing
# can change. Light in the box changes only by reaching it from the new page:
#
#   - from the page's own sky: a new column's sky cells start one above its
#     top solid cell and spread MAX_SKY_LIGHT - 1 steps, so no lower than
#     top + 2 - MAX_SKY_LIGHT;
#   - from the old window through the page: every such path crosses the
#     border column beside the page, so a border cell at level L reaches no
#     lower than z + 1 - L. Level 1 counts too: it lights nothing further,
#     but the surface fill copies it onto the solid page cell beside it;
#   - and never above the highest top solid cell in the box: above its top a
#     column is open sky, already at MAX_SKY_LIGHT.
#
# Each world's sweep visits only [z_low, z_high]. The bounds are a min and a
# max, so the atomic updates give the same range in any thread order.
@wp.struct
class SkySlideSweepRange:
    z_low: wp.array(dtype=wp.int32)
    z_high: wp.array(dtype=wp.int32)


@wp.kernel
def reset_sky_slide_sweep_range_kernel(
    work: SelectedCellWork,
    shape: GridShape,
    sweep: SkySlideSweepRange,
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        world = selected_cell(work, index)[0]
        sweep.z_low[world] = shape.z
        sweep.z_high[world] = -1
        index += wp.int64(work.stride)


@wp.func
def _widen_sky_slide_sweep_range_at_column(
    world: int,
    local_u: int,
    local_v: int,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    slab_w: int,
    halo: int,
    window: WindowVoxelView,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    sky_light_level: wp.array4d(dtype=wp.uint8),
    sweep: SkySlideSweepRange,
    sky_lit_min_z: wp.array3d(dtype=wp.int32),
) -> None:
    pos = _slab_logical_xy(sliding, geometry, axis, slab_w, halo, world, local_u, local_v)
    if pos[0] < 0:
        return
    physical = _window_physical_xy(window, shape, world, pos[0], pos[1])
    top = sky_top_z[world, physical[0], physical[1]]
    sky_lit_min_z[world, physical[0], physical[1]] = top + 1
    if top > sweep.z_high[world]:
        wp.atomic_max(sweep.z_high, world, top)
    along = pos[0]
    extent = geometry.window_x
    shift = sliding.pending_shift_dx_page[world]
    if axis != 0:
        along = pos[1]
        extent = geometry.window_y
        shift = sliding.pending_shift_dy_page[world]
    page_start = 0
    border = slab_w
    if shift > 0:
        page_start = extent - slab_w
        border = page_start - 1
    if along >= page_start and along < page_start + slab_w:
        cand = top + 2 - MAX_SKY_LIGHT
        if cand < sweep.z_low[world]:
            wp.atomic_min(sweep.z_low, world, cand)
    elif along == border:
        low = shape.z
        # Above `top + 1`, open sky has level MAX_SKY_LIGHT and `z + 1 - L`
        # grows with `z`, so scanning past `top + 1` cannot lower the bound.
        z_limit = wp.min(top + 2, shape.z)
        for z in range(z_limit):
            level = int(sky_light_level[world, physical[0], physical[1], z])
            if level >= 1:
                low = wp.min(low, z + 1 - level)
        if low < sweep.z_low[world]:
            wp.atomic_min(sweep.z_low, world, low)


@wp.kernel
def widen_sky_slide_sweep_range_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    slab_w: int,
    halo: int,
    window: WindowVoxelView,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    sky_light_level: wp.array4d(dtype=wp.uint8),
    sweep: SkySlideSweepRange,
    sky_lit_min_z: wp.array3d(dtype=wp.int32),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        _widen_sky_slide_sweep_range_at_column(cell[0], cell[1], cell[2], sliding, geometry, axis, slab_w, halo,
                                               window, shape, sky_top_z, sky_light_level, sweep, sky_lit_min_z)
        index += wp.int64(work.stride)


# A slide's sweep reads the box's levels plus one border cell on every side;
# the box and that border are prepared and filled as an edit's are (see
# _prepare_sweep_cell). Touching just them replaces a copy of the whole
# window per sliding world.
@wp.func
def _sky_slide_border_cell(
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    slab_w: int,
    halo: int,
    sweep: SkySlideSweepRange,
    cell: wp.vec4i,
) -> wp.vec2i:
    world = cell[0]
    z = cell[3]
    if z < sweep.z_low[world] - 1 or z > sweep.z_high[world] + 1:
        return wp.vec2i(-1, 0)
    return _slab_logical_xy(sliding, geometry, axis, slab_w, halo + 1, world, cell[1], cell[2])


@wp.kernel
def prepare_sky_slide_sweep_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    slab_w: int,
    halo: int,
    sweep: SkySlideSweepRange,
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    front: wp.array4d(dtype=wp.uint8),
    back: wp.array4d(dtype=wp.uint8),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        pos = _sky_slide_border_cell(sliding, geometry, axis, slab_w, halo, sweep, cell)
        if pos[0] >= 0:
            _prepare_sweep_cell(front, back, collision_solid, window, shape, cell[0], pos[0], pos[1], cell[3])
        index += wp.int64(work.stride)


@wp.kernel
def fill_sky_slide_surface_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    slab_w: int,
    halo: int,
    sweep: SkySlideSweepRange,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        pos = _sky_slide_border_cell(sliding, geometry, axis, slab_w, halo, sweep, cell)
        if pos[0] >= 0:
            _fill_solid_surface_in_sweep(light_level, collision_solid, window, shape, cell[0], pos[0], pos[1], cell[3])
        index += wp.int64(work.stride)


@wp.func
def _propagate_sky_light_slab_dirty_worlds_at_cell(
    world: int,
    local_u: int,
    local_v: int,
    local_z: int,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    slab_w: int,
    halo: int,
    z_base: int,
    sweep: SkySlideSweepRange,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    light_level_out: wp.array4d(dtype=wp.uint8),
) -> None:
    z = z_base + local_z
    if z < sweep.z_low[world] or z > sweep.z_high[world]:
        return
    pos = _slab_logical_xy(sliding, geometry, axis, slab_w, halo, world, local_u, local_v)
    if pos[0] < 0:
        return
    _propagate_pixel_inplace(light_level, light_level_out, collision_solid, window, shape,
                             world, pos[0], pos[1], z)


@wp.kernel
def propagate_sky_light_slab_dirty_worlds_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    slab_w: int,
    halo: int,
    z_base: int,
    sweep: SkySlideSweepRange,
    light_level: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    light_level_out: wp.array4d(dtype=wp.uint8),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        _propagate_sky_light_slab_dirty_worlds_at_cell(cell[0], cell[1], cell[2], cell[3], sliding, geometry, axis, slab_w, halo, z_base, sweep, light_level, collision_solid, window, shape, light_level_out)
        index += wp.int64(work.stride)


# In-place column-tiled wavefront stages for sky light (full recompute, slide
# sweep and local edit box). Each stage visits only `[z_low, z_high]` in steps
# of `LIGHT_UPDATE_HEIGHT_TILE`, resolves page-ring columns once per tile, and
# avoids any ping-pong back buffer.
SKY_UPDATE_SEED = 0
SKY_UPDATE_FLOOD = 1
SKY_UPDATE_SHADE = 2
SKY_UPDATE_SLIDE_PREP = 3


@wp.func
def _fixed_sky_neighbor_light(
    window: WindowVoxelView,
    world: int,
    neighbor_column: wp.vec2i,
    z: int,
    fixed: bool,
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
) -> int:
    if not fixed or neighbor_column[0] < 0:
        return 0
    if int(collision_solid[int(window.voxels[world, neighbor_column[0], neighbor_column[1], z])]) != 0:
        return 0
    return int(sky_light_level[world, neighbor_column[0], neighbor_column[1], z]) - 1


@wp.func
def _pass_sky_light_to(
    window: WindowVoxelView,
    world: int,
    neighbor_column: wp.vec2i,
    z: int,
    value: int,
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    if neighbor_column[0] < 0:
        return
    if int(sky_light_level[world, neighbor_column[0], neighbor_column[1], z]) >= value:
        return
    if int(collision_solid[int(window.voxels[world, neighbor_column[0], neighbor_column[1], z])]) != 0:
        return
    sky_light_level[world, neighbor_column[0], neighbor_column[1], z] = wp.uint8(value)


@wp.func
def _update_sky_light_column(
    stage: int,
    level: int,
    window: WindowVoxelView,
    world: int,
    x: int,
    y: int,
    z_start: int,
    z_step: int,
    z_low: int,
    z_high: int,
    west_fixed: bool,
    east_fixed: bool,
    south_fixed: bool,
    north_fixed: bool,
    clamp_flood_to_top: bool,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    z = z_start
    if stage == SKY_UPDATE_FLOOD:
        center = _window_column(window, world, x, y, shape)
        z_end = z_high
        has_column = wp.int32(0)
        column = LightUpdateColumn()
        if clamp_flood_to_top:
            top = int(sky_top_z[world, center[0], center[1]])
            if level < MAX_SKY_LIGHT:
                if top < z_end:
                    z_end = top
            else:
                column = _light_update_column(window, world, x, y, shape)
                has_column = wp.int32(1)
                max_top = top + 1
                if column.west[0] >= 0:
                    max_top = wp.max(max_top, int(sky_top_z[world, column.west[0], column.west[1]]))
                if column.east[0] >= 0:
                    max_top = wp.max(max_top, int(sky_top_z[world, column.east[0], column.east[1]]))
                if column.south[0] >= 0:
                    max_top = wp.max(max_top, int(sky_top_z[world, column.south[0], column.south[1]]))
                if column.north[0] >= 0:
                    max_top = wp.max(max_top, int(sky_top_z[world, column.north[0], column.north[1]]))
                if max_top < z_end:
                    z_end = max_top
        while z <= z_end:
            if int(sky_light_level[world, center[0], center[1], z]) == level:
                if has_column == 0:
                    column = _light_update_column(window, world, x, y, shape)
                    has_column = wp.int32(1)
                value = level - 1
                if not west_fixed:
                    _pass_sky_light_to(window, world, column.west, z, value, collision_solid, sky_light_level)
                if not east_fixed:
                    _pass_sky_light_to(window, world, column.east, z, value, collision_solid, sky_light_level)
                if not south_fixed:
                    _pass_sky_light_to(window, world, column.south, z, value, collision_solid, sky_light_level)
                if not north_fixed:
                    _pass_sky_light_to(window, world, column.north, z, value, collision_solid, sky_light_level)
                if z > z_low:
                    _pass_sky_light_to(window, world, center, z - 1, value, collision_solid, sky_light_level)
                if z < z_high:
                    _pass_sky_light_to(window, world, center, z + 1, value, collision_solid, sky_light_level)
            z += z_step
    elif stage == SKY_UPDATE_SEED:
        if not west_fixed and not east_fixed and not south_fixed and not north_fixed and z_low == 0 and z_high == shape.z - 1:
            center = _window_column(window, world, x, y, shape)
            cx = center[0]
            cy = center[1]
            top = int(sky_top_z[world, cx, cy])
            while z <= z_high:
                sky_light_level[world, cx, cy, z] = wp.uint8(MAX_SKY_LIGHT if z > top else 0)
                z += z_step
        else:
            column = _light_update_column(window, world, x, y, shape)
            cx = column.center[0]
            cy = column.center[1]
            top = int(sky_top_z[world, cx, cy])
            while z <= z_high:
                value = 0
                if int(collision_solid[int(window.voxels[world, cx, cy, z])]) == 0:
                    if z > top:
                        value = MAX_SKY_LIGHT
                    else:
                        value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.west, z, west_fixed, collision_solid, sky_light_level))
                        value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.east, z, east_fixed, collision_solid, sky_light_level))
                        value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.south, z, south_fixed, collision_solid, sky_light_level))
                        value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.north, z, north_fixed, collision_solid, sky_light_level))
                        if z > 0:
                            value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.center, z - 1, z - 1 < z_low, collision_solid, sky_light_level))
                        if z < shape.z - 1:
                            value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.center, z + 1, z + 1 > z_high, collision_solid, sky_light_level))
                sky_light_level[world, cx, cy, z] = wp.uint8(value)
                z += z_step
    elif stage == SKY_UPDATE_SLIDE_PREP:
        column = _light_update_column(window, world, x, y, shape)
        cx = column.center[0]
        cy = column.center[1]
        while z <= z_high:
            if int(collision_solid[int(window.voxels[world, cx, cy, z])]) != 0:
                sky_light_level[world, cx, cy, z] = wp.uint8(0)
            else:
                cur = int(sky_light_level[world, cx, cy, z])
                value = cur
                if west_fixed:
                    value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.west, z, True, collision_solid, sky_light_level))
                if east_fixed:
                    value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.east, z, True, collision_solid, sky_light_level))
                if south_fixed:
                    value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.south, z, True, collision_solid, sky_light_level))
                if north_fixed:
                    value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.north, z, True, collision_solid, sky_light_level))
                if z == z_low and z > 0:
                    value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.center, z - 1, True, collision_solid, sky_light_level))
                if z == z_high and z < shape.z - 1:
                    value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.center, z + 1, True, collision_solid, sky_light_level))
                if value != cur:
                    sky_light_level[world, cx, cy, z] = wp.uint8(value)
            z += z_step
    else:
        column = _light_update_column(window, world, x, y, shape)
        cx = column.center[0]
        cy = column.center[1]
        z_end = z_high
        if clamp_flood_to_top:
            top = int(sky_top_z[world, cx, cy])
            if top < z_end:
                z_end = top
        while z <= z_end:
            if int(collision_solid[int(window.voxels[world, cx, cy, z])]) != 0:
                best = 0
                best = _open_neighbor_light(window, world, column.west, z, best, collision_solid, sky_light_level)
                best = _open_neighbor_light(window, world, column.east, z, best, collision_solid, sky_light_level)
                best = _open_neighbor_light(window, world, column.south, z, best, collision_solid, sky_light_level)
                best = _open_neighbor_light(window, world, column.north, z, best, collision_solid, sky_light_level)
                if z > 0:
                    best = _open_neighbor_light(window, world, column.center, z - 1, best, collision_solid, sky_light_level)
                if z < shape.z - 1:
                    best = _open_neighbor_light(window, world, column.center, z + 1, best, collision_solid, sky_light_level)
                sky_light_level[world, cx, cy, z] = wp.uint8(best)
            z += z_step


# Sky-light propagation with per-column lowest-lit-cell tracking (`sky_lit_min_z`).
# Above `sky_top_z`, every cell starts at MAX_SKY_LIGHT; below `sky_top_z`, only
# open cells under overhangs or inside cave mouths ever receive levels 9..1.
# Tracking the lowest lit open cell per column lets FLOOD(10) start at `top + 1`,
# lets FLOOD(9..2) skip buried stone below `sky_lit_min_z`, and lets full-window
# SHADE skip solid rock whose 6 neighbors are guaranteed dark.
@wp.func
def _pass_sky_light_to_tracked(
    window: WindowVoxelView,
    world: int,
    neighbor_column: wp.vec2i,
    z: int,
    value: int,
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
    sky_lit_min_z: wp.array3d(dtype=wp.int32),
) -> None:
    if neighbor_column[0] < 0:
        return
    nx = neighbor_column[0]
    ny = neighbor_column[1]
    if int(sky_light_level[world, nx, ny, z]) >= value:
        return
    if int(collision_solid[int(window.voxels[world, nx, ny, z])]) != 0:
        return
    sky_light_level[world, nx, ny, z] = wp.uint8(value)
    if z < sky_lit_min_z[world, nx, ny]:
        wp.atomic_min(sky_lit_min_z, world, nx, ny, z)


@wp.func
def _update_sky_light_column_tracked(
    stage: int,
    level: int,
    window: WindowVoxelView,
    world: int,
    x: int,
    y: int,
    z_start: int,
    z_step: int,
    z_low: int,
    z_high: int,
    west_fixed: bool,
    east_fixed: bool,
    south_fixed: bool,
    north_fixed: bool,
    full_shade_skip: bool,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
    sky_lit_min_z: wp.array3d(dtype=wp.int32),
) -> None:
    z = z_start
    if stage == SKY_UPDATE_FLOOD:
        center = _window_column(window, world, x, y, shape)
        cx = center[0]
        cy = center[1]
        top = int(sky_top_z[world, cx, cy])
        z_end = z_high
        has_column = wp.int32(0)
        column = LightUpdateColumn()
        z_lo_col = wp.int32(0)
        if level < MAX_SKY_LIGHT:
            if top < z_end:
                z_end = top
            z_lo_col = int(sky_lit_min_z[world, cx, cy])
        else:
            column = _light_update_column(window, world, x, y, shape)
            has_column = wp.int32(1)
            max_top = top + 1
            if column.west[0] >= 0:
                max_top = wp.max(max_top, int(sky_top_z[world, column.west[0], column.west[1]]))
            if column.east[0] >= 0:
                max_top = wp.max(max_top, int(sky_top_z[world, column.east[0], column.east[1]]))
            if column.south[0] >= 0:
                max_top = wp.max(max_top, int(sky_top_z[world, column.south[0], column.south[1]]))
            if column.north[0] >= 0:
                max_top = wp.max(max_top, int(sky_top_z[world, column.north[0], column.north[1]]))
            if max_top < z_end:
                z_end = max_top
            z_lo_col = top + 1
        if z_lo_col > z_end:
            return
        if z < z_lo_col:
            z = z + ((z_lo_col - z + z_step - 1) // z_step) * z_step
        while z <= z_end:
            if int(sky_light_level[world, cx, cy, z]) == level:
                if has_column == 0:
                    column = _light_update_column(window, world, x, y, shape)
                    has_column = wp.int32(1)
                value = level - 1
                if not west_fixed:
                    _pass_sky_light_to_tracked(window, world, column.west, z, value, collision_solid, sky_light_level, sky_lit_min_z)
                if not east_fixed:
                    _pass_sky_light_to_tracked(window, world, column.east, z, value, collision_solid, sky_light_level, sky_lit_min_z)
                if not south_fixed:
                    _pass_sky_light_to_tracked(window, world, column.south, z, value, collision_solid, sky_light_level, sky_lit_min_z)
                if not north_fixed:
                    _pass_sky_light_to_tracked(window, world, column.north, z, value, collision_solid, sky_light_level, sky_lit_min_z)
                if z > z_low:
                    _pass_sky_light_to_tracked(window, world, center, z - 1, value, collision_solid, sky_light_level, sky_lit_min_z)
                if z < z_high:
                    _pass_sky_light_to_tracked(window, world, center, z + 1, value, collision_solid, sky_light_level, sky_lit_min_z)
            z += z_step
    elif stage == SKY_UPDATE_SEED:
        center = _window_column(window, world, x, y, shape)
        cx = center[0]
        cy = center[1]
        top = int(sky_top_z[world, cx, cy])
        if z_start == 0:
            sky_lit_min_z[world, cx, cy] = top + 1
        while z <= z_high:
            sky_light_level[world, cx, cy, z] = wp.uint8(MAX_SKY_LIGHT if z > top else 0)
            z += z_step
    elif stage == SKY_UPDATE_SLIDE_PREP:
        column = _light_update_column(window, world, x, y, shape)
        cx = column.center[0]
        cy = column.center[1]
        top = int(sky_top_z[world, cx, cy])
        z_end = wp.min(z_high, top)
        local_min_z = top + 1
        while z <= z_end:
            if int(collision_solid[int(window.voxels[world, cx, cy, z])]) != 0:
                sky_light_level[world, cx, cy, z] = wp.uint8(0)
            else:
                cur = int(sky_light_level[world, cx, cy, z])
                value = cur
                if west_fixed:
                    value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.west, z, True, collision_solid, sky_light_level))
                if east_fixed:
                    value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.east, z, True, collision_solid, sky_light_level))
                if south_fixed:
                    value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.south, z, True, collision_solid, sky_light_level))
                if north_fixed:
                    value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.north, z, True, collision_solid, sky_light_level))
                if z == z_low and z > 0:
                    value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.center, z - 1, True, collision_solid, sky_light_level))
                if z == z_high and z < shape.z - 1:
                    value = wp.max(value, _fixed_sky_neighbor_light(window, world, column.center, z + 1, True, collision_solid, sky_light_level))
                if value != cur:
                    sky_light_level[world, cx, cy, z] = wp.uint8(value)
                if value >= 2 and z < local_min_z:
                    local_min_z = z
            z += z_step
        if local_min_z < sky_lit_min_z[world, cx, cy]:
            wp.atomic_min(sky_lit_min_z, world, cx, cy, local_min_z)
    else:
        column = _light_update_column(window, world, x, y, shape)
        cx = column.center[0]
        cy = column.center[1]
        top = int(sky_top_z[world, cx, cy])
        z_end = z_high
        if top < z_end:
            z_end = top
        if full_shade_skip:
            z_lo_col = int(sky_lit_min_z[world, cx, cy]) - 1
            if column.west[0] >= 0:
                z_lo_col = wp.min(z_lo_col, int(sky_lit_min_z[world, column.west[0], column.west[1]]))
            if column.east[0] >= 0:
                z_lo_col = wp.min(z_lo_col, int(sky_lit_min_z[world, column.east[0], column.east[1]]))
            if column.south[0] >= 0:
                z_lo_col = wp.min(z_lo_col, int(sky_lit_min_z[world, column.south[0], column.south[1]]))
            if column.north[0] >= 0:
                z_lo_col = wp.min(z_lo_col, int(sky_lit_min_z[world, column.north[0], column.north[1]]))
            if z_lo_col < z_low:
                z_lo_col = z_low
            if z_lo_col > z_end:
                return
            if z < z_lo_col:
                z = z + ((z_lo_col - z + z_step - 1) // z_step) * z_step
        while z <= z_end:
            if int(collision_solid[int(window.voxels[world, cx, cy, z])]) != 0:
                best = 0
                best = _open_neighbor_light(window, world, column.west, z, best, collision_solid, sky_light_level)
                best = _open_neighbor_light(window, world, column.east, z, best, collision_solid, sky_light_level)
                best = _open_neighbor_light(window, world, column.south, z, best, collision_solid, sky_light_level)
                best = _open_neighbor_light(window, world, column.north, z, best, collision_solid, sky_light_level)
                if z > 0:
                    best = _open_neighbor_light(window, world, column.center, z - 1, best, collision_solid, sky_light_level)
                if z < shape.z - 1:
                    best = _open_neighbor_light(window, world, column.center, z + 1, best, collision_solid, sky_light_level)
                if not full_shade_skip or best != 0:
                    sky_light_level[world, cx, cy, z] = wp.uint8(best)
            z += z_step


@wp.kernel
def update_full_sky_light_kernel(
    work: SelectedCellWork,
    stage: int,
    level: int,
    window: WindowVoxelView,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
    sky_lit_min_z: wp.array3d(dtype=wp.int32),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        _update_sky_light_column_tracked(
            stage, level, window, cell[0], cell[1], cell[2],
            cell[3], work.shape[2], 0, shape.z - 1,
            False, False, False, False, True,
            shape, sky_top_z, collision_solid, sky_light_level, sky_lit_min_z,
        )
        index += wp.int64(work.stride)


@wp.kernel
def update_sky_slide_band_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    slab_w: int,
    halo: int,
    stage: int,
    level: int,
    sweep: SkySlideSweepRange,
    window: WindowVoxelView,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
    sky_lit_min_z: wp.array3d(dtype=wp.int32),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world = cell[0]
        raw_low = sweep.z_low[world]
        raw_high = sweep.z_high[world]
        if raw_high >= 0 and raw_low <= raw_high:
            box_halo = halo + 1 if stage == SKY_UPDATE_SHADE else halo
            pos = _slab_logical_xy(sliding, geometry, axis, slab_w, box_halo, world, cell[1], cell[2])
            if pos[0] >= 0:
                x = pos[0]
                y = pos[1]
                z_low = wp.max(raw_low - 1, 0) if stage == SKY_UPDATE_SHADE else wp.max(raw_low, 0)
                z_high = wp.min(raw_high + 1, shape.z - 1) if stage == SKY_UPDATE_SHADE else wp.min(raw_high, shape.z - 1)
                west_fixed = False
                east_fixed = False
                south_fixed = False
                north_fixed = False
                if stage != SKY_UPDATE_SHADE:
                    if axis == 0:
                        shift = sliding.pending_shift_dx_page[world]
                        if shift > 0:
                            box_low = wp.max(0, geometry.window_x - slab_w - halo)
                            west_fixed = x == box_low and x > 0
                        else:
                            box_high = wp.min(geometry.window_x - 1, slab_w + halo - 1)
                            east_fixed = x == box_high and x < shape.x - 1
                    else:
                        shift = sliding.pending_shift_dy_page[world]
                        if shift > 0:
                            box_low = wp.max(0, geometry.window_y - slab_w - halo)
                            south_fixed = y == box_low and y > 0
                        else:
                            box_high = wp.min(geometry.window_y - 1, slab_w + halo - 1)
                            north_fixed = y == box_high and y < shape.y - 1
                _update_sky_light_column_tracked(
                    stage, level, window, world, x, y,
                    z_low + cell[3], work.shape[2], z_low, z_high,
                    west_fixed, east_fixed, south_fixed, north_fixed, False,
                    shape, sky_top_z, collision_solid, sky_light_level, sky_lit_min_z,
                )
        index += wp.int64(work.stride)


@wp.kernel
def update_sky_local_box_kernel(
    work: SelectedCellWork,
    edit_xyz: wp.array2d(dtype=wp.int32),
    radius: int,
    stage: int,
    level: int,
    window: WindowVoxelView,
    shape: GridShape,
    sky_top_z: wp.array3d(dtype=wp.int32),
    collision_solid: wp.array(dtype=wp.uint8),
    sky_light_level: wp.array4d(dtype=wp.uint8),
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world = cell[0]
        ex = int(edit_xyz[world, 0])
        ey = int(edit_xyz[world, 1])
        ez = int(edit_xyz[world, 2])
        eff_r = radius + 1 if stage == SKY_UPDATE_SHADE else radius
        x = ex + cell[1] - eff_r
        y = ey + cell[2] - eff_r
        if x >= 0 and x < shape.x and y >= 0 and y < shape.y:
            z_low = wp.max(ez - eff_r, 0)
            z_high = wp.min(ez + eff_r, shape.z - 1)
            if z_low <= z_high:
                x_low = wp.max(ex - radius, 0)
                x_high = wp.min(ex + radius, shape.x - 1)
                y_low = wp.max(ey - radius, 0)
                y_high = wp.min(ey + radius, shape.y - 1)
                west_fixed = x == x_low and x > 0
                east_fixed = x == x_high and x < shape.x - 1
                south_fixed = y == y_low and y > 0
                north_fixed = y == y_high and y < shape.y - 1
                _update_sky_light_column(
                    stage, level, window, world, x, y,
                    z_low + cell[3], work.shape[2], z_low, z_high,
                    west_fixed, east_fixed, south_fixed, north_fixed, True,
                    shape, sky_top_z, collision_solid, sky_light_level,
                )
        index += wp.int64(work.stride)


@wp.func
def _read_sky_light(
    sky_light_level: wp.array4d(dtype=wp.uint8),
    window: WindowVoxelView,
    shape: GridShape,
    world: int,
    x: int,
    y: int,
    z: int,
) -> int:
    if x < 0 or x >= shape.x or y < 0 or y >= shape.y or z < 0 or z >= shape.z:
        return 0
    p = _window_physical_xy(window, shape, world, x, y)
    return int(sky_light_level[world, p[0], p[1], z])


@wp.func
def _apply_cave_light_to_pixel(
    frame: FrameTargets,
    window: WindowVoxelView,
    shape: GridShape,
    collision_solid: wp.array(dtype=wp.uint8),
    sky_top_z: wp.array3d(dtype=wp.int32),
    sky_light_level: wp.array4d(dtype=wp.uint8),
    ambient_floor: float,
    time_of_day: wp.array(dtype=wp.float32),
    light_gamma: float,
    world: int,
    py: int,
    px: int,
) -> None:
    d = frame.depth[world, py, px, 0]
    if d <= 0.0 or d >= 1.0e30:
        return
    block = int(frame.hit_block[world, py, px, 0])
    if block == 0:
        return
    bx = int(frame.hit_block[world, py, px, 1])
    by = int(frame.hit_block[world, py, px, 2])
    bz = int(frame.hit_block[world, py, px, 3])
    face_dir = int(frame.hit_face[world, py, px, 0])

    if int(collision_solid[block]) != 0:
        sx = bx + _face_dx(face_dir)
        sy = by + _face_dy(face_dir)
        sz = bz + _face_dz(face_dir)
    else:
        sx = bx
        sy = by
        sz = bz

    level = _read_sky_light(sky_light_level, window, shape, world, sx, sy, sz)
    sky_frac = wp.min(1.0, wp.float(level) / wp.float(MAX_SKY_LIGHT))

    day_factor = compute_day_night_brightness(time_of_day[world])  # 0 night .. 1 day
    nx = wp.float(_face_dx(face_dir))
    ny = wp.float(_face_dy(face_dir))
    nz = wp.float(_face_dz(face_dir))
    key_ndotl = wp.max(0.0, -(nx * KEY_LIGHT_DIR_X + ny * KEY_LIGHT_DIR_Y + nz * KEY_LIGHT_DIR_Z))
    fill_ndotl = wp.max(0.0, -(nx * FILL_LIGHT_DIR_X + ny * FILL_LIGHT_DIR_Y + nz * FILL_LIGHT_DIR_Z))
    kg = KEY_LIGHT_INTENSITY * key_ndotl
    fg = FILL_LIGHT_INTENSITY * fill_ndotl
    amb_c = DAY_NIGHT_AMBIENT_MAX
    sc_r = KEY_LIGHT_RGB_LINEAR_R * kg + FILL_LIGHT_RGB_LINEAR_R * fg + amb_c
    sc_g = KEY_LIGHT_RGB_LINEAR_G * kg + FILL_LIGHT_RGB_LINEAR_G * fg + amb_c
    sc_b = KEY_LIGHT_RGB_LINEAR_B * kg + FILL_LIGHT_RGB_LINEAR_B * fg + amb_c
    dim = ambient_floor + (1.0 - ambient_floor) * sky_frac * day_factor
    if light_gamma != 1.0:
        dim = _minecraft_gamma(dim, light_gamma)
    sky_term = sky_frac * day_factor
    m = (kg + fg) * sky_term + amb_c * dim
    eps = 1.0e-4
    lin = srgb_to_linear_vec(wp.vec3(
        wp.float(frame.rgba[world, py, px, 0]) / 255.0,
        wp.float(frame.rgba[world, py, px, 1]) / 255.0,
        wp.float(frame.rgba[world, py, px, 2]) / 255.0,
    ))
    out = linear_to_srgb_vec(wp.vec3(
        lin[0] * m / (sc_r + eps),
        lin[1] * m / (sc_g + eps),
        lin[2] * m / (sc_b + eps),
    ))
    frame.rgba[world, py, px, 0] = wp.uint8(wp.min(255.0, wp.max(0.0, out[0] * 255.0)))
    frame.rgba[world, py, px, 1] = wp.uint8(wp.min(255.0, wp.max(0.0, out[1] * 255.0)))
    frame.rgba[world, py, px, 2] = wp.uint8(wp.min(255.0, wp.max(0.0, out[2] * 255.0)))


@wp.kernel
def apply_cave_light_kernel(
    world_indices: wp.array(dtype=wp.int32),
    frame: FrameTargets,
    window: WindowVoxelView,
    shape: GridShape,
    collision_solid: wp.array(dtype=wp.uint8),
    sky_top_z: wp.array3d(dtype=wp.int32),
    sky_light_level: wp.array4d(dtype=wp.uint8),
    ambient_floor: float,
    time_of_day: wp.array(dtype=wp.float32),
    light_gamma: float,
) -> None:
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    _apply_cave_light_to_pixel(
        frame, window, shape, collision_solid, sky_top_z, sky_light_level,
        ambient_floor, time_of_day, light_gamma, world, py, px,
    )
