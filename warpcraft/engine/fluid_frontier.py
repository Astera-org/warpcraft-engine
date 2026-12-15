from __future__ import annotations

# Fluid flood after a break, in the order `fluid_pipeline.run_fluid_flood`
# launches it: the seed kernel finds the fluid beside the broken cell, the
# relaxation passes grow its pocket, and the commit kernel records the
# written cells as persistent edits.
#
# A relaxation pass first proposes cells against the previous committed world,
# then admits a deterministic prefix, and finally applies those writes.
# Separating reads from writes removes the neighbor race; column order makes
# the capped pocket independent of CUDA block scheduling. Vertical flow closes
# within each column before the next horizontal relaxation pass.
import warp as wp

from .constants import BLOCK_AIR, BLOCK_LAVA, BLOCK_WATER
from .grid_access import get_block_by_window_coords, is_coord_in_world_bounds, set_block_by_window_coords
from .grid_types import GridShape, WindowVoxelView, grid_coord, grid_shape, window_voxel_view
from .kernel_components import SlidingWindowState, WorldLayout, WorldStorage
from .persistent_edit_kernels import apply_window_edit
from .selected_cells import SelectedCellWork, selected_cell, selected_cell_count

FLOOD_COLUMN_COUNT = 225


@wp.struct
class FluidFloodRequests:
    x: wp.array(dtype=wp.int32)
    y: wp.array(dtype=wp.int32)
    z: wp.array(dtype=wp.int32)          # the broken cell; -1: no request
    top_z: wp.array(dtype=wp.int32)      # the highest cell the break opened


@wp.struct
class FluidFloodFrontier:
    proposed: wp.array3d(dtype=wp.uint8)
    proposed_count: wp.array2d(dtype=wp.int32)
    commit_start: wp.array2d(dtype=wp.int32)
    commit_count: wp.array2d(dtype=wp.int32)


# How far a pocket spreads from the broken cell, in columns, and how many
# cells one world's flood may write.
WATER_FLOOD_RADIUS = 7
LAVA_FLOOD_RADIUS = 3
FLOOD_FILL_LIST_CAP = 4096


# The fluid beside (or above) an open cell that would flow into it: water
# wins over lava; 0 when there is none.
@wp.func
def _fluid_flowing_into(window: WindowVoxelView, world: int, x: int, y: int, z: int, shape: GridShape) -> int:
    fluid = wp.int32(0)
    for axis in range(2):
        for sign in range(-1, 2, 2):
            nx = x
            ny = y
            if axis == 0:
                nx = x + sign
            else:
                ny = y + sign
            neighbor = get_block_by_window_coords(window, world, grid_coord(nx, ny, z), shape)
            if neighbor == BLOCK_WATER:
                fluid = wp.int32(BLOCK_WATER)
            elif neighbor == BLOCK_LAVA and fluid != BLOCK_WATER:
                fluid = wp.int32(BLOCK_LAVA)
    above_neighbor = get_block_by_window_coords(window, world, grid_coord(x, y, z + 1), shape)
    if above_neighbor == BLOCK_WATER:
        fluid = wp.int32(BLOCK_WATER)
    elif above_neighbor == BLOCK_LAVA and fluid != BLOCK_WATER:
        fluid = wp.int32(BLOCK_LAVA)
    return fluid


# A break opens the cells of its column from the broken one up to the
# highest cell a falling block left (`top_z`). Sand or gravel that settled
# into the broken cell fills it, and the fluid must not replace it; the cell
# the sand left above is open instead. The highest open cell that touches
# water or lava (beside it or above it) starts the flood: the fluid fills it
# at once, the request moves there, and its radius bounds the pocket the
# passes below relax as the fluid falls down the column.
@wp.kernel
def flood_seed_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    flood_bx: wp.array(dtype=wp.int32),
    flood_by: wp.array(dtype=wp.int32),
    flood_bz: wp.array(dtype=wp.int32),
    flood_top_z: wp.array(dtype=wp.int32),
    flood_fluid: wp.array(dtype=wp.int32),
    flood_radius: wp.array(dtype=wp.int32),
    fill_count: wp.array(dtype=wp.int32),
) -> None:
    world = wp.tid()
    flood_fluid[world] = 0
    fill_count[world] = 0
    bz = flood_bz[world]
    if bz < 0:
        return
    bx = flood_bx[world]
    by = flood_by[world]
    # A request that names no higher cell opened only the broken one.
    top_z = wp.max(flood_top_z[world], bz)
    window = window_voxel_view(
        storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    fluid = wp.int32(0)
    seed_z = bz
    for dz in range(top_z - bz + 1):
        z = top_z - dz
        if fluid == 0 and get_block_by_window_coords(window, world, grid_coord(bx, by, z), shape) == BLOCK_AIR:
            fluid = _fluid_flowing_into(window, world, bx, by, z, shape)
            seed_z = z
    if fluid == 0:
        return
    flood_bz[world] = seed_z
    apply_window_edit(storage, sliding, geometry, world, grid_coord(bx, by, seed_z), fluid, 0)
    flood_fluid[world] = fluid
    if fluid == BLOCK_LAVA:
        flood_radius[world] = wp.int32(LAVA_FLOOD_RADIUS)
    else:
        flood_radius[world] = wp.int32(WATER_FLOOD_RADIUS)


@wp.kernel
def propose_flood_columns_kernel(
    work: SelectedCellWork,
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    requests: FluidFloodRequests,
    fluids: wp.array(dtype=wp.int32),
    radii: wp.array(dtype=wp.int32),
    frontier: FluidFloodFrontier,
):
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work,index)
        world,column = cell[0],cell[1]
        dx,dy = column%15-7,column//15-7
        count = int(0)
        radius = radii[world]
        if dx >= -radius and dx <= radius and dy >= -radius and dy <= radius:
            x,y = requests.x[world]+dx,requests.y[world]+dy
            bz = requests.z[world]
            fluid = fluids[world]
            window = window_voxel_view(storage.voxels,sliding.sliding_enabled,
                                       sliding.ring_base_px,sliding.ring_base_py)
            shape = grid_shape(geometry.window_x,geometry.window_y,geometry.window_z)
            falling = int(get_block_by_window_coords(window,world,grid_coord(x,y,bz+1),shape)==fluid)
            for dz in range(bz+1):
                z = bz-dz
                coord = grid_coord(x,y,z)
                if is_coord_in_world_bounds(coord,shape) != 0:
                    block = get_block_by_window_coords(window,world,coord,shape)
                    proposed = int(0)
                    if block == BLOCK_AIR:
                        proposed = falling
                        for axis in range(2):
                            for sign in range(-1,2,2):
                                nx,ny = x,y
                                if axis == 0:
                                    nx += sign
                                else:
                                    ny += sign
                                if get_block_by_window_coords(window,world,grid_coord(nx,ny,z),shape)==fluid:
                                    proposed = 1
                        falling = proposed
                    else:
                        falling = int(block==fluid)
                    frontier.proposed[world,column,z] = wp.uint8(proposed)
                    count += proposed
                else:
                    falling = 0
        frontier.proposed_count[world,column] = count
        index += wp.int64(work.stride)


# Each world admits columns in the same order, reserving disjoint list ranges.
# A full list admits no further live write. Every applied cell reaches the edit
# commit pass, which retains the overlay's configured eviction policy.
@wp.kernel
def admit_flood_columns_kernel(
    indices: wp.array(dtype=wp.int32),
    frontier: FluidFloodFrontier,
    fill_count: wp.array(dtype=wp.int32),
    changed: wp.array(dtype=wp.int32),
    capacity: int,
):
    world = indices[wp.tid()]
    if world < 0:
        return
    initial = fill_count[world]
    total = initial
    for column in range(FLOOD_COLUMN_COUNT):
        admitted = wp.min(frontier.proposed_count[world,column],capacity-total)
        frontier.commit_start[world,column] = total
        frontier.commit_count[world,column] = admitted
        total += admitted
    fill_count[world] = total
    if total > initial:
        wp.atomic_max(changed,0,1)


@wp.kernel
def apply_flood_columns_kernel(
    work: SelectedCellWork,
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    requests: FluidFloodRequests,
    fluids: wp.array(dtype=wp.int32),
    frontier: FluidFloodFrontier,
    fill_list: wp.array2d(dtype=wp.int32),
):
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work,index)
        world,column = cell[0],cell[1]
        admitted = frontier.commit_count[world,column]
        if admitted > 0:
            x = requests.x[world]+column%15-7
            y = requests.y[world]+column//15-7
            bz = requests.z[world]
            written = int(0)
            start = frontier.commit_start[world,column]
            window = window_voxel_view(storage.voxels,sliding.sliding_enabled,
                                       sliding.ring_base_px,sliding.ring_base_py)
            shape = grid_shape(geometry.window_x,geometry.window_y,geometry.window_z)
            for dz in range(bz+1):
                z = bz-dz
                if z >= 0 and z < shape.z and written < admitted and frontier.proposed[world,column,z] != wp.uint8(0):
                    set_block_by_window_coords(window,world,grid_coord(x,y,z),shape,fluids[world])
                    fill_list[world,start+written] = (x*shape.y+y)*shape.z+z
                    written += 1
        index += wp.int64(work.stride)


# The written cells become persistent edits, so a refill or slide keeps the
# pocket.
@wp.kernel
def flood_commit_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    flood_list: wp.array(dtype=wp.int32),
    flood_fluid: wp.array(dtype=wp.int32),
    fill_list: wp.array2d(dtype=wp.int32),
    fill_count: wp.array(dtype=wp.int32),
    cap: int,
) -> None:
    i = wp.tid()
    world = flood_list[i]
    if world < 0:
        return
    fluid = flood_fluid[world]
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    n = fill_count[world]
    if n > cap:
        n = cap
    for s in range(n):
        p = fill_list[world, s]
        z = p % shape.z
        t = p // shape.z
        y = t % shape.y
        x = t // shape.y
        apply_window_edit(storage, sliding, geometry, world, grid_coord(x, y, z), fluid, 0)
