from __future__ import annotations

# Device metadata connects a fixed-capacity world batch to region generation.
# Origins, episode seeds and tree-cache deltas are read from live device state;
# Python supplies only the static region kind, axis and allocation bounds.
import warp as wp

from warpcraft.engine.kernel_components import SlidingWindowState, WorldLayout
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY


RESET_REGION = 0
REFILL_REGION = 1
TERRAIN_FRONTIER = 2
TREE_CACHE_FRONTIER = 3


@wp.struct
class TerrainRegionState:
    worlds: wp.array(dtype=wp.int32)
    mask: wp.array(dtype=wp.bool)
    origin_x: wp.array(dtype=wp.int32)
    origin_y: wp.array(dtype=wp.int32)
    local_x: wp.array(dtype=wp.int32)
    local_y: wp.array(dtype=wp.int32)
    seed_mix: wp.array(dtype=wp.int32)
    dx: wp.array(dtype=wp.int32)
    dy: wp.array(dtype=wp.int32)
    cache_dx: wp.array(dtype=wp.int32)
    cache_dy: wp.array(dtype=wp.int32)
    any_selected: wp.array(dtype=wp.int32)


def allocate_region_state(selection) -> TerrainRegionState:
    state = TerrainRegionState()
    state.worlds = selection.indices_wp
    state.mask = wp.from_torch(selection.mask)
    count,device = selection.indices.numel(),selection.indices_wp.device
    for name in ('origin_x','origin_y','local_x','local_y','seed_mix',
                 'dx','dy','cache_dx','cache_dy'):
        setattr(state,name,wp.zeros(count,dtype=wp.int32,device=device))
    state.any_selected = selection.any_selected
    return state


@wp.kernel
def prepare_region_state_kernel(indices: wp.array(dtype=wp.int32),
                                sliding: SlidingWindowState, geometry: WorldLayout,
                                seeds: wp.array(dtype=wp.int64),
                                cache_x: wp.array(dtype=wp.int64), cache_y: wp.array(dtype=wp.int64),
                                has_cache: int, halo: int, kind: int, axis: int,
                                state: TerrainRegionState):
    slot = wp.tid()
    page = wp.int32(WINDOW_PAGE_SIZE_XY)
    world = indices[slot]
    state.worlds[slot] = -1
    state.mask[slot] = False
    state.origin_x[slot] = 0
    state.origin_y[slot] = 0
    state.local_x[slot] = 0
    state.local_y[slot] = 0
    state.seed_mix[slot] = 0
    state.dx[slot] = 0
    state.dy[slot] = 0
    state.cache_dx[slot] = 0
    state.cache_dy[slot] = 0
    if world < 0:
        return
    ox,oy = sliding.window_origin_x[world],sliding.window_origin_y[world]
    dx,dy = sliding.pending_shift_dx_page[world],sliding.pending_shift_dy_page[world]
    cache_dx,cache_dy = int(0),int(0)
    if has_cache != 0:
        cache_dx = int((wp.int64(ox)-cache_x[world])//wp.int64(page))
        cache_dy = int((wp.int64(oy)-cache_y[world])//wp.int64(page))
    direction = dx
    if axis == 1:
        direction = dy
    if kind == TREE_CACHE_FRONTIER:
        direction = cache_dx
        if axis == 1:
            direction = cache_dy
    if kind != RESET_REGION and direction == 0:
        return
    lx,ly = -halo,-halo
    if kind != RESET_REGION:
        if axis == 0:
            if direction > 0:
                lx = geometry.window_x-page-halo
                if kind != REFILL_REGION:
                    lx += 2*halo
        else:
            if direction > 0:
                ly = geometry.window_y-page-halo
                if kind != REFILL_REGION:
                    ly += 2*halo
    state.worlds[slot] = world
    state.mask[slot] = True
    state.origin_x[slot] = ox+lx
    state.origin_y[slot] = oy+ly
    state.local_x[slot] = lx
    state.local_y[slot] = ly
    state.seed_mix[slot] = int(seeds[world])
    state.dx[slot] = dx
    state.dy[slot] = dy
    state.cache_dx[slot] = cache_dx
    state.cache_dy[slot] = cache_dy
    wp.atomic_max(state.any_selected,0,1)


@wp.kernel
def scatter_reset_region_kernel(state: TerrainRegionState, halo: int,
                                region: wp.array4d(dtype=wp.uint8), overlay: wp.array4d(dtype=wp.uint8),
                                height: wp.array3d(dtype=wp.int32), biome: wp.array3d(dtype=wp.uint8),
                                voxels: wp.array4d(dtype=wp.uint8), submerged: wp.array4d(dtype=wp.uint8),
                                stored_height: wp.array3d(dtype=wp.int32), stored_biome: wp.array3d(dtype=wp.uint8)):
    slot,x,y,z = wp.tid()
    world = state.worlds[slot]
    if world < 0:
        return
    rx,ry = (x+halo)%region.shape[1],(y+halo)%region.shape[2]
    voxels[world,x,y,z] = region[slot,rx,ry,z]
    submerged[world,x,y,z] = overlay[slot,rx,ry,z]
    if z == 0:
        stored_height[world,x,y] = height[slot,rx,ry]
        stored_biome[world,x,y] = biome[slot,rx,ry]


@wp.kernel
def commit_tree_cache_kernel(state: TerrainRegionState, source: wp.array4d(dtype=wp.uint8),
                             cache: wp.array4d(dtype=wp.uint8), sliding: SlidingWindowState,
                             cache_x: wp.array(dtype=wp.int64), cache_y: wp.array(dtype=wp.int64)):
    slot,spec,x,y = wp.tid()
    world = state.worlds[slot]
    if world < 0:
        return
    cache[world,spec,x,y] = source[slot,spec,x,y]
    if spec == 0 and x == 0 and y == 0:
        cache_x[world] = wp.int64(sliding.window_origin_x[world])
        cache_y[world] = wp.int64(sliding.window_origin_y[world])


@wp.kernel
def validate_tree_record_kernel(state: TerrainRegionState,
                                cached: wp.array4d(dtype=wp.uint8), fresh: wp.array4d(dtype=wp.uint8),
                                errors: wp.array(dtype=wp.int32)):
    slot,spec,x,y = wp.tid()
    if state.worlds[slot] >= 0 and cached[slot,spec,x,y] != fresh[slot,spec,x,y]:
        wp.atomic_add(errors,0,1)
