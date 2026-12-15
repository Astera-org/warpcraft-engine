from __future__ import annotations

# Generation uses bounded batches with device-selected world IDs. Every voxel,
# column and tree pass rejects inactive slots before doing terrain work. The
# batch bound limits the empty cell grid scheduled for sparse refills.

import os
import time

import numpy as np
import warp as wp
from .terrain_packets import (
    TerrainBatchCoordinates, ColumnNoiseTable, TerrainColumnState,
    TerrainDensityNoise, TerrainCaveRules, RiverProfile, TerrainWriteRegion,
)

_PROFILE_GEN = bool(int(os.environ.get("GLOBO_PROFILE_GEN", "0")))
GEN_PHASE_MS: dict = {}

from .world_gen_kernels import (
    DecoParams,
    GpuCaveConfig,
    GpuDecorationConfig,
    NoiseField,
    NUM_COLUMN_FIELDS,
    _AIR,
    _BEDROCK,
    cave_carved,
    _decorate_stone,
    eval_field_2d_seeded,
    _FIELD_HEIGHT,
    _FIELD_RIVERS,
    _FIELD_SLOPE,
    _FIELD_VDEPTH,
    _FIELD_VPROFILE,
    _RIVER_FLOOR,
    _STONE,
    value_fbm_2d,
    value_fbm_3d,
    _VPROFILE_EPS,
    _WATER,
    world_hash,
)

_COLUMN_FIELD_NAMES = (
    "inter_valley_slope", "rivers", "terrain_height", "valley_depth", "valley_profile",
)


# ---------------------------------------------------------------------------
# Terrain (batched over worlds)
# ---------------------------------------------------------------------------
@wp.kernel
def compute_column_fields_batched_kernel(
    batch: TerrainBatchCoordinates,
    noise: ColumnNoiseTable,
    water_level: float,
    river_profile: RiverProfile,
    columns: TerrainColumnState,
) -> None:
    w, x, y = wp.tid()
    if batch.world_indices[w] < 0:
        return
    sm = batch.seed_mix[w]
    fx = float(batch.origin_x[w] + x)
    fy = float(batch.origin_y[w] + y)

    n_slope = value_fbm_2d(fx, fy, noise.offset[_FIELD_SLOPE], noise.scale[_FIELD_SLOPE],
        noise.spread_x[_FIELD_SLOPE], noise.spread_y[_FIELD_SLOPE], noise.seed[_FIELD_SLOPE] ^ sm,
        noise.octaves[_FIELD_SLOPE], noise.persistence[_FIELD_SLOPE], noise.lacunarity[_FIELD_SLOPE])
    n_rivers = value_fbm_2d(fx, fy, noise.offset[_FIELD_RIVERS], noise.scale[_FIELD_RIVERS],
        noise.spread_x[_FIELD_RIVERS], noise.spread_y[_FIELD_RIVERS], noise.seed[_FIELD_RIVERS] ^ sm,
        noise.octaves[_FIELD_RIVERS], noise.persistence[_FIELD_RIVERS], noise.lacunarity[_FIELD_RIVERS])
    n_terrain = value_fbm_2d(fx, fy, noise.offset[_FIELD_HEIGHT], noise.scale[_FIELD_HEIGHT],
        noise.spread_x[_FIELD_HEIGHT], noise.spread_y[_FIELD_HEIGHT], noise.seed[_FIELD_HEIGHT] ^ sm,
        noise.octaves[_FIELD_HEIGHT], noise.persistence[_FIELD_HEIGHT], noise.lacunarity[_FIELD_HEIGHT])
    n_valley = value_fbm_2d(fx, fy, noise.offset[_FIELD_VDEPTH], noise.scale[_FIELD_VDEPTH],
        noise.spread_x[_FIELD_VDEPTH], noise.spread_y[_FIELD_VDEPTH], noise.seed[_FIELD_VDEPTH] ^ sm,
        noise.octaves[_FIELD_VDEPTH], noise.persistence[_FIELD_VDEPTH], noise.lacunarity[_FIELD_VDEPTH])
    n_vprofile = value_fbm_2d(fx, fy, noise.offset[_FIELD_VPROFILE], noise.scale[_FIELD_VPROFILE],
        noise.spread_x[_FIELD_VPROFILE], noise.spread_y[_FIELD_VPROFILE], noise.seed[_FIELD_VPROFILE] ^ sm,
        noise.octaves[_FIELD_VPROFILE], noise.persistence[_FIELD_VPROFILE], noise.lacunarity[_FIELD_VPROFILE])

    valley_d = n_valley * n_valley
    base = n_terrain + valley_d
    river = wp.abs(n_rivers) - river_profile.size_factor
    safe_vp = wp.max(n_vprofile, _VPROFILE_EPS)
    tv = wp.max(river / safe_vp, 0.0)
    valley_h = valley_d * (1.0 - wp.exp(-tv * tv))
    surface_y = base + valley_h
    slope = n_slope * valley_h
    river_y = base - 1.0

    in_river = wp.uint8(0)
    if river < 0.0:
        tr = river / river_profile.size_factor + 1.0
        depth = river_profile.depth_bed * wp.sqrt(wp.max(0.0, 1.0 - tr * tr))
        carved = wp.min(wp.max(base - depth, _RIVER_FLOOR), surface_y)
        surface_y = carved
        slope = 0.0
        in_river = wp.uint8(1)

    columns.surface_height[w, x, y] = surface_y + water_level
    columns.river_height[w, x, y] = river_y + water_level
    columns.slope[w, x, y] = slope
    columns.in_river[w, x, y] = in_river



@wp.kernel
def fill_voxels_batched_kernel(
    batch: TerrainBatchCoordinates,
    columns: TerrainColumnState,
    noise: TerrainDensityNoise,
    water_level: float,
    caves: TerrainCaveRules,
    deco: DecoParams,
    region: TerrainWriteRegion,
    voxels_out: wp.array4d(dtype=wp.uint8),
) -> None:
    w, x, y, z = wp.tid()
    if batch.world_indices[w] < 0:
        return
    if z == 0:
        voxels_out[w, x, y, z] = _BEDROCK
        return
    sm = batch.seed_mix[w]
    in_page = (x >= region.x and x < region.x + region.width and y >= region.y and y < region.y + region.height)
    wx = float(batch.origin_x[w] + x)
    wy = float(batch.origin_y[w] + y)
    fz = float(z)
    surface_y = columns.surface_height[w, x, y]
    slope = columns.slope[w, x, y]

    # value_fbm_3d returns offset + scale * r with |r| <= 1, so |slope * n_fill|
    # is strictly bounded by |slope| * (|offset| + |scale|). Skip 3D FBM for the
    # ~75-85% of sky and deep-underground cells whose density sign is guaranteed.
    n_bound = wp.abs(noise.offset) + wp.abs(noise.scale) + 1.0e-3
    max_slope_term = wp.abs(slope) * n_bound
    dz_surf = fz - surface_y
    block = _AIR
    if dz_surf > max_slope_term:
        if fz <= water_level:
            block = _WATER
    elif -dz_surf > max_slope_term:
        block = _STONE
    else:
        n_fill = value_fbm_3d(wx, wy, fz, noise.offset, noise.scale,
            noise.spread_x, noise.spread_y, noise.spread_z,
            noise.seed ^ sm, noise.octaves, noise.persistence, noise.lacunarity)
        density = slope * n_fill - dz_surf
        if density > 0.0:
            block = _STONE
        elif fz <= water_level:
            block = _WATER

    if in_page and block == _STONE:
        depth = surface_y - fz
        if depth > caves.margin and fz > caves.floor:
            if cave_carved(wx, wy, fz, caves.seed ^ sm, caves.spaghetti_spread, caves.spaghetti_thresh,
                            caves.cheese_spread, caves.cheese_thresh):
                block = _AIR

    if in_page and deco.enabled != 0 and block == _STONE:
        depth = surface_y - fz
        if depth > deco.margin and fz > deco.floor:
            block = _decorate_stone(wx, wy, fz, deco, sm)

    voxels_out[w, x, y, z] = block



# ---------------------------------------------------------------------------
# Biome stage (batched over worlds)
# ---------------------------------------------------------------------------
@wp.kernel
def derive_heightmaps_batched_kernel(
    world_indices: wp.array(dtype=wp.int32),
    voxels: wp.array4d(dtype=wp.uint8),
    size_z: int,
    heightmap_out: wp.array3d(dtype=wp.int32),
    seabed_out: wp.array3d(dtype=wp.int32),
    stone_hm_out: wp.array3d(dtype=wp.int32),
) -> None:
    w, x, y = wp.tid()
    if world_indices[w] < 0:
        return
    hm = int(0); seabed = int(0); stone_hm = int(0)
    found_hm = int(0); found_seabed = int(0); found_stone = int(0)
    for zz in range(size_z - 1, -1, -1):
        b = voxels[w, x, y, zz]
        if found_hm == 0 and b != _AIR:
            hm = zz; found_hm = 1
        if found_seabed == 0 and b != _AIR and b != _WATER:
            seabed = zz; found_seabed = 1
        if found_stone == 0 and b == _STONE:
            stone_hm = zz; found_stone = 1
        if found_hm != 0 and found_seabed != 0 and found_stone != 0:
            break
    heightmap_out[w, x, y] = hm
    seabed_out[w, x, y] = seabed
    stone_hm_out[w, x, y] = stone_hm


@wp.kernel
def classify_biomes_batched_kernel(
    world_indices: wp.array(dtype=wp.int32),
    seabed_hm: wp.array3d(dtype=wp.int32),
    water_level: int,
    heat: NoiseField,
    humid: NoiseField,
    heat_blend: NoiseField,
    humid_blend: NoiseField,
    forest: NoiseField,
    forest_thresh: float,
    woodland_id: int,
    woodland_ymin: int,
    woodland_ymax: int,
    b_heat: wp.array(dtype=float),
    b_humid: wp.array(dtype=float),
    b_ymin: wp.array(dtype=int),
    b_ymax: wp.array(dtype=int),
    b_id: wp.array(dtype=int),
    num_biomes: int,
    biome_none: int,
    origin_x: wp.array(dtype=int),
    origin_y: wp.array(dtype=int),
    seed_mix: wp.array(dtype=int),
    biome_map_out: wp.array3d(dtype=wp.uint8),
) -> None:
    w, x, y = wp.tid()
    if world_indices[w] < 0:
        return
    sm = seed_mix[w]
    fx = float(origin_x[w] + x)
    fy = float(origin_y[w] + y)
    h = eval_field_2d_seeded(fx, fy, heat, sm) + eval_field_2d_seeded(fx, fy, heat_blend, sm)
    hu = eval_field_2d_seeded(fx, fy, humid, sm) + eval_field_2d_seeded(fx, fy, humid_blend, sm)
    y_luanti = seabed_hm[w, x, y] - water_level + 1

    best_id = biome_none
    best_d = float(1.0e30)
    for i in range(num_biomes):
        if y_luanti >= b_ymin[i] and y_luanti <= b_ymax[i]:
            dh = h - b_heat[i]
            dhu = hu - b_humid[i]
            d = dh * dh + dhu * dhu
            if d < best_d:
                best_d = d
                best_id = b_id[i]

    fo = eval_field_2d_seeded(fx, fy, forest, sm)
    if fo > forest_thresh and y_luanti >= woodland_ymin and y_luanti <= woodland_ymax:
        best_id = woodland_id

    biome_map_out[w, x, y] = wp.uint8(best_id)


@wp.kernel
def paint_biomes_batched_kernel(
    world_indices: wp.array(dtype=wp.int32),
    voxels: wp.array4d(dtype=wp.uint8),
    size_z: int,
    seabed_hm: wp.array3d(dtype=wp.int32),
    stone_hm: wp.array3d(dtype=wp.int32),
    biome_map: wp.array3d(dtype=wp.uint8),
    in_river: wp.array3d(dtype=wp.uint8),
    b_node_top: wp.array(dtype=int),
    b_depth_top: wp.array(dtype=int),
    b_node_filler: wp.array(dtype=int),
    b_depth_filler: wp.array(dtype=int),
    b_node_dust: wp.array(dtype=int),
    b_node_riverbed: wp.array(dtype=int),
    b_depth_riverbed: wp.array(dtype=int),
    biome_none: int,
) -> None:
    w, x, y = wp.tid()
    if world_indices[w] < 0:
        return
    bid = int(biome_map[w, x, y])
    if bid == biome_none:
        return
    row = bid - 1
    hm = seabed_hm[w, x, y]
    if int(in_river[w, x, y]) == 0:
        for dz in range(b_depth_top[row]):
            z = hm - dz
            if z >= 1 and z < size_z and voxels[w, x, y, z] == _STONE:
                voxels[w, x, y, z] = wp.uint8(b_node_top[row])
        for dz in range(b_depth_filler[row]):
            z = hm - b_depth_top[row] - dz
            if z >= 1 and z < size_z and voxels[w, x, y, z] == _STONE:
                voxels[w, x, y, z] = wp.uint8(b_node_filler[row])
        if b_node_dust[row] != 0:
            z = hm + 1
            if z >= 1 and z < size_z and voxels[w, x, y, z] == _AIR:
                voxels[w, x, y, z] = wp.uint8(b_node_dust[row])
    else:
        shm = stone_hm[w, x, y]
        for dz in range(b_depth_riverbed[row]):
            z = shm - dz
            if z >= 1 and z < size_z and voxels[w, x, y, z] == _STONE:
                voxels[w, x, y, z] = wp.uint8(b_node_riverbed[row])


@wp.kernel
def stone_to_limestone_batched_kernel(
    world_indices: wp.array(dtype=wp.int32),
    voxels: wp.array4d(dtype=wp.uint8),
    limestone_block: int,
    cx0: int,
    cy0: int,
    cwx: int,
    cwy: int,
) -> None:
    w, x, y, z = wp.tid()
    if world_indices[w] < 0:
        return
    # Deep limestone is only visible in the page that is written to the window;
    # the halo border is discarded, so skip its (256-deep) conversion.
    if x < cx0 or x >= cx0 + cwx or y < cy0 or y >= cy0 + cwy:
        return
    if voxels[w, x, y, z] == _STONE:
        voxels[w, x, y, z] = wp.uint8(limestone_block)


@wp.kernel
def place_stairs_batched_kernel(
    world_indices: wp.array(dtype=wp.int32),
    voxels: wp.array4d(dtype=wp.uint8),
    size_x: int,
    size_y: int,
    size_z: int,
    heightmap: wp.array3d(dtype=wp.int32),
    surface_to_stair: wp.array(dtype=int),
    cx0: int,
    cy0: int,
    cwx: int,
    cwy: int,
) -> None:
    w, x, y = wp.tid()
    if world_indices[w] < 0:
        return
    # Center mask: only WRITE stairs inside the centre window (neighbours are
    # still read from the halo).  Stairs are neighbour-dependent, so they live in
    # stage F (over a haloed region), not the cached terrain.
    if x < cx0 or x >= cx0 + cwx or y < cy0 or y >= cy0 + cwy:
        return
    h = heightmap[w, x, y]
    if h < 1 or h >= size_z:
        return
    sblock = voxels[w, x, y, h]
    if sblock == _AIR or sblock == _WATER:
        return
    stair = surface_to_stair[int(sblock)]
    if stair == 0:
        return
    xm = wp.max(x - 1, 0)
    xp = wp.min(x + 1, size_x - 1)
    ym = wp.max(y - 1, 0)
    yp = wp.min(y + 1, size_y - 1)
    has_lower = (heightmap[w, xp, y] < h or heightmap[w, xm, y] < h
                 or heightmap[w, x, yp] < h or heightmap[w, x, ym] < h)
    if not has_lower:
        return
    z_above = h + 1
    above_air = z_above >= size_z or voxels[w, x, y, z_above] == _AIR
    if not above_air:
        return
    voxels[w, x, y, h] = wp.uint8(stair)


# ---------------------------------------------------------------------------
# Trees (batched over worlds) — shared TreeSpecTable / SchematicTable
# ---------------------------------------------------------------------------
from .world_gen_kernels import SchematicTable, TreeSpecTable

@wp.kernel
def record_trees_kernel(
    world_indices: wp.array(dtype=wp.int32),
    voxels: wp.array4d(dtype=wp.uint8),
    biome_map: wp.array3d(dtype=wp.uint8),
    heightmap: wp.array3d(dtype=wp.int32),
    is_soil: wp.array(dtype=int),
    size_z: int,
    spec: TreeSpecTable,
    schem: SchematicTable,
    origin_x: wp.array(dtype=int),
    origin_y: wp.array(dtype=int),
    seed_mix: wp.array(dtype=int),
    basez_rec: wp.array4d(dtype=wp.uint8),
) -> None:
    w, s, cx, cy = wp.tid()
    if world_indices[w] < 0:
        return
    h = heightmap[w, cx, cy]
    if h < spec.zmin[s] or h > spec.zmax[s]:
        return
    if int(biome_map[w, cx, cy]) != spec.biome[s]:
        return
    surf = int(voxels[w, cx, cy, h])
    if is_soil[surf] == 0:
        return

    sm = seed_mix[w]
    ox = origin_x[w]
    oy = origin_y[w]
    wcell = world_hash(ox, cx, oy, cy)
    spec_seed = spec.seed[s] ^ sm
    if spec.is_noise[s] != 0:
        nv = value_fbm_2d(float(ox + cx), float(oy + cy),
                           spec.n_off[s], spec.n_scale[s], spec.n_spx[s], spec.n_spy[s],
                           spec.n_seed[s] ^ sm, spec.n_oct[s], spec.n_pers[s], spec.n_lac[s])
        dens = wp.clamp(nv, 0.0, 1.0)
    else:
        dens = spec.fill[s]
    if wp.randf(wp.rand_init(spec_seed, wcell)) >= dens:
        return

    rot = int(0)
    if spec.randrot[s] != 0:
        rot = int(wp.randf(wp.rand_init(spec_seed + 99991, wcell)) * 4.0)
        if rot > 3:
            rot = 3
    vi = s * 4 + rot
    sz = schem.sz[vi]

    base_z = h + 1 + spec.offset_y[s]
    if base_z + sz > size_z or base_z < 1:
        return
    # Accepted: persist the root height (>0).  rot is re-derived at stamp time
    # from the same world hash, so it need not be stored.
    basez_rec[w, s, cx, cy] = wp.uint8(base_z)


@wp.kernel
def stamp_trees_from_record_kernel(
    world_indices: wp.array(dtype=wp.int32),
    basez_rec: wp.array4d(dtype=wp.uint8),
    spec: TreeSpecTable,
    schem: SchematicTable,
    num_specs: int,
    origin_x: wp.array(dtype=int),
    origin_y: wp.array(dtype=int),
    seed_mix: wp.array(dtype=int),
    size_x: int,
    size_y: int,
    size_z: int,
    cx0: int,
    cy0: int,
    cwx: int,
    cwy: int,
    prio: wp.array4d(dtype=wp.int32),
) -> None:
    w, s, cx, cy = wp.tid()
    if world_indices[w] < 0:
        return
    base_z = int(basez_rec[w, s, cx, cy])
    if base_z == 0:
        return
    sm = seed_mix[w]
    ox = origin_x[w]
    oy = origin_y[w]
    wcell = world_hash(ox, cx, oy, cy)
    rot = int(0)
    if spec.randrot[s] != 0:
        rot = int(wp.randf(wp.rand_init((spec.seed[s] ^ sm) + 99991, wcell)) * 4.0)
        if rot > 3:
            rot = 3
    vi = s * 4 + rot
    sx = schem.sx[vi]; sy = schem.sy[vi]
    if spec.center[s] != 0:
        x0 = cx - sx // 2; y0 = cy - sy // 2
    else:
        x0 = cx; y0 = cy

    myid = (cx * size_y + cy) * num_specs + s + 1
    cbase = schem.cell_off[vi]
    ccount = schem.cell_count[vi]
    for c in range(ccount):
        ci = cbase + c
        wx = x0 + schem.cell_lx[ci]
        wy = y0 + schem.cell_ly[ci]
        wz = base_z + schem.cell_lz[ci]
        if wx < 0 or wx >= size_x or wy < 0 or wy >= size_y or wz < 0 or wz >= size_z:
            continue
        if wx < cx0 or wx >= cx0 + cwx or wy < cy0 or wy >= cy0 + cwy:
            continue
        px = wx - cx0; py = wy - cy0
        wp.atomic_max(prio, w, px, py, wz, myid * 256 + int(schem.cell_block[ci]))


@wp.kernel
def decode_tree_prio_kernel(
    world_indices: wp.array(dtype=wp.int32),
    prio: wp.array4d(dtype=wp.int32),    # [K, cwx, cwy, sz]
    region: wp.array4d(dtype=wp.uint8),  # [K, sx, sy, sz]
    cx0: int,
    cy0: int,
) -> None:
    k, px, py, z = wp.tid()
    if world_indices[k] < 0:
        return
    p = prio[k, px, py, z]
    if p > 0:
        region[k, px + cx0, py + cy0, z] = wp.uint8(p & 255)


@wp.kernel
def shift_tree_cache_kernel(
    cache: wp.array4d(dtype=wp.uint8),
    world_idx: wp.array(dtype=int),
    dpx: wp.array(dtype=int),
    dpy: wp.array(dtype=int),
    page: int,
    RX: int,
    RY: int,
    scratch: wp.array4d(dtype=wp.uint8),
) -> None:
    k, s, cx, cy = wp.tid()
    world = world_idx[k]
    if world < 0:
        return
    srcx = cx + dpx[k] * page
    srcy = cy + dpy[k] * page
    v = wp.uint8(0)
    if srcx >= 0 and srcx < RX and srcy >= 0 and srcy < RY:
        v = cache[world, s, srcx, srcy]
    scratch[k, s, cx, cy] = v


@wp.kernel
def write_tree_band_kernel(
    band_rec: wp.array4d(dtype=wp.uint8),
    dp: wp.array(dtype=int),
    band_axis: int,
    page: int,
    RX: int,
    RY: int,
    scratch: wp.array4d(dtype=wp.uint8),
) -> None:
    # Drop a freshly re-decided frontier band record into the vacated edge of
    # `scratch`, masked to the worlds that actually exposed that band (dp != 0).
    k, s, i, j = wp.tid()
    if dp[k] == 0:
        return
    if band_axis == 0:
        if dp[k] > 0:
            scratch[k, s, RX - page + i, j] = band_rec[k, s, i, j]
        else:
            scratch[k, s, i, j] = band_rec[k, s, i, j]
    else:
        if dp[k] > 0:
            scratch[k, s, i, RY - page + j] = band_rec[k, s, i, j]
        else:
            scratch[k, s, i, j] = band_rec[k, s, i, j]


@wp.kernel
def gather_strip_rec_kernel(
    scratch: wp.array4d(dtype=wp.uint8),
    dxl: wp.array(dtype=int),
    dyl: wp.array(dtype=int),
    axis: int,
    window_x: int,
    window_y: int,
    page: int,
    strip_rec: wp.array4d(dtype=wp.uint8),
) -> None:
    # strip_rec[k] = the leading-edge window of the (origin-aligned) scratch for
    # this call's axis + per-world slide direction — the strip's full record.
    k, s, su, sv = wp.tid()
    cx = su
    cy = sv
    if axis == 0:
        if dxl[k] > 0:
            cx = window_x - page + su
    else:
        if dyl[k] > 0:
            cy = window_y - page + sv
    strip_rec[k, s, su, sv] = scratch[k, s, cx, cy]


@wp.kernel
def split_submerged_overlay_batched_kernel(
    world_indices: wp.array(dtype=wp.int32),
    region: wp.array4d(dtype=wp.uint8),
    overlay_out: wp.array4d(dtype=wp.uint8),
    is_submerged: wp.array(dtype=wp.uint8),
    cx0: int,
    cy0: int,
) -> None:
    k, px, py, z = wp.tid()
    if world_indices[k] < 0:
        return
    x = px + cx0
    y = py + cy0
    v = region[k, x, y, z]
    if is_submerged[int(v)] != wp.uint8(0):
        overlay_out[k, x, y, z] = v
        region[k, x, y, z] = _WATER
    else:
        overlay_out[k, x, y, z] = wp.uint8(0)


from dataclasses import dataclass

@dataclass
class BatchedGenTables:
    column_fields: ColumnNoiseTable
    density: TerrainDensityNoise
    caves: TerrainCaveRules
    river: RiverProfile
    deco: DecoParams
    water_level: int
    limestone_block: int
    # biome table (device arrays) + climate fields
    b_heat: object; b_humid: object; b_ymin: object; b_ymax: object; b_id: object
    b_node_top: object; b_depth_top: object; b_node_filler: object; b_depth_filler: object
    b_node_dust: object; b_node_riverbed: object; b_depth_riverbed: object
    num_biomes: int; biome_none: int
    heat: object; humid: object; heat_blend: object; humid_blend: object; forest: object
    forest_thresh: float; woodland_id: int; woodland_ymin: int; woodland_ymax: int
    surface_to_stair: object


def build_batched_gen_tables(*, params, world_seed, water_level, river_size_factor,
                             river_depth_bed, limestone_block,
                             cave_config=None, decoration_config=None) -> BatchedGenTables:
    from .biomes import (_BIOMES, _FOREST_THRESHOLD, _make_biome_noise_params,
                         _make_forest_mask_params, BIOME_NONE)
    from .stairs import _SURFACE_TO_STAIR

    offs = np.empty(NUM_COLUMN_FIELDS, np.float32); sca = np.empty(NUM_COLUMN_FIELDS, np.float32)
    spx = np.empty(NUM_COLUMN_FIELDS, np.float32); spy = np.empty(NUM_COLUMN_FIELDS, np.float32)
    sds = np.empty(NUM_COLUMN_FIELDS, np.int32); octv = np.empty(NUM_COLUMN_FIELDS, np.int32)
    per = np.empty(NUM_COLUMN_FIELDS, np.float32); lac = np.empty(NUM_COLUMN_FIELDS, np.float32)
    for slot, name in enumerate(_COLUMN_FIELD_NAMES):
        p = params[name]
        offs[slot] = p.offset; sca[slot] = p.scale; spx[slot] = p.spread[0]; spy[slot] = p.spread[1]
        sds[slot] = p._composed_seed; octv[slot] = max(1, int(p.octaves))
        per[slot] = p.persistence; lac[slot] = p.lacunarity
    fill = params["inter_valley_fill"]
    if float(fill.persistence) < 0.0:
        raise ValueError(f"inter_valley_fill persistence must be >= 0.0 (got {fill.persistence})")
    cave = cave_config if cave_config is not None else GpuCaveConfig()
    deco_cfg = decoration_config if decoration_config is not None else GpuDecorationConfig()

    deco = DecoParams()
    deco.enabled = 1
    deco.margin = float(deco_cfg.margin); deco.floor = float(deco_cfg.floor)
    deco.seed = int(fill._composed_seed) ^ 0x0DEC0DE5
    deco.gravel_spread = float(deco_cfg.gravel_spread); deco.gravel_thresh = float(deco_cfg.gravel_thresh)
    deco.lava_z_max = float(deco_cfg.lava_z_max); deco.lava_spread = float(deco_cfg.lava_spread)
    deco.lava_thresh = float(deco_cfg.lava_thresh)
    deco.ore_spread = float(deco_cfg.ore_spread); deco.ore_thresh = float(deco_cfg.ore_thresh)

    ia = lambda a: wp.array(np.asarray(a, dtype=np.int32), dtype=int)
    fa = lambda a: wp.array(np.asarray(a, dtype=np.float32), dtype=float)

    assert all(b.id == i + 1 for i, b in enumerate(_BIOMES)), "biome ids must be 1..N in order"
    woodland = next(b for b in _BIOMES if b.name == "woodland")

    def _field(p) -> NoiseField:
        nf = NoiseField()
        nf.offset = float(p.offset); nf.scale = float(p.scale)
        nf.spread_x = float(p.spread[0]); nf.spread_y = float(p.spread[1])
        nf.seed = int(p._composed_seed); nf.octaves = max(1, int(p.octaves))
        nf.persistence = float(p.persistence); nf.lacunarity = float(p.lacunarity)
        return nf
    bp = _make_biome_noise_params(world_seed)

    column_fields = ColumnNoiseTable()
    column_fields.offset, column_fields.scale = fa(offs), fa(sca)
    column_fields.spread_x, column_fields.spread_y = fa(spx), fa(spy)
    column_fields.seed, column_fields.octaves = ia(sds), ia(octv)
    column_fields.persistence, column_fields.lacunarity = fa(per), fa(lac)
    density = TerrainDensityNoise()
    density.offset, density.scale = float(fill.offset), float(fill.scale)
    density.spread_x, density.spread_y, density.spread_z = map(float, fill.spread)
    density.seed, density.octaves = int(fill._composed_seed), max(1, int(fill.octaves))
    density.persistence, density.lacunarity = float(fill.persistence), float(fill.lacunarity)
    caves = TerrainCaveRules()
    caves.margin, caves.floor = float(cave.margin), float(cave.floor)
    caves.seed = int(fill._composed_seed) ^ 0x5CA1AB1E
    caves.spaghetti_spread, caves.spaghetti_thresh = float(cave.spaghetti_spread), float(cave.spaghetti_thresh)
    caves.cheese_spread, caves.cheese_thresh = float(cave.cheese_spread), float(cave.cheese_thresh)
    river = RiverProfile()
    river.size_factor, river.depth_bed = float(river_size_factor), float(river_depth_bed)
    return BatchedGenTables(column_fields=column_fields, density=density, caves=caves,
                            river=river, deco=deco,
        water_level=int(water_level), limestone_block=int(limestone_block),
        b_heat=fa([b.heat_point for b in _BIOMES]), b_humid=fa([b.humid_point for b in _BIOMES]),
        b_ymin=ia([b.y_min for b in _BIOMES]), b_ymax=ia([b.y_max for b in _BIOMES]),
        b_id=ia([b.id for b in _BIOMES]),
        b_node_top=ia([b.node_top for b in _BIOMES]), b_depth_top=ia([b.depth_top for b in _BIOMES]),
        b_node_filler=ia([b.node_filler for b in _BIOMES]), b_depth_filler=ia([b.depth_filler for b in _BIOMES]),
        b_node_dust=ia([b.node_dust for b in _BIOMES]),
        b_node_riverbed=ia([b.node_riverbed for b in _BIOMES]), b_depth_riverbed=ia([b.depth_riverbed for b in _BIOMES]),
        num_biomes=len(_BIOMES), biome_none=int(BIOME_NONE),
        heat=_field(bp["heat"]), humid=_field(bp["humid"]),
        heat_blend=_field(bp["heat_blend"]), humid_blend=_field(bp["humid_blend"]),
        forest=_field(_make_forest_mask_params(world_seed)), forest_thresh=float(_FOREST_THRESHOLD),
        woodland_id=int(woodland.id), woodland_ymin=int(woodland.y_min), woodland_ymax=int(woodland.y_max),
        surface_to_stair=ia(np.asarray(_SURFACE_TO_STAIR, dtype=np.int32)),
    )


def generate_region_batched(region, overlay, *, workspace, world_indices_wp, origins_x_wp, origins_y_wp, seed_mix_wp,
                            tables: BatchedGenTables, tree_tables, fused_flora, submerged_lut_wp,
                            center=None, feature_center=None,
                            tree_record_in=None, tree_record_out=None):
    K, sx, sy, sz = region.shape
    # Optional per-phase timing (GLOBO_PROFILE_GEN=1): sync + accumulate ms.
    _tprev = [0.0]
    if _PROFILE_GEN:
        wp.synchronize_device()
        _tprev[0] = time.perf_counter()

    def _mark(name):
        if _PROFILE_GEN:
            wp.synchronize_device()
            now = time.perf_counter()
            GEN_PHASE_MS[name] = GEN_PHASE_MS.get(name, 0.0) + (now - _tprev[0])
            _tprev[0] = now

    biome_map, hm = stage_terrain_batched(
        region, workspace=workspace, world_indices_wp=world_indices_wp, origins_x_wp=origins_x_wp, origins_y_wp=origins_y_wp,
        seed_mix_wp=seed_mix_wp, tables=tables, write_center=feature_center, _mark=_mark)

    hm_prefeature = workspace.prefeature_height
    wp.copy(hm_prefeature,hm)
    stage_features_batched(
        region, overlay, workspace=workspace, world_indices_wp=world_indices_wp, origins_x_wp=origins_x_wp, origins_y_wp=origins_y_wp,
        seed_mix_wp=seed_mix_wp,
        biome_map=biome_map, hm=hm, tables=tables, tree_tables=tree_tables,
        fused_flora=fused_flora, submerged_lut_wp=submerged_lut_wp, center=center,
        feature_center=feature_center,
        tree_record_in=tree_record_in, tree_record_out=tree_record_out, _mark=_mark)

    return biome_map, hm_prefeature


def _noop_mark(name):
    return None


def stage_terrain_batched(region, *, workspace, world_indices_wp, origins_x_wp, origins_y_wp, seed_mix_wp,
                          tables: BatchedGenTables, write_center=None, _mark=_noop_mark):
    K, sx, sy, sz = region.shape
    t = tables
    wc0, wc1, wcwx, wcwy = (0, 0, sx, sy) if write_center is None else write_center
    columns = workspace.columns
    in_river = columns.in_river
    hm = workspace.height
    seabed = workspace.seabed
    stone_hm = workspace.stone_height
    biome_map = workspace.biome

    batch = TerrainBatchCoordinates()
    batch.world_indices = world_indices_wp
    batch.origin_x, batch.origin_y, batch.seed_mix = origins_x_wp, origins_y_wp, seed_mix_wp
    write_region = TerrainWriteRegion()
    write_region.x, write_region.y, write_region.width, write_region.height = wc0, wc1, wcwx, wcwy
    wp.launch(compute_column_fields_batched_kernel, dim=(K, sx, sy),
              inputs=[batch, t.column_fields, float(t.water_level), t.river, columns], device=region.device)
    wp.launch(fill_voxels_batched_kernel, dim=(K, sx, sy, sz),
              inputs=[batch, columns, t.density, float(t.water_level), t.caves, t.deco,
                      write_region, region], device=region.device)
    _mark("terrain_fill")

    wp.launch(derive_heightmaps_batched_kernel, dim=(K, sx, sy),
              inputs=[world_indices_wp,region, sz, hm, seabed, stone_hm], device=region.device)
    wp.launch(classify_biomes_batched_kernel, dim=(K, sx, sy), inputs=[world_indices_wp,
        seabed, int(t.water_level), t.heat, t.humid, t.heat_blend, t.humid_blend, t.forest,
        t.forest_thresh, t.woodland_id, t.woodland_ymin, t.woodland_ymax,
        t.b_heat, t.b_humid, t.b_ymin, t.b_ymax, t.b_id, t.num_biomes, t.biome_none,
        origins_x_wp, origins_y_wp, seed_mix_wp, biome_map], device=region.device)
    wp.launch(paint_biomes_batched_kernel, dim=(K, sx, sy), inputs=[world_indices_wp,
        region, sz, seabed, stone_hm, biome_map, in_river,
        t.b_node_top, t.b_depth_top, t.b_node_filler, t.b_depth_filler,
        t.b_node_dust, t.b_node_riverbed, t.b_depth_riverbed, t.biome_none], device=region.device)
    wp.launch(stone_to_limestone_batched_kernel, dim=(K, sx, sy, sz),
              inputs=[world_indices_wp,region, t.limestone_block, wc0, wc1, wcwx, wcwy], device=region.device)
    _mark("biome")
    return biome_map, hm


def stage_features_batched(region, overlay, *, workspace, world_indices_wp, origins_x_wp, origins_y_wp, seed_mix_wp,
                           biome_map, hm, tables: BatchedGenTables, tree_tables,
                           fused_flora, submerged_lut_wp, center=None, feature_center=None,
                           tree_record_in=None, tree_record_out=None, _mark=_noop_mark):
    K, sx, sy, sz = region.shape
    t = tables
    cx0, cy0, cwx, cwy = (0, 0, sx, sy) if center is None else center
    fx0, fy0, fwx, fwy = (cx0, cy0, cwx, cwy) if feature_center is None else feature_center
    seabed = workspace.seabed
    stone_hm = workspace.stone_height
    basez_rec = None
    if tree_tables.num_specs > 0:
        if tree_record_in is not None:
            basez_rec = tree_record_in
        else:
            basez_rec = (tree_record_out if tree_record_out is not None
                         else workspace.tree_record)
            basez_rec.zero_()
            wp.launch(record_trees_kernel, dim=(K, tree_tables.num_specs, sx, sy), inputs=[world_indices_wp,
                region, biome_map, hm, tree_tables.is_soil, sz,
                tree_tables.spec, tree_tables.schem,
                origins_x_wp, origins_y_wp, seed_mix_wp, basez_rec], device=region.device)
    _mark("tree_place")
    wp.launch(place_stairs_batched_kernel, dim=(K, sx, sy),
              inputs=[world_indices_wp,region, sx, sy, sz, hm, t.surface_to_stair, cx0, cy0, cwx, cwy], device=region.device)
    _mark("stairs")

    if tree_tables.num_specs > 0:
        prio = workspace.tree_priority
        prio.zero_()
        _mark("prio_zero")
        wp.launch(stamp_trees_from_record_kernel, dim=(K, tree_tables.num_specs, sx, sy), inputs=[world_indices_wp,
            basez_rec, tree_tables.spec, tree_tables.schem, tree_tables.num_specs,
            origins_x_wp, origins_y_wp, seed_mix_wp, sx, sy, sz, fx0, fy0, fwx, fwy, prio], device=region.device)
        _mark("stamp_p0")
        wp.launch(decode_tree_prio_kernel, dim=(K, fwx, fwy, sz),
                  inputs=[world_indices_wp,prio, region, fx0, fy0], device=region.device)
        _mark("stamp_p1")
    wp.launch(derive_heightmaps_batched_kernel, dim=(K, sx, sy),
              inputs=[world_indices_wp,region, sz, hm, seabed, stone_hm], device=region.device)

    ff = fused_flora
    if ff.s_num > 0:
        wp.launch(scatter_surface_fused_kernel, dim=(K, sx, sy), inputs=[world_indices_wp,
            region, sz, hm, ff.s_num, ff.s_block, ff.s_fill, ff.s_poff, ff.s_colh,
            ff.s_zmin, ff.s_zmax, ff.s_seed, ff.s_soil, origins_x_wp, origins_y_wp,
            seed_mix_wp, fx0, fy0, fwx, fwy], device=region.device)
    if ff.m_num > 0:
        wp.launch(scatter_submerged_fused_kernel, dim=(K, sx, sy), inputs=[world_indices_wp,
            region, sz, seabed, int(t.water_level), ff.m_num, ff.m_block, ff.m_fill,
            ff.m_poff, ff.m_colh, ff.m_zmin, ff.m_zmax, ff.m_seed, ff.m_soil,
            origins_x_wp, origins_y_wp, seed_mix_wp, fx0, fy0, fwx, fwy], device=region.device)
    _mark("flora")

    wp.launch(split_submerged_overlay_batched_kernel, dim=(K, fwx, fwy, sz),
              inputs=[world_indices_wp,region, overlay, submerged_lut_wp, fx0, fy0], device=region.device)
    _mark("split")


@dataclass
class FusedFloraTable:
    s_num: int          # surface species count
    s_block: object; s_fill: object; s_poff: object; s_colh: object
    s_zmin: object; s_zmax: object; s_seed: object; s_soil: object
    m_num: int          # submerged species count
    m_block: object; m_fill: object; m_poff: object; m_colh: object
    m_zmin: object; m_zmax: object; m_seed: object; m_soil: object


def pack_flora_group(group, *, world_seed: int, water_level: int):
    # Pack a list of `(catalogue_index, FloraSpec)` into the per-species device
    # arrays the fused scatter kernels consume.  The catalogue index seeds each
    # species' placement RNG, so two species never share a per-cell roll.  Shared
    # by `build_fused_flora_table` (whole catalogue) and the flora pipeline tests
    # (arbitrary spec subsets), so tests drive the exact runtime packing.
    n = len(group)
    block = np.zeros(n, np.int32); fill = np.zeros(n, np.float32)
    poff = np.zeros(n, np.int32); colh = np.zeros(n, np.int32)
    zmin = np.zeros(n, np.int32); zmax = np.zeros(n, np.int32); seed = np.zeros(n, np.int32)
    soil = np.zeros(n * 256, np.int32)
    for i, (idx, sp) in enumerate(group):
        block[i] = int(sp.block_id); fill[i] = float(sp.fill_ratio)
        poff[i] = max(1, int(sp.place_offset_y)); colh[i] = max(1, int(sp.column_height))
        zmin[i] = int(water_level) + int(sp.y_min_luanti) - 1
        zmax[i] = int(water_level) + int(sp.y_max_luanti) - 1
        seed[i] = (int(world_seed) + idx * 7919) & 0x7FFFFFFF
        for b in sp.place_on_soils:
            soil[i * 256 + int(b)] = 1
    ia = lambda a: wp.array(a, dtype=int)
    fa = lambda a: wp.array(a, dtype=float)
    return n, ia(block), fa(fill), ia(poff), ia(colh), ia(zmin), ia(zmax), ia(seed), ia(soil)


def build_fused_flora_table(*, world_seed: int, water_level: int) -> FusedFloraTable:
    from .flora import GLOBO_FLORA

    def pack(group):
        return pack_flora_group(group, world_seed=world_seed, water_level=water_level)

    surface = [(i, sp) for i, sp in enumerate(GLOBO_FLORA) if not sp.submerged]
    submerged = [(i, sp) for i, sp in enumerate(GLOBO_FLORA) if sp.submerged]
    s = pack(surface); m = pack(submerged)
    return FusedFloraTable(
        s_num=s[0], s_block=s[1], s_fill=s[2], s_poff=s[3], s_colh=s[4],
        s_zmin=s[5], s_zmax=s[6], s_seed=s[7], s_soil=s[8],
        m_num=m[0], m_block=m[1], m_fill=m[2], m_poff=m[3], m_colh=m[4],
        m_zmin=m[5], m_zmax=m[6], m_seed=m[7], m_soil=m[8])


@wp.kernel
def scatter_surface_fused_kernel(
    world_indices: wp.array(dtype=wp.int32),
    region: wp.array4d(dtype=wp.uint8),
    size_z: int,
    heightmap: wp.array3d(dtype=wp.int32),
    num_species: int,
    block_id: wp.array(dtype=int),
    fill_ratio: wp.array(dtype=float),
    place_offset: wp.array(dtype=int),
    column_height: wp.array(dtype=int),
    z_min_abs: wp.array(dtype=int),
    z_max_abs: wp.array(dtype=int),
    spec_seed: wp.array(dtype=int),
    soil: wp.array(dtype=int),       # [num_species * 256]
    origin_x: wp.array(dtype=int),
    origin_y: wp.array(dtype=int),
    seed_mix: wp.array(dtype=int),
    cx0: int,
    cy0: int,
    cwx: int,
    cwy: int,
) -> None:
    w, x, y = wp.tid()
    if world_indices[w] < 0:
        return
    if x < cx0 or x >= cx0 + cwx or y < cy0 or y >= cy0 + cwy:
        return
    h = heightmap[w, x, y]
    if h < 0 or h >= size_z:
        return
    surf = int(region[w, x, y, h])
    zb = h - 1
    backed = zb >= 0 and region[w, x, y, zb] != _AIR
    if not backed:
        return
    sm = seed_mix[w]
    cell = world_hash(origin_x[w], x, origin_y[w], y)
    for s in range(num_species):
        if h < z_min_abs[s] or h > z_max_abs[s]:
            continue
        if soil[s * 256 + surf] == 0:
            continue
        z_above = h + place_offset[s]
        if z_above < 0 or z_above >= size_z or region[w, x, y, z_above] != _AIR:
            continue
        if wp.randf(wp.rand_init(spec_seed[s] ^ sm, cell)) >= fill_ratio[s]:
            continue
        region[w, x, y, z_above] = wp.uint8(block_id[s])
        for off in range(1, column_height[s]):
            tz = z_above + off
            if tz >= size_z:
                break
            if region[w, x, y, tz] == _AIR:
                region[w, x, y, tz] = wp.uint8(block_id[s])


@wp.kernel
def scatter_submerged_fused_kernel(
    world_indices: wp.array(dtype=wp.int32),
    region: wp.array4d(dtype=wp.uint8),
    size_z: int,
    seabed: wp.array3d(dtype=wp.int32),
    water_level: int,
    num_species: int,
    block_id: wp.array(dtype=int),
    fill_ratio: wp.array(dtype=float),
    place_offset: wp.array(dtype=int),
    column_height: wp.array(dtype=int),
    z_min_abs: wp.array(dtype=int),
    z_max_abs: wp.array(dtype=int),
    spec_seed: wp.array(dtype=int),
    soil: wp.array(dtype=int),
    origin_x: wp.array(dtype=int),
    origin_y: wp.array(dtype=int),
    seed_mix: wp.array(dtype=int),
    cx0: int,
    cy0: int,
    cwx: int,
    cwy: int,
) -> None:
    w, x, y = wp.tid()
    if world_indices[w] < 0:
        return
    if x < cx0 or x >= cx0 + cwx or y < cy0 or y >= cy0 + cwy:
        return
    h = seabed[w, x, y]
    if h < 0 or h >= size_z:
        return
    sb = int(region[w, x, y, h])
    sm = seed_mix[w]
    cell = world_hash(origin_x[w], x, origin_y[w], y)
    for s in range(num_species):
        if h < z_min_abs[s] or h > z_max_abs[s]:
            continue
        if soil[s * 256 + sb] == 0:
            continue
        z_above = h + place_offset[s]
        if z_above < 0 or z_above >= size_z:
            continue
        if region[w, x, y, z_above] != _WATER:
            continue
        if z_above > water_level:
            continue
        if wp.randf(wp.rand_init(spec_seed[s] ^ sm, cell)) >= fill_ratio[s]:
            continue
        region[w, x, y, z_above] = wp.uint8(block_id[s])
        for off in range(1, column_height[s]):
            tz = z_above + off
            if tz >= size_z:
                break
            if region[w, x, y, tz] == _WATER:
                region[w, x, y, tz] = wp.uint8(block_id[s])
