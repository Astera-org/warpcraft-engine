from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_BEDROCK,
    BLOCK_COAL_ORE,
    BLOCK_DIAMOND_ORE,
    BLOCK_EMERALD_ORE,
    BLOCK_GOLD_ORE,
    BLOCK_GRAVEL,
    BLOCK_IRON_ORE,
    BLOCK_LAPIS_ORE,
    BLOCK_LAVA,
    BLOCK_REDSTONE_ORE,
    BLOCK_STONE,
    BLOCK_WATER,
)
from warpcraft.engine.grid_types import grid_coord
from warpcraft.engine.kernel_components import SlidingWindowState, WorldLayout, WorldStorage
from warpcraft.engine.persistent_edit_kernels import (
    resolve_source_block_with_overlay,
    write_resolved_window_sample,
)
from warpcraft.engine.raycast_dda import AXIS_X
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_axis_to_physical_axis_wp

from warpcraft.engine.worldgen_noise import (  # noqa: F401  (re-exported)
    NoiseField,
    cave_carved,
    eval_field_2d_seeded,
    lattice_2d,
    lattice_3d,
    value_fbm_2d,
    value_fbm_3d,
    world_hash,
)


# Block ids as kernel-visible constants.
_AIR = wp.constant(wp.uint8(BLOCK_AIR))
_STONE = wp.constant(wp.uint8(BLOCK_STONE))
_WATER = wp.constant(wp.uint8(BLOCK_WATER))
_BEDROCK = wp.constant(wp.uint8(BLOCK_BEDROCK))
_GRAVEL = wp.constant(wp.uint8(BLOCK_GRAVEL))
_LAVA = wp.constant(wp.uint8(BLOCK_LAVA))
_COAL = wp.constant(wp.uint8(BLOCK_COAL_ORE))
_IRON = wp.constant(wp.uint8(BLOCK_IRON_ORE))
_GOLD = wp.constant(wp.uint8(BLOCK_GOLD_ORE))
_REDSTONE = wp.constant(wp.uint8(BLOCK_REDSTONE_ORE))
_LAPIS = wp.constant(wp.uint8(BLOCK_LAPIS_ORE))
_EMERALD = wp.constant(wp.uint8(BLOCK_EMERALD_ORE))
_DIAMOND = wp.constant(wp.uint8(BLOCK_DIAMOND_ORE))

# Fixed slot order for the five 2D noise fields the column formula consumes.
# The host wrapper packs per-field parameters into length-5 arrays in this
# exact order, and the kernel reads them back by these indices.
_FIELD_SLOPE = wp.constant(0)
_FIELD_RIVERS = wp.constant(1)
_FIELD_HEIGHT = wp.constant(2)
_FIELD_VDEPTH = wp.constant(3)
_FIELD_VPROFILE = wp.constant(4)
NUM_COLUMN_FIELDS = 5

# Valleys terrain guards used by the batched column generator: carved river
# beds never drop below -2, and the valley profile is never divided by less
# than 1e-6.
_RIVER_FLOOR = wp.constant(-2.0)
_VPROFILE_EPS = wp.constant(1.0e-6)


@wp.struct
class DecoParams:
    enabled: int       # 0 disables all decoration (plain stone)
    margin: float      # min blocks below the surface before ores/gravel start
    floor: float       # min z, keeps decoration off the bedrock layer
    seed: int          # base seed for the decoration noise fields
    gravel_spread: float
    gravel_thresh: float
    lava_z_max: float  # lava only appears at or below this absolute z
    lava_spread: float
    lava_thresh: float
    ore_spread: float
    ore_thresh: float


@wp.func
def _ore_for_depth(z: float, sel: float) -> wp.uint8:
    if z <= 16.0:
        if sel < 0.12:
            return _DIAMOND
        if sel < 0.26:
            return _REDSTONE
        if sel < 0.40:
            return _LAPIS
        if sel < 0.50:
            return _EMERALD
        if sel < 0.64:
            return _GOLD
        if sel < 0.82:
            return _IRON
        return _COAL
    if z <= 28.0:
        if sel < 0.08:
            return _EMERALD
        if sel < 0.22:
            return _LAPIS
        if sel < 0.40:
            return _GOLD
        if sel < 0.70:
            return _IRON
        return _COAL
    if z <= 32.0:
        if sel < 0.18:
            return _LAPIS
        if sel < 0.38:
            return _GOLD
        if sel < 0.68:
            return _IRON
        return _COAL
    if z <= 48.0:
        if sel < 0.40:
            return _IRON
        return _COAL
    if z <= 63.0:
        if sel < 0.30:
            return _IRON
        return _COAL
    return _COAL


@wp.func
def _decorate_stone(x: float, y: float, z: float, dp: DecoParams, seed_mix: int) -> wp.uint8:
    seed = dp.seed ^ seed_mix
    ng = value_fbm_3d(x, y, z, 0.0, 1.0,
                       dp.gravel_spread, dp.gravel_spread, dp.gravel_spread,
                       seed + 11, 2, 0.5, 2.0)
    if ng > dp.gravel_thresh:
        return _GRAVEL

    if z <= dp.lava_z_max:
        nl = value_fbm_3d(x, y, z, 0.0, 1.0,
                           dp.lava_spread, dp.lava_spread, dp.lava_spread,
                           seed + 22, 1, 1.0, 2.0)
        if nl > dp.lava_thresh:
            return _LAVA

    no = value_fbm_3d(x, y, z, 0.0, 1.0,
                       dp.ore_spread, dp.ore_spread, dp.ore_spread,
                       seed + 33, 2, 0.5, 2.0)
    if no > dp.ore_thresh:
        state = wp.rand_init(seed + 44,
                             int(x) * 92837111 + int(y) * 689287499 + int(z) * 283923481)
        return _ore_for_depth(z, wp.randf(state))

    return _STONE


@wp.struct
class TreeSpecTable:
    biome: wp.array(dtype=int)
    offset_y: wp.array(dtype=int)
    zmin: wp.array(dtype=int)
    zmax: wp.array(dtype=int)
    center: wp.array(dtype=int)     # place_center_xy (1/0)
    randrot: wp.array(dtype=int)    # random_rotation (1/0)
    seed: wp.array(dtype=int)
    is_noise: wp.array(dtype=int)   # density from noise (1) or flat fill (0)
    fill: wp.array(dtype=float)
    n_off: wp.array(dtype=float)    # density NoiseParams (when is_noise)
    n_scale: wp.array(dtype=float)
    n_spx: wp.array(dtype=float)
    n_spy: wp.array(dtype=float)
    n_seed: wp.array(dtype=int)
    n_oct: wp.array(dtype=int)
    n_pers: wp.array(dtype=float)
    n_lac: wp.array(dtype=float)


@wp.struct
class SchematicTable:
    sx: wp.array(dtype=int)
    sy: wp.array(dtype=int)
    sz: wp.array(dtype=int)
    cell_off: wp.array(dtype=int)     # start index into cell_* arrays per variant
    cell_count: wp.array(dtype=int)   # number of non-IGNORE cells per variant
    cell_lx: wp.array(dtype=int)      # local x/y/z + block id, flat over all variants
    cell_ly: wp.array(dtype=int)
    cell_lz: wp.array(dtype=int)
    cell_block: wp.array(dtype=wp.uint8)


@dataclass(frozen=True)
class GpuCaveConfig:
    margin: float = 4.0            # min blocks below the surface before caves start
    floor: float = 2.0             # min z, keeps caves off the bedrock layer
    spaghetti_spread: float = 28.0  # tunnel winding scale (smaller = tighter)
    spaghetti_thresh: float = 0.07  # tube radius (larger = wider tunnels)
    cheese_spread: float = 40.0     # cavern size scale
    cheese_thresh: float = 0.55     # cavern rarity (larger = rarer)


@dataclass(frozen=True)
class GpuDecorationConfig:
    margin: float = 3.0           # min blocks below the surface before decoration
    floor: float = 2.0            # min z, keeps decoration off the bedrock layer
    gravel_spread: float = 12.0
    gravel_thresh: float = 0.60
    lava_z_max: float = 10.0
    lava_spread: float = 14.0
    lava_thresh: float = 0.55
    ore_spread: float = 10.0
    ore_thresh: float = 0.58


# Build the flora specs on the CURRENT Warp device (call inside a ScopedDevice).


@dataclass
class TreeTables:
    spec: "TreeSpecTable"
    schem: "SchematicTable"
    is_soil: object          # wp.array(dtype=int) [256]
    num_specs: int


# Build the tree tables on the CURRENT Warp device (call inside a ScopedDevice).
def build_tree_tables(*, world_seed: int, water_level: int) -> TreeTables:
    from warpcraft.engine.mts_schematic import rotate_schematic_z

    from .blocks import SOIL_BLOCKS
    from .decorations import make_tree_decoration_specs

    specs = make_tree_decoration_specs(int(world_seed))
    num_specs = len(specs)

    is_soil_np = np.zeros(256, dtype=np.int32)
    for b in SOIL_BLOCKS:
        is_soil_np[int(b)] = 1

    cols: dict[str, list] = {k: [] for k in (
        "biome", "offy", "zmin", "zmax", "center", "randrot", "seed",
        "is_noise", "fill", "n_off", "n_scale", "n_spx", "n_spy",
        "n_seed", "n_oct", "n_pers", "n_lac")}
    from warpcraft.engine.mts_schematic import SCHEM_IGNORE as _IGNORE
    cell_lx: list[int] = []
    cell_ly: list[int] = []
    cell_lz: list[int] = []
    cell_block: list[int] = []
    cell_off: list[int] = []
    cell_count: list[int] = []
    ssx: list[int] = []
    ssy: list[int] = []
    ssz: list[int] = []
    cur = 0
    for idx, sp in enumerate(specs):
        cols["biome"].append(int(sp.biome_id))
        cols["offy"].append(int(sp.place_offset_y))
        cols["zmin"].append(int(water_level) + int(sp.y_min_luanti) - 1)
        cols["zmax"].append(int(water_level) + int(sp.y_max_luanti) - 1)
        cols["center"].append(1 if sp.place_center_xy else 0)
        cols["randrot"].append(1 if sp.random_rotation else 0)
        cols["seed"].append((int(world_seed) + idx * 7919) & 0x7FFFFFFF)
        if sp.noise_params is not None:
            p = sp.noise_params
            cols["is_noise"].append(1)
            cols["fill"].append(0.0)
            cols["n_off"].append(float(p.offset))
            cols["n_scale"].append(float(p.scale))
            cols["n_spx"].append(float(p.spread[0]))
            cols["n_spy"].append(float(p.spread[1]))
            cols["n_seed"].append(int(p._composed_seed))
            cols["n_oct"].append(max(1, int(p.octaves)))
            cols["n_pers"].append(float(p.persistence))
            cols["n_lac"].append(float(p.lacunarity))
        else:
            cols["is_noise"].append(0)
            cols["fill"].append(float(sp.fill_ratio if sp.fill_ratio is not None else 0.0))
            cols["n_off"].append(0.0)
            cols["n_scale"].append(0.0)
            cols["n_spx"].append(1.0)
            cols["n_spy"].append(1.0)
            cols["n_seed"].append(0)
            cols["n_oct"].append(1)
            cols["n_pers"].append(0.5)
            cols["n_lac"].append(2.0)
        for r in range(4):
            b = rotate_schematic_z(sp.schematic.blocks, r)
            ssx.append(int(b.shape[0]))
            ssy.append(int(b.shape[1]))
            ssz.append(int(b.shape[2]))
            # Keep only the real (non-IGNORE) cells; the kernel iterates these
            # instead of the whole bounding box (mostly empty).
            nz = np.argwhere(b != int(_IGNORE))
            cell_off.append(cur)
            cell_count.append(int(nz.shape[0]))
            cur += int(nz.shape[0])
            if nz.shape[0] > 0:
                cell_lx.extend(nz[:, 0].tolist())
                cell_ly.extend(nz[:, 1].tolist())
                cell_lz.extend(nz[:, 2].tolist())
                cell_block.extend(b[nz[:, 0], nz[:, 1], nz[:, 2]].astype(np.int32).tolist())

    def _ia(values):
        return wp.array(np.asarray(values, dtype=np.int32), dtype=int)

    def _fa(values):
        return wp.array(np.asarray(values, dtype=np.float32), dtype=float)

    spec = TreeSpecTable()
    spec.biome = _ia(cols["biome"])
    spec.offset_y = _ia(cols["offy"])
    spec.zmin = _ia(cols["zmin"])
    spec.zmax = _ia(cols["zmax"])
    spec.center = _ia(cols["center"])
    spec.randrot = _ia(cols["randrot"])
    spec.seed = _ia(cols["seed"])
    spec.is_noise = _ia(cols["is_noise"])
    spec.fill = _fa(cols["fill"])
    spec.n_off = _fa(cols["n_off"])
    spec.n_scale = _fa(cols["n_scale"])
    spec.n_spx = _fa(cols["n_spx"])
    spec.n_spy = _fa(cols["n_spy"])
    spec.n_seed = _ia(cols["n_seed"])
    spec.n_oct = _ia(cols["n_oct"])
    spec.n_pers = _fa(cols["n_pers"])
    spec.n_lac = _fa(cols["n_lac"])

    schem = SchematicTable()
    schem.sx = _ia(ssx)
    schem.sy = _ia(ssy)
    schem.sz = _ia(ssz)
    schem.cell_off = _ia(cell_off)
    schem.cell_count = _ia(cell_count)
    schem.cell_lx = _ia(cell_lx)
    schem.cell_ly = _ia(cell_ly)
    schem.cell_lz = _ia(cell_lz)
    schem.cell_block = wp.array(np.asarray(cell_block, dtype=np.uint8), dtype=wp.uint8)

    return TreeTables(spec=spec, schem=schem, is_soil=_ia(is_soil_np), num_specs=num_specs)


@wp.kernel
def write_strip_batched_kernel(
    region: wp.array4d(dtype=wp.uint8),     # [K, RX, RY, sz] haloed regions
    halo: int,
    world_idx: wp.array(dtype=wp.int32),    # [K]
    axis: int,
    dx_page: wp.array(dtype=wp.int32),      # [K]
    dy_page: wp.array(dtype=wp.int32),      # [K]
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
) -> None:
    k, su, sv, z = wp.tid()
    world = int(world_idx[k])
    if world < 0:
        return
    local_x = su
    local_y = sv
    if axis == AXIS_X:
        if dx_page[k] > 0:
            local_x = geometry.window_x - WINDOW_PAGE_SIZE_XY + su
    else:
        if dy_page[k] > 0:
            local_y = geometry.window_y - WINDOW_PAGE_SIZE_XY + sv

    source_local_x = sliding.window_origin_x[world] + local_x - geometry.source_origin_x
    source_local_y = sliding.window_origin_y[world] + local_y - geometry.source_origin_y
    source_local_z = geometry.source_window_z_start + z
    source_coord = grid_coord(source_local_x, source_local_y, source_local_z)
    blk = int(region[k, halo + su, halo + sv, z])
    resolved = resolve_source_block_with_overlay(storage, world, source_coord, blk)
    write_resolved_window_sample(storage, sliding, geometry, world, grid_coord(local_x, local_y, z), resolved)


@wp.kernel
def gather_strip_fused_kernel(
    storage_vox: wp.array4d(dtype=wp.uint8),   # [N, Sx, Sy, Z] ring storage
    store_hm: wp.array3d(dtype=wp.int32),      # [N, Sx, Sy]
    store_bi: wp.array3d(dtype=wp.uint8),      # [N, Sx, Sy]
    world_idx: wp.array(dtype=int),            # [K]
    lox: wp.array(dtype=int),                  # [K]
    loy: wp.array(dtype=int),                  # [K]
    ring_px: wp.array(dtype=int),              # [N]
    ring_py: wp.array(dtype=int),              # [N]
    out_vox: wp.array4d(dtype=wp.uint8),       # [K, rx, ry, Z]
    out_hm: wp.array3d(dtype=wp.int32),        # [K, rx, ry]
    out_bi: wp.array3d(dtype=wp.uint8),        # [K, rx, ry]
) -> None:
    # z stays a parallel launch axis (coalesced voxel copy); the 2D heightmap +
    # biome are written once per column on the z==0 thread.
    k, su, sv, z = wp.tid()
    w = world_idx[k]
    if w < 0:
        return
    px = page_ring_local_axis_to_physical_axis_wp(
        lox[k] + su, ring_px[w], storage_vox.shape[1], WINDOW_PAGE_SIZE_XY)
    py = page_ring_local_axis_to_physical_axis_wp(
        loy[k] + sv, ring_py[w], storage_vox.shape[2], WINDOW_PAGE_SIZE_XY)
    out_vox[k, su, sv, z] = storage_vox[w, px, py, z]
    if z == 0:
        out_hm[k, su, sv] = store_hm[w, px, py]
        out_bi[k, su, sv] = store_bi[w, px, py]


@wp.kernel
def scatter_frontier_fused_kernel(
    src_vox: wp.array4d(dtype=wp.uint8),       # [K, fx, fy, Z] frontier
    src_hm: wp.array3d(dtype=wp.int32),        # [K, fx, fy]
    src_bi: wp.array3d(dtype=wp.uint8),        # [K, fx, fy]
    world_idx: wp.array(dtype=int),
    lox: wp.array(dtype=int),
    loy: wp.array(dtype=int),
    ring_px: wp.array(dtype=int),
    ring_py: wp.array(dtype=int),
    storage_vox: wp.array4d(dtype=wp.uint8),   # [N, Sx, Sy, Z] out
    store_hm: wp.array3d(dtype=wp.int32),      # [N, Sx, Sy] out
    store_bi: wp.array3d(dtype=wp.uint8),      # [N, Sx, Sy] out
) -> None:
    # z stays a parallel launch axis; hm/biome written on the z==0 thread.
    k, fu, fv, z = wp.tid()
    w = world_idx[k]
    if w < 0:
        return
    px = page_ring_local_axis_to_physical_axis_wp(
        lox[k] + fu, ring_px[w], storage_vox.shape[1], WINDOW_PAGE_SIZE_XY)
    py = page_ring_local_axis_to_physical_axis_wp(
        loy[k] + fv, ring_py[w], storage_vox.shape[2], WINDOW_PAGE_SIZE_XY)
    storage_vox[w, px, py, z] = src_vox[k, fu, fv, z]
    if z == 0:
        store_hm[w, px, py] = src_hm[k, fu, fv]
        store_bi[w, px, py] = src_bi[k, fu, fv]
