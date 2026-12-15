from __future__ import annotations

import numpy as np
import warp as wp
from warpcraft.engine.selected_cells import SelectedCellWork, selected_cell, selected_cell_count

from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_BEDROCK,
    BLOCK_CACTUS,
    BLOCK_COAL_ORE,
    BLOCK_DIAMOND_ORE,
    BLOCK_EMERALD_ORE,
    BLOCK_GOLD_ORE,
    BLOCK_GRASS,
    BLOCK_HUGE_BROWN_MUSHROOM_CAP,
    BLOCK_IRON_ORE,
    BLOCK_LAPIS_ORE,
    BLOCK_LAVA,
    BLOCK_MYCELIUM,
    BLOCK_PODZOL,
    BLOCK_SNOW,
    BLOCK_REDSTONE_ORE,
    BLOCK_SAND,
    BLOCK_SNOW_LAYER,
    BLOCK_STONE,
    BLOCK_WATER,
)
from warpcraft.engine.worldgen_noise import value_fbm_2d, value_fbm_3d

_AIR = wp.constant(wp.uint8(BLOCK_AIR))
_BEDROCK = wp.constant(wp.uint8(BLOCK_BEDROCK))
_STONE = wp.constant(wp.uint8(BLOCK_STONE))

_HEIGHT_SEED = wp.constant(20260629)
_TEMP_SEED = wp.constant(11400714)
_MOIST_SEED = wp.constant(40503019)
_RARE_SEED = wp.constant(73856093)

from warpcraft.env.diamond.biomes import BIOME_SCALE as _BIOME_SCALE_PY  # noqa: E402
_BIOME_SCALE = wp.constant(float(_BIOME_SCALE_PY))

_BLEND_RADIUS_PY = 6
_BLEND_RADIUS = wp.constant(_BLEND_RADIUS_PY)

_TREE_HALO_PY = 3
_TREE_SPACING_PY = 4
_TREE_SPACING = wp.constant(_TREE_SPACING_PY)
_TREE_HALO = wp.constant(_TREE_HALO_PY)
_RAW_HALO_PY = _TREE_HALO_PY + _BLEND_RADIUS_PY
_RAW_HALO = wp.constant(_RAW_HALO_PY)
_DIAMOND_FILL_Z_TILE = 4


def _tree_record_cell_dim(hwx: int, hwy: int) -> tuple[int, int]:
    ncx = hwx // _TREE_SPACING_PY + 2
    ncy = hwy // _TREE_SPACING_PY + 2
    return ncx, ncy
_TREE_SEED = wp.constant(2246822519)
_TREE_SPRUCE = wp.constant(3)
_TREE_MUSHROOM_RED = wp.constant(7)
_TREE_MUSHROOM_BROWN = wp.constant(8)

_MAX_VEG_PY = 4
_MAX_VEG = wp.constant(_MAX_VEG_PY)
_VEG_SEED = wp.constant(374761393)
_CACTUS = wp.constant(wp.uint8(BLOCK_CACTUS))
_SAND = wp.constant(wp.uint8(BLOCK_SAND))

_SNOW_LAYER = wp.constant(wp.uint8(BLOCK_SNOW_LAYER))

_COAL = wp.constant(wp.uint8(BLOCK_COAL_ORE))
_IRON = wp.constant(wp.uint8(BLOCK_IRON_ORE))
_GOLD = wp.constant(wp.uint8(BLOCK_GOLD_ORE))
_REDSTONE = wp.constant(wp.uint8(BLOCK_REDSTONE_ORE))
_LAPIS = wp.constant(wp.uint8(BLOCK_LAPIS_ORE))
_DIAMOND = wp.constant(wp.uint8(BLOCK_DIAMOND_ORE))

_CAVE_SEED = wp.constant(916971519)
_CAVE_FLOOR = wp.constant(5)
_CAVE_SPAG_SPREAD = wp.constant(28.0)
_CAVE_SPAG_THRESH = wp.constant(0.07)
_CAVE_CHEESE_SPREAD = wp.constant(40.0)
_CAVE_CHEESE_THRESH = wp.constant(0.55)
_CHEESE_MIN_DEPTH = wp.constant(12)
_CAVE_SURFACE_MARGIN = wp.constant(4)

_ORE_SEED = wp.constant(283923481)
_ORE_SPREAD = wp.constant(10.0)
_ORE_THRESH = wp.constant(0.58)

_EMERALD = wp.constant(wp.uint8(BLOCK_EMERALD_ORE))
_EMERALD_SEED = wp.constant(198491317)
_EMERALD_Z_MIN = wp.constant(4)
_EMERALD_Z_SPAN = wp.constant(28)           # z in [4, 31]
_EMERALD_CHANCE = wp.constant(5.5 / 256.0)

_CLAY_BAND_LEN_PY = 12
_CLAY_BAND_LEN = wp.constant(_CLAY_BAND_LEN_PY)

_LAVA = wp.constant(wp.uint8(BLOCK_LAVA))
_LAVA_Z_MAX = wp.constant(10)
_WATER = wp.constant(wp.uint8(BLOCK_WATER))

_RIVER_SEED = wp.constant(515871931)
_RIVER_SPREAD = wp.constant(70.0)
_RIVER_WIDTH = wp.constant(0.06)
_RIVER_DEPTH = wp.constant(2.0)
_RIVER_REACH = wp.constant(2)
_LAKE_SEED = wp.constant(286097199)
_LAKE_SPREAD = wp.constant(55.0)
_LAKE_THRESH = wp.constant(0.55)
_LAKE_DEPTH = wp.constant(3.0)
_LAKE_REACH = wp.constant(2)
_WATERBED = wp.constant(wp.uint8(BLOCK_SAND))
_WATER_SEAL = wp.constant(4)

_MOB_CHUNK = wp.constant(16)
_MOB_PACK_CHANCE = wp.constant(0.10)
_MOB_PACK_RADIUS = wp.constant(5)
_MOB_SEED = wp.constant(610839793)
_MOB_MAX_PASSIVE_PER_BIOME_PY = 6
_MOB_MAX_PASSIVE_PER_BIOME = wp.constant(_MOB_MAX_PASSIVE_PER_BIOME_PY)

_MOB_FLOOR_RABBIT = wp.constant(1)
_MOB_FLOOR_MYCELIUM = wp.constant(2)
_MOB_FLOOR_WOLF = wp.constant(3)
_MOB_GRASS = wp.constant(wp.uint8(BLOCK_GRASS))
_MOB_SANDB = wp.constant(wp.uint8(BLOCK_SAND))
_MOB_SNOWB = wp.constant(wp.uint8(BLOCK_SNOW))
_MOB_MYCELIUMB = wp.constant(wp.uint8(BLOCK_MYCELIUM))
_MOB_PODZOLB = wp.constant(wp.uint8(BLOCK_PODZOL))


@wp.struct
class DiamondPassiveMobTables:
    biome_species: wp.array(dtype=int)
    biome_species_count: wp.array(dtype=int)
    floor_rule: wp.array(dtype=int)
    rate: wp.array(dtype=float)
    pack_size: wp.array(dtype=int)
    hp: wp.array(dtype=float)


@wp.func
def _mob_floor_accepts(rule: int, surface_block: wp.uint8) -> bool:
    if rule == _MOB_FLOOR_MYCELIUM:
        return surface_block == _MOB_MYCELIUMB
    # Mirrors world_gen._surface_block_accepts_species: the taigas' snow
    # layer and podzol count for rabbits and wolves.
    if rule == _MOB_FLOOR_RABBIT:
        return (surface_block == _MOB_GRASS
                or surface_block == _MOB_SANDB
                or surface_block == _MOB_SNOWB
                or surface_block == _SNOW_LAYER
                or surface_block == _MOB_PODZOLB)
    if rule == _MOB_FLOOR_WOLF:
        return (surface_block == _MOB_GRASS
                or surface_block == _SNOW_LAYER
                or surface_block == _MOB_PODZOLB)
    return surface_block == _MOB_GRASS


@wp.struct
class DiamondBiomeTables:
    num_biomes: int
    climate_id: wp.array(dtype=int)
    height_offset: wp.array(dtype=float)
    amplitude: wp.array(dtype=float)
    surface: wp.array(dtype=wp.uint8)
    subsurface: wp.array(dtype=wp.uint8)
    filler: wp.array(dtype=wp.uint8)

    tree_type: wp.array(dtype=int)
    tree_density: wp.array(dtype=float)
    tree_h_min: wp.array(dtype=int)
    tree_h_max: wp.array(dtype=int)
    tree_log: wp.array(dtype=wp.uint8)
    tree_leaf: wp.array(dtype=wp.uint8)

    veg_count: wp.array(dtype=int)
    veg_block: wp.array(dtype=wp.uint8)
    veg_density: wp.array(dtype=float)

    temp_thresh: wp.array(dtype=float)
    moist_thresh: wp.array(dtype=float)

    num_rare: int
    rare_base: wp.array(dtype=int)
    rare_id: wp.array(dtype=int)
    rare_chance: wp.array(dtype=float)

    mesa_id: int
    extreme_hills_id: int
    clay_bands: wp.array(dtype=wp.uint8)


@wp.func
def _climate_bucket(value: float, thresh: wp.array(dtype=float)) -> int:
    b = int(0)
    if value >= thresh[0]:
        b = 1
    if value >= thresh[1]:
        b = 2
    if value >= thresh[2]:
        b = 3
    return b


@wp.func
def _diamond_biome_at(wx: float, wy: float, seed_mix: int, bt: DiamondBiomeTables) -> int:
    temp = value_fbm_2d(wx, wy, 0.0, 1.0, _BIOME_SCALE, _BIOME_SCALE,
                         _TEMP_SEED ^ seed_mix, 3, 0.5, 2.0)
    moist = value_fbm_2d(wx, wy, 0.0, 1.0, _BIOME_SCALE, _BIOME_SCALE,
                          _MOIST_SEED ^ seed_mix, 3, 0.5, 2.0)
    tb = _climate_bucket(temp, bt.temp_thresh)
    mb = _climate_bucket(moist, bt.moist_thresh)
    biome = bt.climate_id[tb * 4 + mb]
    for r in range(bt.num_rare):
        if biome == bt.rare_base[r]:
            state = wp.rand_init(_RARE_SEED ^ seed_mix,
                                 int(wx) * 92837111 + int(wy) * 689287499)
            if wp.randf(state) < bt.rare_chance[r]:
                biome = bt.rare_id[r]
    return biome


@wp.func
def _diamond_raw_height_from_biome(
    wx: float,
    wy: float,
    biome: int,
    base_height: float,
    amplitude: float,
    seed_mix: int,
    bt: DiamondBiomeTables,
) -> float:
    boff = base_height + base_height * bt.height_offset[biome]
    bamp = amplitude * bt.amplitude[biome]
    return value_fbm_2d(wx, wy, boff, bamp, 32.0, 32.0, _HEIGHT_SEED ^ seed_mix, 4, 0.5, 2.0)


@wp.func
def _diamond_blended_height(
    wx: float,
    wy: float,
    base_height: float,
    amplitude: float,
    seed_mix: int,
    max_surface_z: int,
    bt: DiamondBiomeTables,
) -> int:
    acc = float(0.0)
    cnt = float(0.0)
    for dx in range(-_BLEND_RADIUS, _BLEND_RADIUS + 1):
        for dy in range(-_BLEND_RADIUS, _BLEND_RADIUS + 1):
            nx = wx + float(dx)
            ny = wy + float(dy)
            b = _diamond_biome_at(nx, ny, seed_mix, bt)
            acc += _diamond_raw_height_from_biome(nx, ny, b, base_height, amplitude, seed_mix, bt)
            cnt += 1.0
    hi = int(wp.floor(acc / cnt + 0.5))
    if hi < 4:
        hi = 4
    if hi > max_surface_z:
        hi = max_surface_z
    return hi


@wp.func
def _diamond_blend_height_from_raw(
    raw_h: wp.array3d(dtype=wp.float32),
    world: int,
    rx: int,
    ry: int,
    max_surface_z: int,
) -> int:
    # Sum in the exact same (dx, dy) order as `_diamond_blended_height` so
    # float32 rounding at half-integer boundaries stays bit-identical.
    acc = float(0.0)
    for dx in range(-_BLEND_RADIUS, _BLEND_RADIUS + 1):
        for dy in range(-_BLEND_RADIUS, _BLEND_RADIUS + 1):
            acc += raw_h[world, rx + dx, ry + dy]
    hi = int(wp.floor(acc / 169.0 + 0.5))
    if hi < 4:
        hi = 4
    if hi > max_surface_z:
        hi = max_surface_z
    return hi


@wp.func
def _diamond_ore_for_depth(z: int, sel: float) -> wp.uint8:
    if z <= 16:
        if sel < 0.12:
            return _DIAMOND
        if sel < 0.26:
            return _REDSTONE
        if sel < 0.40:
            return _LAPIS
        if sel < 0.58:
            return _GOLD
        if sel < 0.80:
            return _IRON
        return _COAL
    if z <= 32:
        if sel < 0.20:
            return _GOLD
        if sel < 0.55:
            return _IRON
        return _COAL
    if z <= 64:
        if sel < 0.40:
            return _IRON
        return _COAL
    return _COAL


@wp.func
def _diamond_carved_surface(wx: float, wy: float, h: int, water_level: int, seed_mix: int) -> int:
    he = h
    if h <= water_level + _RIVER_REACH:
        rn = value_fbm_2d(wx, wy, 0.0, 1.0, _RIVER_SPREAD, _RIVER_SPREAD,
                           _RIVER_SEED ^ seed_mix, 3, 0.5, 2.0)
        a = wp.abs(rn)
        if a < _RIVER_WIDTH:
            tr = a / _RIVER_WIDTH
            floor = water_level - int(_RIVER_DEPTH * wp.sqrt(wp.max(0.0, 1.0 - tr * tr)) + 0.5)
            if floor < he:
                he = floor
    if h <= water_level + _LAKE_REACH:
        ln = value_fbm_2d(wx, wy, 0.0, 1.0, _LAKE_SPREAD, _LAKE_SPREAD,
                           _LAKE_SEED ^ seed_mix, 2, 0.5, 2.0)
        if ln > _LAKE_THRESH:
            tl = (ln - _LAKE_THRESH) / (1.0 - _LAKE_THRESH)
            floor = water_level - int(_LAKE_DEPTH * tl + 0.5)
            if floor < he:
                he = floor
    return he


@wp.func
def _diamond_cave_solid_carved(wx: float, wy: float, wz: float, h: int, seed_mix: int) -> bool:
    s = _CAVE_SEED ^ seed_mix
    na = value_fbm_3d(wx, wy, wz, 0.0, 1.0, _CAVE_SPAG_SPREAD, _CAVE_SPAG_SPREAD,
                       _CAVE_SPAG_SPREAD, s + 101, 2, 0.5, 2.0)
    if wp.abs(na) < _CAVE_SPAG_THRESH:
        nb = value_fbm_3d(wx, wy, wz, 0.0, 1.0, _CAVE_SPAG_SPREAD, _CAVE_SPAG_SPREAD,
                           _CAVE_SPAG_SPREAD, s + 202, 2, 0.5, 2.0)
        if wp.abs(nb) < _CAVE_SPAG_THRESH:
            return True
    if wz < float(h - _CHEESE_MIN_DEPTH):
        nc = value_fbm_3d(wx, wy, wz, 0.0, 1.0, _CAVE_CHEESE_SPREAD, _CAVE_CHEESE_SPREAD,
                           _CAVE_CHEESE_SPREAD, s + 303, 1, 1.0, 2.0)
        if nc > _CAVE_CHEESE_THRESH:
            return True
    return False


@wp.func
def _diamond_cave_carved_at(wx: int, wy: int, wz: int, h: int, seed_mix: int) -> bool:
    if wz < _CAVE_FLOOR or wz > h:
        return False
    if not _diamond_cave_solid_carved(float(wx), float(wy), float(wz), h, seed_mix):
        return False
    if wz > h - _CAVE_SURFACE_MARGIN:
        if not _diamond_cave_solid_carved(float(wx), float(wy), float(h - _CAVE_SURFACE_MARGIN), h, seed_mix):
            return False
        return _diamond_cave_solid_carved(float(wx), float(wy), float(h), h, seed_mix)
    return True


@wp.func
def _diamond_block(
    wx: int,
    wy: int,
    wz: int,
    he: int,
    biome: int,
    seed_mix: int,
    water_level: int,
    bt: DiamondBiomeTables,
) -> wp.uint8:
    if wz == 0:
        return _BEDROCK
    if wz >= 1 and wz <= 4:
        offset = wx * 73856093 + wy * 19349663 + wz * 83492791
        bstate = wp.rand_init(_HEIGHT_SEED ^ seed_mix, offset)
        if wp.randf(bstate) < (5.0 - float(wz)) / 5.0:
            return _BEDROCK

    if wz > he:
        if wz <= _LAVA_Z_MAX:
            return _LAVA
        if wz <= water_level:
            return _WATER
        return _AIR

    underwater = he < water_level
    blk = _AIR
    if wz == he:
        blk = _WATERBED if underwater else bt.surface[biome]
    elif wz >= he - 2:
        blk = _WATERBED if underwater else bt.subsurface[biome]
    else:
        if biome == bt.mesa_id:
            blk = bt.clay_bands[wz % _CLAY_BAND_LEN]
        else:
            blk = bt.filler[biome]

    # Check caves before ore/emerald 3D noise: carved cells become air/lava
    # regardless of which stone or ore sat there.
    cave_ceiling = he
    if underwater:
        cave_ceiling = he - _WATER_SEAL
    if blk != _AIR and _diamond_cave_carved_at(wx, wy, wz, cave_ceiling, seed_mix):
        if wz <= _LAVA_Z_MAX:
            return _LAVA
        return _AIR

    if blk == _STONE and wz >= _CAVE_FLOOR and wz < he:
        no = value_fbm_3d(float(wx), float(wy), float(wz), 0.0, 1.0,
                           _ORE_SPREAD, _ORE_SPREAD, _ORE_SPREAD,
                           _ORE_SEED ^ seed_mix, 2, 0.5, 2.0)
        if no > _ORE_THRESH:
            ostate = wp.rand_init(_ORE_SEED ^ seed_mix,
                                  wx * 92837111 + wy * 689287499 + wz * 283923481)
            blk = _diamond_ore_for_depth(wz, wp.randf(ostate))

    if biome == bt.extreme_hills_id and blk == _STONE and wz >= _EMERALD_Z_MIN:
        estate = wp.rand_init(_EMERALD_SEED ^ seed_mix,
                              wx * 374761393 + wy * 668265263)
        if wp.randf(estate) < _EMERALD_CHANCE:
            ez = _EMERALD_Z_MIN + int(wp.randf(estate) * float(_EMERALD_Z_SPAN))
            if wz == ez:
                blk = _EMERALD

    if blk == _AIR and wz <= _LAVA_Z_MAX:
        return _LAVA
    return blk


@wp.struct
class _CellTree:
    present: int
    tx: int
    ty: int
    ttop: int
    tbase: int
    ttype: int


@wp.func
def _diamond_cell_tree(
    cellx: int,
    celly: int,
    seed_mix: int,
    base_height: float,
    amplitude: float,
    max_surface_z: int,
    water_level: int,
    bt: DiamondBiomeTables,
) -> _CellTree:
    ct = _CellTree()
    ct.present = 0
    ct.tx = 0
    ct.ty = 0
    ct.ttop = 0
    ct.tbase = 0
    ct.ttype = 0

    state = wp.rand_init(_TREE_SEED ^ seed_mix, cellx * 73856093 + celly * 19349663)
    jx = cellx * _TREE_SPACING + int(wp.randf(state) * float(_TREE_SPACING))
    jy = celly * _TREE_SPACING + int(wp.randf(state) * float(_TREE_SPACING))
    biome = _diamond_biome_at(float(jx), float(jy), seed_mix, bt)
    ttype = bt.tree_type[biome]
    if ttype == 0:
        return ct
    pcell = bt.tree_density[biome] * float(_TREE_SPACING * _TREE_SPACING)
    if pcell > 1.0:
        pcell = 1.0
    if wp.randf(state) >= pcell:
        return ct
    hmin = bt.tree_h_min[biome]
    hmax = bt.tree_h_max[biome]
    trunk_h = hmin + int(wp.randf(state) * float(hmax - hmin + 1))
    surface_z = _diamond_blended_height(float(jx), float(jy), base_height, amplitude,
                                        seed_mix, max_surface_z, bt)

    he_col = _diamond_carved_surface(float(jx), float(jy), surface_z, water_level, seed_mix)
    if he_col < water_level or he_col < surface_z:
        return ct
    if _diamond_cave_carved_at(jx, jy, surface_z, surface_z, seed_mix):
        return ct

    base = surface_z + 1
    if bt.surface[biome] == _SNOW_LAYER:
        base = surface_z

    if ttype == _TREE_MUSHROOM_RED and wp.randf(state) < 0.5:
        ttype = int(_TREE_MUSHROOM_BROWN)
    ct.present = 1
    ct.tx = jx
    ct.ty = jy
    ct.tbase = base
    ct.ttop = base + trunk_h - 1
    ct.ttype = ttype
    return ct


@wp.func
def _diamond_floor_div(a: int, b: int) -> int:
    return int(wp.floor(float(a) / float(b)))


@wp.func
def _diamond_tree_stamp(
    rec_top: wp.array(dtype=wp.int32, ndim=3),
    rec_base: wp.array(dtype=wp.int32, ndim=3),
    rec_type: wp.array(dtype=wp.uint8, ndim=3),
    k: int,
    ci: int,
    cj: int,
    wz: int,
    bt: DiamondBiomeTables,
) -> int:
    out = int(0)
    for dx in range(-_TREE_HALO, _TREE_HALO + 1):
        for dy in range(-_TREE_HALO, _TREE_HALO + 1):
            ttop = rec_top[k, ci + dx, cj + dy]
            if ttop < 0:
                continue
            ttype = int(rec_type[k, ci + dx, cj + dy])
            tbase2 = rec_base[k, ci + dx, cj + dy]
            trunk_h = ttop - tbase2 + 1

            if dx == 0 and dy == 0 and wz >= tbase2 and wz <= ttop:
                out = int(bt.tree_log[ttype])
            r2 = dx * dx + dy * dy
            is_leaf = int(0)
            if ttype == _TREE_SPRUCE:
                dz = ttop - wz
                if dz >= -1 and dz <= trunk_h // 2:
                    r = dz
                    if r < 1:
                        r = 1
                    if r > 3:
                        r = 3
                    if r2 <= r * r + 1:
                        is_leaf = 1
            elif ttype == _TREE_MUSHROOM_RED:
                if r2 <= 3 * 3 + 1:
                    if wz == ttop + 1:
                        is_leaf = 1
                    if wz == ttop and (wp.abs(dx) >= 2 or wp.abs(dy) >= 2):
                        is_leaf = 1
            elif ttype == _TREE_MUSHROOM_BROWN:
                if r2 <= 2 * 2 + 1 and wz == ttop + 1:
                    is_leaf = 1
            else:
                cr = 2
                if trunk_h >= 8:
                    cr = 3
                ddz = wz - ttop
                if r2 + ddz * ddz <= cr * cr + 1:
                    is_leaf = 1
            if is_leaf == 1 and out == 0:
                out = int(bt.tree_leaf[ttype])
    return out


@wp.func
def _diamond_column_tree_z_bounds(
    rec_top: wp.array(dtype=wp.int32, ndim=3),
    rec_base: wp.array(dtype=wp.int32, ndim=3),
    k: int,
    ci: int,
    cj: int,
) -> wp.vec2i:
    z_min = int(1 << 30)
    z_max = int(-1)
    for dx in range(-_TREE_HALO, _TREE_HALO + 1):
        for dy in range(-_TREE_HALO, _TREE_HALO + 1):
            ttop = rec_top[k, ci + dx, cj + dy]
            if ttop < 0:
                continue
            tbase = rec_base[k, ci + dx, cj + dy]
            lo = wp.min(tbase, ttop - 3)
            hi = ttop + 3
            if lo < z_min:
                z_min = lo
            if hi > z_max:
                z_max = hi
    return wp.vec2i(z_min, z_max)


@wp.func
def _diamond_column_vegetation(
    wx: int,
    wy: int,
    h: int,
    he: int,
    biome: int,
    surface_block: wp.uint8,
    seed_mix: int,
    water_level: int,
    bt: DiamondBiomeTables,
) -> wp.vec3i:
    # Resolve a column's vegetation once instead of re-evaluating 3D caves and
    # 2D rivers on every sky cell above the surface. Returns (block, z_min, z_max).
    n = bt.veg_count[biome]
    if n == 0 or he < water_level or he < h:
        return wp.vec3i(0, 0, -1)
    if _diamond_cave_carved_at(wx, wy, h, h, seed_mix):
        return wp.vec3i(0, 0, -1)
    state = wp.rand_init(_VEG_SEED ^ seed_mix, wx * 92837111 + wy * 689287499)
    chosen = int(0)
    for slot in range(n):
        density = bt.veg_density[biome * _MAX_VEG + slot]
        if chosen == 0 and wp.randf(state) < density:
            chosen = int(bt.veg_block[biome * _MAX_VEG + slot])
    if chosen == 0:
        return wp.vec3i(0, 0, -1)
    if chosen == int(_CACTUS):
        if surface_block != _SAND:
            return wp.vec3i(0, 0, -1)
        cactus_h = 1 + int(wp.randf(state) * 3.0)
        return wp.vec3i(chosen, h + 1, h + cactus_h)
    base_z = h if surface_block == _SNOW_LAYER else h + 1
    return wp.vec3i(chosen, base_z, base_z)


@wp.func
def _diamond_vegetation_block(
    wx: int,
    wy: int,
    wz: int,
    h: int,
    biome: int,
    surface_block: wp.uint8,
    seed_mix: int,
    water_level: int,
    bt: DiamondBiomeTables,
) -> int:
    base_z = h + 1
    if surface_block == _SNOW_LAYER:
        base_z = h
    if wz < base_z or wz > h + 3:
        return 0
    he_col = _diamond_carved_surface(float(wx), float(wy), h, water_level, seed_mix)
    veg = _diamond_column_vegetation(wx, wy, h, he_col, biome, surface_block, seed_mix, water_level, bt)
    if veg[0] != 0 and wz >= veg[1] and wz <= veg[2]:
        return veg[0]
    return 0


@wp.struct
class DiamondGenScratch:
    raw_height: wp.array3d(dtype=wp.float32)
    raw_biome: wp.array3d(dtype=wp.uint8)
    blended_height: wp.array3d(dtype=wp.int32)
    tree_top: wp.array3d(dtype=wp.int32)
    tree_base: wp.array3d(dtype=wp.int32)
    tree_type: wp.array3d(dtype=wp.uint8)


@wp.func
def _diamond_cell_tree_from_cached(
    cellx: int,
    celly: int,
    ox: int,
    oy: int,
    li_min: int,
    li_max: int,
    lj_min: int,
    lj_max: int,
    world: int,
    sm: int,
    water_level: int,
    bt: DiamondBiomeTables,
    raw_biome: wp.array3d(dtype=wp.uint8),
    blended_height: wp.array3d(dtype=wp.int32),
) -> _CellTree:
    ct = _CellTree()
    ct.present = 0
    ct.tx = 0
    ct.ty = 0
    ct.ttop = 0
    ct.tbase = 0
    ct.ttype = 0

    state = wp.rand_init(_TREE_SEED ^ sm, cellx * 73856093 + celly * 19349663)
    jx = cellx * _TREE_SPACING + int(wp.randf(state) * float(_TREE_SPACING))
    jy = celly * _TREE_SPACING + int(wp.randf(state) * float(_TREE_SPACING))
    li = jx - ox
    lj = jy - oy
    if li < li_min or li >= li_max or lj < lj_min or lj >= lj_max:
        return ct
    biome = int(raw_biome[world, li + _BLEND_RADIUS, lj + _BLEND_RADIUS])
    ttype = bt.tree_type[biome]
    if ttype == 0:
        return ct
    pcell = bt.tree_density[biome] * float(_TREE_SPACING * _TREE_SPACING)
    if pcell > 1.0:
        pcell = 1.0
    if wp.randf(state) >= pcell:
        return ct
    hmin = bt.tree_h_min[biome]
    hmax = bt.tree_h_max[biome]
    trunk_h = hmin + int(wp.randf(state) * float(hmax - hmin + 1))
    surface_z = blended_height[world, li, lj]

    he_col = _diamond_carved_surface(float(jx), float(jy), surface_z, water_level, sm)
    if he_col < water_level or he_col < surface_z:
        return ct
    if _diamond_cave_carved_at(jx, jy, surface_z, surface_z, sm):
        return ct

    base = surface_z + 1
    if bt.surface[biome] == _SNOW_LAYER:
        base = surface_z

    if ttype == _TREE_MUSHROOM_RED and wp.randf(state) < 0.5:
        ttype = int(_TREE_MUSHROOM_BROWN)
    ct.present = 1
    ct.tx = jx
    ct.ty = jy
    ct.tbase = base
    ct.ttop = base + trunk_h - 1
    ct.ttype = ttype
    return ct


@wp.kernel
def compute_raw_columns_batched_kernel(
    origin_x: wp.array(dtype=int),
    origin_y: wp.array(dtype=int),
    seed_mix: wp.array(dtype=int),
    raw_halo: int,
    base_height: float,
    amplitude: float,
    bt: DiamondBiomeTables,
    raw_h_out: wp.array3d(dtype=wp.float32),
    raw_biome_out: wp.array3d(dtype=wp.uint8),
) -> None:
    k, rx, ry = wp.tid()
    wx = float(origin_x[k] + rx - raw_halo)
    wy = float(origin_y[k] + ry - raw_halo)
    sm = seed_mix[k]
    b = _diamond_biome_at(wx, wy, sm, bt)
    raw_biome_out[k, rx, ry] = wp.uint8(b)
    raw_h_out[k, rx, ry] = _diamond_raw_height_from_biome(wx, wy, b, base_height, amplitude, sm, bt)


@wp.kernel
def blend_heightmap_batched_kernel(
    raw_h: wp.array3d(dtype=wp.float32),
    max_surface_z: int,
    blended_out: wp.array3d(dtype=wp.int32),
) -> None:
    k, bx, by = wp.tid()
    blended_out[k, bx, by] = _diamond_blend_height_from_raw(
        raw_h, k, bx + _BLEND_RADIUS, by + _BLEND_RADIUS, max_surface_z)


@wp.kernel
def diamond_tree_record_cached_kernel(
    origin_x: wp.array(dtype=int),
    origin_y: wp.array(dtype=int),
    seed_mix: wp.array(dtype=int),
    halo: int,
    water_level: int,
    bt: DiamondBiomeTables,
    raw_biome: wp.array3d(dtype=wp.uint8),
    blended_height: wp.array3d(dtype=wp.int32),
    rec_top: wp.array(dtype=wp.int32, ndim=3),
    rec_base: wp.array(dtype=wp.int32, ndim=3),
    rec_type: wp.array(dtype=wp.uint8, ndim=3),
) -> None:
    k, ci, cj = wp.tid()
    ox = origin_x[k] - halo
    oy = origin_y[k] - halo
    sm = seed_mix[k]
    base_cellx = _diamond_floor_div(ox, _TREE_SPACING)
    base_celly = _diamond_floor_div(oy, _TREE_SPACING)
    ct = _diamond_cell_tree_from_cached(
        base_cellx + ci, base_celly + cj, ox, oy,
        0, rec_top.shape[1], 0, rec_top.shape[2],
        k, sm, water_level, bt, raw_biome, blended_height,
    )
    if ct.present == 1:
        li = ct.tx - ox
        lj = ct.ty - oy
        rec_top[k, li, lj] = ct.ttop
        rec_base[k, li, lj] = ct.tbase
        rec_type[k, li, lj] = wp.uint8(ct.ttype)


@wp.kernel
def diamond_tree_record_kernel(
    origin_x: wp.array(dtype=int),
    origin_y: wp.array(dtype=int),
    seed_mix: wp.array(dtype=int),
    halo: int,
    base_height: float,
    amplitude: float,
    max_surface_z: int,
    bt: DiamondBiomeTables,
    rec_top: wp.array(dtype=wp.int32, ndim=3),
    rec_base: wp.array(dtype=wp.int32, ndim=3),
    rec_type: wp.array(dtype=wp.uint8, ndim=3),
) -> None:
    k, ci, cj = wp.tid()
    ox = origin_x[k] - halo
    oy = origin_y[k] - halo
    sm = seed_mix[k]
    base_cellx = _diamond_floor_div(ox, _TREE_SPACING)
    base_celly = _diamond_floor_div(oy, _TREE_SPACING)
    cellx = base_cellx + ci
    celly = base_celly + cj
    wl = int(base_height - amplitude * 0.5)
    ct = _diamond_cell_tree(cellx, celly, sm, base_height, amplitude, max_surface_z, wl, bt)
    if ct.present == 1:
        li = ct.tx - ox
        lj = ct.ty - oy
        if li >= 0 and li < rec_top.shape[1] and lj >= 0 and lj < rec_top.shape[2]:
            rec_top[k, li, lj] = ct.ttop
            rec_base[k, li, lj] = ct.tbase
            rec_type[k, li, lj] = wp.uint8(ct.ttype)


@wp.kernel
def compute_heightmap_batched_kernel(
    origin_x: wp.array(dtype=int),
    origin_y: wp.array(dtype=int),
    seed_mix: wp.array(dtype=int),
    base_height: float,
    amplitude: float,
    max_surface_z: int,
    bt: DiamondBiomeTables,
    heightmap_out: wp.array(dtype=wp.int32, ndim=3),
) -> None:
    k, x, y = wp.tid()
    wx = float(origin_x[k] + x)
    wy = float(origin_y[k] + y)
    heightmap_out[k, x, y] = _diamond_blended_height(
        wx, wy, base_height, amplitude, seed_mix[k], max_surface_z, bt)


@wp.kernel
def fill_terrain_batched_kernel(
    origin_x: wp.array(dtype=int),
    origin_y: wp.array(dtype=int),
    seed_mix: wp.array(dtype=int),
    blended_height: wp.array(dtype=wp.int32, ndim=3),
    raw_biome: wp.array(dtype=wp.uint8, ndim=3),
    halo: int,
    water_level: int,
    bt: DiamondBiomeTables,
    rec_top: wp.array(dtype=wp.int32, ndim=3),
    rec_base: wp.array(dtype=wp.int32, ndim=3),
    rec_type: wp.array(dtype=wp.uint8, ndim=3),
    region: wp.array(dtype=wp.uint8, ndim=4),
) -> None:
    k, x, y, z_slot = wp.tid()
    wx = origin_x[k] + x
    wy = origin_y[k] + y
    sm = seed_mix[k]
    biome = int(raw_biome[k, x + _RAW_HALO, y + _RAW_HALO])
    hh = blended_height[k, x + halo, y + halo]
    he = _diamond_carved_surface(float(wx), float(wy), hh, water_level, sm)
    veg = _diamond_column_vegetation(wx, wy, hh, he, biome, bt.surface[biome], sm, water_level, bt)
    tree_z = _diamond_column_tree_z_bounds(rec_top, rec_base, k, x + halo, y + halo)
    sz = region.shape[3]
    z = z_slot
    while z < sz:
        blk = _diamond_block(wx, wy, z, he, biome, sm, water_level, bt)
        if blk == _AIR or blk == _SNOW_LAYER:
            tb = int(0)
            if z >= tree_z[0] and z <= tree_z[1]:
                tb = _diamond_tree_stamp(rec_top, rec_base, rec_type, k, x + halo, y + halo, z, bt)
            if tb != 0:
                blk = wp.uint8(tb)
            elif veg[0] != 0 and z >= veg[1] and z <= veg[2]:
                blk = wp.uint8(veg[0])
        region[k, x, y, z] = blk
        z += _DIAMOND_FILL_Z_TILE


def generate_terrain_skeleton_batched(
    region,
    *,
    origins_x_wp,
    origins_y_wp,
    seed_mix_wp,
    size_z: int,
    biome_tables: "DiamondBiomeTables | None" = None,
):
    K, sx, sy, sz = region.shape
    base_height, amplitude = diamond_terrain_params(size_z)
    max_surface_z = min(size_z - 10, sz - 14)
    water_level = int(base_height - amplitude * 0.5)
    bt = biome_tables if biome_tables is not None else build_diamond_biome_tables()

    h = _TREE_HALO_PY
    hwx, hwy = sx + 2 * h, sy + 2 * h
    rwx, rwy = sx + 2 * _RAW_HALO_PY, sy + 2 * _RAW_HALO_PY

    raw_h = wp.empty((K, rwx, rwy), dtype=wp.float32)
    raw_biome = wp.empty((K, rwx, rwy), dtype=wp.uint8)
    wp.launch(compute_raw_columns_batched_kernel, dim=(K, rwx, rwy), inputs=[
        origins_x_wp, origins_y_wp, seed_mix_wp, int(_RAW_HALO_PY),
        base_height, amplitude, bt, raw_h, raw_biome])

    blended_h = wp.empty((K, hwx, hwy), dtype=wp.int32)
    wp.launch(blend_heightmap_batched_kernel, dim=(K, hwx, hwy), inputs=[
        raw_h, int(max_surface_z), blended_h])

    rec_top = wp.empty((K, hwx, hwy), dtype=wp.int32)
    rec_top.fill_(-1)
    rec_base = wp.empty((K, hwx, hwy), dtype=wp.int32)
    rec_type = wp.zeros((K, hwx, hwy), dtype=wp.uint8)
    ncx, ncy = _tree_record_cell_dim(hwx, hwy)
    wp.launch(diamond_tree_record_cached_kernel, dim=(K, ncx, ncy), inputs=[
        origins_x_wp, origins_y_wp, seed_mix_wp, int(h), int(water_level),
        bt, raw_biome, blended_h, rec_top, rec_base, rec_type])

    wp.launch(fill_terrain_batched_kernel, dim=(K, sx, sy, _DIAMOND_FILL_Z_TILE), inputs=[
        origins_x_wp, origins_y_wp, seed_mix_wp, blended_h, raw_biome, int(h), int(water_level), bt,
        rec_top, rec_base, rec_type, region])
    return blended_h[:, h : h + sx, h : h + sy]


def _run_tree_record(origins_x_wp, origins_y_wp, seed_mix_wp, *, halo,
                     base_height, amplitude, max_surface_z, bt, hwx, hwy):
    K = origins_x_wp.shape[0]
    rec_top = wp.empty((K, hwx, hwy), dtype=wp.int32)
    rec_top.fill_(-1)
    rec_base = wp.empty((K, hwx, hwy), dtype=wp.int32)
    rec_type = wp.zeros((K, hwx, hwy), dtype=wp.uint8)
    ncx, ncy = _tree_record_cell_dim(hwx, hwy)
    wp.launch(diamond_tree_record_kernel, dim=(K, ncx, ncy), inputs=[
        origins_x_wp, origins_y_wp, seed_mix_wp, int(halo),
        base_height, amplitude, int(max_surface_z), bt, rec_top, rec_base, rec_type])
    return rec_top, rec_base, rec_type


from warpcraft.engine.grid_types import grid_coord  # noqa: E402
from warpcraft.engine.kernel_components import (  # noqa: E402
    SlidingWindowState,
    WorldLayout,
    MobStorage,
    WorldStorage,
)
from warpcraft.engine.persistent_edit_kernels import (  # noqa: E402
    PersistentEditSample,
    resolve_source_block_with_overlay,
    write_resolved_window_sample,
)
from warpcraft.engine.window_frontier import frontier_exposed_local_xy  # noqa: E402
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_xy_to_physical_xy_wp  # noqa: E402


@wp.kernel
def diamond_reseed_kernel(
    world_indices: wp.array(dtype=wp.int32),
    base_seed: int,
    epoch: wp.array(dtype=wp.int32),
    seed_mix_out: wp.array(dtype=int),
) -> None:
    k = wp.tid()
    w = world_indices[k]
    if w < 0:
        return
    seed_mix_out[w] = (base_seed ^ (w * 2654435761) ^ (epoch[0] * 40503)) & 0x7FFFFFFF


# Streaming terrain preparation computes raw unblended column height/biome
# once across the requested region plus blend/tree halo, blends the 13x13 box
# in exact (dx, dy) order while clearing tree records, evaluates tree cells
# from the cached tile, and fills voxels with hoisted vegetation and tree
# Z-bounds across Z-tiled threads.
@wp.func
def _slide_slab_origin_xy(
    axis: int,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
) -> wp.vec3i:
    # Returns (slab_x0, slab_y0, active) for the newly exposed page along `axis`.
    if axis == 0:
        shift = sliding.pending_shift_dx_page[world]
        if shift == 0:
            return wp.vec3i(0, 0, 0)
        sx0 = geometry.window_x - WINDOW_PAGE_SIZE_XY if shift > 0 else 0
        return wp.vec3i(sx0, 0, 1)
    shift = sliding.pending_shift_dy_page[world]
    if shift == 0:
        return wp.vec3i(0, 0, 0)
    sy0 = geometry.window_y - WINDOW_PAGE_SIZE_XY if shift > 0 else 0
    return wp.vec3i(0, sy0, 1)


@wp.kernel
def compute_diamond_raw_columns_reset_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    seed_mix: wp.array(dtype=int),
    base_height: float,
    amplitude: float,
    bt: DiamondBiomeTables,
    scratch: DiamondGenScratch,
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world, rx, ry = cell[0], cell[1], cell[2]
        sm = seed_mix[world]
        wx = float(sliding.window_origin_x[world] + rx - _RAW_HALO)
        wy = float(sliding.window_origin_y[world] + ry - _RAW_HALO)
        b = _diamond_biome_at(wx, wy, sm, bt)
        scratch.raw_biome[world, rx, ry] = wp.uint8(b)
        scratch.raw_height[world, rx, ry] = _diamond_raw_height_from_biome(
            wx, wy, b, base_height, amplitude, sm, bt)
        index += wp.int64(work.stride)


@wp.kernel
def blend_diamond_heightmap_reset_kernel(
    work: SelectedCellWork,
    max_surface_z: int,
    scratch: DiamondGenScratch,
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world, bx, by = cell[0], cell[1], cell[2]
        scratch.blended_height[world, bx, by] = _diamond_blend_height_from_raw(
            scratch.raw_height, world, bx + _BLEND_RADIUS, by + _BLEND_RADIUS, max_surface_z)
        scratch.tree_top[world, bx, by] = -1
        scratch.tree_type[world, bx, by] = wp.uint8(0)
        index += wp.int64(work.stride)


@wp.kernel
def diamond_tree_record_reset_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    seed_mix: wp.array(dtype=int),
    water_level: int,
    bt: DiamondBiomeTables,
    scratch: DiamondGenScratch,
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world, ci, cj = cell[0], cell[1], cell[2]
        sm = seed_mix[world]
        ox = sliding.window_origin_x[world] - _TREE_HALO
        oy = sliding.window_origin_y[world] - _TREE_HALO
        base_cellx = _diamond_floor_div(ox, _TREE_SPACING)
        base_celly = _diamond_floor_div(oy, _TREE_SPACING)
        ct = _diamond_cell_tree_from_cached(
            base_cellx + ci, base_celly + cj, ox, oy,
            0, scratch.tree_top.shape[1], 0, scratch.tree_top.shape[2],
            world, sm, water_level, bt, scratch.raw_biome, scratch.blended_height,
        )
        if ct.present == 1:
            li = ct.tx - ox
            lj = ct.ty - oy
            scratch.tree_top[world, li, lj] = ct.ttop
            scratch.tree_base[world, li, lj] = ct.tbase
            scratch.tree_type[world, li, lj] = wp.uint8(ct.ttype)
        index += wp.int64(work.stride)


@wp.kernel
def compute_diamond_raw_columns_slide_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    seed_mix: wp.array(dtype=int),
    base_height: float,
    amplitude: float,
    bt: DiamondBiomeTables,
    scratch: DiamondGenScratch,
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world, u, v = cell[0], cell[1], cell[2]
        slab = _slide_slab_origin_xy(axis, sliding, geometry, world)
        if slab[2] != 0:
            rx = slab[0] + u
            ry = slab[1] + v
            sm = seed_mix[world]
            wx = float(sliding.window_origin_x[world] + rx - _RAW_HALO)
            wy = float(sliding.window_origin_y[world] + ry - _RAW_HALO)
            b = _diamond_biome_at(wx, wy, sm, bt)
            scratch.raw_biome[world, rx, ry] = wp.uint8(b)
            scratch.raw_height[world, rx, ry] = _diamond_raw_height_from_biome(
                wx, wy, b, base_height, amplitude, sm, bt)
        index += wp.int64(work.stride)


@wp.kernel
def blend_diamond_heightmap_slide_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    max_surface_z: int,
    scratch: DiamondGenScratch,
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world, u, v = cell[0], cell[1], cell[2]
        slab = _slide_slab_origin_xy(axis, sliding, geometry, world)
        if slab[2] != 0:
            bx = slab[0] + u
            by = slab[1] + v
            scratch.blended_height[world, bx, by] = _diamond_blend_height_from_raw(
                scratch.raw_height, world, bx + _BLEND_RADIUS, by + _BLEND_RADIUS, max_surface_z)
            scratch.tree_top[world, bx, by] = -1
            scratch.tree_type[world, bx, by] = wp.uint8(0)
        index += wp.int64(work.stride)


@wp.kernel
def diamond_tree_record_slide_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    span_x: int,
    span_y: int,
    seed_mix: wp.array(dtype=int),
    water_level: int,
    bt: DiamondBiomeTables,
    scratch: DiamondGenScratch,
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world, ci, cj = cell[0], cell[1], cell[2]
        slab = _slide_slab_origin_xy(axis, sliding, geometry, world)
        if slab[2] != 0:
            sm = seed_mix[world]
            ox = sliding.window_origin_x[world] - _TREE_HALO
            oy = sliding.window_origin_y[world] - _TREE_HALO
            base_cellx = _diamond_floor_div(ox + slab[0], _TREE_SPACING)
            base_celly = _diamond_floor_div(oy + slab[1], _TREE_SPACING)
            ct = _diamond_cell_tree_from_cached(
                base_cellx + ci, base_celly + cj, ox, oy,
                slab[0], slab[0] + span_x, slab[1], slab[1] + span_y,
                world, sm, water_level, bt, scratch.raw_biome, scratch.blended_height,
            )
            if ct.present == 1:
                li = ct.tx - ox
                lj = ct.ty - oy
                scratch.tree_top[world, li, lj] = ct.ttop
                scratch.tree_base[world, li, lj] = ct.tbase
                scratch.tree_type[world, li, lj] = wp.uint8(ct.ttype)
        index += wp.int64(work.stride)


@wp.kernel
def diamond_reset_fill_kernel(
    work: SelectedCellWork,
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    seed_mix: wp.array(dtype=int),
    water_level: int,
    bt: DiamondBiomeTables,
    scratch: DiamondGenScratch,
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world, local_x, local_y, z_slot = cell[0], cell[1], cell[2], cell[3]
        wx = sliding.window_origin_x[world] + local_x
        wy = sliding.window_origin_y[world] + local_y
        sm = seed_mix[world]
        h = scratch.blended_height[world, local_x + _TREE_HALO, local_y + _TREE_HALO]
        biome = int(scratch.raw_biome[world, local_x + _RAW_HALO, local_y + _RAW_HALO])
        he = _diamond_carved_surface(float(wx), float(wy), h, water_level, sm)
        veg = _diamond_column_vegetation(wx, wy, h, he, biome, bt.surface[biome], sm, water_level, bt)
        tree_z = _diamond_column_tree_z_bounds(
            scratch.tree_top, scratch.tree_base, world, local_x + _TREE_HALO, local_y + _TREE_HALO)
        phys_x = local_x
        phys_y = local_y
        if sliding.sliding_enabled[world] != 0:
            p = page_ring_local_xy_to_physical_xy_wp(
                local_x, local_y,
                sliding.ring_base_px[world], sliding.ring_base_py[world],
                storage.voxels.shape[1], storage.voxels.shape[2], WINDOW_PAGE_SIZE_XY,
            )
            phys_x = p[0]
            phys_y = p[1]
        local_z = z_slot
        while local_z < geometry.window_z:
            wz = geometry.source_window_z_start + local_z
            blk = _diamond_block(wx, wy, wz, he, biome, sm, water_level, bt)
            if blk == _AIR or blk == _SNOW_LAYER:
                tb = int(0)
                if wz >= tree_z[0] and wz <= tree_z[1]:
                    tb = _diamond_tree_stamp(
                        scratch.tree_top, scratch.tree_base, scratch.tree_type,
                        world, local_x + _TREE_HALO, local_y + _TREE_HALO, wz, bt)
                if tb != 0:
                    blk = wp.uint8(tb)
                elif veg[0] != 0 and wz >= veg[1] and wz <= veg[2]:
                    blk = wp.uint8(veg[0])
            storage.voxels[world, phys_x, phys_y, local_z] = blk
            storage.placed_mask[world, phys_x, phys_y, local_z] = wp.uint8(0)
            local_z += work.shape[2]
        index += wp.int64(work.stride)


@wp.kernel
def diamond_slide_refill_kernel(
    work: SelectedCellWork,
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    axis: int,
    seed_mix: wp.array(dtype=int),
    water_level: int,
    bt: DiamondBiomeTables,
    scratch: DiamondGenScratch,
) -> None:
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        world, local_u, local_v, z_slot = cell[0], cell[1], cell[2], cell[3]
        dx_page = sliding.pending_shift_dx_page[world]
        dy_page = sliding.pending_shift_dy_page[world]
        exposed = frontier_exposed_local_xy(
            axis, dx_page, dy_page, geometry.window_x, geometry.window_y, local_u, local_v)
        if exposed[2] != 0:
            local_x = exposed[0]
            local_y = exposed[1]
            wx = sliding.window_origin_x[world] + local_x
            wy = sliding.window_origin_y[world] + local_y
            sm = seed_mix[world]
            h = scratch.blended_height[world, local_x + _TREE_HALO, local_y + _TREE_HALO]
            biome = int(scratch.raw_biome[world, local_x + _RAW_HALO, local_y + _RAW_HALO])
            he = _diamond_carved_surface(float(wx), float(wy), h, water_level, sm)
            veg = _diamond_column_vegetation(wx, wy, h, he, biome, bt.surface[biome], sm, water_level, bt)
            tree_z = _diamond_column_tree_z_bounds(
                scratch.tree_top, scratch.tree_base, world, local_x + _TREE_HALO, local_y + _TREE_HALO)
            phys_x = local_x
            phys_y = local_y
            if sliding.sliding_enabled[world] != 0:
                p = page_ring_local_xy_to_physical_xy_wp(
                    local_x, local_y,
                    sliding.ring_base_px[world], sliding.ring_base_py[world],
                    storage.voxels.shape[1], storage.voxels.shape[2], WINDOW_PAGE_SIZE_XY,
                )
                phys_x = p[0]
                phys_y = p[1]
            has_edits = storage.edits.count[world] != 0
            src_x = wx - geometry.source_origin_x
            src_y = wy - geometry.source_origin_y
            local_z = z_slot
            while local_z < geometry.window_z:
                wz = geometry.source_window_z_start + local_z
                blk = _diamond_block(wx, wy, wz, he, biome, sm, water_level, bt)
                if blk == _AIR or blk == _SNOW_LAYER:
                    tb = int(0)
                    if wz >= tree_z[0] and wz <= tree_z[1]:
                        tb = _diamond_tree_stamp(
                            scratch.tree_top, scratch.tree_base, scratch.tree_type,
                            world, local_x + _TREE_HALO, local_y + _TREE_HALO, wz, bt)
                    if tb != 0:
                        blk = wp.uint8(tb)
                    elif veg[0] != 0 and wz >= veg[1] and wz <= veg[2]:
                        blk = wp.uint8(veg[0])
                if has_edits:
                    resolved = resolve_source_block_with_overlay(
                        storage, world, grid_coord(src_x, src_y, wz), int(blk))
                    storage.voxels[world, phys_x, phys_y, local_z] = wp.uint8(resolved.block)
                    storage.placed_mask[world, phys_x, phys_y, local_z] = wp.uint8(resolved.placed)
                else:
                    storage.voxels[world, phys_x, phys_y, local_z] = blk
                    storage.placed_mask[world, phys_x, phys_y, local_z] = wp.uint8(0)
                local_z += work.shape[2]
        index += wp.int64(work.stride)


def diamond_terrain_params(size_z: int) -> tuple[float, float]:
    return float(max(8, size_z // 4)), float(max(4, size_z // 40))


def _diamond_biome_order() -> tuple[list, dict]:
    from warpcraft.env.diamond.biomes import _CLIMATE_TABLE, _RARE_BIOME_REPLACEMENTS

    all_biomes: list = []
    name_to_id: dict[str, int] = {}

    def _get_id(biome) -> int:
        if biome.name not in name_to_id:
            name_to_id[biome.name] = len(all_biomes)
            all_biomes.append(biome)
        return name_to_id[biome.name]

    for (_tb, _mb), biome in _CLIMATE_TABLE.items():
        _get_id(biome)
    for _, rare_biome, _ in _RARE_BIOME_REPLACEMENTS:
        _get_id(rare_biome)
    return all_biomes, name_to_id


def build_diamond_biome_tables() -> DiamondBiomeTables:
    from warpcraft.env.diamond.biomes import _CLIMATE_TABLE, _RARE_BIOME_REPLACEMENTS

    all_biomes, name_to_id = _diamond_biome_order()

    climate = np.zeros(16, dtype=np.int32)
    for (tb, mb), biome in _CLIMATE_TABLE.items():
        climate[tb * 4 + mb] = name_to_id[biome.name]

    rare_base: list[int] = []
    rare_id: list[int] = []
    rare_chance: list[float] = []
    for base_name, rare_biome, chance in _RARE_BIOME_REPLACEMENTS:
        if base_name in name_to_id:
            rare_base.append(name_to_id[base_name])
            rare_id.append(name_to_id[rare_biome.name])
            rare_chance.append(float(chance))

    from warpcraft.env.diamond.biomes import TREE_BLOCKS
    tree_type_ids = {"none": 0, "oak": 1, "birch": 2, "spruce": 3,
                     "jungle": 4, "acacia": 5, "dark_oak": 6, "mushroom": 7,
                     "mushroom_brown": 8}
    n_types = len(tree_type_ids)
    tree_log = np.zeros(n_types, dtype=np.uint8)
    tree_leaf = np.zeros(n_types, dtype=np.uint8)
    for name, tid in tree_type_ids.items():
        if name in TREE_BLOCKS:
            log_b, leaf_b = TREE_BLOCKS[name]
            tree_log[tid] = log_b
            tree_leaf[tid] = leaf_b
    tree_log[8] = TREE_BLOCKS["mushroom"][0]
    tree_leaf[8] = BLOCK_HUGE_BROWN_MUSHROOM_CAP

    def _ua(values, dtype):
        return wp.array(np.asarray(values, dtype=dtype),
                        dtype=(wp.uint8 if dtype == np.uint8 else (float if dtype == np.float32 else int)))

    bt = DiamondBiomeTables()
    bt.num_biomes = len(all_biomes)
    bt.climate_id = _ua(climate, np.int32)
    bt.height_offset = _ua([b.height_offset for b in all_biomes], np.float32)
    bt.amplitude = _ua([b.amplitude for b in all_biomes], np.float32)
    bt.surface = _ua([b.surface_block for b in all_biomes], np.uint8)
    bt.subsurface = _ua([b.subsurface_block for b in all_biomes], np.uint8)
    bt.filler = _ua([b.filler_block for b in all_biomes], np.uint8)
    bt.tree_type = _ua([tree_type_ids.get(b.tree_type, 0) for b in all_biomes], np.int32)
    bt.tree_density = _ua([b.tree_density for b in all_biomes], np.float32)
    bt.tree_h_min = _ua([b.tree_height_min for b in all_biomes], np.int32)
    bt.tree_h_max = _ua([b.tree_height_max for b in all_biomes], np.int32)
    bt.tree_log = _ua(tree_log, np.uint8)
    bt.tree_leaf = _ua(tree_leaf, np.uint8)
    nb = len(all_biomes)
    veg_count = np.zeros(nb, dtype=np.int32)
    veg_block = np.zeros(nb * _MAX_VEG_PY, dtype=np.uint8)
    veg_density = np.zeros(nb * _MAX_VEG_PY, dtype=np.float32)
    for bi, biome in enumerate(all_biomes):
        entries = list(biome.vegetation)[:_MAX_VEG_PY]
        veg_count[bi] = len(entries)
        for slot, (block_id, density) in enumerate(entries):
            veg_block[bi * _MAX_VEG_PY + slot] = int(block_id)
            veg_density[bi * _MAX_VEG_PY + slot] = float(density)
    bt.veg_count = _ua(veg_count, np.int32)
    bt.veg_block = _ua(veg_block, np.uint8)
    bt.veg_density = _ua(veg_density, np.float32)
    bt.temp_thresh = _ua([-0.18, 0.0, 0.18], np.float32)
    bt.moist_thresh = _ua([-0.18, 0.0, 0.18], np.float32)
    bt.num_rare = len(rare_base)
    bt.rare_base = _ua(rare_base if rare_base else [0], np.int32)
    bt.rare_id = _ua(rare_id if rare_id else [0], np.int32)
    bt.rare_chance = _ua(rare_chance if rare_chance else [0.0], np.float32)

    from warpcraft.env.diamond.biomes import MESA_CLAY_BANDS
    bt.mesa_id = name_to_id.get("mesa", -1)
    bt.extreme_hills_id = name_to_id.get("extreme_hills", -1)
    bt.clay_bands = _ua(np.asarray(MESA_CLAY_BANDS, dtype=np.uint8), np.uint8)
    return bt


@wp.func
def _diamond_chunk_pack(cellx: int, celly: int, sm: int,
                        bt: DiamondBiomeTables, mt: DiamondPassiveMobTables) -> wp.vec3i:
    ccx = cellx * _MOB_CHUNK + _MOB_CHUNK / 2
    ccy = celly * _MOB_CHUNK + _MOB_CHUNK / 2
    out = wp.vec3i(0, 0, 0)
    state = wp.rand_init(_MOB_SEED ^ sm, cellx * 73856093 + celly * 19349663)
    if wp.randf(state) >= _MOB_PACK_CHANCE:
        return out
    biome = _diamond_biome_at(float(ccx), float(ccy), sm, bt)
    nsp = mt.biome_species_count[biome]
    if nsp == 0:
        return out
    pick = int(wp.randf(state) * float(nsp))
    if pick >= nsp:
        pick = nsp - 1
    species = mt.biome_species[biome * _MOB_MAX_PASSIVE_PER_BIOME + pick]
    if wp.randf(state) >= mt.rate[species]:
        return out
    out[0] = 1
    out[1] = species
    out[2] = mt.pack_size[species]
    return out


@wp.func
def _diamond_mob_member_home_cached(
    world: int, cellx: int, celly: int, member: int, sm: int, rule: int,
    base_height: float, amplitude: float, max_surface_z: int,
    bt: DiamondBiomeTables,
    ox: int, oy: int,
    cache_x0: int, cache_x1: int, cache_y0: int, cache_y1: int,
    blended_height: wp.array(dtype=wp.int32, ndim=3),
    raw_biome: wp.array(dtype=wp.uint8, ndim=3),
) -> wp.vec4i:
    ccx = cellx * _MOB_CHUNK + _MOB_CHUNK / 2
    ccy = celly * _MOB_CHUNK + _MOB_CHUNK / 2
    wl = int(base_height - amplitude * 0.5)
    state = wp.rand_init(_MOB_SEED ^ sm,
                         (cellx * 73856093 + celly * 19349663) ^ (member * 2654435761))
    span = 2 * _MOB_PACK_RADIUS + 1
    mx = ccx + int(wp.randf(state) * float(span)) - _MOB_PACK_RADIUS
    my = ccy + int(wp.randf(state) * float(span)) - _MOB_PACK_RADIUS
    bx = mx - ox + _TREE_HALO
    by = my - oy + _TREE_HALO
    in_cache = bx >= cache_x0 and bx < cache_x1 and by >= cache_y0 and by < cache_y1
    if in_cache:
        bm = int(raw_biome[world, bx + _BLEND_RADIUS, by + _BLEND_RADIUS])
    else:
        bm = _diamond_biome_at(float(mx), float(my), sm, bt)
    if not _mob_floor_accepts(rule, bt.surface[bm]):
        return wp.vec4i(0, 0, 0, 0)
    if in_cache:
        h = blended_height[world, bx, by]
    else:
        h = _diamond_blended_height(float(mx), float(my), base_height, amplitude,
                                    sm, max_surface_z, bt)
    he = _diamond_carved_surface(float(mx), float(my), h, wl, sm)
    if he < wl or he < h:
        return wp.vec4i(0, 0, 0, 0)
    if _diamond_cave_carved_at(mx, my, h, h, sm):
        return wp.vec4i(0, 0, 0, 0)
    if he <= 4:
        surf = _diamond_block(mx, my, he, he, bm, sm, wl, bt)
        if not _mob_floor_accepts(rule, surf):
            return wp.vec4i(0, 0, 0, 0)
    return wp.vec4i(1, mx, my, he + 1)


from .mob_reset import MobSpawnTemplate, MobHomeState


# Compacted work queue for passive mob home placement outside the cached
# streaming window. Most chunks have no pack (~90%) or fail the biome floor
# filter (~5%); compacting the ~4% surviving out-of-cache members avoids warp
# divergence during `_diamond_blended_height` (a 13x13 neighborhood blend).
@wp.struct
class DiamondMobSeedQueue:
    count: wp.array(dtype=wp.int32)
    world: wp.array(dtype=wp.int32)
    slot: wp.array(dtype=wp.int32)
    mx: wp.array(dtype=wp.int32)
    my: wp.array(dtype=wp.int32)
    species: wp.array(dtype=wp.int32)
    biome: wp.array(dtype=wp.int32)
    capacity: int


@wp.func
def _finish_mob_member_home(
    world: int,
    slot: int,
    mx: int,
    my: int,
    h: int,
    sm: int,
    wl: int,
    bm: int,
    species: int,
    hp: float,
    rule: int,
    bt: DiamondBiomeTables,
    out_count: wp.array(dtype=wp.int32),
    candidates: MobSpawnTemplate,
) -> None:
    he = _diamond_carved_surface(float(mx), float(my), h, wl, sm)
    if he < wl or he < h:
        return
    if _diamond_cave_carved_at(mx, my, h, h, sm):
        return
    if he <= 4:
        surf = _diamond_block(mx, my, he, he, bm, sm, wl, bt)
        if not _mob_floor_accepts(rule, surf):
            return
    wp.atomic_add(out_count, world, 1)
    candidates.x[world, slot] = mx
    candidates.y[world, slot] = my
    candidates.z[world, slot] = he + 1
    candidates.species[world, slot] = species
    candidates.alive[world, slot] = 1
    candidates.health[world, slot] = hp


# Pass 1 of compacted passive mob seeding: filter chunk packs and biome floor
# rules, finish in-cache members directly from `scratch.blended_height`, and
# enqueue out-of-cache survivors into `queue` (falling back inline if full).
@wp.kernel
def diamond_passive_mob_collect_kernel(
    world_indices: wp.array(dtype=wp.int32),
    sliding: SlidingWindowState,
    seed_mix: wp.array(dtype=int),
    base_height: float,
    amplitude: float,
    max_surface_z: int,
    window_x: int,
    window_y: int,
    region_half: int,
    bt: DiamondBiomeTables,
    mt: DiamondPassiveMobTables,
    scratch: DiamondGenScratch,
    use_cache: int,
    candidate_stride: int,
    queue: DiamondMobSeedQueue,
    out_count: wp.array(dtype=wp.int32),
    candidates: MobSpawnTemplate,
) -> None:
    k, cxi, cyi, m = wp.tid()
    world = world_indices[k]
    if world < 0:
        return
    sm = seed_mix[world]
    ox = sliding.window_origin_x[world]
    oy = sliding.window_origin_y[world]
    center_x = ox + window_x / 2
    center_y = oy + window_y / 2
    base_cell_x = _diamond_floor_div(center_x - region_half, _MOB_CHUNK)
    base_cell_y = _diamond_floor_div(center_y - region_half, _MOB_CHUNK)
    cellx = base_cell_x + cxi
    celly = base_cell_y + cyi

    pack = _diamond_chunk_pack(cellx, celly, sm, bt, mt)
    if pack[0] == 0 or m >= pack[2]:
        return
    species = pack[1]
    rule = mt.floor_rule[species]
    ccx = cellx * _MOB_CHUNK + _MOB_CHUNK / 2
    ccy = celly * _MOB_CHUNK + _MOB_CHUNK / 2
    state = wp.rand_init(
        _MOB_SEED ^ sm,
        (cellx * 73856093 + celly * 19349663) ^ (m * 2654435761),
    )
    span = 2 * _MOB_PACK_RADIUS + 1
    mx = ccx + int(wp.randf(state) * float(span)) - _MOB_PACK_RADIUS
    my = ccy + int(wp.randf(state) * float(span)) - _MOB_PACK_RADIUS
    bx = mx - ox + _TREE_HALO
    by = my - oy + _TREE_HALO
    cx1 = scratch.blended_height.shape[1] if use_cache != 0 else 0
    cy1 = scratch.blended_height.shape[2] if use_cache != 0 else 0
    in_cache = bx >= 0 and bx < cx1 and by >= 0 and by < cy1
    if in_cache:
        bm = int(scratch.raw_biome[world, bx + _BLEND_RADIUS, by + _BLEND_RADIUS])
    else:
        bm = _diamond_biome_at(float(mx), float(my), sm, bt)
    if not _mob_floor_accepts(rule, bt.surface[bm]):
        return
    slot = (cxi * candidate_stride + cyi) * 4 + m
    wl = int(base_height - amplitude * 0.5)
    if in_cache:
        h = scratch.blended_height[world, bx, by]
        _finish_mob_member_home(
            world, slot, mx, my, h, sm, wl, bm, species, mt.hp[species], rule,
            bt, out_count, candidates,
        )
        return
    qidx = wp.atomic_add(queue.count, 0, 1)
    if qidx < queue.capacity:
        queue.world[qidx] = world
        queue.slot[qidx] = slot
        queue.mx[qidx] = mx
        queue.my[qidx] = my
        queue.species[qidx] = species
        queue.biome[qidx] = bm
    else:
        h = _diamond_blended_height(
            float(mx), float(my), base_height, amplitude,
            sm, max_surface_z, bt,
        )
        _finish_mob_member_home(
            world, slot, mx, my, h, sm, wl, bm, species, mt.hp[species], rule,
            bt, out_count, candidates,
        )


# Pass 2 of compacted passive mob seeding: evaluate `_diamond_blended_height`
# at full warp utilization over the dense queue of out-of-cache survivors.
@wp.kernel
def diamond_passive_mob_eval_kernel(
    queue: DiamondMobSeedQueue,
    stride: int,
    seed_mix: wp.array(dtype=int),
    base_height: float,
    amplitude: float,
    max_surface_z: int,
    bt: DiamondBiomeTables,
    mt: DiamondPassiveMobTables,
    out_count: wp.array(dtype=wp.int32),
    candidates: MobSpawnTemplate,
) -> None:
    total = wp.min(queue.count[0], queue.capacity)
    wl = int(base_height - amplitude * 0.5)
    idx = wp.tid()
    while idx < total:
        world = queue.world[idx]
        slot = queue.slot[idx]
        mx = queue.mx[idx]
        my = queue.my[idx]
        species = queue.species[idx]
        bm = queue.biome[idx]
        sm = seed_mix[world]
        h = _diamond_blended_height(
            float(mx), float(my), base_height, amplitude,
            sm, max_surface_z, bt,
        )
        _finish_mob_member_home(
            world, slot, mx, my, h, sm, wl, bm, species, mt.hp[species], mt.floor_rule[species],
            bt, out_count, candidates,
        )
        idx += stride


@wp.kernel
def diamond_mob_reclaim_freelist_kernel(
    world_indices: wp.array(dtype=wp.int32),
    sliding: SlidingWindowState,
    window_x: int,
    window_y: int,
    keep_margin: int,
    passive_cap: int,
    home_sx: wp.array(dtype=wp.int32, ndim=2),
    home_sy: wp.array(dtype=wp.int32, ndim=2),
    mob_hp: wp.array(dtype=wp.float32, ndim=2),
    mob_alive: wp.array(dtype=wp.int32, ndim=2),
    free_count: wp.array(dtype=wp.int32),
    freelist: wp.array(dtype=wp.int32, ndim=2),
) -> None:
    world = world_indices[wp.tid()]
    if world < 0:
        return
    ox = sliding.window_origin_x[world]
    oy = sliding.window_origin_y[world]
    count = int(0)
    for slot in range(passive_cap):
        lx = home_sx[world,slot] - ox
        ly = home_sy[world,slot] - oy
        far = (lx < -keep_margin or lx >= window_x + keep_margin
               or ly < -keep_margin or ly >= window_y + keep_margin)
        if mob_hp[world,slot] > 0.0 and far:
            mob_hp[world,slot] = 0.0
            mob_alive[world,slot] = 0
        if mob_hp[world,slot] <= 0.0:
            freelist[world,count] = slot
            count += 1
    free_count[world] = count


# Seed passive mobs in the chunks a slide or recenter brought into the window:
# those inside the current window but outside the one the seeder last covered,
# `homes.seeded_origin_*`. A recenter moves the origin by an arbitrary amount
# and zeroes the pending page shift, so that shift cannot name the old window.
@wp.kernel
def diamond_mob_slide_seed_kernel(
    world_indices: wp.array(dtype=wp.int32),
    sliding: SlidingWindowState,
    seed_mix: wp.array(dtype=int),
    base_height: float,
    amplitude: float,
    max_surface_z: int,
    window_x: int,
    window_y: int,
    chunk_pad: int,
    bt: DiamondBiomeTables,
    mt: DiamondPassiveMobTables,
    scratch: DiamondGenScratch,
    use_cache: int,
    axis: int,
    passive_cap: int,
    homes: MobHomeState,
    mobs: MobStorage,
    candidates: MobSpawnTemplate,
    candidate_stride: int,
) -> None:
    k, cxi, cyi, m = wp.tid()
    world = world_indices[k]
    if world < 0:
        return
    sm = seed_mix[world]
    ox = sliding.window_origin_x[world]
    oy = sliding.window_origin_y[world]
    base_cell_x = _diamond_floor_div(ox, _MOB_CHUNK) - chunk_pad
    base_cell_y = _diamond_floor_div(oy, _MOB_CHUNK) - chunk_pad
    cellx = base_cell_x + cxi
    celly = base_cell_y + cyi

    ox_before = homes.seeded_origin_x[world]
    oy_before = homes.seeded_origin_y[world]
    cx0 = cellx * _MOB_CHUNK
    cy0 = celly * _MOB_CHUNK
    now = (cx0 + _MOB_CHUNK > ox and cx0 < ox + window_x
           and cy0 + _MOB_CHUNK > oy and cy0 < oy + window_y)
    before = (cx0 + _MOB_CHUNK > ox_before and cx0 < ox_before + window_x
              and cy0 + _MOB_CHUNK > oy_before and cy0 < oy_before + window_y)
    if not now or before:
        return

    pack = _diamond_chunk_pack(cellx, celly, sm, bt, mt)
    if pack[0] == 0 or m >= pack[2]:
        return

    for slot in range(passive_cap):
        if mobs.hp[world, slot] > 0.0:
            if (_diamond_floor_div(homes.x[world, slot], _MOB_CHUNK) == cellx
                    and _diamond_floor_div(homes.y[world, slot], _MOB_CHUNK) == celly):
                return

    species = pack[1]
    hp = mt.hp[species]
    rule = mt.floor_rule[species]
    cache_x0 = int(0)
    cache_x1 = int(0)
    cache_y0 = int(0)
    cache_y1 = int(0)
    if use_cache != 0:
        if axis == 0:
            shift = sliding.pending_shift_dx_page[world]
            if shift != 0:
                sx0 = window_x - WINDOW_PAGE_SIZE_XY if shift > 0 else 0
                cache_x0 = sx0
                cache_x1 = sx0 + WINDOW_PAGE_SIZE_XY + 2 * _TREE_HALO
                cache_y0 = 0
                cache_y1 = window_y + 2 * _TREE_HALO
        else:
            shift = sliding.pending_shift_dy_page[world]
            if shift != 0:
                sy0 = window_y - WINDOW_PAGE_SIZE_XY if shift > 0 else 0
                cache_x0 = 0
                cache_x1 = window_x + 2 * _TREE_HALO
                cache_y0 = sy0
                cache_y1 = sy0 + WINDOW_PAGE_SIZE_XY + 2 * _TREE_HALO
    home = _diamond_mob_member_home_cached(
        world, cellx, celly, m, sm, rule,
        base_height, amplitude, max_surface_z, bt,
        ox, oy, cache_x0, cache_x1, cache_y0, cache_y1,
        scratch.blended_height, scratch.raw_biome,
    )
    if home[0] == 0:
        return
    slot = (cxi * candidate_stride + cyi) * 4 + m
    candidates.x[world, slot] = home[1]
    candidates.y[world, slot] = home[2]
    candidates.z[world, slot] = home[3]
    candidates.species[world, slot] = species
    candidates.health[world, slot] = hp
    candidates.alive[world, slot] = 1


def build_diamond_passive_mob_tables(catalog) -> DiamondPassiveMobTables:
    all_biomes, _ = _diamond_biome_order()
    species_ids = {spec.name: int(spec.species_id) for spec in catalog}

    nb = len(all_biomes)
    biome_species = np.zeros(nb * _MOB_MAX_PASSIVE_PER_BIOME_PY, dtype=np.int32)
    biome_species_count = np.zeros(nb, dtype=np.int32)
    for bi, biome in enumerate(all_biomes):
        allow = [species_ids[n] for n in biome.passive_mobs if n in species_ids]
        allow = allow[:_MOB_MAX_PASSIVE_PER_BIOME_PY]
        biome_species_count[bi] = len(allow)
        for slot, sid in enumerate(allow):
            biome_species[bi * _MOB_MAX_PASSIVE_PER_BIOME_PY + slot] = sid

    n_species = max((int(s.species_id) for s in catalog), default=0) + 1
    floor_rule = np.zeros(n_species, dtype=np.int32)
    rate = np.ones(n_species, dtype=np.float32)
    pack_size = np.full(n_species, 4, dtype=np.int32)
    hp = np.zeros(n_species, dtype=np.float32)
    for spec in catalog:
        sid = int(spec.species_id)
        hp[sid] = float(spec.max_hp)
        if spec.name == "rabbit":
            floor_rule[sid] = 1
            pack_size[sid] = 3
        elif spec.name == "mooshroom":
            floor_rule[sid] = 2
        elif spec.name == "wolf":
            floor_rule[sid] = 3
        if spec.name == "ocelot":
            rate[sid] = 1.0 / 3.0

    def _ua(values, dtype):
        return wp.array(np.asarray(values, dtype=dtype),
                        dtype=(int if dtype == np.int32 else float))

    mt = DiamondPassiveMobTables()
    mt.biome_species = _ua(biome_species, np.int32)
    mt.biome_species_count = _ua(biome_species_count, np.int32)
    mt.floor_rule = _ua(floor_rule, np.int32)
    mt.rate = _ua(rate, np.float32)
    mt.pack_size = _ua(pack_size, np.int32)
    mt.hp = _ua(hp, np.float32)
    return mt
