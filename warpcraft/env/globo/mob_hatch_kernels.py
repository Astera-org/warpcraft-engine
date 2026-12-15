from __future__ import annotations

import numpy as np
import warp as wp

from .world_gen_kernels import value_fbm_2d
from .terrain_dispatch import TerrainRegionState
from warpcraft.engine.kernel_components import MobStorage

_AIR = wp.constant(wp.uint8(0))
_N_CAND_CAP = wp.constant(128)  # safety bound on per-node candidate emits


@wp.func
def _hash_u32(a: wp.uint32) -> wp.uint32:
    x = a
    x = (x ^ wp.uint32(61)) ^ (x >> wp.uint32(16))
    x = x + (x << wp.uint32(3))
    x = x ^ (x >> wp.uint32(4))
    x = x * wp.uint32(0x27d4eb2d)
    x = x ^ (x >> wp.uint32(15))
    return x


@wp.func
def _unit_rollf(seed: int, wx: int, wy: int) -> float:
    h = _hash_u32(
        wp.uint32(wx) * wp.uint32(73856093)
        ^ wp.uint32(wy) * wp.uint32(19349663)
        ^ wp.uint32(seed) * wp.uint32(83492791)
    )
    return float(h) / 4294967296.0


# Per-spec placement/hatch table (struct-of-arrays, indexed by spec).
@wp.struct
class MobFieldSpecTable:
    is_herd: wp.array(dtype=int)
    is_noise: wp.array(dtype=int)
    fill: wp.array(dtype=float)
    ymin: wp.array(dtype=int)
    ymax: wp.array(dtype=int)
    roll_seed: wp.array(dtype=int)
    # placement noise (radius==0 noise specs): p = clamp(offset + scale*fbm)
    n_off: wp.array(dtype=float)
    n_scale: wp.array(dtype=float)
    n_spread: wp.array(dtype=float)
    n_seed: wp.array(dtype=int)
    n_oct: wp.array(dtype=int)
    n_pers: wp.array(dtype=float)
    n_lac: wp.array(dtype=float)
    # herd density scan (herd specs): N ~ density * box * wsum, jittered in radius
    radius: wp.array(dtype=int)
    dmin: wp.array(dtype=float)
    dmax: wp.array(dtype=float)
    wsum: wp.array(dtype=float)
    # weighted species pick (1 or 2 entries; single-entry -> sp_b == sp_a)
    sp_a: wp.array(dtype=int)
    sp_b: wp.array(dtype=int)
    prob_a: wp.array(dtype=float)
    # flat [num_specs * 256] soil mask: soil[s*256 + block] == 1 if allowed
    soil: wp.array(dtype=int)


# Shared column-validity check: surface in [ymin,ymax], on spec soil, air above.
@wp.func
def _column_ok(
    voxels: wp.array3d(dtype=wp.uint8),
    heightmap: wp.array2d(dtype=wp.int32),
    spec: MobFieldSpecTable,
    s: int,
    size_x: int,
    size_y: int,
    size_z: int,
    cx: int,
    cy: int,
) -> int:
    if cx < 2 or cx >= size_x - 2 or cy < 2 or cy >= size_y - 2:
        return 0
    h = heightmap[cx, cy]
    if h < 0 or h + 1 >= size_z:
        return 0
    if h < spec.ymin[s] or h > spec.ymax[s]:
        return 0
    surf = int(voxels[cx, cy, h])
    if spec.soil[s * 256 + surf] == 0:
        return 0
    if int(voxels[cx, cy, h + 1]) != int(_AIR):
        return 0
    return 1


@wp.func
def hatch_mob_column(
    voxels: wp.array3d(dtype=wp.uint8),
    heightmap: wp.array2d(dtype=wp.int32),
    size_x: int,
    size_y: int,
    size_z: int,
    origin_x: int,
    origin_y: int,
    spec: MobFieldSpecTable,
    num_specs: int,
    mob_field_out: wp.array2d(dtype=wp.int32),
    node_spec_out: wp.array2d(dtype=wp.int32),
    cx: int,
    cy: int,
) -> None:
    mob_field_out[cx, cy] = 0
    node_spec_out[cx, cy] = -1

    wux = origin_x + cx
    wuy = origin_y + cy
    wx = float(wux)
    wy = float(wuy)

    for s in range(num_specs):
        if _column_ok(voxels, heightmap, spec, s, size_x, size_y, size_z, cx, cy) == 0:
            continue

        if spec.is_herd[s] != 0:
            if _unit_rollf(spec.roll_seed[s], wux, wuy) < spec.fill[s]:
                node_spec_out[cx, cy] = s
                return
            continue

        if spec.is_noise[s] != 0:
            nv = value_fbm_2d(
                wx, wy, spec.n_off[s], spec.n_scale[s], spec.n_spread[s], spec.n_spread[s],
                spec.n_seed[s], spec.n_oct[s], spec.n_pers[s], spec.n_lac[s],
            )
            p = wp.clamp(nv, 0.0, 1.0)
        else:
            p = spec.fill[s]

        if _unit_rollf(spec.roll_seed[s], wux, wuy) < p:
            if _unit_rollf(spec.roll_seed[s] + 7, wux, wuy) < spec.prob_a[s]:
                mob_field_out[cx, cy] = spec.sp_a[s] + 1
            else:
                mob_field_out[cx, cy] = spec.sp_b[s] + 1
            return


@wp.func
def emit_herd_column(
    node_spec: wp.array2d(dtype=wp.int32),
    voxels: wp.array3d(dtype=wp.uint8),
    heightmap: wp.array2d(dtype=wp.int32),
    size_x: int,
    size_y: int,
    size_z: int,
    origin_x: int,
    origin_y: int,
    spec: MobFieldSpecTable,
    mob_field: wp.array2d(dtype=wp.int32),
    nx: int,
    ny: int,
) -> None:
    s = int(node_spec[nx, ny])
    if s < 0:
        return
    wnx = origin_x + nx
    wny = origin_y + ny
    r = spec.radius[s]
    span = float(2 * r + 1)

    d = spec.dmin[s] + (spec.dmax[s] - spec.dmin[s]) * _unit_rollf(spec.roll_seed[s] + 11, wnx, wny)
    ncand = int(d * span * span * spec.wsum[s])
    if ncand > int(_N_CAND_CAP):
        ncand = int(_N_CAND_CAP)

    for k in range(ncand):
        dx = int(_unit_rollf(spec.roll_seed[s] + 200 + k * 3, wnx, wny) * span) - r
        dy = int(_unit_rollf(spec.roll_seed[s] + 201 + k * 3, wnx, wny) * span) - r
        mx = nx + dx
        my = ny + dy
        if _column_ok(voxels, heightmap, spec, s, size_x, size_y, size_z, mx, my) == 0:
            continue
        if _unit_rollf(spec.roll_seed[s] + 202 + k * 3, wnx, wny) < spec.prob_a[s]:
            wp.atomic_max(mob_field, mx, my, spec.sp_a[s] + 1)
        else:
            wp.atomic_max(mob_field, mx, my, spec.sp_b[s] + 1)


@wp.func
def compact_window_mobs(
    widx: int,
    mob_field: wp.array2d(dtype=wp.int32),    # [sx, sy]
    heightmap: wp.array2d(dtype=wp.int32),    # [sx, sy]
    size_x: int,
    size_y: int,
    cap: int,
    origin_x: int,
    origin_y: int,
    window_origin_z: int,
    sentinel: int,
    out_sx: wp.array2d(dtype=wp.int32),       # [N, MAX]
    out_sy: wp.array2d(dtype=wp.int32),
    out_sz: wp.array2d(dtype=wp.int32),
    out_species: wp.array2d(dtype=wp.int32),
) -> None:
    slot = int(0)
    for x in range(size_x):
        for y in range(size_y):
            v = mob_field[x, y]
            if v > 0 and slot < cap:
                out_sx[widx, slot] = origin_x + x
                out_sy[widx, slot] = origin_y + y
                out_sz[widx, slot] = heightmap[x, y] + 1 + window_origin_z
                out_species[widx, slot] = v - 1
                slot = slot + 1
    for s in range(slot, cap):
        out_sx[widx, s] = sentinel
        out_sy[widx, s] = sentinel
        out_sz[widx, s] = 0
        out_species[widx, s] = 0


# ---------------------------------------------------------------------------
# Host wrapper
# ---------------------------------------------------------------------------

@wp.struct
class GloboMobHomes:
    initial_x: wp.array2d(dtype=wp.int32)
    initial_y: wp.array2d(dtype=wp.int32)
    initial_z: wp.array2d(dtype=wp.int32)
    home_x: wp.array2d(dtype=wp.int32)
    home_y: wp.array2d(dtype=wp.int32)
    home_z: wp.array2d(dtype=wp.int32)
    species: wp.array2d(dtype=wp.int32)


@wp.kernel
def prepare_mob_seeds_kernel(state: TerrainRegionState, base: MobFieldSpecTable,
                             world_seed: int, roll: wp.array2d(dtype=wp.int32),
                             noise: wp.array2d(dtype=wp.int32)):
    slot,spec = wp.tid()
    seed = (world_seed ^ state.seed_mix[slot]) & 0x7fffffff
    roll[slot,spec] = (seed + base.roll_seed[spec]) & 0x7fffffff
    noise[slot,spec] = (seed + base.n_seed[spec]) & 0x7fffffff


@wp.kernel
def hatch_mob_field_batched_kernel(state: TerrainRegionState,
                                   voxels: wp.array4d(dtype=wp.uint8),
                                   height: wp.array3d(dtype=wp.int32),
                                   base: MobFieldSpecTable, roll: wp.array2d(dtype=wp.int32),
                                   noise: wp.array2d(dtype=wp.int32), halo: int,
                                   field: wp.array3d(dtype=wp.int32), nodes: wp.array3d(dtype=wp.int32)):
    slot,x,y = wp.tid()
    if state.worlds[slot] < 0:
        return
    spec = base
    spec.roll_seed = roll[slot]
    spec.n_seed = noise[slot]
    hatch_mob_column(voxels[slot],height[slot],voxels.shape[1],voxels.shape[2],voxels.shape[3],
                     state.origin_x[slot]+halo,state.origin_y[slot]+halo,spec,base.fill.shape[0],
                     field[slot],nodes[slot],x,y)


@wp.kernel
def emit_herds_batched_kernel(state: TerrainRegionState, voxels: wp.array4d(dtype=wp.uint8),
                              height: wp.array3d(dtype=wp.int32), base: MobFieldSpecTable,
                              roll: wp.array2d(dtype=wp.int32), noise: wp.array2d(dtype=wp.int32),
                              halo: int, field: wp.array3d(dtype=wp.int32),
                              nodes: wp.array3d(dtype=wp.int32)):
    slot,x,y = wp.tid()
    if state.worlds[slot] < 0:
        return
    spec = base
    spec.roll_seed = roll[slot]
    spec.n_seed = noise[slot]
    emit_herd_column(nodes[slot],voxels[slot],height[slot],voxels.shape[1],voxels.shape[2],voxels.shape[3],
                     state.origin_x[slot]+halo,state.origin_y[slot]+halo,spec,field[slot],x,y)


@wp.kernel
def compact_batched_mob_homes_kernel(state: TerrainRegionState,
                                     field: wp.array3d(dtype=wp.int32),
                                     height: wp.array3d(dtype=wp.int32), homes: GloboMobHomes,
                                     halo: int, origin_z: int, cap: int):
    slot = wp.tid()
    world = state.worlds[slot]
    if world < 0:
        return
    compact_window_mobs(world,field[slot],height[slot],field.shape[1],field.shape[2],cap,
                        state.origin_x[slot]+halo,state.origin_y[slot]+halo,origin_z,-1000000,
                        homes.initial_x,homes.initial_y,homes.initial_z,homes.species)


@wp.kernel
def reset_batched_mob_homes_kernel(indices: wp.array(dtype=wp.int32), homes: GloboMobHomes,
                                   mobs: MobStorage, health: wp.array(dtype=wp.float32),
                                   energy: wp.array(dtype=wp.float32)):
    slot,mob = wp.tid()
    world = indices[slot]
    if world < 0:
        return
    homes.home_x[world,mob] = homes.initial_x[world,mob]
    homes.home_y[world,mob] = homes.initial_y[world,mob]
    homes.home_z[world,mob] = homes.initial_z[world,mob]
    mobs.alive[world,mob] = 0
    species = homes.species[world,mob]
    mobs.hp[world,mob] = health[species]
    mobs.energy[world,mob] = energy[species]
    mobs.age[world,mob] = 0.0

def _build_spec_table(specs, soil_blocks, world_seed, device):
    from warpcraft.engine.spawn_nodes import PLACEMENT_NOISE

    n = len(specs)
    is_herd = np.zeros(n, np.int32); is_noise = np.zeros(n, np.int32)
    fill = np.zeros(n, np.float32); ymin = np.zeros(n, np.int32); ymax = np.zeros(n, np.int32)
    roll_seed = np.zeros(n, np.int32)
    n_off = np.zeros(n, np.float32); n_scale = np.zeros(n, np.float32); n_spread = np.ones(n, np.float32)
    n_seed = np.zeros(n, np.int32); n_oct = np.ones(n, np.int32); n_pers = np.full(n, 0.5, np.float32); n_lac = np.full(n, 2.0, np.float32)
    radius = np.zeros(n, np.int32); dmin = np.zeros(n, np.float32); dmax = np.zeros(n, np.float32); wsum = np.ones(n, np.float32)
    sp_a = np.zeros(n, np.int32); sp_b = np.zeros(n, np.int32); prob_a = np.ones(n, np.float32)
    soil = np.zeros(n * 256, np.int32)

    for i, sp in enumerate(specs):
        ymin[i] = int(sp.y_min); ymax[i] = int(min(sp.y_max, 2_000_000_000))
        roll_seed[i] = (int(world_seed) + i * 7919) & 0x7FFFFFFF
        w = list(sp.species_weights)
        if len(w) == 1:
            sp_a[i] = int(w[0][0]); sp_b[i] = int(w[0][0]); prob_a[i] = 1.0
        else:
            wa, wb = float(w[0][1]), float(w[1][1])
            sp_a[i] = int(w[0][0]); sp_b[i] = int(w[1][0]); prob_a[i] = wa / max(1e-9, wa + wb)
        wsum[i] = float(sum(wt for _, wt in w))
        eff = sp.surface_blocks if sp.surface_blocks is not None else soil_blocks
        for b in eff:
            soil[i * 256 + int(b)] = 1
        if sp.spawn_radius > 0:
            is_herd[i] = 1
            radius[i] = int(sp.spawn_radius)
            dmin[i] = float(sp.density_min); dmax[i] = float(max(sp.density_min, sp.density_max))
            fill[i] = float(sp.fill_ratio)  # node placement is fill_ratio for all herd specs
        elif sp.placement == PLACEMENT_NOISE:
            is_noise[i] = 1
            p = sp.noise_params
            n_off[i] = float(p.offset); n_scale[i] = float(p.scale); n_spread[i] = float(p.spread)
            n_seed[i] = (int(world_seed) + int(p.seed)) & 0x7FFFFFFF
            n_oct[i] = max(1, int(p.octaves)); n_pers[i] = float(p.persistence); n_lac[i] = float(p.lacunarity)
        else:
            fill[i] = float(sp.fill_ratio)

    with wp.ScopedDevice(device):
        t = MobFieldSpecTable()
        ia = lambda a: wp.array(a, dtype=int)
        fa = lambda a: wp.array(a, dtype=float)
        t.is_herd = ia(is_herd); t.is_noise = ia(is_noise); t.fill = fa(fill)
        t.ymin = ia(ymin); t.ymax = ia(ymax); t.roll_seed = ia(roll_seed)
        t.n_off = fa(n_off); t.n_scale = fa(n_scale); t.n_spread = fa(n_spread)
        t.n_seed = ia(n_seed); t.n_oct = ia(n_oct); t.n_pers = fa(n_pers); t.n_lac = fa(n_lac)
        t.radius = ia(radius); t.dmin = fa(dmin); t.dmax = fa(dmax); t.wsum = fa(wsum)
        t.sp_a = ia(sp_a); t.sp_b = ia(sp_b); t.prob_a = fa(prob_a); t.soil = ia(soil)
    return t


__all__ = [
    "MobFieldSpecTable",
]
