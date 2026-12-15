from __future__ import annotations

from enum import Enum

import warp as wp

class WorldGenMode(str, Enum):
    # How an env's world is produced. PREGEN_CPU, PREGEN_GPU and PROVIDED use ONE
    # big shared world (generated up front, or built by the caller) and copy the
    # exposed slab from it as the window slides (the classic source-backed path);
    # the last three STREAM the active window on the fly from per-world noise (no
    # stored world). The shared-world modes are Diamond-only; Globo uses the three
    # streaming modes.
    PREGEN_CPU = "pregen_cpu"          # one shared world from the CPU generator
    PREGEN_GPU = "pregen_gpu"          # one shared world from the GPU generator
    PROVIDED = "provided"              # one shared world supplied by the caller (source_world=...)
    STABLE_COMMON = "stable_common"    # streaming: every world identical (shared seed)
    STABLE_PER_AGENT = "stable_per_agent"  # streaming: each world distinct, stable across resets
    RANDOM = "random"                  # streaming: re-rolled every reset


@wp.func
def lattice_2d(cx: int, cy: int, field_seed: int, octave: int) -> float:
    seed = field_seed + octave * 1009
    offset = cx * 73856093 + cy * 19349663
    state = wp.rand_init(seed, offset)
    return wp.randf(state) * 2.0 - 1.0


@wp.func
def lattice_3d(cx: int, cy: int, cz: int, field_seed: int, octave: int) -> float:
    seed = field_seed + octave * 1009
    offset = cx * 73856093 + cy * 19349663 + cz * 83492791
    state = wp.rand_init(seed, offset)
    return wp.randf(state) * 2.0 - 1.0


@wp.func
def value_fbm_2d(
    x: float,
    y: float,
    offset: float,
    scale: float,
    spread_x: float,
    spread_y: float,
    field_seed: int,
    octaves: int,
    persistence: float,
    lacunarity: float,
) -> float:
    base_sx = wp.max(1.0, spread_x)
    base_sy = wp.max(1.0, spread_y)
    result = float(0.0)
    amplitude = float(1.0)
    total = float(0.0)
    freq = float(1.0)
    for octave in range(octaves):
        step_x = wp.max(1.0, base_sx / freq)
        step_y = wp.max(1.0, base_sy / freq)
        gx = x / step_x
        gy = y / step_y
        cx = int(wp.floor(gx))
        cy = int(wp.floor(gy))
        fx = gx - float(cx)
        fy = gy - float(cy)
        v00 = lattice_2d(cx, cy, field_seed, octave)
        v10 = lattice_2d(cx + 1, cy, field_seed, octave)
        v01 = lattice_2d(cx, cy + 1, field_seed, octave)
        v11 = lattice_2d(cx + 1, cy + 1, field_seed, octave)
        interp = (
            v00 * (1.0 - fx) * (1.0 - fy)
            + v10 * fx * (1.0 - fy)
            + v01 * (1.0 - fx) * fy
            + v11 * fx * fy
        )
        result += amplitude * interp
        total += amplitude
        amplitude *= persistence
        freq *= lacunarity
    if total > 0.0:
        result /= total
    return offset + scale * result


@wp.func
def value_fbm_3d(
    x: float,
    y: float,
    z: float,
    offset: float,
    scale: float,
    spread_x: float,
    spread_y: float,
    spread_z: float,
    field_seed: int,
    octaves: int,
    persistence: float,
    lacunarity: float,
) -> float:
    base_sx = wp.max(1.0, spread_x)
    base_sy = wp.max(1.0, spread_y)
    base_sz = wp.max(1.0, spread_z)
    result = float(0.0)
    amplitude = float(1.0)
    total = float(0.0)
    freq = float(1.0)
    for octave in range(octaves):
        step_x = wp.max(1.0, base_sx / freq)
        step_y = wp.max(1.0, base_sy / freq)
        step_z = wp.max(1.0, base_sz / freq)
        gx = x / step_x
        gy = y / step_y
        gz = z / step_z
        cx = int(wp.floor(gx))
        cy = int(wp.floor(gy))
        cz = int(wp.floor(gz))
        fx = gx - float(cx)
        fy = gy - float(cy)
        fz = gz - float(cz)
        c000 = lattice_3d(cx, cy, cz, field_seed, octave)
        c100 = lattice_3d(cx + 1, cy, cz, field_seed, octave)
        c010 = lattice_3d(cx, cy + 1, cz, field_seed, octave)
        c110 = lattice_3d(cx + 1, cy + 1, cz, field_seed, octave)
        c001 = lattice_3d(cx, cy, cz + 1, field_seed, octave)
        c101 = lattice_3d(cx + 1, cy, cz + 1, field_seed, octave)
        c011 = lattice_3d(cx, cy + 1, cz + 1, field_seed, octave)
        c111 = lattice_3d(cx + 1, cy + 1, cz + 1, field_seed, octave)
        c00 = c000 * (1.0 - fx) + c100 * fx
        c10 = c010 * (1.0 - fx) + c110 * fx
        c01 = c001 * (1.0 - fx) + c101 * fx
        c11 = c011 * (1.0 - fx) + c111 * fx
        c0 = c00 * (1.0 - fy) + c10 * fy
        c1 = c01 * (1.0 - fy) + c11 * fy
        interp = c0 * (1.0 - fz) + c1 * fz
        result += amplitude * interp
        total += amplitude
        amplitude *= persistence
        freq *= lacunarity
    if total > 0.0:
        result /= total
    return offset + scale * result


@wp.func
def cave_carved(
    x: float,
    y: float,
    z: float,
    base_seed: int,
    spag_spread: float,
    spag_thresh: float,
    cheese_spread: float,
    cheese_thresh: float,
) -> bool:
    na = value_fbm_3d(x, y, z, 0.0, 1.0,
                       spag_spread, spag_spread, spag_spread,
                       base_seed + 101, 2, 0.5, 2.0)
    if wp.abs(na) < spag_thresh:
        nb = value_fbm_3d(x, y, z, 0.0, 1.0,
                           spag_spread, spag_spread, spag_spread,
                           base_seed + 202, 2, 0.5, 2.0)
        if wp.abs(nb) < spag_thresh:
            return True
    nc = value_fbm_3d(x, y, z, 0.0, 1.0,
                       cheese_spread, cheese_spread, cheese_spread,
                       base_seed + 303, 1, 1.0, 2.0)
    if nc > cheese_thresh:
        return True
    return False


@wp.struct
class NoiseField:
    offset: float
    scale: float
    spread_x: float
    spread_y: float
    seed: int
    octaves: int
    persistence: float
    lacunarity: float


@wp.func
def eval_field_2d_seeded(x: float, y: float, f: NoiseField, sm: int) -> float:
    return value_fbm_2d(x, y, f.offset, f.scale, f.spread_x, f.spread_y,
                         f.seed ^ sm, f.octaves, f.persistence, f.lacunarity)


@wp.func
def world_hash(origin_x: int, x: int, origin_y: int, y: int) -> int:
    return (origin_x + x) * 73856093 + (origin_y + y) * 19349663
