from __future__ import annotations

# Generation passes consume coherent views of the selected batch, authored
# noise rules, column results and the region permitted to receive features.
# Arrays remain in their existing dense storage; packets only bind addresses.
import warp as wp


@wp.struct
class TerrainBatchCoordinates:
    world_indices: wp.array(dtype=wp.int32)
    origin_x: wp.array(dtype=wp.int32)
    origin_y: wp.array(dtype=wp.int32)
    seed_mix: wp.array(dtype=wp.int32)


@wp.struct
class ColumnNoiseTable:
    offset: wp.array(dtype=wp.float32)
    scale: wp.array(dtype=wp.float32)
    spread_x: wp.array(dtype=wp.float32)
    spread_y: wp.array(dtype=wp.float32)
    seed: wp.array(dtype=wp.int32)
    octaves: wp.array(dtype=wp.int32)
    persistence: wp.array(dtype=wp.float32)
    lacunarity: wp.array(dtype=wp.float32)


@wp.struct
class TerrainColumnState:
    surface_height: wp.array3d(dtype=wp.float32)
    river_height: wp.array3d(dtype=wp.float32)
    slope: wp.array3d(dtype=wp.float32)
    in_river: wp.array3d(dtype=wp.uint8)


@wp.struct
class TerrainDensityNoise:
    offset: float
    scale: float
    spread_x: float
    spread_y: float
    spread_z: float
    seed: int
    octaves: int
    persistence: float
    lacunarity: float


@wp.struct
class TerrainCaveRules:
    margin: float
    floor: float
    seed: int
    spaghetti_spread: float
    spaghetti_thresh: float
    cheese_spread: float
    cheese_thresh: float


@wp.struct
class RiverProfile:
    size_factor: float
    depth_bed: float


@wp.struct
class TerrainWriteRegion:
    x: int
    y: int
    width: int
    height: int
