from __future__ import annotations

from dataclasses import dataclass


from warpcraft.engine.constants import (
    BLOCK_CLAY,
    BLOCK_GRAVEL,
    BLOCK_SAND,
    BLOCK_SNOW,
    BLOCK_STONE,
)
from .blocks import (
    BLOCK_DUNELAND_SOIL,
    BLOCK_GRASSLAND_SOIL,
    BLOCK_HIGHLAND_SOIL,
    BLOCK_LOAM,
    BLOCK_MARSHLAND_SOIL,
    BLOCK_SILT,
    BLOCK_WOODLAND_SOIL,
)

from .noise_params import _NoiseParams

@dataclass(frozen=True)
class BiomeDef:
    id: int
    name: str
    heat_point: float
    humid_point: float
    y_min: int
    y_max: int
    node_top: int = BLOCK_GRASSLAND_SOIL
    depth_top: int = 1
    node_filler: int = BLOCK_CLAY
    depth_filler: int = 2
    node_dust: int = 0              # 0 == no dust
    node_riverbed: int = BLOCK_SAND
    depth_riverbed: int = 2


_BIOMES: tuple[BiomeDef, ...] = (
    BiomeDef( 1, "grassland",          50,  50,    5,    90,
              node_top=BLOCK_GRASSLAND_SOIL, depth_top=1,
              node_filler=BLOCK_CLAY, depth_filler=2,
              node_riverbed=BLOCK_CLAY, depth_riverbed=1),
    BiomeDef( 2, "upland_grassland",   50,  50,   90,   100,
              node_top=BLOCK_GRASSLAND_SOIL, depth_top=1,
              node_filler=BLOCK_CLAY, depth_filler=2,
              node_riverbed=BLOCK_CLAY, depth_riverbed=1),
    BiomeDef( 3, "marshland",          75,  95,    5,     9,
              node_top=BLOCK_MARSHLAND_SOIL, depth_top=1,
              node_filler=BLOCK_SILT, depth_filler=6,
              node_riverbed=BLOCK_SILT, depth_riverbed=5),
    BiomeDef( 4, "highland",           35,  65,  100,   170,
              node_top=BLOCK_HIGHLAND_SOIL, depth_top=1,
              node_filler=BLOCK_GRAVEL, depth_filler=1,
              node_dust=BLOCK_SNOW,
              node_riverbed=BLOCK_GRAVEL, depth_riverbed=3),
    BiomeDef( 5, "duneland",           50,   5,    5,    19,
              node_top=BLOCK_DUNELAND_SOIL, depth_top=1,
              node_filler=BLOCK_SAND, depth_filler=5,
              node_riverbed=BLOCK_SAND, depth_riverbed=2),
    BiomeDef( 6, "woodland",           25,  75,    5,    29,
              node_top=BLOCK_WOODLAND_SOIL, depth_top=1,
              node_filler=BLOCK_LOAM, depth_filler=3,
              node_riverbed=BLOCK_LOAM, depth_riverbed=2),
    BiomeDef( 7, "snowcap",            25,  75,  170, 31000,
              node_top=BLOCK_SNOW, depth_top=2,
              node_filler=BLOCK_GRAVEL, depth_filler=2,
              node_dust=BLOCK_SNOW,
              node_riverbed=BLOCK_GRAVEL, depth_riverbed=2),
    BiomeDef( 8, "silty_beach",        50,  75,    1,     5,
              node_top=BLOCK_SILT, depth_top=1,
              node_filler=BLOCK_SILT, depth_filler=2,
              node_riverbed=BLOCK_SILT, depth_riverbed=4),
    BiomeDef( 9, "silty_beach_lower",  50,  75,  -10,     2,
              node_top=BLOCK_SILT, depth_top=1,
              node_filler=BLOCK_SILT, depth_filler=2,
              node_riverbed=BLOCK_SILT, depth_riverbed=4),
    BiomeDef(10, "sandy_beach",        50,  50,    1,     5,
              node_top=BLOCK_SAND, depth_top=1,
              node_filler=BLOCK_SAND, depth_filler=2,
              node_riverbed=BLOCK_SAND, depth_riverbed=4),
    BiomeDef(11, "sandy_beach_lower",  50,  50,  -10,     2,
              node_top=BLOCK_SAND, depth_top=1,
              node_filler=BLOCK_SAND, depth_filler=2,
              node_riverbed=BLOCK_SAND, depth_riverbed=4),
    BiomeDef(12, "gravel_beach",        5,  50,    1,     5,
              node_top=BLOCK_GRAVEL, depth_top=1,
              node_filler=BLOCK_GRAVEL, depth_filler=2,
              node_riverbed=BLOCK_GRAVEL, depth_riverbed=4),
    BiomeDef(13, "gravel_beach_lower",  5,  50,  -10,     2,
              node_top=BLOCK_GRAVEL, depth_top=1,
              node_filler=BLOCK_GRAVEL, depth_filler=2,
              node_riverbed=BLOCK_GRAVEL, depth_riverbed=4),
    BiomeDef(14, "shallow_ocean",      50,  50,  -30,   -10,
              node_top=BLOCK_SAND, depth_top=1,
              node_filler=BLOCK_SAND, depth_filler=3,
              node_riverbed=BLOCK_SAND, depth_riverbed=2),
    BiomeDef(15, "deep_ocean",         50,  50, -120,   -30,
              node_top=BLOCK_SILT, depth_top=1,
              node_filler=BLOCK_SILT, depth_filler=3,
              node_riverbed=BLOCK_SAND, depth_riverbed=2),
    BiomeDef(16, "underground",        50,  50, -1500, -120,
              node_top=BLOCK_STONE, depth_top=0,
              node_filler=BLOCK_STONE, depth_filler=0),
    BiomeDef(17, "deep_underground",   50,  50, -31000, -1500,
              node_top=BLOCK_STONE, depth_top=0,
              node_filler=BLOCK_STONE, depth_filler=0),
)

# Convenience name → id map so callers can write `GRASSLAND` etc.
BIOME_ID_BY_NAME = {b.name: b.id for b in _BIOMES}
BIOME_NONE = 0   # sentinel for "no eligible biome at this (heat, humid, y)"

GRASSLAND = BIOME_ID_BY_NAME["grassland"]
WOODLAND  = BIOME_ID_BY_NAME["woodland"]


# ---------------------------------------------------------------------------
# Noise fields
# ---------------------------------------------------------------------------

def _make_biome_noise_params(world_seed: int) -> dict[str, _NoiseParams]:
    # Heat and humidity use a 256-block feature scale; the 8-block blend
    # fields add smaller boundary variation. These are local tuning choices
    # for compact maps, using this module's value-noise sampler.
    return {
        "heat":        _NoiseParams(
            50.0, 50.0, (256, 256, 256),  5349, 3, 0.5, 2.0,
            world_seed=world_seed),
        "humid":       _NoiseParams(
            50.0, 50.0, (256, 256, 256),   842, 3, 0.5, 2.0,
            world_seed=world_seed),
        "heat_blend":  _NoiseParams(
             0.0,  1.5, (   8,    8,    8),    13, 2, 1.0, 2.0,
            world_seed=world_seed),
        "humid_blend": _NoiseParams(
             0.0,  1.5, (   8,    8,    8), 90003, 2, 1.0, 2.0,
            world_seed=world_seed),
    }


# A separate broad noise field adds woodland within its eligible altitude
# band. This local override gives tree placement a forest mask in addition
# to the heat/humidity classifier; it is not upstream biome parity.
def _make_forest_mask_params(world_seed: int) -> _NoiseParams:
    # Spread=320 on a 1024 world gives ~3 big coherent forest
    # zones per axis — woodlands feel like actual forests you can
    # spot from a distance, not a speckle pattern.
    return _NoiseParams(
        0.0, 1.0, (320, 320, 320), 8172, 3, 0.55, 2.0, world_seed=world_seed,
    )


# Columns above this forest-noise threshold become woodland when their
# altitude is eligible. Coverage depends on the seed and generated extent.
_FOREST_THRESHOLD = 0.0


__all__ = [
    "BiomeDef",
    "BIOME_ID_BY_NAME",
    "BIOME_NONE",
    "GRASSLAND",
    "WOODLAND",
]
