# Biome definitions and climate-based biome selection for world generation.
#
# Each biome defines terrain shape, surface blocks, tree types, and vegetation.
# A 2D climate noise map (temperature + moisture) selects the biome per column.
# The CPU generator smooths biome height transitions using its blend radius.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from warpcraft.engine.constants import (
    BLOCK_ACACIA_LEAVES,
    BLOCK_ACACIA_LOG,
    BLOCK_BIRCH_LEAVES,
    BLOCK_BIRCH_LOG,
    BLOCK_BROWN_MUSHROOM,
    BLOCK_CACTUS,
    BLOCK_COARSE_DIRT,
    BLOCK_DARK_OAK_LEAVES,
    BLOCK_DARK_OAK_LOG,
    BLOCK_DEAD_BUSH,
    BLOCK_DIRT,
    BLOCK_FERN,
    BLOCK_GRASS,
    BLOCK_HARDENED_CLAY,
    BLOCK_HUGE_MUSHROOM_CAP,
    BLOCK_HUGE_MUSHROOM_STEM,
    BLOCK_JUNGLE_LEAVES,
    BLOCK_JUNGLE_LOG,
    BLOCK_LEAVES,
    BLOCK_LILY_PAD,
    BLOCK_MELON,
    BLOCK_MYCELIUM,
    BLOCK_PACKED_ICE,
    BLOCK_PODZOL,
    BLOCK_RED_FLOWER,
    BLOCK_RED_MUSHROOM,
    BLOCK_SAND,
    BLOCK_SNOW,
    BLOCK_SNOW_LAYER,
    BLOCK_SPRUCE_LEAVES,
    BLOCK_SPRUCE_LOG,
    BLOCK_STAINED_CLAY_BROWN,
    BLOCK_STAINED_CLAY_ORANGE,
    BLOCK_STAINED_CLAY_RED,
    BLOCK_STAINED_CLAY_WHITE,
    BLOCK_STAINED_CLAY_YELLOW,
    BLOCK_STONE,
    BLOCK_TALLGRASS,
    BLOCK_VINE,
    BLOCK_WOOD,
    BLOCK_YELLOW_FLOWER,
)


# ---------------------------------------------------------------------------
# BiomeDef: per-biome parameters consumed by the world generator.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BiomeDef:
    name: str
    # Terrain shape: height_offset is added to the world base height,
    # amplitude multiplies the local noise.  The generator supplies their world-height scale.
    height_offset: float = 0.0        # fraction of base_height to add
    amplitude: float = 1.0            # multiplier on default amplitude
    # Surface blocks.
    surface_block: int = BLOCK_GRASS
    subsurface_block: int = BLOCK_DIRT
    filler_block: int = BLOCK_STONE
    # Tree parameters.
    tree_type: str = "none"           # "oak", "birch", "spruce", "jungle", "acacia", "dark_oak"
    tree_density: float = 0.0
    tree_height_min: int = 4
    tree_height_max: int = 6
    # Vegetation: list of (block_id, density) placed on the surface.
    vegetation: tuple = ()
    # Snow cover.
    has_snow_cover: bool = False
    # Swamp-style lowered water table (blocks below surface height).
    water_table_depth: int = 0
    # Passive mobs that may spawn on this biome's surface, encoded by
    # species name as registered in the env's mob catalog (e.g.
    # `warpcraft.env.diamond.mob_catalog.DIAMOND_MOB_CATALOG`).  Empty = no
    # passive spawn for this biome.  Mirrors Minecraft 1.11.2's
    # per-biome `spawnableCreatureList` — the world generator picks a
    # uniform-random species from this tuple when seeding a pack on
    # this biome's column.  Names that do not resolve in the active
    # catalog are silently dropped at spawn time so a partial port
    # does not crash world-gen.
    passive_mobs: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# All 17 biome definitions.
# ---------------------------------------------------------------------------
# Spawnable creature lists below mirror Minecraft 1.11.2's
# `BiomeGenBase.spawnableCreatureList` per biome.  Names must resolve in
# the active env's mob catalog (for diamond, see warpcraft/env/diamond/mob_catalog.py);
# unknown names are silently dropped at spawn time.

BIOME_PLAINS = BiomeDef(
    name="plains",
    height_offset=0.0,
    amplitude=0.5,
    tree_type="oak",
    tree_density=0.003,
    vegetation=(
        (BLOCK_TALLGRASS, 0.08),
        (BLOCK_YELLOW_FLOWER, 0.005),
        (BLOCK_RED_FLOWER, 0.003),
    ),
    passive_mobs=("cow", "pig", "sheep", "chicken", "horse", "rabbit"),
)

BIOME_FOREST = BiomeDef(
    name="forest",
    height_offset=0.05,
    amplitude=0.8,
    tree_type="oak",
    tree_density=0.04,
    vegetation=(
        (BLOCK_TALLGRASS, 0.04),
        (BLOCK_BROWN_MUSHROOM, 0.003),
    ),
    passive_mobs=("cow", "pig", "sheep", "chicken", "wolf"),
)

BIOME_BIRCH_FOREST = BiomeDef(
    name="birch_forest",
    height_offset=0.05,
    amplitude=0.8,
    tree_type="birch",
    tree_density=0.04,
    vegetation=(
        (BLOCK_TALLGRASS, 0.04),
        (BLOCK_YELLOW_FLOWER, 0.005),
    ),
    passive_mobs=("cow", "pig", "sheep", "chicken"),
)

BIOME_ROOFED_FOREST = BiomeDef(
    name="roofed_forest",
    height_offset=0.05,
    amplitude=0.7,
    tree_type="dark_oak",
    tree_density=0.06,
    vegetation=(
        (BLOCK_BROWN_MUSHROOM, 0.01),
        (BLOCK_RED_MUSHROOM, 0.005),
    ),
    passive_mobs=("cow", "pig", "sheep", "chicken"),
)

BIOME_DESERT = BiomeDef(
    name="desert",
    height_offset=-0.05,
    amplitude=0.3,
    surface_block=BLOCK_SAND,
    subsurface_block=BLOCK_SAND,
    vegetation=(
        (BLOCK_CACTUS, 0.004),
        (BLOCK_DEAD_BUSH, 0.003),
    ),
    # MC 1.11.2 desert biomes spawn rabbits exclusively — cows/pigs etc
    # need grass-block tops which deserts don't have.
    passive_mobs=("rabbit",),
)

BIOME_SAVANNA = BiomeDef(
    name="savanna",
    height_offset=0.0,
    amplitude=0.4,
    surface_block=BLOCK_GRASS,
    subsurface_block=BLOCK_DIRT,
    tree_type="acacia",
    tree_density=0.008,
    vegetation=(
        (BLOCK_TALLGRASS, 0.06),
    ),
    # MC savanna spawns cows/sheep/horses/chickens (and later llamas);
    # no pigs in vanilla savanna.
    passive_mobs=("cow", "sheep", "horse", "chicken"),
)

BIOME_JUNGLE = BiomeDef(
    name="jungle",
    height_offset=0.05,
    amplitude=0.9,
    tree_type="jungle",
    tree_density=0.05,
    tree_height_min=8,
    tree_height_max=16,
    vegetation=(
        (BLOCK_FERN, 0.06),
        (BLOCK_VINE, 0.02),
        (BLOCK_MELON, 0.002),
    ),
    # MC jungles spawn chickens + ocelots (parrots only added in 1.12).
    passive_mobs=("chicken", "ocelot"),
)

BIOME_TAIGA = BiomeDef(
    name="taiga",
    height_offset=0.05,
    amplitude=0.8,
    tree_type="spruce",
    tree_density=0.03,
    tree_height_min=6,
    tree_height_max=10,
    vegetation=(
        (BLOCK_FERN, 0.04),
        (BLOCK_BROWN_MUSHROOM, 0.003),
    ),
    # Taiga shares plains animals + wolves and rabbits.
    passive_mobs=("cow", "pig", "sheep", "chicken", "wolf", "rabbit"),
)

BIOME_COLD_TAIGA = BiomeDef(
    name="cold_taiga",
    height_offset=0.05,
    amplitude=0.8,
    surface_block=BLOCK_SNOW_LAYER,
    tree_type="spruce",
    tree_density=0.03,
    tree_height_min=6,
    tree_height_max=10,
    vegetation=(
        (BLOCK_FERN, 0.02),
    ),
    # Cold taiga: wolves + rabbits only (no warm-weather livestock).
    passive_mobs=("wolf", "rabbit"),
)

BIOME_MEGA_TAIGA = BiomeDef(
    name="mega_taiga",
    height_offset=0.08,
    amplitude=0.9,
    surface_block=BLOCK_PODZOL,
    subsurface_block=BLOCK_COARSE_DIRT,
    tree_type="spruce",
    tree_density=0.04,
    tree_height_min=10,
    tree_height_max=18,
    vegetation=(
        (BLOCK_FERN, 0.05),
        (BLOCK_BROWN_MUSHROOM, 0.005),
    ),
    passive_mobs=("wolf", "rabbit"),
)

BIOME_EXTREME_HILLS = BiomeDef(
    name="extreme_hills",
    height_offset=0.3,
    amplitude=2.5,
    tree_type="oak",
    tree_density=0.005,
    vegetation=(
        (BLOCK_TALLGRASS, 0.02),
    ),
    # MC extreme hills spawn cows/sheep/pigs/chickens (and llamas in 1.11+).
    passive_mobs=("cow", "pig", "sheep", "chicken"),
)

BIOME_SWAMPLAND = BiomeDef(
    name="swampland",
    height_offset=-0.08,
    amplitude=0.3,
    tree_type="oak",
    tree_density=0.015,
    water_table_depth=2,
    vegetation=(
        (BLOCK_VINE, 0.02),
        (BLOCK_LILY_PAD, 0.01),
        (BLOCK_BROWN_MUSHROOM, 0.005),
    ),
    # MC vanilla swamps spawn no passive mobs — only slimes/witches at night.
    passive_mobs=(),
)

BIOME_ICE_PLAINS = BiomeDef(
    name="ice_plains",
    height_offset=-0.02,
    amplitude=0.3,
    surface_block=BLOCK_SNOW,
    subsurface_block=BLOCK_DIRT,
    has_snow_cover=True,
    # Rabbits + polar bears (we don't have polar bear; rabbit only).
    passive_mobs=("rabbit",),
)

BIOME_ICE_SPIKES = BiomeDef(
    name="ice_spikes",
    height_offset=-0.02,
    amplitude=0.3,
    surface_block=BLOCK_SNOW,
    subsurface_block=BLOCK_PACKED_ICE,
    has_snow_cover=True,
    passive_mobs=("rabbit",),
)

BIOME_MESA = BiomeDef(
    name="mesa",
    height_offset=0.15,
    amplitude=1.5,
    surface_block=BLOCK_HARDENED_CLAY,
    subsurface_block=BLOCK_HARDENED_CLAY,
    filler_block=BLOCK_HARDENED_CLAY,
    vegetation=(
        (BLOCK_DEAD_BUSH, 0.002),
    ),
    # MC mesa: no passive spawns in vanilla.
    passive_mobs=(),
)

BIOME_MUSHROOM_ISLAND = BiomeDef(
    name="mushroom_island",
    height_offset=0.05,
    amplitude=0.6,
    surface_block=BLOCK_MYCELIUM,
    subsurface_block=BLOCK_DIRT,
    tree_type="mushroom",
    tree_density=0.015,
    tree_height_min=5,
    tree_height_max=8,
    vegetation=(
        (BLOCK_RED_MUSHROOM, 0.02),
        (BLOCK_BROWN_MUSHROOM, 0.02),
    ),
    # Mushroom Island is the only biome where mooshrooms spawn in vanilla,
    # and they're the ONLY mob that spawns there (hostiles are blocked).
    passive_mobs=("mooshroom",),
)

BIOME_FLOWER_FOREST = BiomeDef(
    name="flower_forest",
    height_offset=0.05,
    amplitude=0.8,
    tree_type="oak",
    tree_density=0.02,
    vegetation=(
        (BLOCK_RED_FLOWER, 0.03),
        (BLOCK_YELLOW_FLOWER, 0.03),
        (BLOCK_TALLGRASS, 0.06),
    ),
    passive_mobs=("cow", "pig", "sheep", "chicken", "rabbit", "horse"),
)


# ---------------------------------------------------------------------------
# Climate lookup table.
#
# Temperature buckets: FROZEN (0), COLD (1), WARM (2), HOT (3)
# Moisture buckets:    DRY (0), MEDIUM (1), WET (2), VERY_WET (3)
# ---------------------------------------------------------------------------
_CLIMATE_TABLE = {
    # (temp_bucket, moisture_bucket) -> BiomeDef
    (0, 0): BIOME_ICE_PLAINS,
    (0, 1): BIOME_ICE_SPIKES,
    (0, 2): BIOME_COLD_TAIGA,
    (0, 3): BIOME_MUSHROOM_ISLAND,
    (1, 0): BIOME_EXTREME_HILLS,
    (1, 1): BIOME_TAIGA,
    (1, 2): BIOME_MEGA_TAIGA,
    (1, 3): BIOME_ROOFED_FOREST,
    (2, 0): BIOME_PLAINS,
    (2, 1): BIOME_FOREST,
    (2, 2): BIOME_BIRCH_FOREST,
    (2, 3): BIOME_SWAMPLAND,
    (3, 0): BIOME_DESERT,
    (3, 1): BIOME_SAVANNA,
    (3, 2): BIOME_JUNGLE,
    (3, 3): BIOME_FLOWER_FOREST,
}

# Rare biome replacements: list of (base_biome_name, rare_biome, chance).
# These add variety within a climate zone — the rare biome occasionally
# replaces the base biome at individual columns.
_RARE_BIOME_REPLACEMENTS: list[tuple[str, "BiomeDef", float]] = [
    (BIOME_PLAINS.name, BIOME_FLOWER_FOREST, 0.08),
    (BIOME_DESERT.name, BIOME_MESA, 0.10),
]

# Biome scale: approximate width of one biome region in blocks.
BIOME_SCALE = 80


# ---------------------------------------------------------------------------
# Climate noise → biome map for an entire world.
# ---------------------------------------------------------------------------
def generate_biome_map(
    size_x: int,
    size_y: int,
    *,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[BiomeDef]]:
    """Return (biome_id_map[size_x, size_y], biome_list) from climate noise.

    biome_id_map contains integer indices into biome_list.
    """
    from warpcraft.env.diamond.world_gen import _fractal_noise_2d

    # Two independent climate noise fields.  Use a large scale so biome
    # regions are ~BIOME_SCALE blocks wide, but add a coarse low-frequency
    # layer so temperature/moisture span the full [0,1] range even in small
    # worlds — otherwise all 4 buckets may not appear.
    scale = max(16, BIOME_SCALE)
    temp_fine = _fractal_noise_2d((size_x, size_y), rng=rng, octaves=3, base_scale=scale)
    temp_coarse = _fractal_noise_2d((size_x, size_y), rng=rng, octaves=1, base_scale=max(size_x, size_y) // 2)
    moisture_fine = _fractal_noise_2d((size_x, size_y), rng=rng, octaves=3, base_scale=scale)
    moisture_coarse = _fractal_noise_2d((size_x, size_y), rng=rng, octaves=1, base_scale=max(size_x, size_y) // 2)

    # Blend fine detail with a coarse gradient to vary climate across the map.
    temp_noise = 0.6 * temp_fine + 0.4 * temp_coarse
    moisture_noise = 0.6 * moisture_fine + 0.4 * moisture_coarse

    # Normalize to [0, 1].
    def _norm(arr: np.ndarray) -> np.ndarray:
        lo, hi = arr.min(), arr.max()
        if hi - lo < 1e-6:
            return np.full_like(arr, 0.5)
        return (arr - lo) / (hi - lo)

    temp_norm = _norm(temp_noise)
    moist_norm = _norm(moisture_noise)

    # Quantize to 4 buckets using percentiles so each bucket gets ~25% of
    # the area regardless of noise distribution shape.
    def _percentile_bucket(arr: np.ndarray) -> np.ndarray:
        flat = arr.ravel()
        q25, q50, q75 = np.percentile(flat, [25, 50, 75])
        out = np.zeros_like(arr, dtype=np.int32)
        out[arr >= q25] = 1
        out[arr >= q50] = 2
        out[arr >= q75] = 3
        return out

    temp_bucket = _percentile_bucket(temp_norm)
    moist_bucket = _percentile_bucket(moist_norm)

    # Build the climate → biome lookup as a 4×4 array of BiomeDef objects.
    all_biomes: list[BiomeDef] = []
    biome_name_to_id: dict[str, int] = {}

    def _get_id(biome: BiomeDef) -> int:
        if biome.name not in biome_name_to_id:
            biome_name_to_id[biome.name] = len(all_biomes)
            all_biomes.append(biome)
        return biome_name_to_id[biome.name]

    # Pre-register all biomes from the climate table and rare replacements.
    climate_id_table = np.zeros((4, 4), dtype=np.int32)
    for (tb, mb), biome in _CLIMATE_TABLE.items():
        climate_id_table[tb, mb] = _get_id(biome)
    for _, rare_biome, _ in _RARE_BIOME_REPLACEMENTS:
        _get_id(rare_biome)

    # Vectorized climate → biome mapping.
    biome_id_map = climate_id_table[temp_bucket, moist_bucket]

    # Apply rare biome replacements.
    rare_noise = rng.random((size_x, size_y))
    for base_name, rare_biome, rare_chance in _RARE_BIOME_REPLACEMENTS:
        base_id = biome_name_to_id.get(base_name, -1)
        rare_id = biome_name_to_id[rare_biome.name]
        if base_id >= 0:
            mask = (biome_id_map == base_id) & (rare_noise < rare_chance)
            biome_id_map[mask] = rare_id

    return biome_id_map, all_biomes


# ---------------------------------------------------------------------------
# Tree shape helpers — log/leaf block pairs per tree type.
# ---------------------------------------------------------------------------
TREE_BLOCKS: dict[str, tuple[int, int]] = {
    "oak": (BLOCK_WOOD, BLOCK_LEAVES),
    "birch": (BLOCK_BIRCH_LOG, BLOCK_BIRCH_LEAVES),
    "spruce": (BLOCK_SPRUCE_LOG, BLOCK_SPRUCE_LEAVES),
    "jungle": (BLOCK_JUNGLE_LOG, BLOCK_JUNGLE_LEAVES),
    "acacia": (BLOCK_ACACIA_LOG, BLOCK_ACACIA_LEAVES),
    "dark_oak": (BLOCK_DARK_OAK_LOG, BLOCK_DARK_OAK_LEAVES),
    "mushroom": (BLOCK_HUGE_MUSHROOM_STEM, BLOCK_HUGE_MUSHROOM_CAP),
}


# Mesa clay band pattern (repeating Z layers).
MESA_CLAY_BANDS = [
    BLOCK_HARDENED_CLAY,
    BLOCK_STAINED_CLAY_ORANGE,
    BLOCK_STAINED_CLAY_ORANGE,
    BLOCK_HARDENED_CLAY,
    BLOCK_STAINED_CLAY_YELLOW,
    BLOCK_HARDENED_CLAY,
    BLOCK_STAINED_CLAY_RED,
    BLOCK_STAINED_CLAY_RED,
    BLOCK_HARDENED_CLAY,
    BLOCK_STAINED_CLAY_WHITE,
    BLOCK_STAINED_CLAY_BROWN,
    BLOCK_HARDENED_CLAY,
]
