from __future__ import annotations

from warpcraft.engine.constants import (
    BLOCK_CLAY,
    BLOCK_GRAVEL,
    BLOCK_SAND,
    BLOCK_STONE,
)
from .blocks import (
    BLOCK_DUNELAND_SOIL,
    BLOCK_GRASSLAND_BARREN_SOIL,
    BLOCK_GRASSLAND_SOIL,
    BLOCK_HIGHLAND_SOIL,
    BLOCK_LIMESTONE,
    BLOCK_MARSHLAND_SOIL,
    BLOCK_SILT,
    BLOCK_WOODLAND_SOIL,
)
from warpcraft.engine.spawn_nodes import (
    PLACEMENT_FILL_RATIO,
    PLACEMENT_NOISE,
    NoiseParams,
    SpawnNodeSpec,
)

from .mob_catalog import (
    COW_FEMALE,
    COW_MALE,
    DARKASTHAAN,
    FIREPUFFIN,
    GAZELLE_FEMALE,
    GAZELLE_MALE,
    IMPETHU,
    KUBWAKUBWA,
    LAVAOX_FEMALE,
    LAVAOX_MALE,
    MONGOOSE,
    PEGASUN_FEMALE,
    PEGASUN_MALE,
    PUMA,
    SNEACHAN,
    WOLF_FEMALE,
    WOLF_MALE,
)

COW_SPEC = SpawnNodeSpec(
    mob_type="cow",
    species_weights=(
        (COW_FEMALE.species_id, 1.0),
        (COW_MALE.species_id, 1.0),
    ),
    placement=PLACEMENT_FILL_RATIO,
    fill_ratio=0.000060,
    y_min=1,
    y_max=600,
    spawn_radius=15,
    density_min=0.002,
    density_max=0.013,
)

PEGASUN_SPEC = SpawnNodeSpec(
    mob_type="pegasun",
    species_weights=(
        (PEGASUN_FEMALE.species_id, 0.4),
        (PEGASUN_MALE.species_id, 0.6),
    ),
    placement=PLACEMENT_NOISE,
    noise_params=NoiseParams(
        offset=0.0,
        scale=0.0015,
        spread=100,
        seed=1882,
        octaves=2,
        persistence=0.9,
        lacunarity=2.0,
    ),
    y_min=3,
    y_max=600,
    spawn_radius=0,
)

WOLF_SPEC = SpawnNodeSpec(
    mob_type="wolf",
    species_weights=(
        (WOLF_FEMALE.species_id, 0.5),
        (WOLF_MALE.species_id, 0.5),
    ),
    placement=PLACEMENT_NOISE,
    noise_params=NoiseParams(
        offset=0.0,
        scale=0.0010,
        spread=100,
        seed=1019,
        octaves=2,
        persistence=0.9,
        lacunarity=2.0,
    ),
    y_min=1,
    y_max=600,
    spawn_radius=0,
)

GAZELLE_SPEC = SpawnNodeSpec(
    mob_type="gazelle",
    species_weights=(
        (GAZELLE_FEMALE.species_id, 1.0),
        (GAZELLE_MALE.species_id, 1.0),
    ),
    placement=PLACEMENT_FILL_RATIO,
    fill_ratio=0.000060,
    y_min=1,
    y_max=40,
    surface_blocks=frozenset({BLOCK_GRASSLAND_SOIL}),
    spawn_radius=20,
    density_min=0.002,
    density_max=0.002,
)

SNEACHAN_SPEC = SpawnNodeSpec(
    mob_type="sneachan",
    species_weights=((SNEACHAN.species_id, 1.0),),
    placement=PLACEMENT_FILL_RATIO,
    fill_ratio=0.002,
    y_min=3,
    spawn_radius=0,
)

IMPETHU_SPEC = SpawnNodeSpec(
    mob_type="impethu",
    species_weights=((IMPETHU.species_id, 1.0),),
    placement=PLACEMENT_FILL_RATIO,
    fill_ratio=0.005,
    y_min=-1300,
    y_max=600,
    surface_blocks=frozenset({
        BLOCK_STONE,
        BLOCK_LIMESTONE,
        BLOCK_CLAY,
        BLOCK_SAND,
        BLOCK_GRAVEL,
        BLOCK_SILT,
    }),
    spawn_radius=0,
)

LAVAOX_SPEC = SpawnNodeSpec(
    mob_type="lavaox",
    species_weights=(
        (LAVAOX_FEMALE.species_id, 1.0),
        (LAVAOX_MALE.species_id, 1.0),
    ),
    placement=PLACEMENT_FILL_RATIO,
    fill_ratio=0.000035,
    y_min=1,
    y_max=600,
    surface_blocks=frozenset({BLOCK_DUNELAND_SOIL}),
    spawn_radius=15,
    density_min=0.001,
    density_max=0.007,
)

PUMA_SPEC = SpawnNodeSpec(
    mob_type="puma",
    species_weights=((PUMA.species_id, 1.0),),
    placement=PLACEMENT_NOISE,
    noise_params=NoiseParams(
        offset=0.0,
        scale=0.0010,
        spread=100,
        seed=1021,
        octaves=2,
        persistence=0.9,
        lacunarity=2.0,
    ),
    y_min=1,
    y_max=600,
    spawn_radius=0,
)

DARKASTHAAN_SPEC = SpawnNodeSpec(
    mob_type="darkasthaan",
    species_weights=((DARKASTHAAN.species_id, 1.0),),
    placement=PLACEMENT_FILL_RATIO,
    fill_ratio=0.00004,
    y_min=0,
    y_max=600,
    surface_blocks=frozenset({
        BLOCK_GRASSLAND_SOIL,
        BLOCK_GRASSLAND_BARREN_SOIL,
        BLOCK_WOODLAND_SOIL,
        BLOCK_MARSHLAND_SOIL,
        BLOCK_DUNELAND_SOIL,
        BLOCK_HIGHLAND_SOIL,
    }),
    spawn_radius=0,
)

KUBWAKUBWA_SPEC = SpawnNodeSpec(
    mob_type="kubwakubwa",
    species_weights=((KUBWAKUBWA.species_id, 1.0),),
    placement=PLACEMENT_FILL_RATIO,
    fill_ratio=0.0015,
    y_min=-150,
    y_max=600,
    surface_blocks=frozenset({
        BLOCK_STONE,
        BLOCK_LIMESTONE,
        BLOCK_CLAY,
        BLOCK_SAND,
        BLOCK_GRAVEL,
        BLOCK_SILT,
    }),
    spawn_radius=0,
)

MONGOOSE_SPEC = SpawnNodeSpec(
    mob_type="mongoose",
    species_weights=((MONGOOSE.species_id, 1.0),),
    placement=PLACEMENT_NOISE,
    noise_params=NoiseParams(
        offset=0.0,
        scale=0.0015,
        spread=100,
        seed=1020,
        octaves=2,
        persistence=0.9,
        lacunarity=2.0,
    ),
    y_min=1,
    y_max=600,
    spawn_radius=0,
)


FIREPUFFIN_SPEC = SpawnNodeSpec(
    mob_type="firepuffin",
    species_weights=((FIREPUFFIN.species_id, 1.0),),
    placement=PLACEMENT_FILL_RATIO,
    fill_ratio=0.000020,
    y_min=3,
    y_max=600,
    spawn_radius=0,
)


GLOBO_SPAWN_SPECS: tuple[SpawnNodeSpec, ...] = (
    COW_SPEC,
    PEGASUN_SPEC,
    WOLF_SPEC,
    GAZELLE_SPEC,
    SNEACHAN_SPEC,
    IMPETHU_SPEC,
    LAVAOX_SPEC,
    PUMA_SPEC,
    DARKASTHAAN_SPEC,
    KUBWAKUBWA_SPEC,
    MONGOOSE_SPEC,
    FIREPUFFIN_SPEC,
)


__all__ = [
    "COW_SPEC",
    "DARKASTHAAN_SPEC",
    "FIREPUFFIN_SPEC",
    "GAZELLE_SPEC",
    "GLOBO_SPAWN_SPECS",
    "IMPETHU_SPEC",
    "KUBWAKUBWA_SPEC",
    "LAVAOX_SPEC",
    "MONGOOSE_SPEC",
    "PEGASUN_SPEC",
    "PUMA_SPEC",
    "SNEACHAN_SPEC",
    "WOLF_SPEC",
]
