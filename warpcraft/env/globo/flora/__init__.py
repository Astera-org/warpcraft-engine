# Globo flora — env-owned plant declarations.
#
# This package is the env side of the engine/env split for plant
# rendering and behaviour.  The engine knows nothing about sari,
# tangkal, mushrooms, or any other species; it only reads the per-block
# tables (drawtype, collision_solid, light_emission, damage_per_second,
# climbable, …) that this package writes into MaterialTables.
#
# Pipeline at world build:
#
#   spec list (FloraSpec)        -- warpcraft/env/globo/flora/flora_set.py
#       │
#       ▼
#   register_flora(tables, ...)  -- writes per-block engine tables
#       │
#       ▼
#   build_fused_flora_table + scatter_*_fused_kernel
#       (warpcraft/env/globo/world_gen_batched.py) -- the batched GPU scatter
#       the live window generator launches to write flora block ids
#       into each world.
#
# After this, the engine sees a normal voxel world with per-block
# flags and renders the flora as plain xcross sprites.
from ..blocks import (
    BLOCK_ALAF,
    BLOCK_ANPERLA,
    BLOCK_BARLEY,
    BLOCK_BRAMBLES,
    BLOCK_BRONACH,
    BLOCK_CANA,
    BLOCK_CHALIN,
    BLOCK_COFFEE,
    BLOCK_DAMO,
    BLOCK_DAWN_CACTUS,
    BLOCK_DESCOR,
    BLOCK_EMBER,
    BLOCK_FLAME,
    BLOCK_GALANTA,
    BLOCK_GEMEDI,
    BLOCK_GITIRI,
    BLOCK_GLOW_STONE,
    BLOCK_GOLDCAP,
    BLOCK_GRIB_WEED,
    BLOCK_GUMBOLINE,
    BLOCK_HAKIMI,
    BLOCK_KAGUM_LEAVES,
    BLOCK_KAGUM_POD,
    BLOCK_KAGUM_TREE,
    BLOCK_BALLOO_HYCE_PLANT,
    BLOCK_KELP,
    BLOCK_MARBHAN,
    BLOCK_MERKI,
    BLOCK_MOMO,
    BLOCK_MOON_BERRY,
    BLOCK_NEBIYI,
    BLOCK_PAPAYA,
    BLOCK_POTATOES,
    BLOCK_PULSE_BLOSSOM,
    BLOCK_PULSE_BLOSSOM_ON,
    BLOCK_SARI,
    BLOCK_SASARAN_CONE,
    BLOCK_SASARAN_LEAVES,
    BLOCK_SASARAN_TREE,
    BLOCK_SEAGRASS,
    BLOCK_SEA_BEANS,
    BLOCK_SEA_LETTUCE,
    BLOCK_SUMAC,
    BLOCK_SUN_BERRY,
    BLOCK_TANAI,
    BLOCK_TASHVISH,
    BLOCK_THOKA,
    BLOCK_THORNS,
    BLOCK_THORNS_FRUIT,
    BLOCK_TIKEN,
    BLOCK_TIKUSATI,
    BLOCK_VANSANO,
    BLOCK_WIHA,
    BLOCK_ZUFANI,
    FLORA_BLOCK_BASE_ID,
)
from .flora_register import register_flora
from .flora_set import (
    ALAF,
    ANPERLA,
    BALLOO_HYCE_PLANT,
    BARLEY,
    BRAMBLES,
    BRONACH,
    CANA,
    CHALIN,
    COFFEE,
    DAMO,
    DAWN_CACTUS,
    DESCOR,
    GALANTA,
    GEMEDI,
    GITIRI,
    GLOBO_FLORA,
    GLOW_STONE,
    GOLDCAP,
    GRIB_WEED,
    GUMBOLINE,
    HAKIMI,
    KELP,
    MARBHAN,
    MERKI,
    MOMO,
    MOON_BERRY,
    NEBIYI,
    PAPAYA,
    POTATOES,
    PULSE_BLOSSOM,
    PULSE_BLOSSOM_ON,
    SARI,
    SEAGRASS,
    SEA_BEANS_DEEP,
    SEA_BEANS_DEEPER,
    SEA_BEANS_SHALLOW,
    SEA_LETTUCE,
    SUMAC,
    SUN_BERRY,
    TANAI,
    TASHVISH,
    THOKA,
    THORNS,
    THORNS_FRUIT,
    TIKEN,
    TIKUSATI,
    VANSANO,
    WIHA,
    ZUFANI,
)
from .flora_spec import FloraSpec


__all__ = [
    # Block ids
    "BLOCK_ALAF", "BLOCK_ANPERLA", "BLOCK_BARLEY", "BLOCK_BRAMBLES",
    "BLOCK_BALLOO_HYCE_PLANT",
    "BLOCK_BRONACH", "BLOCK_CANA", "BLOCK_CHALIN", "BLOCK_COFFEE",
    "BLOCK_DAMO", "BLOCK_DAWN_CACTUS",
    "BLOCK_DESCOR", "BLOCK_EMBER", "BLOCK_FLAME", "BLOCK_GALANTA", "BLOCK_GEMEDI", "BLOCK_GITIRI",
    "BLOCK_GLOW_STONE", "BLOCK_GOLDCAP", "BLOCK_GRIB_WEED",
    "BLOCK_GUMBOLINE", "BLOCK_HAKIMI",
    "BLOCK_KAGUM_LEAVES", "BLOCK_KAGUM_POD", "BLOCK_KAGUM_TREE",
    "BLOCK_KELP",
    "BLOCK_MARBHAN", "BLOCK_MERKI", "BLOCK_MOMO", "BLOCK_MOON_BERRY",
    "BLOCK_NEBIYI", "BLOCK_PAPAYA", "BLOCK_POTATOES",
    "BLOCK_PULSE_BLOSSOM", "BLOCK_PULSE_BLOSSOM_ON", "BLOCK_SARI",
    "BLOCK_SASARAN_CONE", "BLOCK_SASARAN_LEAVES", "BLOCK_SASARAN_TREE",
    "BLOCK_SEAGRASS", "BLOCK_SEA_BEANS", "BLOCK_SEA_LETTUCE",
    "BLOCK_SUMAC", "BLOCK_SUN_BERRY", "BLOCK_TANAI", "BLOCK_TASHVISH",
    "BLOCK_THOKA", "BLOCK_THORNS", "BLOCK_THORNS_FRUIT", "BLOCK_TIKEN", "BLOCK_TIKUSATI",
    "BLOCK_VANSANO", "BLOCK_WIHA", "BLOCK_ZUFANI",
    "FLORA_BLOCK_BASE_ID",
    # Specs
    "ALAF", "ANPERLA", "BALLOO_HYCE_PLANT", "BARLEY", "BRAMBLES",
    "BRONACH", "CANA",
    "CHALIN", "COFFEE",
    "DAMO", "DAWN_CACTUS", "DESCOR", "GALANTA", "GEMEDI", "GITIRI",
    "GLOW_STONE", "GOLDCAP", "GRIB_WEED", "GUMBOLINE", "HAKIMI",
    "KELP",
    "MARBHAN", "MERKI", "MOMO", "MOON_BERRY", "NEBIYI", "PAPAYA",
    "POTATOES", "PULSE_BLOSSOM", "PULSE_BLOSSOM_ON",
    "SARI",
    "SEAGRASS", "SEA_BEANS_SHALLOW", "SEA_BEANS_DEEP", "SEA_BEANS_DEEPER",
    "SEA_LETTUCE", "SUMAC", "SUN_BERRY",
    "TANAI", "TASHVISH", "THOKA",
    "THORNS", "THORNS_FRUIT", "TIKEN", "TIKUSATI", "VANSANO", "WIHA", "ZUFANI",
    "GLOBO_FLORA",
    # Helpers
    "FloraSpec",
    "register_flora",
]
