from __future__ import annotations

from dataclasses import dataclass


from .blocks import (
    BLOCK_FRESHWATER,
    BLOCK_MARAKA_LEAVES,
    BLOCK_MARAKA_NUT,
    BLOCK_MARAKA_TREE,
    BLOCK_TANGKAL_FRUIT,
    BLOCK_TANGKAL_LEAVES,
    BLOCK_TANGKAL_TREE,
)

from .flora import (
    BLOCK_KAGUM_LEAVES,
    BLOCK_KAGUM_POD,
    BLOCK_KAGUM_TREE,
    BLOCK_SARI,
    BLOCK_SASARAN_CONE,
    BLOCK_SASARAN_LEAVES,
    BLOCK_SASARAN_TREE,
)
from warpcraft.engine.mts_schematic import (
    SCHEM_IGNORE,
    Schematic,
    load_mts,
)

from warpcraft.resources import ResourceId
from warpcraft.resources.asset_directory import resolve_asset_directory, resolve_resource_override
from .generated_trees import generate_tree_schematic

from .biomes import BIOME_ID_BY_NAME, GRASSLAND, WOODLAND
from .noise_params import _NoiseParams


# ---------------------------------------------------------------------------
# Globo node-name to BLOCK_* mapping
# ---------------------------------------------------------------------------
#
# Translation from Luanti node names the Globo mod ships with to our
# per-species `BLOCK_*` ids.  `tree_mark` is Luanti's placement
# anchor — maps to `SCHEM_IGNORE` so it never overwrites the soil
# underneath the trunk.  Explicit schematic `air` cells map to
# IGNORE too so we don't punch holes through neighbouring blocks.

_GLOBO_NAME_MAP: dict[str, int] = {
    "air":                             int(SCHEM_IGNORE),
    "nodes_nature:tree_mark":          int(SCHEM_IGNORE),
    # Maraka palette.
    "nodes_nature:maraka_tree":        int(BLOCK_MARAKA_TREE),
    "nodes_nature:maraka_leaves":      int(BLOCK_MARAKA_LEAVES),
    "nodes_nature:maraka_nut":         int(BLOCK_MARAKA_NUT),
    # Tangkal palette.
    "nodes_nature:tangkal_tree":       int(BLOCK_TANGKAL_TREE),
    "nodes_nature:tangkal_leaves":     int(BLOCK_TANGKAL_LEAVES),
    "nodes_nature:tangkal_fruit":      int(BLOCK_TANGKAL_FRUIT),
    # Sari is a trunk-side decoration that appears in tangkal_tree.
    "nodes_nature:sari":               int(BLOCK_SARI),
    # Kagum palette for coastal trees and their light-emitting fruit.
    "nodes_nature:kagum_tree":         int(BLOCK_KAGUM_TREE),
    "nodes_nature:kagum_leaves":       int(BLOCK_KAGUM_LEAVES),
    "nodes_nature:kagum_pod":          int(BLOCK_KAGUM_POD),
    # Sasaran palette — alpine pine.
    "nodes_nature:sasaran_tree":       int(BLOCK_SASARAN_TREE),
    "nodes_nature:sasaran_leaves":     int(BLOCK_SASARAN_LEAVES),
    "nodes_nature:sasaran_cone":       int(BLOCK_SASARAN_CONE),
    # Maraka base pool.
    "nodes_nature:freshwater_source":  int(BLOCK_FRESHWATER),
}


def _load_tree_schematic(short_name: str) -> Schematic:
    schematic_resource = ResourceId("warpcraft.env.globo", f"main/schematics/{short_name}.mts")
    schematic_path = resolve_resource_override(schematic_resource, resolve_asset_directory())
    if schematic_path is not None:
        return load_mts(str(schematic_path), name_to_block=_GLOBO_NAME_MAP)
    return generate_tree_schematic(short_name)


# ---------------------------------------------------------------------------
# Decoration spec
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DecorationSpec:
    name: str
    biome_id: int
    schematic: Schematic
    place_offset_y: int
    y_max_luanti: int
    y_min_luanti: int
    fill_ratio: float | None
    noise_params: _NoiseParams | None
    random_rotation: bool = True
    place_center_xy: bool = True


# ---------------------------------------------------------------------------
# Tree decoration rules adapted from the upstream catalog.

def make_tree_decoration_specs(world_seed: int) -> list[DecorationSpec]:
    schs = {
        short: _load_tree_schematic(short)
        for short in (
            "maraka_tree",
            "tangkal_old", "tangkal_tree", "tangkal_young",
            "kagum1", "sasaran1",
        )
    }

    return [
        # Maraka patches inside grassland — clustered by Perlin
        DecorationSpec(
            name="maraka_grassland",
            biome_id=GRASSLAND,
            schematic=schs["maraka_tree"],
            place_offset_y=-3,
            y_max_luanti=22,
            y_min_luanti=1,
            fill_ratio=None,
            noise_params=_NoiseParams(
                0.00, 0.0007, (250, 250, 250), 222, 3, 0.7, 2.0,
                world_seed=world_seed,
            ),
        ),
        # Maraka in woodland
        DecorationSpec(
            name="maraka_woodland",
            biome_id=WOODLAND,
            schematic=schs["maraka_tree"],
            place_offset_y=-3,
            y_max_luanti=40,
            y_min_luanti=1,
            fill_ratio=0.006,
            noise_params=None,
        ),
        # The old tangkal form has the broadest generated crown.
        DecorationSpec(
            name="tangkal_old",
            biome_id=WOODLAND,
            schematic=schs["tangkal_old"],
            place_offset_y=-5,
            y_max_luanti=25,
            y_min_luanti=1,
            fill_ratio=0.0009,
            noise_params=None,
        ),
        # The adult form is taller than young tangkal.
        DecorationSpec(
            name="tangkal_adult",
            biome_id=WOODLAND,
            schematic=schs["tangkal_tree"],
            place_offset_y=-5,
            y_max_luanti=25,
            y_min_luanti=1,
            fill_ratio=0.0007,
            noise_params=None,
        ),
        # Young tangkal uses the smallest tangkal prototype.
        DecorationSpec(
            name="tangkal_young",
            biome_id=WOODLAND,
            schematic=schs["tangkal_young"],
            place_offset_y=-3,
            y_max_luanti=25,
            y_min_luanti=1,
            fill_ratio=0.0005,
            noise_params=None,
        ),
        # Sasaran — alpine pine on grassland soil at y_min=50 (covers both
        # grassland 5..90 and upland_grassland 90..100).
        DecorationSpec(
            name="sasaran_grassland",
            biome_id=GRASSLAND,
            schematic=schs["sasaran1"],
            place_offset_y=-4,
            y_max_luanti=31000,
            y_min_luanti=50,
            fill_ratio=None,
            noise_params=_NoiseParams(
                -0.5, 0.65, (128, 128, 128), 51122, 3, 0.5, 2.0,
                world_seed=world_seed,
            ),
        ),
        DecorationSpec(
            name="sasaran_upland",
            biome_id=BIOME_ID_BY_NAME["upland_grassland"],
            schematic=schs["sasaran1"],
            place_offset_y=-4,
            y_max_luanti=31000,
            y_min_luanti=50,
            fill_ratio=None,
            noise_params=_NoiseParams(
                -0.5, 0.65, (128, 128, 128), 51122, 3, 0.5, 2.0,
                world_seed=world_seed,
            ),
        ),
        # Kagum — saltwater coast tree.  Lua scatters on
        # silt_wet_salty (silty beach biomes), y_min=-1, y_max=3.
        # Two specs cover both biome variants.
        DecorationSpec(
            name="kagum_beach_upper",
            biome_id=BIOME_ID_BY_NAME["silty_beach"],
            schematic=schs["kagum1"],
            place_offset_y=0,
            y_max_luanti=3,
            y_min_luanti=-1,
            fill_ratio=None,
            noise_params=_NoiseParams(
                0.0, 0.065, (128, 128, 128), 51122, 3, 0.5, 2.0,
                world_seed=world_seed,
            ),
        ),
        DecorationSpec(
            name="kagum_beach_lower",
            biome_id=BIOME_ID_BY_NAME["silty_beach_lower"],
            schematic=schs["kagum1"],
            place_offset_y=0,
            y_max_luanti=3,
            y_min_luanti=-1,
            fill_ratio=None,
            noise_params=_NoiseParams(
                0.0, 0.065, (128, 128, 128), 51122, 3, 0.5, 2.0,
                world_seed=world_seed,
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------


__all__ = [
    "DecorationSpec",
    "make_tree_decoration_specs",
]
