from __future__ import annotations

# Procedural texture-table builders for the Globo environment's *block*
# palette.  Two entry points:
#
#   * `build_globo_texture_tables` — opaque block faces (stone, grass,
#     ores, tree wood, biome soils, etc.).
#   * `build_globo_xcross_tables`  — Luanti-style plantlike sprites
#     (tall grass, flowers, mushrooms, fruit dangles).
#
# Mob visuals are built by the engine mesh bank from generated geometry and
# skins, with optional asset-directory overrides declared by each catalog.
import numpy as np

from warpcraft.engine.constants import (
    ALL_FACES,
    BLOCK_BEDROCK,
    BLOCK_BROWN_MUSHROOM,
    BLOCK_CLAY,
    BLOCK_COAL_ORE,
    BLOCK_DIAMOND_ORE,
    BLOCK_DIRT,
    BLOCK_EMERALD_ORE,
    BLOCK_GOLD_ORE,
    BLOCK_GRASS,
    BLOCK_GRAVEL,
    BLOCK_IRON_ORE,
    BLOCK_LAPIS_ORE,
    BLOCK_LAVA,
    BLOCK_LEAVES,
    BLOCK_RED_FLOWER,
    BLOCK_RED_MUSHROOM,
    BLOCK_REDSTONE_ORE,
    BLOCK_SAND,
    BLOCK_SNOW,
    BLOCK_SNOW_LAYER,
    BLOCK_STONE,
    BLOCK_TALLGRASS,
    BLOCK_WATER,
    BLOCK_WOOD,
    BLOCK_YELLOW_FLOWER,
    FACE_NEG_Z,
    FACE_POS_Z,
    SIDE_FACES,
)
from warpcraft.engine.material_tables import FACE_COLOR_TABLE_SIZE
from .blocks import (
    BLOCK_DUNELAND_SOIL,
    BLOCK_EGG,
    BLOCK_FRESHWATER,
    BLOCK_GRASSLAND_BARREN_SOIL,
    GLOBO_MOB_EGG_BLOCKS,
    BLOCK_GRASSLAND_SOIL,
    BLOCK_HIGHLAND_SOIL,
    BLOCK_LIMESTONE,
    BLOCK_LOAM,
    BLOCK_MARAKA_LEAVES,
    BLOCK_MARAKA_NUT,
    BLOCK_MARAKA_TREE,
    BLOCK_MARSHLAND_SOIL,
    BLOCK_SILT,
    BLOCK_TANGKAL_FRUIT,
    BLOCK_TANGKAL_LEAVES,
    BLOCK_TANGKAL_TREE,
    BLOCK_WOODLAND_SOIL,
)
from warpcraft.engine.texture_atlas import (
    TEXTURE_SIZE,
    build_face_texture_index,
    build_texture_atlas_rgba,
)
from warpcraft.resources import ResourceId
from warpcraft.resources.asset_directory import load_visual_texture, resolve_asset_directory

# Env-owned flora — see warpcraft/env/globo/flora/.  We iterate over the
# canonical catalogue when wiring sprites so adding a new species
# is a one-liner in flora_set.py instead of a hardcoded line here.
from .flora import (
    BLOCK_EMBER,
    BLOCK_FLAME,
    BLOCK_KAGUM_LEAVES,
    BLOCK_KAGUM_POD,
    BLOCK_KAGUM_TREE,
    BLOCK_SASARAN_CONE,
    BLOCK_SASARAN_LEAVES,
    BLOCK_SASARAN_TREE,
    GLOBO_FLORA,
)

# Reuse environment-independent procedural generators from resources.voxel_textures.
from warpcraft.resources.voxel_textures import (
    generate_bedrock_texture,
    generate_brown_mushroom_texture,
    generate_coal_ore_texture,
    generate_diamond_ore_texture,
    generate_dirt_texture,
    generate_emerald_ore_texture,
    generate_gold_ore_texture,
    generate_grass_side_texture,
    generate_grass_top_texture,
    generate_gravel_texture,
    generate_iron_ore_texture,
    generate_lapis_ore_texture,
    generate_lava_texture,
    generate_leaves_texture,
    generate_log_side_texture,
    generate_log_top_texture,
    generate_red_flower_texture,
    generate_red_mushroom_texture,
    generate_redstone_ore_texture,
    generate_sand_texture,
    generate_snow_texture,
    generate_stone_texture,
    generate_tallgrass_texture,
    generate_water_texture,
    generate_yellow_flower_texture,
)


TOP_BOTTOM_FACES = (FACE_POS_Z, FACE_NEG_Z)


# Logical PNG slots preserve the upstream filename mapping for user packs.
# Without an override, each slot receives deterministic generated artwork.
GLOBO_ENV_ANCHOR = "warpcraft.env.globo"


def _globo_png(name: str):
    """Resolve a nodes_nature logical sprite slot.

    The short name receives the nodes_nature_ prefix; generated art is used
    unless the selected asset directory provides a matching PNG."""
    return load_visual_texture(
        ResourceId(GLOBO_ENV_ANCHOR, f"nodes_nature/textures/nodes_nature_{name}.png"),
        resolve_asset_directory(),
        size=(TEXTURE_SIZE, TEXTURE_SIZE),
    )


def _main_png(name: str):
    """Resolve a main-mod logical sprite slot, generating art when no override exists.

    The name is the filename without .png under env/globo/main/textures."""
    return load_visual_texture(
        ResourceId(GLOBO_ENV_ANCHOR, f"main/textures/{name}.png"),
        resolve_asset_directory(),
        size=(TEXTURE_SIZE, TEXTURE_SIZE),
    )


def _animals_png(name: str):
    return load_visual_texture(
        ResourceId(GLOBO_ENV_ANCHOR, f"animals/textures/animals_{name}.png"),
        resolve_asset_directory(),
        size=(TEXTURE_SIZE, TEXTURE_SIZE),
    )


def _flora_png(spec):
    """Resolve a flora spec to generated RGBA pixels or its selected PNG override.

    The logical path is relative to warpcraft/env/globo and preserves the
    nodes_nature/textures or main/textures namespace used by asset packs."""
    return load_visual_texture(
        ResourceId(GLOBO_ENV_ANCHOR, spec.texture_path),
        resolve_asset_directory(),
        size=(TEXTURE_SIZE, TEXTURE_SIZE),
    )


# ---------------------------------------------------------------------------
# Block atlases
# ---------------------------------------------------------------------------

def build_globo_texture_tables() -> tuple[np.ndarray, np.ndarray]:
    """Build RGBA cube-face atlas and face_texture_index for Globo blocks.

    Returns (atlas_rgba, face_texture_index) matching the engine's
    MaterialTables contract.  Only includes blocks that appear in Globo.
    """
    textures: list[np.ndarray] = []
    face_assignments: dict[int, dict[int, int]] = {}

    def _add(block_id: int, faces: tuple[int, ...], tex: np.ndarray) -> None:
        tex_id = len(textures)
        textures.append(tex)
        if block_id not in face_assignments:
            face_assignments[block_id] = {}
        for f in faces:
            face_assignments[block_id][f] = tex_id

    # Natural world blocks.
    _add(BLOCK_DIRT, ALL_FACES, generate_dirt_texture())
    _add(BLOCK_GRASS, SIDE_FACES, generate_grass_side_texture())
    _add(BLOCK_GRASS, (FACE_POS_Z,), generate_grass_top_texture())
    _add(BLOCK_GRASS, (FACE_NEG_Z,), generate_dirt_texture(seed=40))
    _add(BLOCK_STONE, ALL_FACES, generate_stone_texture())
    _add(BLOCK_BEDROCK, ALL_FACES, generate_bedrock_texture())
    _add(BLOCK_SAND, ALL_FACES, generate_sand_texture())
    _add(BLOCK_WATER, ALL_FACES, generate_water_texture())
    _add(BLOCK_LEAVES, ALL_FACES, generate_leaves_texture())
    _add(BLOCK_SNOW, ALL_FACES, generate_snow_texture())
    _add(BLOCK_SNOW_LAYER, ALL_FACES, generate_snow_texture())
    _add(BLOCK_GRAVEL, ALL_FACES, generate_gravel_texture())

    # Log (BLOCK_WOOD) — bark on sides, tree rings on top/bottom.
    _add(BLOCK_WOOD, SIDE_FACES, generate_log_side_texture())
    _add(BLOCK_WOOD, (FACE_POS_Z, FACE_NEG_Z), generate_log_top_texture())

    # Decorative ores — visual variety in underground stone.
    _add(BLOCK_COAL_ORE, ALL_FACES, generate_coal_ore_texture())
    _add(BLOCK_IRON_ORE, ALL_FACES, generate_iron_ore_texture())
    _add(BLOCK_DIAMOND_ORE, ALL_FACES, generate_diamond_ore_texture())
    _add(BLOCK_GOLD_ORE, ALL_FACES, generate_gold_ore_texture())
    _add(BLOCK_REDSTONE_ORE, ALL_FACES, generate_redstone_ore_texture())
    _add(BLOCK_LAPIS_ORE, ALL_FACES, generate_lapis_ore_texture())
    _add(BLOCK_EMERALD_ORE, ALL_FACES, generate_emerald_ore_texture())

    # Lava — glowing underground pools.
    _add(BLOCK_LAVA, ALL_FACES, generate_lava_texture())

    _add(BLOCK_EMBER, ALL_FACES, _main_png("ember"))

    egg_tex = _animals_png("gundu_eggs")
    _add(BLOCK_EGG, ALL_FACES, egg_tex)
    for _mob_egg in GLOBO_MOB_EGG_BLOCKS:
        _add(int(_mob_egg), ALL_FACES, egg_tex)

    # Vegetation sprites rendered as cube faces.
    _add(BLOCK_TALLGRASS, ALL_FACES, generate_tallgrass_texture())
    _add(BLOCK_RED_FLOWER, ALL_FACES, generate_red_flower_texture())
    _add(BLOCK_YELLOW_FLOWER, ALL_FACES, generate_yellow_flower_texture())
    _add(BLOCK_BROWN_MUSHROOM, ALL_FACES, generate_brown_mushroom_texture())
    _add(BLOCK_RED_MUSHROOM, ALL_FACES, generate_red_mushroom_texture())

    # Globo biome surface palette — soil textures with distinct
    # top (`*_soil.png`) and side (`*_soil_side.png`) faces, matching
    # the originals in `globo/mods/nodes_nature/textures/`.  Bottom
    # also uses the side texture so the underside of a cliff looks
    # like dirt rather than grass.
    _add(BLOCK_GRASSLAND_SOIL,        (FACE_POS_Z,),    _globo_png("grassland_soil"))
    _add(BLOCK_GRASSLAND_SOIL,        SIDE_FACES,       _globo_png("grassland_soil_side"))
    _add(BLOCK_GRASSLAND_SOIL,        (FACE_NEG_Z,),    _globo_png("grassland_soil_side"))
    _add(BLOCK_WOODLAND_SOIL,         (FACE_POS_Z,),    _globo_png("woodland_soil"))
    _add(BLOCK_WOODLAND_SOIL,         SIDE_FACES,       _globo_png("woodland_soil_side"))
    _add(BLOCK_WOODLAND_SOIL,         (FACE_NEG_Z,),    _globo_png("woodland_soil_side"))
    _add(BLOCK_MARSHLAND_SOIL,        (FACE_POS_Z,),    _globo_png("marshland_soil"))
    _add(BLOCK_MARSHLAND_SOIL,        SIDE_FACES,       _globo_png("marshland_soil_side"))
    _add(BLOCK_MARSHLAND_SOIL,        (FACE_NEG_Z,),    _globo_png("marshland_soil_side"))
    _add(BLOCK_DUNELAND_SOIL,         (FACE_POS_Z,),    _globo_png("duneland_soil"))
    _add(BLOCK_DUNELAND_SOIL,         SIDE_FACES,       _globo_png("duneland_soil_side"))
    _add(BLOCK_DUNELAND_SOIL,         (FACE_NEG_Z,),    _globo_png("duneland_soil_side"))
    _add(BLOCK_HIGHLAND_SOIL,         (FACE_POS_Z,),    _globo_png("highland_soil"))
    _add(BLOCK_HIGHLAND_SOIL,         SIDE_FACES,       _globo_png("highland_soil_side"))
    _add(BLOCK_HIGHLAND_SOIL,         (FACE_NEG_Z,),    _globo_png("highland_soil_side"))
    _add(BLOCK_GRASSLAND_BARREN_SOIL, (FACE_POS_Z,),    _globo_png("grassland_barren_soil"))
    _add(BLOCK_GRASSLAND_BARREN_SOIL, SIDE_FACES,       _globo_png("grassland_barren_soil_side"))
    _add(BLOCK_GRASSLAND_BARREN_SOIL, (FACE_NEG_Z,),    _globo_png("grassland_barren_soil_side"))
    # Single-texture biome blocks.
    _add(BLOCK_SILT,      ALL_FACES, _globo_png("silt"))
    _add(BLOCK_LOAM,      ALL_FACES, _globo_png("loam"))
    _add(BLOCK_LIMESTONE, ALL_FACES, _globo_png("limestone"))
    _add(BLOCK_CLAY,      ALL_FACES, _globo_png("clay"))

    # Tree texture slots resolve to generated art or PNG overrides. Trunks
    # have separate bark and end-grain faces; leaves and fruit share one tile.
    _add(BLOCK_MARAKA_TREE,    SIDE_FACES,        _globo_png("maraka_tree"))
    _add(BLOCK_MARAKA_TREE,    TOP_BOTTOM_FACES,  _globo_png("maraka_tree_top"))
    _add(BLOCK_MARAKA_LEAVES,  ALL_FACES,         _globo_png("maraka_leaves"))
    _add(BLOCK_MARAKA_NUT,     ALL_FACES,         _globo_png("maraka_nut"))
    _add(BLOCK_TANGKAL_TREE,   SIDE_FACES,        _globo_png("tangkal_tree"))
    _add(BLOCK_TANGKAL_TREE,   TOP_BOTTOM_FACES,  _globo_png("tangkal_tree_top"))
    _add(BLOCK_TANGKAL_LEAVES, ALL_FACES,         _globo_png("tangkal_leaves"))
    _add(BLOCK_TANGKAL_FRUIT,  ALL_FACES,         _globo_png("tangkal_fruit"))
    _add(BLOCK_FRESHWATER,     ALL_FACES,         _globo_png("freshwater"))

    # Kagum tree — saltwater coast specialist.  Trunk uses bark side
    # texture and end-grain top, leaves and pods load as cube-face
    # fallbacks (the renderer also has xcross slots for the pod).
    _add(BLOCK_KAGUM_TREE,     SIDE_FACES,        _globo_png("kagum_tree"))
    _add(BLOCK_KAGUM_TREE,     TOP_BOTTOM_FACES,  _globo_png("kagum_tree_top"))
    _add(BLOCK_KAGUM_LEAVES,   ALL_FACES,         _globo_png("kagum_leaves"))
    _add(BLOCK_KAGUM_POD,      ALL_FACES,         _globo_png("kagum_pod"))
    # Sasaran tree — alpine pine.
    _add(BLOCK_SASARAN_TREE,   SIDE_FACES,        _globo_png("sasaran_tree"))
    _add(BLOCK_SASARAN_TREE,   TOP_BOTTOM_FACES,  _globo_png("sasaran_tree_top"))
    _add(BLOCK_SASARAN_LEAVES, ALL_FACES,         _globo_png("sasaran_leaves"))
    _add(BLOCK_SASARAN_CONE,   ALL_FACES,         _globo_png("sasaran_cone"))

    # Env-owned flora — every species also gets a cube-face entry so
    # any code path that treats the block as a cube (icons, fallbacks,
    # mistaken drawtype lookups) still sees the right texture.  The
    # drawtype selects the xcross atlas for plantlike entries; cube flora
    # such as glow stone uses these cube faces.
    for spec in GLOBO_FLORA:
        _add(spec.block_id, ALL_FACES, _flora_png(spec))

    # Terrain-surface slab blocks — top face uses the biome's surface texture
    # (same as the full block's top face) so the slab top is visually continuous
    # with the surrounding terrain.  Side and bottom faces use the side texture
    # so the slab blends with the cliff face it sits on.
    from .stairs import (
        BLOCK_DUNELAND_SOIL_STAIR,
        BLOCK_GRASSLAND_BARREN_SOIL_STAIR,
        BLOCK_GRASSLAND_SOIL_STAIR,
        BLOCK_HIGHLAND_SOIL_STAIR,
        BLOCK_MARSHLAND_SOIL_STAIR,
        BLOCK_SILT_STAIR,
        BLOCK_WOODLAND_SOIL_STAIR,
    )
    _STAIR_SIDE_FACES = SIDE_FACES + (FACE_NEG_Z,)
    _add(BLOCK_GRASSLAND_SOIL_STAIR,        (FACE_POS_Z,),     _globo_png("grassland_soil"))
    _add(BLOCK_GRASSLAND_SOIL_STAIR,        _STAIR_SIDE_FACES, _globo_png("grassland_soil_side"))
    _add(BLOCK_WOODLAND_SOIL_STAIR,         (FACE_POS_Z,),     _globo_png("woodland_soil"))
    _add(BLOCK_WOODLAND_SOIL_STAIR,         _STAIR_SIDE_FACES, _globo_png("woodland_soil_side"))
    _add(BLOCK_MARSHLAND_SOIL_STAIR,        (FACE_POS_Z,),     _globo_png("marshland_soil"))
    _add(BLOCK_MARSHLAND_SOIL_STAIR,        _STAIR_SIDE_FACES, _globo_png("marshland_soil_side"))
    _add(BLOCK_DUNELAND_SOIL_STAIR,         (FACE_POS_Z,),     _globo_png("duneland_soil"))
    _add(BLOCK_DUNELAND_SOIL_STAIR,         _STAIR_SIDE_FACES, _globo_png("duneland_soil_side"))
    _add(BLOCK_HIGHLAND_SOIL_STAIR,         (FACE_POS_Z,),     _globo_png("highland_soil"))
    _add(BLOCK_HIGHLAND_SOIL_STAIR,         _STAIR_SIDE_FACES, _globo_png("highland_soil_side"))
    _add(BLOCK_GRASSLAND_BARREN_SOIL_STAIR, (FACE_POS_Z,),     _globo_png("grassland_barren_soil"))
    _add(BLOCK_GRASSLAND_BARREN_SOIL_STAIR, _STAIR_SIDE_FACES, _globo_png("grassland_barren_soil_side"))
    _add(BLOCK_SILT_STAIR,                  ALL_FACES,         _globo_png("silt"))

    atlas = build_texture_atlas_rgba(tuple(textures))
    face_index = build_face_texture_index((FACE_COLOR_TABLE_SIZE, 6), face_assignments)
    return atlas, face_index


def generate_egg_texture() -> np.ndarray:
    """Procedurally generate a 128x128 egg texture (no PNG needed)."""
    S = TEXTURE_SIZE
    img = np.zeros((S, S, 4), dtype=np.uint8)

    # Egg colours.
    shell = np.array([245, 230, 202, 255], dtype=np.uint8)
    highlight = np.array([255, 245, 225, 255], dtype=np.uint8)
    shadow = np.array([210, 190, 160, 255], dtype=np.uint8)

    cx, cy = S // 2, S // 2
    # Semi-axes: wider near bottom, narrower at top (egg shape).
    rx = S * 0.30  # horizontal radius
    ry = S * 0.42  # vertical radius

    for y in range(S):
        for x in range(S):
            # Egg-shaped implicit: ((x-cx)/rx)^2 + ((y-cy)/ry)^2 <= 1
            # with slight top-narrowing: shrink rx when y < cy.
            dy = (y - cy) / ry
            top_squeeze = 1.0 - 0.25 * max(0.0, -dy)  # narrower at top
            dx = (x - cx) / (rx * top_squeeze)
            dist2 = dx * dx + dy * dy
            if dist2 > 1.0:
                continue
            # Shading: left-top = highlight, right-bottom = shadow.
            shade = dx * 0.5 + dy * 0.3
            if shade < -0.25:
                img[y, x] = highlight
            elif shade > 0.35:
                img[y, x] = shadow
            else:
                img[y, x] = shell

    return img


def build_globo_xcross_tables() -> tuple[np.ndarray, np.ndarray]:
    """Build xcross atlas and per-block index for Globo vegetation.

    Returns (xcross_atlas_rgba, xcross_block_index).
    """
    textures: list[np.ndarray] = []
    block_index = np.full((FACE_COLOR_TABLE_SIZE,), -1, dtype=np.int32)

    def _add_xcross(block_id: int, tex: np.ndarray) -> None:
        tex_id = len(textures)
        textures.append(tex)
        block_index[block_id] = tex_id

    _add_xcross(BLOCK_EGG, generate_egg_texture())
    _add_xcross(BLOCK_TALLGRASS, generate_tallgrass_texture())
    _add_xcross(BLOCK_FLAME, _main_png("flame"))
    _add_xcross(BLOCK_RED_FLOWER, generate_red_flower_texture())
    _add_xcross(BLOCK_YELLOW_FLOWER, generate_yellow_flower_texture())
    _add_xcross(BLOCK_BROWN_MUSHROOM, generate_brown_mushroom_texture())
    _add_xcross(BLOCK_RED_MUSHROOM, generate_red_mushroom_texture())
    # Globo species decorations drawn as xcross sprites — matches
    # Luanti `drawtype = "plantlike"` for fruits, nuts and sari
    # trailers.
    _add_xcross(BLOCK_MARAKA_NUT, _globo_png("maraka_nut"))
    _add_xcross(BLOCK_TANGKAL_FRUIT, _globo_png("tangkal_fruit"))

    # All four tree-species leaves are `drawtype="plantlike"` in Lua
    # (leaning xcross sprites with place_param2=4), and so are the
    # fruits / pods / cones.  Register both leaves and fruits in the
    # xcross atlas so the renderer picks them up when materials.py sets
    # MaterialTables.drawtype to DRAWTYPE_XCROSS for these blocks.
    _add_xcross(BLOCK_MARAKA_LEAVES,  _globo_png("maraka_leaves"))
    _add_xcross(BLOCK_TANGKAL_LEAVES, _globo_png("tangkal_leaves"))
    _add_xcross(BLOCK_KAGUM_LEAVES,   _globo_png("kagum_leaves"))
    _add_xcross(BLOCK_KAGUM_POD,      _globo_png("kagum_pod"))
    _add_xcross(BLOCK_SASARAN_LEAVES, _globo_png("sasaran_leaves"))
    _add_xcross(BLOCK_SASARAN_CONE,   _globo_png("sasaran_cone"))

    # Env-owned flora — driven by GLOBO_FLORA so new species need only
    # be appended in flora_set.py.  Texture path is taken straight from
    # `spec.texture_path`, which already encodes the mod folder
    # (nodes_nature vs main) and exact filename.
    for spec in GLOBO_FLORA:
        _add_xcross(spec.block_id, _flora_png(spec))

    atlas = build_texture_atlas_rgba(tuple(textures))
    return atlas, block_index


__all__ = [
    "build_globo_texture_tables",
    "build_globo_xcross_tables",
]
