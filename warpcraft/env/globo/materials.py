from __future__ import annotations

# Globo material authoring: build block tables before uploading
# world storage. Terrain, flora and inventory drops share this one catalog;
# collision, break timing and stack limits remain Globo's rules.
import numpy as np
from warpcraft.engine.constants import BLOCK_LAVA, BLOCK_SNOW_LAYER, BLOCK_WATER
from .blocks import (
    BLOCK_MARAKA_LEAVES,
    BLOCK_MARAKA_TREE,
    BLOCK_TANGKAL_LEAVES,
    BLOCK_TANGKAL_TREE,
    BLOCK_TANGLER_HEART,
)
from warpcraft.engine.material_tables import (
    DRAWTYPE_XCROSS,
    MaterialTables,
    build_default_block_alpha_table,
    build_default_climbable_table,
    build_default_collision_solid_table,
    build_default_damage_per_second_table,
    build_default_drawtype_table,
    build_default_face_color_table,
    build_default_gravity_affected_table,
    build_default_light_emission_table,
    build_default_liquid_drag_table,
    build_default_pushable_table,
    mark_material_blocks,
    set_block_nodebox,
)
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
    register_flora,
)


_COLOR_GLOW_FLOWER_CYAN = 0x33CCAA
_COLOR_EGG_SHELL = 0xF5E6CA
_COLOR_SLEEP_ITEM = 0x4A6A9E  # muted blue — sleep action slot
_COLOR_FRESHWATER = 0x5AA8D4
_COLOR_GRASSLAND_SOIL_TOP = 0x5A8035
_COLOR_GRASSLAND_SOIL_SIDE = 0x6B5028
_COLOR_WOODLAND_SOIL = 0x2E5028
_COLOR_MARSHLAND_SOIL = 0x3A4428
_COLOR_DUNELAND_SOIL = 0xC8A868
_COLOR_HIGHLAND_SOIL = 0x7A8A55
_COLOR_GRASSLAND_BARREN_SOIL = 0x8C8050
_COLOR_SILT = 0x8C6B45
_COLOR_LOAM = 0x6B4A28
_COLOR_LIMESTONE = 0xC8C8B0
_COLOR_MARAKA_TREE = 0x6B4E36
_COLOR_MARAKA_LEAVES = 0x3D6A2E
_COLOR_MARAKA_NUT = 0x8C5A28
_COLOR_TANGKAL_TREE = 0x5A4028
_COLOR_TANGKAL_LEAVES = 0x4A7A2A
_COLOR_TANGKAL_FRUIT = 0xCC5020


def build_globo_material_tables() -> MaterialTables:
    """Merge engine/default and Globo texture tables, then bind task rules.

    Generated art and explicit asset overrides use the same catalog. All
    collision, flora, mining, drop and stack policies are authored here before
    the engine uploads these authored material tables.
    """
    from warpcraft.env.globo.textures import build_globo_texture_tables, build_globo_xcross_tables
    from warpcraft.engine.default_textures import merge_env_texture_tables_rgba

    # Globo's procedural cube and xcross textures go after the base atlases.
    globo_atlas, globo_face_tex = build_globo_texture_tables()
    globo_xcross_atlas, globo_xcross_index = build_globo_xcross_tables()
    atlas_rgba, face_tex, xcross_atlas, xcross_index = merge_env_texture_tables_rgba(
        globo_atlas, globo_face_tex, globo_xcross_atlas, globo_xcross_index,
    )

    # Globo registers BLOCK_WATER as a Luanti-style viscous liquid: drag
    # rate of 20 (1/s) against gravity = -9.81 yields a terminal sink
    # velocity of about -0.5 b/s, so the player drifts down gently for
    # several seconds instead of plummeting — same bobbing feel the
    # upstream Luanti mod gets out of `default:water_source`.  Other
    # liquids (e.g. lava) stay at 0 and behave like dry voxels for
    # vertical physics; horizontal `lava_speed` is still applied by
    # the engine via MovementConfig.
    liquid_drag = build_default_liquid_drag_table()
    liquid_drag[BLOCK_WATER] = 20.0

    tables = MaterialTables(
        face_colors=build_default_face_color_table(),
        collision_solid=build_default_collision_solid_table(),
        pushable=build_default_pushable_table(),
        gravity_affected=build_default_gravity_affected_table(),
        texture_atlas_rgba=np.ascontiguousarray(atlas_rgba),
        face_texture_index=face_tex,
        drawtype=build_default_drawtype_table(),
        xcross_texture_atlas_rgba=np.ascontiguousarray(xcross_atlas),
        xcross_texture_index=xcross_index,
        light_emission=build_default_light_emission_table(),
        block_alpha=build_default_block_alpha_table(),
        liquid_drag=liquid_drag,
        damage_per_second=build_default_damage_per_second_table(),
        climbable=build_default_climbable_table(),
    )

    _wire_globo_blocks(tables)

    # Hand the env-owned flora set its slot in the engine tables.
    # After this call, every species in GLOBO_FLORA has its drawtype,
    # collision, climb, light, damage and replaceable bits set; the
    # engine will treat the block ids as ordinary voxels from there.
    register_flora(tables, GLOBO_FLORA)

    tables.damage_per_second[BLOCK_MARAKA_LEAVES] = 50

    tables.damage_per_second[BLOCK_LAVA] = 200

    # Tree leaves in Luanti are `drawtype="plantlike"` with
    # `place_param2=4` — leaning xcross sprites, not solid cubes.
    # Fruits / pods / cones use the same render path.
    for leaf_block in (
        BLOCK_MARAKA_LEAVES, BLOCK_TANGKAL_LEAVES,
        BLOCK_KAGUM_LEAVES, BLOCK_SASARAN_LEAVES,
    ):
        tables.drawtype[leaf_block] = int(DRAWTYPE_XCROSS)
        tables.collision_solid[leaf_block] = 0
        tables.climbable[leaf_block] = 1
    for fruit_block in (BLOCK_KAGUM_POD, BLOCK_SASARAN_CONE):
        tables.collision_solid[fruit_block] = 0
        tables.drawtype[fruit_block] = int(DRAWTYPE_XCROSS)
        tables.replaceable[fruit_block] = 1

    tables.light_emission[BLOCK_KAGUM_POD] = 7

    set_block_nodebox(
        tables,
        BLOCK_EMBER,
        aabb_min=(0.375, 0.375, 0.0),
        aabb_max=(0.625, 0.625, 0.375),
    )
    tables.light_emission[BLOCK_EMBER] = 3
    tables.collision_solid[BLOCK_EMBER] = 0
    tables.damage_per_second[BLOCK_EMBER] = 50
    tables.gravity_affected[BLOCK_EMBER] = 1

    tables.drawtype[BLOCK_FLAME] = int(DRAWTYPE_XCROSS)
    tables.collision_solid[BLOCK_FLAME] = 0
    tables.light_emission[BLOCK_FLAME] = 13
    tables.damage_per_second[BLOCK_FLAME] = 200
    tables.replaceable[BLOCK_FLAME] = 1

    tables.collision_solid[BLOCK_TANGLER_HEART] = 1
    tables.flammable_level[BLOCK_TANGLER_HEART] = 25

    mark_material_blocks(
        tables.spawn_passable,
        BLOCK_MARAKA_LEAVES, BLOCK_MARAKA_TREE,
        BLOCK_TANGKAL_LEAVES, BLOCK_TANGKAL_TREE,
        BLOCK_KAGUM_LEAVES, BLOCK_KAGUM_TREE,
        BLOCK_SASARAN_LEAVES, BLOCK_SASARAN_TREE,
    )

    set_block_nodebox(
        tables,
        BLOCK_SNOW_LAYER,
        aabb_min=(0.0, 0.0, 0.0),
        aabb_max=(1.0, 1.0, 0.25),
    )

    from .stairs import register_stair_material_tables
    register_stair_material_tables(tables)

    _wire_globo_drop_table(tables)
    _wire_globo_mine_level(tables)
    _wire_globo_loot_stack_max(tables)
    _wire_globo_break_ticks_needed(tables)

    return tables


def _wire_globo_blocks(tables: MaterialTables) -> None:
    from .blocks import (
        BLOCK_DUNELAND_SOIL,
        BLOCK_EGG,
        BLOCK_FRESHWATER,
        BLOCK_GLOW_FLOWER,
        BLOCK_SLEEP,
        BLOCK_GRASSLAND_BARREN_SOIL,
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
    from warpcraft.engine.constants import FACE_POS_Z
    from warpcraft.engine.material_tables import DRAWTYPE_TRANSPARENT, DRAWTYPE_XCROSS

    tables.face_colors[BLOCK_GLOW_FLOWER, :] = _COLOR_GLOW_FLOWER_CYAN
    tables.face_colors[BLOCK_EGG, :] = _COLOR_EGG_SHELL
    tables.face_colors[BLOCK_SLEEP, :] = _COLOR_SLEEP_ITEM
    tables.collision_solid[BLOCK_GLOW_FLOWER] = 0
    tables.collision_solid[BLOCK_EGG] = 0
    tables.collision_solid[BLOCK_SLEEP] = 0
    tables.drawtype[BLOCK_GLOW_FLOWER] = DRAWTYPE_XCROSS
    tables.drawtype[BLOCK_SLEEP] = DRAWTYPE_XCROSS
    tables.replaceable[BLOCK_GLOW_FLOWER] = 1
    tables.floor_attached[BLOCK_GLOW_FLOWER] = 1
    tables.light_emission[BLOCK_GLOW_FLOWER] = 10

    _EGG_AABB_MIN = (0.375, 0.375, 0.0)
    _EGG_AABB_MAX = (0.625, 0.625, 0.375)
    set_block_nodebox(tables, BLOCK_EGG, _EGG_AABB_MIN, _EGG_AABB_MAX)
    # A laid egg is not replaceable: placing another egg on it used to
    # overwrite it while both hatch timers kept running, so one cell paid
    # the hatch reward once per stacked egg.
    tables.replaceable[BLOCK_EGG] = 0

    from .blocks import GLOBO_MOB_EGG_BLOCKS
    for egg_block in GLOBO_MOB_EGG_BLOCKS:
        tables.face_colors[egg_block, :] = _COLOR_EGG_SHELL
        tables.collision_solid[egg_block] = 0
        set_block_nodebox(tables, egg_block, _EGG_AABB_MIN, _EGG_AABB_MAX)
        tables.replaceable[egg_block] = 1

    tables.face_colors[BLOCK_MARAKA_TREE, :] = _COLOR_MARAKA_TREE
    tables.face_colors[BLOCK_MARAKA_LEAVES, :] = _COLOR_MARAKA_LEAVES
    tables.face_colors[BLOCK_MARAKA_NUT, :] = _COLOR_MARAKA_NUT
    tables.face_colors[BLOCK_TANGKAL_TREE, :] = _COLOR_TANGKAL_TREE
    tables.face_colors[BLOCK_TANGKAL_LEAVES, :] = _COLOR_TANGKAL_LEAVES
    tables.face_colors[BLOCK_TANGKAL_FRUIT, :] = _COLOR_TANGKAL_FRUIT
    tables.collision_solid[BLOCK_MARAKA_LEAVES] = 0
    tables.collision_solid[BLOCK_MARAKA_NUT] = 0
    tables.collision_solid[BLOCK_TANGKAL_LEAVES] = 0
    tables.collision_solid[BLOCK_TANGKAL_FRUIT] = 0
    tables.drawtype[BLOCK_MARAKA_NUT] = DRAWTYPE_XCROSS
    tables.drawtype[BLOCK_TANGKAL_FRUIT] = DRAWTYPE_XCROSS
    tables.replaceable[BLOCK_MARAKA_NUT] = 1
    tables.replaceable[BLOCK_TANGKAL_FRUIT] = 1

    tables.face_colors[BLOCK_FRESHWATER, :] = _COLOR_FRESHWATER
    tables.collision_solid[BLOCK_FRESHWATER] = 0
    tables.drawtype[BLOCK_FRESHWATER] = DRAWTYPE_TRANSPARENT
    tables.block_alpha[BLOCK_FRESHWATER] = 0.4
    # Freshwater swims, sinks and drowns like sea water.
    tables.is_drownable[BLOCK_FRESHWATER] = 1
    tables.liquid_drag[BLOCK_FRESHWATER] = tables.liquid_drag[BLOCK_WATER]
    # Water blocks are replaceable so the player can place blocks into water,
    # matching Luanti behaviour where water_source is in the `liquid` group.
    tables.replaceable[BLOCK_WATER] = 1
    tables.replaceable[BLOCK_FRESHWATER] = 1

    tables.face_colors[BLOCK_GRASSLAND_SOIL, :] = _COLOR_GRASSLAND_SOIL_SIDE
    tables.face_colors[BLOCK_GRASSLAND_SOIL, FACE_POS_Z] = _COLOR_GRASSLAND_SOIL_TOP
    tables.face_colors[BLOCK_WOODLAND_SOIL, :] = _COLOR_GRASSLAND_SOIL_SIDE
    tables.face_colors[BLOCK_WOODLAND_SOIL, FACE_POS_Z] = _COLOR_WOODLAND_SOIL
    tables.face_colors[BLOCK_MARSHLAND_SOIL, :] = _COLOR_GRASSLAND_SOIL_SIDE
    tables.face_colors[BLOCK_MARSHLAND_SOIL, FACE_POS_Z] = _COLOR_MARSHLAND_SOIL
    tables.face_colors[BLOCK_DUNELAND_SOIL, :] = _COLOR_DUNELAND_SOIL
    tables.face_colors[BLOCK_HIGHLAND_SOIL, :] = _COLOR_GRASSLAND_SOIL_SIDE
    tables.face_colors[BLOCK_HIGHLAND_SOIL, FACE_POS_Z] = _COLOR_HIGHLAND_SOIL
    tables.face_colors[BLOCK_GRASSLAND_BARREN_SOIL, :] = _COLOR_GRASSLAND_SOIL_SIDE
    tables.face_colors[BLOCK_GRASSLAND_BARREN_SOIL, FACE_POS_Z] = _COLOR_GRASSLAND_BARREN_SOIL
    tables.face_colors[BLOCK_SILT, :] = _COLOR_SILT
    tables.face_colors[BLOCK_LOAM, :] = _COLOR_LOAM
    tables.face_colors[BLOCK_LIMESTONE, :] = _COLOR_LIMESTONE

    for soil_block in (
        BLOCK_GRASSLAND_SOIL,
        BLOCK_WOODLAND_SOIL,
        BLOCK_MARSHLAND_SOIL,
        BLOCK_HIGHLAND_SOIL,
    ):
        tables.food_for_grazing[soil_block] = 1


def _soft_earth_blocks() -> tuple:
    from warpcraft.engine.constants import (
        BLOCK_CLAY, BLOCK_COARSE_DIRT, BLOCK_DIRT, BLOCK_GRASS, BLOCK_MYCELIUM, BLOCK_PODZOL,
    )
    from .blocks import (
        BLOCK_DUNELAND_SOIL, BLOCK_DUNELAND_SOIL_STAIR,
        BLOCK_GRASSLAND_BARREN_SOIL, BLOCK_GRASSLAND_BARREN_SOIL_STAIR,
        BLOCK_GRASSLAND_SOIL, BLOCK_GRASSLAND_SOIL_STAIR,
        BLOCK_HIGHLAND_SOIL, BLOCK_HIGHLAND_SOIL_STAIR,
        BLOCK_LOAM,
        BLOCK_MARSHLAND_SOIL, BLOCK_MARSHLAND_SOIL_STAIR,
        BLOCK_SILT, BLOCK_SILT_STAIR,
        BLOCK_WOODLAND_SOIL, BLOCK_WOODLAND_SOIL_STAIR,
    )
    return (
        BLOCK_DIRT, BLOCK_GRASS, BLOCK_COARSE_DIRT, BLOCK_PODZOL, BLOCK_MYCELIUM,
        BLOCK_CLAY, BLOCK_LOAM,
        BLOCK_GRASSLAND_SOIL, BLOCK_GRASSLAND_SOIL_STAIR,
        BLOCK_WOODLAND_SOIL, BLOCK_WOODLAND_SOIL_STAIR,
        BLOCK_MARSHLAND_SOIL, BLOCK_MARSHLAND_SOIL_STAIR,
        BLOCK_DUNELAND_SOIL, BLOCK_DUNELAND_SOIL_STAIR,
        BLOCK_HIGHLAND_SOIL, BLOCK_HIGHLAND_SOIL_STAIR,
        BLOCK_GRASSLAND_BARREN_SOIL, BLOCK_GRASSLAND_BARREN_SOIL_STAIR,
        BLOCK_SILT, BLOCK_SILT_STAIR,
    )


def _breakable_xcross_flora() -> tuple:
    from .blocks import (
        BLOCK_ANPERLA,
        BLOCK_BARLEY,
        BLOCK_CANA,
        BLOCK_CHALIN,
        BLOCK_DAWN_CACTUS,
        BLOCK_DAMO,
        BLOCK_DESCOR,
        BLOCK_EMBER,
        BLOCK_GALANTA,
        BLOCK_GEMEDI,
        BLOCK_GITIRI,
        BLOCK_GOLDCAP,
        BLOCK_GRIB_WEED,
        BLOCK_HAKIMI,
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
        BLOCK_SUMAC,
        BLOCK_SUN_BERRY,
        BLOCK_TANAI,
        BLOCK_TASHVISH,
        BLOCK_TIKUSATI,
        BLOCK_VANSANO,
        BLOCK_WIHA,
        BLOCK_ZUFANI,
    )
    # Hand-breakable flora and inventory-hazard blocks routed into the 2 loot
    # slots so dropping/placing stops hazard damage and berries decay from the
    # held stack.
    return (
        # herbaceous plants (snappy=3)
        BLOCK_VANSANO, BLOCK_MOMO, BLOCK_WIHA, BLOCK_HAKIMI, BLOCK_TIKUSATI,
        BLOCK_GALANTA, BLOCK_ANPERLA, BLOCK_GITIRI, BLOCK_DAMO,
        # fibrous plants (snappy=3)
        BLOCK_SARI, BLOCK_TANAI, BLOCK_TASHVISH,
        # mushrooms (snappy=3)
        BLOCK_NEBIYI, BLOCK_ZUFANI, BLOCK_MARBHAN, BLOCK_MERKI, BLOCK_GOLDCAP,
        # canes (snappy=3)
        BLOCK_GEMEDI, BLOCK_CANA, BLOCK_CHALIN,
        # other plantlike from main module
        BLOCK_BARLEY, BLOCK_DESCOR, BLOCK_GRIB_WEED, BLOCK_PAPAYA,
        BLOCK_POTATOES, BLOCK_SUMAC,
        # thorny cactus (snappy=1)
        BLOCK_DAWN_CACTUS,
        # inventory-hazard flora & embers
        BLOCK_SUN_BERRY, BLOCK_MOON_BERRY,
        BLOCK_PULSE_BLOSSOM, BLOCK_PULSE_BLOSSOM_ON,
        BLOCK_EMBER,
    )


def _wire_globo_drop_table(tables: MaterialTables) -> None:
    from warpcraft.engine.constants import BLOCK_CLAY, BLOCK_GRAVEL, BLOCK_SAND
    from .blocks import (
        BLOCK_DUNELAND_SOIL, BLOCK_DUNELAND_SOIL_STAIR,
        BLOCK_GRASSLAND_BARREN_SOIL, BLOCK_GRASSLAND_BARREN_SOIL_STAIR,
        BLOCK_GRASSLAND_SOIL, BLOCK_GRASSLAND_SOIL_STAIR,
        BLOCK_HIGHLAND_SOIL, BLOCK_HIGHLAND_SOIL_STAIR,
        BLOCK_LOAM,
        BLOCK_MARSHLAND_SOIL, BLOCK_MARSHLAND_SOIL_STAIR,
        BLOCK_SILT, BLOCK_SILT_STAIR,
        BLOCK_WOODLAND_SOIL, BLOCK_WOODLAND_SOIL_STAIR,
    )
    tables.drop_item_id[:] = 0  # globo does not use the generic self-drop default
    for block in _soft_earth_blocks():
        tables.drop_item_id[block] = block
    # Living soils drop their underlying sediment block.
    soil_sediment_drops = {
        BLOCK_GRASSLAND_SOIL: BLOCK_CLAY,
        BLOCK_GRASSLAND_SOIL_STAIR: BLOCK_CLAY,
        BLOCK_GRASSLAND_BARREN_SOIL: BLOCK_CLAY,
        BLOCK_GRASSLAND_BARREN_SOIL_STAIR: BLOCK_CLAY,
        BLOCK_WOODLAND_SOIL: BLOCK_LOAM,
        BLOCK_WOODLAND_SOIL_STAIR: BLOCK_LOAM,
        BLOCK_MARSHLAND_SOIL: BLOCK_SILT,
        BLOCK_MARSHLAND_SOIL_STAIR: BLOCK_SILT,
        BLOCK_SILT_STAIR: BLOCK_SILT,
        BLOCK_DUNELAND_SOIL: BLOCK_SAND,
        BLOCK_DUNELAND_SOIL_STAIR: BLOCK_SAND,
        BLOCK_HIGHLAND_SOIL: BLOCK_GRAVEL,
        BLOCK_HIGHLAND_SOIL_STAIR: BLOCK_GRAVEL,
    }
    for soil, sediment in soil_sediment_drops.items():
        tables.drop_item_id[soil] = sediment
    for block in _breakable_xcross_flora():
        tables.drop_item_id[block] = block


def _wire_globo_mine_level(tables: MaterialTables) -> None:
    # MINE_LEVEL_HAND blocks can be broken bare-handed; everything else stays 0.
    from warpcraft.engine.constants import MINE_LEVEL_HAND
    for block in _soft_earth_blocks():
        tables.mine_level[block] = MINE_LEVEL_HAND
    for block in _breakable_xcross_flora():
        tables.mine_level[block] = MINE_LEVEL_HAND


def _wire_globo_break_ticks_needed(tables: MaterialTables) -> None:
    # Ticks of continuous BREAK_BLOCK required to break each block type at 60 Hz:
    # Flora (snappy=3): 0.5 s = 30 ticks; soft earth (crumbly=3): 1.0 s = 60 ticks;
    # Embers (dig_immediate): 1 tick.
    from .blocks import BLOCK_EMBER
    for block in _breakable_xcross_flora():
        tables.break_ticks_needed[block] = 30
    tables.break_ticks_needed[BLOCK_EMBER] = 1
    for block in _soft_earth_blocks():
        tables.break_ticks_needed[block] = 60


def _wire_globo_loot_stack_max(tables: MaterialTables) -> None:
    from warpcraft.engine.constants import BLOCK_CLAY, BLOCK_GRAVEL, BLOCK_SAND
    for block in _soft_earth_blocks():
        tables.loot_stack_max[block] = 2
    for sed in (BLOCK_CLAY, BLOCK_GRAVEL, BLOCK_SAND):
        tables.loot_stack_max[sed] = 2
    for block in _breakable_xcross_flora():
        tables.loot_stack_max[block] = 24  # stack_max_medium in Lua-globo

