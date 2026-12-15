# Author block behavior and texture indices before runtime upload.
# Live world edits use world_content; these tables describe block rules.

from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from .contracts import DrawType
from .constants import (
    BLOCK_ACACIA_LEAVES,
    BLOCK_ACACIA_LOG,
    BLOCK_AIR,
    BLOCK_SPAWN_NODE,
    BLOCK_APPLE,
    BLOCK_BEDROCK,
    BLOCK_BIRCH_LEAVES,
    BLOCK_BIRCH_LOG,
    BLOCK_BROWN_MUSHROOM,
    BLOCK_CACTUS,
    BLOCK_CLAY,
    BLOCK_COARSE_DIRT,
    BLOCK_COCOA,
    BLOCK_COBBLESTONE,
    BLOCK_COAL_ORE,
    BLOCK_CRAFTING_TABLE,
    BLOCK_DARK_OAK_LEAVES,
    BLOCK_DARK_OAK_LOG,
    BLOCK_DEAD_BUSH,
    BLOCK_DIAMOND_ORE,
    BLOCK_DIRT,
    BLOCK_EMERALD_ORE,
    BLOCK_FERN,
    BLOCK_GOLD_ORE,
    BLOCK_GRAVEL,
    BLOCK_FURNACE,
    BLOCK_GRASS,
    BLOCK_HARDENED_CLAY,
    BLOCK_HUGE_BROWN_MUSHROOM_CAP,
    BLOCK_HUGE_MUSHROOM_CAP,
    BLOCK_HUGE_MUSHROOM_STEM,
    BLOCK_ICE,
    BLOCK_IRON_ORE,
    BLOCK_JUNGLE_LEAVES,
    BLOCK_JUNGLE_LOG,
    BLOCK_LAPIS_ORE,
    BLOCK_LEAVES,
    BLOCK_LILY_PAD,
    BLOCK_MELON,
    BLOCK_MOSSY_COBBLESTONE,
    BLOCK_MYCELIUM,
    BLOCK_OBSIDIAN,
    BLOCK_PACKED_ICE,
    BLOCK_PLANKS,
    BLOCK_PODZOL,
    BLOCK_RED_FLOWER,
    BLOCK_RED_MUSHROOM,
    BLOCK_REDSTONE_ORE,
    BLOCK_REEDS,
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
    BLOCK_LAVA,
    BLOCK_VINE,
    BLOCK_WATER,
    BLOCK_WOOD,
    BLOCK_YELLOW_FLOWER,
    BLOCK_ROSE,
    FACE_POS_X,
    FACE_POS_Z,
)


FACE_COLOR_TABLE_SIZE = 256
DRAWTYPE_CUBE = int(DrawType.CUBE)
DRAWTYPE_XCROSS = int(DrawType.XCROSS)
DRAWTYPE_TRANSPARENT = int(DrawType.TRANSPARENT)
DRAWTYPE_NODEBOX = int(DrawType.NODEBOX)

DEFAULT_FACE_COLOR = 0x8C8C8C
COLOR_AIR_BLACK = 0x000000
COLOR_DIRT_BROWN = 0x9B6B3D
COLOR_STONE_GRAY = 0x8C8C8C
COLOR_BEDROCK_DARK_GRAY = 0x4A4A4A
COLOR_GRASS_GREEN = 0x5CB338
COLOR_SAND_TAN = 0xD4B86A
COLOR_WATER_BLUE = 0x3B7DD8
COLOR_WOOD_BROWN = 0x6B4226
COLOR_LEAVES_GREEN = 0x3D8C2E
COLOR_APPLE_RED = 0xDD2222
COLOR_SNOW_WHITE = 0xE8F0FF
COLOR_ROSE_PURPLE = 0x9933CC
COLOR_PLANKS_TAN = 0xBC9862
COLOR_COBBLESTONE_GRAY = 0x7A7A7A
COLOR_GRAVEL_GRAY = 0x857B7B
COLOR_CLAY_LIGHT = 0xA0A0B4
COLOR_MYCELIUM_PURPLE = 0x6D6062
COLOR_PODZOL_BROWN = 0x6B5032
COLOR_ICE_LIGHT_BLUE = 0xA0C8F0
COLOR_PACKED_ICE_BLUE = 0x8CAADC
COLOR_OBSIDIAN_DARK = 0x1A0A2E
COLOR_IRON_ORE_BEIGE = 0xA89080
COLOR_DIAMOND_ORE_CYAN = 0x5ECDC8
COLOR_COAL_ORE_DARK = 0x3A3A3A
COLOR_GOLD_ORE = 0xFCDB5A
COLOR_REDSTONE_ORE = 0xAA0000
COLOR_LAPIS_ORE = 0x2546A8
COLOR_EMERALD_ORE = 0x1B9C3A
COLOR_CRAFTING_TABLE_TOP = 0xA06030
COLOR_CRAFTING_TABLE_SIDE = 0x8B5A2B
COLOR_FURNACE_FRONT = 0x6E6E6E
COLOR_FURNACE_SIDE = 0x808080
COLOR_TALLGRASS = 0x5A8C28
COLOR_RED_FLOWER = 0xDD2222
COLOR_YELLOW_FLOWER = 0xE8D020
COLOR_BROWN_MUSHROOM = 0x8C6E50
COLOR_RED_MUSHROOM = 0xCC3030
COLOR_CACTUS_GREEN = 0x4A7A28
COLOR_REEDS_GREEN = 0x6AAA40
COLOR_VINE_GREEN = 0x3A6A20
COLOR_LAVA_ORANGE = 0xD4500A
COLOR_BIRCH_LOG = 0xD5C9A3
COLOR_BIRCH_LEAVES = 0x6B8C3A
COLOR_SPRUCE_LOG = 0x4A3222
COLOR_SPRUCE_LEAVES = 0x2E5028
COLOR_JUNGLE_LOG = 0x6B5A32
COLOR_JUNGLE_LEAVES = 0x30A020
COLOR_ACACIA_LOG = 0x6B5030
COLOR_ACACIA_LEAVES = 0x6A8C1A
COLOR_DARK_OAK_LOG = 0x3A2812
COLOR_DARK_OAK_LEAVES = 0x2A6410
COLOR_SNOW_LAYER = 0xF0F8FF
COLOR_COARSE_DIRT = 0x7A5B3D
COLOR_HARDENED_CLAY = 0x9A6448
COLOR_STAINED_CLAY_ORANGE = 0xA25428
COLOR_STAINED_CLAY_YELLOW = 0xB8952E
COLOR_STAINED_CLAY_RED = 0x8E3828
COLOR_STAINED_CLAY_WHITE = 0xD1B9A0
COLOR_STAINED_CLAY_BROWN = 0x604028
COLOR_DEAD_BUSH = 0x6B5830
COLOR_FERN = 0x4A7A20
COLOR_LILY_PAD = 0x207828
COLOR_COCOA = 0x804820
COLOR_MELON_GREEN = 0x6A8830
COLOR_MOSSY_COBBLESTONE = 0x6A7A5A
COLOR_MUSHROOM_STEM = 0xC8B8A0
COLOR_MUSHROOM_CAP = 0x8C3020


@dataclass(frozen=True)
class TintedTextureSpec:
    path: str
    tint_rgb: int


@dataclass(frozen=True)
class MaterialTables:
    face_colors: npt.NDArray[np.int32]                 # CPU [B, 6] int32
    collision_solid: npt.NDArray[np.uint8]             # CPU [B] uint8
    pushable: npt.NDArray[np.uint8]                    # CPU [B] uint8
    gravity_affected: npt.NDArray[np.uint8]            # CPU [B] uint8
    texture_atlas_rgba: npt.NDArray[np.uint8]          # CPU [T*H, W, 4] uint8
    face_texture_index: npt.NDArray[np.int32]          # CPU [B, 6] int32
    drawtype: npt.NDArray[np.uint8]                    # CPU [B] uint8
    xcross_texture_atlas_rgba: npt.NDArray[np.uint8]   # CPU [T*H, W, 4] uint8
    xcross_texture_index: npt.NDArray[np.int32]        # CPU [B] int32
    aabb_min: npt.NDArray[np.float32] = field(default_factory=lambda: build_default_aabb_min_table()) # CPU [B, 3] float32
    aabb_max: npt.NDArray[np.float32] = field(default_factory=lambda: build_default_aabb_max_table()) # CPU [B, 3] float32
    light_emission: npt.NDArray[np.uint8] = field(default_factory=lambda: build_default_light_emission_table())  # CPU [B] uint8 — light level emitted (0-15)
    block_alpha: npt.NDArray[np.float32] = field(default_factory=lambda: build_default_block_alpha_table())  # CPU [B] float32 — per-block opacity (0.0-1.0)
    is_drownable: npt.NDArray[np.uint8] = field(default_factory=lambda: build_default_is_drownable_table())  # CPU [B] uint8 — 1 = liquid that causes drowning/swimming
    replaceable: npt.NDArray[np.uint8] = field(default_factory=lambda: build_default_replaceable_table())  # CPU [B] uint8
    liquid_drag: npt.NDArray[np.float32] = field(default_factory=lambda: build_default_liquid_drag_table()) # CPU [B] float32
    damage_per_second: npt.NDArray[np.uint8] = field(default_factory=lambda: build_default_damage_per_second_table()) # CPU [B] uint8
    climbable: npt.NDArray[np.uint8] = field(default_factory=lambda: build_default_climbable_table()) # CPU [B] uint8
    food_for_grazing: npt.NDArray[np.uint8] = field(default_factory=lambda: build_default_food_for_grazing_table()) # CPU [B] uint8
    floor_attached: npt.NDArray[np.uint8] = field(default_factory=lambda: build_default_floor_attached_table()) # CPU [B] uint8 — Luanti `attached_node=1`; only Globo's break path removes these when their floor is broken
    flammable_level: npt.NDArray[np.uint8] = field(default_factory=lambda: build_default_flammable_level_table()) # CPU [B] uint8 — Luanti `groups.flammable` (0-100)
    drop_item_id: npt.NDArray[np.uint8] = field(default_factory=lambda: np.arange(256, dtype=np.uint8))       # CPU [B] uint8 — block/item ID that drops when this block is broken; 0 = nothing drops. Default: each block drops itself.
    mine_level: npt.NDArray[np.uint8] = field(default_factory=lambda: np.zeros(256, dtype=np.uint8))          # CPU [B] uint8 — 0 = indestructible, 1 = hand-breakable, 2+ = reserved for tool tiers
    loot_stack_max: npt.NDArray[np.uint8] = field(default_factory=lambda: np.zeros(256, dtype=np.uint8))      # CPU [B] uint8 — max items of this block per loot slot; 0 = not a loot item
    break_ticks_needed: npt.NDArray[np.uint8] = field(default_factory=lambda: np.zeros(256, dtype=np.uint8))  # CPU [B] uint8 — ticks of continuous BREAK_BLOCK to break; 0 = instant
    spawn_passable: npt.NDArray[np.uint8] = field(default_factory=lambda: build_default_spawn_passable_table()) # CPU [B] uint8 — top-down spawn search skips blocks where this is 1 (leaves, canopies, plantlike flora)

def build_default_face_color_table() -> np.ndarray:
    face_colors = np.full((FACE_COLOR_TABLE_SIZE, 6), DEFAULT_FACE_COLOR, dtype=np.int32)
    face_colors[BLOCK_AIR, :] = COLOR_AIR_BLACK
    face_colors[BLOCK_DIRT, :] = COLOR_DIRT_BROWN
    face_colors[BLOCK_STONE, :] = COLOR_STONE_GRAY
    face_colors[BLOCK_BEDROCK, :] = COLOR_BEDROCK_DARK_GRAY
    face_colors[BLOCK_GRASS, :] = COLOR_DIRT_BROWN
    face_colors[BLOCK_GRASS, FACE_POS_Z] = COLOR_GRASS_GREEN
    face_colors[BLOCK_SAND, :] = COLOR_SAND_TAN
    face_colors[BLOCK_WATER, :] = COLOR_WATER_BLUE
    face_colors[BLOCK_WOOD, :] = COLOR_WOOD_BROWN
    face_colors[BLOCK_LEAVES, :] = COLOR_LEAVES_GREEN
    face_colors[BLOCK_APPLE, :] = COLOR_APPLE_RED
    face_colors[BLOCK_SNOW, :] = COLOR_SNOW_WHITE
    face_colors[BLOCK_ROSE, :] = COLOR_ROSE_PURPLE
    face_colors[BLOCK_PLANKS, :] = COLOR_PLANKS_TAN
    face_colors[BLOCK_COBBLESTONE, :] = COLOR_COBBLESTONE_GRAY
    face_colors[BLOCK_IRON_ORE, :] = COLOR_IRON_ORE_BEIGE
    face_colors[BLOCK_DIAMOND_ORE, :] = COLOR_DIAMOND_ORE_CYAN
    face_colors[BLOCK_COAL_ORE, :] = COLOR_COAL_ORE_DARK
    face_colors[BLOCK_CRAFTING_TABLE, :] = COLOR_CRAFTING_TABLE_SIDE
    face_colors[BLOCK_CRAFTING_TABLE, FACE_POS_Z] = COLOR_CRAFTING_TABLE_TOP
    face_colors[BLOCK_FURNACE, :] = COLOR_FURNACE_SIDE
    face_colors[BLOCK_FURNACE, FACE_POS_X] = COLOR_FURNACE_FRONT
    face_colors[BLOCK_GRAVEL, :] = COLOR_GRAVEL_GRAY
    face_colors[BLOCK_CLAY, :] = COLOR_CLAY_LIGHT
    face_colors[BLOCK_MYCELIUM, :] = COLOR_DIRT_BROWN
    face_colors[BLOCK_MYCELIUM, FACE_POS_Z] = COLOR_MYCELIUM_PURPLE
    face_colors[BLOCK_PODZOL, :] = COLOR_DIRT_BROWN
    face_colors[BLOCK_PODZOL, FACE_POS_Z] = COLOR_PODZOL_BROWN
    face_colors[BLOCK_ICE, :] = COLOR_ICE_LIGHT_BLUE
    face_colors[BLOCK_PACKED_ICE, :] = COLOR_PACKED_ICE_BLUE
    face_colors[BLOCK_OBSIDIAN, :] = COLOR_OBSIDIAN_DARK
    face_colors[BLOCK_GOLD_ORE, :] = COLOR_GOLD_ORE
    face_colors[BLOCK_REDSTONE_ORE, :] = COLOR_REDSTONE_ORE
    face_colors[BLOCK_LAPIS_ORE, :] = COLOR_LAPIS_ORE
    face_colors[BLOCK_EMERALD_ORE, :] = COLOR_EMERALD_ORE
    face_colors[BLOCK_TALLGRASS, :] = COLOR_TALLGRASS
    face_colors[BLOCK_RED_FLOWER, :] = COLOR_RED_FLOWER
    face_colors[BLOCK_YELLOW_FLOWER, :] = COLOR_YELLOW_FLOWER
    face_colors[BLOCK_BROWN_MUSHROOM, :] = COLOR_BROWN_MUSHROOM
    face_colors[BLOCK_RED_MUSHROOM, :] = COLOR_RED_MUSHROOM
    face_colors[BLOCK_CACTUS, :] = COLOR_CACTUS_GREEN
    face_colors[BLOCK_REEDS, :] = COLOR_REEDS_GREEN
    face_colors[BLOCK_VINE, :] = COLOR_VINE_GREEN
    face_colors[BLOCK_LAVA, :] = COLOR_LAVA_ORANGE
    face_colors[BLOCK_BIRCH_LOG, :] = COLOR_BIRCH_LOG
    face_colors[BLOCK_BIRCH_LEAVES, :] = COLOR_BIRCH_LEAVES
    face_colors[BLOCK_SPRUCE_LOG, :] = COLOR_SPRUCE_LOG
    face_colors[BLOCK_SPRUCE_LEAVES, :] = COLOR_SPRUCE_LEAVES
    face_colors[BLOCK_JUNGLE_LOG, :] = COLOR_JUNGLE_LOG
    face_colors[BLOCK_JUNGLE_LEAVES, :] = COLOR_JUNGLE_LEAVES
    face_colors[BLOCK_ACACIA_LOG, :] = COLOR_ACACIA_LOG
    face_colors[BLOCK_ACACIA_LEAVES, :] = COLOR_ACACIA_LEAVES
    face_colors[BLOCK_DARK_OAK_LOG, :] = COLOR_DARK_OAK_LOG
    face_colors[BLOCK_DARK_OAK_LEAVES, :] = COLOR_DARK_OAK_LEAVES
    face_colors[BLOCK_SNOW_LAYER, :] = COLOR_SNOW_LAYER
    face_colors[BLOCK_COARSE_DIRT, :] = COLOR_COARSE_DIRT
    face_colors[BLOCK_HARDENED_CLAY, :] = COLOR_HARDENED_CLAY
    face_colors[BLOCK_STAINED_CLAY_ORANGE, :] = COLOR_STAINED_CLAY_ORANGE
    face_colors[BLOCK_STAINED_CLAY_YELLOW, :] = COLOR_STAINED_CLAY_YELLOW
    face_colors[BLOCK_STAINED_CLAY_RED, :] = COLOR_STAINED_CLAY_RED
    face_colors[BLOCK_STAINED_CLAY_WHITE, :] = COLOR_STAINED_CLAY_WHITE
    face_colors[BLOCK_STAINED_CLAY_BROWN, :] = COLOR_STAINED_CLAY_BROWN
    face_colors[BLOCK_DEAD_BUSH, :] = COLOR_DEAD_BUSH
    face_colors[BLOCK_FERN, :] = COLOR_FERN
    face_colors[BLOCK_LILY_PAD, :] = COLOR_LILY_PAD
    face_colors[BLOCK_COCOA, :] = COLOR_COCOA
    face_colors[BLOCK_MELON, :] = COLOR_MELON_GREEN
    face_colors[BLOCK_MOSSY_COBBLESTONE, :] = COLOR_MOSSY_COBBLESTONE
    face_colors[BLOCK_HUGE_MUSHROOM_STEM, :] = COLOR_MUSHROOM_STEM
    face_colors[BLOCK_HUGE_MUSHROOM_CAP, :] = COLOR_MUSHROOM_CAP
    face_colors[BLOCK_HUGE_BROWN_MUSHROOM_CAP, :] = COLOR_BROWN_MUSHROOM
    face_colors[BLOCK_SPAWN_NODE, :] = COLOR_AIR_BLACK
    return face_colors


def build_default_collision_solid_table() -> np.ndarray:
    solids = np.ones((FACE_COLOR_TABLE_SIZE,), dtype=np.uint8)
    solids[BLOCK_AIR] = 0
    solids[BLOCK_APPLE] = 0
    solids[BLOCK_ROSE] = 0
    solids[BLOCK_TALLGRASS] = 0
    solids[BLOCK_RED_FLOWER] = 0
    solids[BLOCK_YELLOW_FLOWER] = 0
    solids[BLOCK_BROWN_MUSHROOM] = 0
    solids[BLOCK_RED_MUSHROOM] = 0
    solids[BLOCK_REEDS] = 0
    solids[BLOCK_VINE] = 0
    solids[BLOCK_WATER] = 0
    solids[BLOCK_LAVA] = 0
    solids[BLOCK_SNOW_LAYER] = 0
    solids[BLOCK_DEAD_BUSH] = 0
    solids[BLOCK_FERN] = 0
    solids[BLOCK_LILY_PAD] = 0
    solids[BLOCK_COCOA] = 0
    solids[BLOCK_SPAWN_NODE] = 0
    return solids


def build_default_pushable_table() -> np.ndarray:
    return np.zeros((FACE_COLOR_TABLE_SIZE,), dtype=np.uint8)


def build_default_gravity_affected_table() -> np.ndarray:
    gravity = np.zeros((FACE_COLOR_TABLE_SIZE,), dtype=np.uint8)
    gravity[BLOCK_SAND] = 1
    gravity[BLOCK_GRAVEL] = 1
    gravity[BLOCK_SNOW_LAYER] = 1
    return gravity


def build_default_replaceable_table() -> np.ndarray:
    replaceable = np.zeros((FACE_COLOR_TABLE_SIZE,), dtype=np.uint8)
    replaceable[BLOCK_AIR] = 1
    replaceable[BLOCK_APPLE] = 1
    replaceable[BLOCK_ROSE] = 1
    replaceable[BLOCK_TALLGRASS] = 1
    replaceable[BLOCK_RED_FLOWER] = 1
    replaceable[BLOCK_YELLOW_FLOWER] = 1
    replaceable[BLOCK_BROWN_MUSHROOM] = 1
    replaceable[BLOCK_RED_MUSHROOM] = 1
    replaceable[BLOCK_REEDS] = 1
    replaceable[BLOCK_VINE] = 1
    replaceable[BLOCK_DEAD_BUSH] = 1
    replaceable[BLOCK_FERN] = 1
    replaceable[BLOCK_LILY_PAD] = 1
    replaceable[BLOCK_COCOA] = 1
    replaceable[BLOCK_SNOW_LAYER] = 1
    return replaceable


def build_default_drawtype_table() -> np.ndarray:
    drawtype = np.full((FACE_COLOR_TABLE_SIZE,), DRAWTYPE_CUBE, dtype=np.uint8)
    drawtype[BLOCK_APPLE] = DRAWTYPE_XCROSS
    drawtype[BLOCK_ROSE] = DRAWTYPE_XCROSS
    drawtype[BLOCK_TALLGRASS] = DRAWTYPE_XCROSS
    drawtype[BLOCK_RED_FLOWER] = DRAWTYPE_XCROSS
    drawtype[BLOCK_YELLOW_FLOWER] = DRAWTYPE_XCROSS
    drawtype[BLOCK_BROWN_MUSHROOM] = DRAWTYPE_XCROSS
    drawtype[BLOCK_RED_MUSHROOM] = DRAWTYPE_XCROSS
    drawtype[BLOCK_REEDS] = DRAWTYPE_XCROSS
    drawtype[BLOCK_VINE] = DRAWTYPE_XCROSS
    drawtype[BLOCK_DEAD_BUSH] = DRAWTYPE_XCROSS
    drawtype[BLOCK_FERN] = DRAWTYPE_XCROSS
    drawtype[BLOCK_LILY_PAD] = DRAWTYPE_XCROSS
    drawtype[BLOCK_COCOA] = DRAWTYPE_XCROSS
    drawtype[BLOCK_WATER] = DRAWTYPE_TRANSPARENT
    drawtype[BLOCK_SPAWN_NODE] = DRAWTYPE_TRANSPARENT
    return drawtype


def build_default_aabb_min_table() -> np.ndarray:
    return np.zeros((FACE_COLOR_TABLE_SIZE, 3), dtype=np.float32)


def build_default_aabb_max_table() -> np.ndarray:
    return np.ones((FACE_COLOR_TABLE_SIZE, 3), dtype=np.float32)


def set_block_nodebox(
    tables: "MaterialTables",
    block_id: int,
    aabb_min: tuple[float, float, float],
    aabb_max: tuple[float, float, float],
) -> None:
    bid = int(block_id)
    tables.drawtype[bid] = DRAWTYPE_NODEBOX
    tables.aabb_min[bid, 0] = float(aabb_min[0])
    tables.aabb_min[bid, 1] = float(aabb_min[1])
    tables.aabb_min[bid, 2] = float(aabb_min[2])
    tables.aabb_max[bid, 0] = float(aabb_max[0])
    tables.aabb_max[bid, 1] = float(aabb_max[1])
    tables.aabb_max[bid, 2] = float(aabb_max[2])


def build_default_light_emission_table() -> np.ndarray:
    emission = np.zeros((FACE_COLOR_TABLE_SIZE,), dtype=np.uint8)
    emission[BLOCK_LAVA] = 15
    return emission


def build_default_block_alpha_table() -> np.ndarray:
    alpha = np.ones((FACE_COLOR_TABLE_SIZE,), dtype=np.float32)
    alpha[BLOCK_WATER] = 0.4
    alpha[BLOCK_SPAWN_NODE] = 0.0
    return alpha


def build_default_is_drownable_table() -> np.ndarray:
    drownable = np.zeros((FACE_COLOR_TABLE_SIZE,), dtype=np.uint8)
    drownable[BLOCK_WATER] = 1
    drownable[BLOCK_LAVA] = 1
    return drownable


def build_default_liquid_drag_table() -> np.ndarray:
    return np.zeros((FACE_COLOR_TABLE_SIZE,), dtype=np.float32)


def build_default_damage_per_second_table() -> np.ndarray:
    return np.zeros((FACE_COLOR_TABLE_SIZE,), dtype=np.uint8)


def build_default_climbable_table() -> np.ndarray:
    return np.zeros((FACE_COLOR_TABLE_SIZE,), dtype=np.uint8)


def build_default_floor_attached_table() -> np.ndarray:
    return np.zeros((FACE_COLOR_TABLE_SIZE,), dtype=np.uint8)


def build_default_food_for_grazing_table() -> np.ndarray:
    return np.zeros((FACE_COLOR_TABLE_SIZE,), dtype=np.uint8)


def build_default_flammable_level_table() -> np.ndarray:
    return np.zeros((FACE_COLOR_TABLE_SIZE,), dtype=np.uint8)


def build_default_spawn_passable_table() -> np.ndarray:
    table = np.zeros((FACE_COLOR_TABLE_SIZE,), dtype=np.uint8)
    mark_material_blocks(
        table,
        BLOCK_LEAVES, BLOCK_WOOD,
        BLOCK_BIRCH_LEAVES, BLOCK_BIRCH_LOG,
        BLOCK_SPRUCE_LEAVES, BLOCK_SPRUCE_LOG,
        BLOCK_JUNGLE_LEAVES, BLOCK_JUNGLE_LOG,
        BLOCK_ACACIA_LEAVES, BLOCK_ACACIA_LOG,
        BLOCK_DARK_OAK_LEAVES, BLOCK_DARK_OAK_LOG,
    )
    return table


def build_default_material_tables() -> MaterialTables:
    from warpcraft.engine.default_textures import (
        build_default_texture_tables_rgba,
        build_default_xcross_texture_tables_rgba,
    )

    atlas_rgba, face_tex = build_default_texture_tables_rgba()
    xcross_atlas_rgba, xcross_index = build_default_xcross_texture_tables_rgba()
    return MaterialTables(
        face_colors=build_default_face_color_table(),
        collision_solid=build_default_collision_solid_table(),
        pushable=build_default_pushable_table(),
        gravity_affected=build_default_gravity_affected_table(),
        texture_atlas_rgba=atlas_rgba,
        face_texture_index=face_tex,
        drawtype=build_default_drawtype_table(),
        xcross_texture_atlas_rgba=xcross_atlas_rgba,
        xcross_texture_index=xcross_index,
        aabb_min=build_default_aabb_min_table(),
        aabb_max=build_default_aabb_max_table(),
        light_emission=build_default_light_emission_table(),
        block_alpha=build_default_block_alpha_table(),
        damage_per_second=build_default_damage_per_second_table(),
        climbable=build_default_climbable_table(),
        food_for_grazing=build_default_food_for_grazing_table(),
        flammable_level=build_default_flammable_level_table(),
        spawn_passable=build_default_spawn_passable_table(),
    )


def mark_material_blocks(table: np.ndarray, *block_ids: int) -> np.ndarray:
    for block_id in block_ids:
        table[int(block_id)] = 1
    return table


def mark_material_block_range(table: np.ndarray, start_block: int, end_block: int) -> np.ndarray:
    table[int(start_block) : int(end_block) + 1] = 1
    return table
