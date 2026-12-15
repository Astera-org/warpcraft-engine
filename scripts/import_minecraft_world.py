#!/usr/bin/env python3
from __future__ import annotations

# Minecraft Java Edition (anvil) -> warpcraft world importer.
#
# File map:
#   parse .mca region files (sector table + zlib chunk payloads)
#   parse chunk NBT (palettized sections: 1.13-1.15 tight packing, 1.16-1.17
#   padded packing, and 1.18+ `block_states` compounds)
#   classify minecraft block names into warpcraft blocks
#   stitch chunk sections into one dense exported voxel world
#
# This is an offline importer, not runtime engine code. The output is a dense
# export file pair that engine/source_world.py can later adapt into runtime
# form (same .npz + .json contract as import_luanti_world.py).
#
# Usage:
#   python scripts/import_minecraft_world.py \
#       "/path/to/world" out_prefix --center 115 -2 --size 1024 1024
import argparse
import json
import struct
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

from warpcraft.engine.world_converters import exported_world_paths
from warpcraft.engine.constants import (
    BLOCK_ACACIA_LEAVES,
    BLOCK_ACACIA_LOG,
    BLOCK_AIR,
    BLOCK_ANDESITE,
    BLOCK_BEDROCK,
    BLOCK_BIRCH_LEAVES,
    BLOCK_BIRCH_LOG,
    BLOCK_BROWN_MUSHROOM,
    BLOCK_CACTUS,
    BLOCK_CLAY,
    BLOCK_COAL_ORE,
    BLOCK_COARSE_DIRT,
    BLOCK_COBBLESTONE,
    BLOCK_CRAFTING_TABLE,
    BLOCK_DARK_OAK_LEAVES,
    BLOCK_DARK_OAK_LOG,
    BLOCK_DEAD_BUSH,
    BLOCK_DIAMOND_ORE,
    BLOCK_DIORITE,
    BLOCK_DIRT,
    BLOCK_EMERALD_ORE,
    BLOCK_FERN,
    BLOCK_FURNACE,
    BLOCK_GOLD_ORE,
    BLOCK_GRANITE,
    BLOCK_GRASS,
    BLOCK_GRAVEL,
    BLOCK_HARDENED_CLAY,
    BLOCK_ICE,
    BLOCK_IRON_ORE,
    BLOCK_JUNGLE_LEAVES,
    BLOCK_JUNGLE_LOG,
    BLOCK_LAPIS_ORE,
    BLOCK_LAVA,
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
    BLOCK_VINE,
    BLOCK_WATER,
    BLOCK_WOOD,
    BLOCK_YELLOW_FLOWER,
)


SECTOR_BYTES = 4096
CHUNK_SIDE = 16
SECTION_VOLUME = CHUNK_SIDE**3
REGION_CHUNKS = 32


# ---------------------------------------------------------------------------
# NBT parsing (just enough for anvil chunk payloads, numpy-backed arrays)
# ---------------------------------------------------------------------------

TAG_END = 0
TAG_BYTE = 1
TAG_SHORT = 2
TAG_INT = 3
TAG_LONG = 4
TAG_FLOAT = 5
TAG_DOUBLE = 6
TAG_BYTE_ARRAY = 7
TAG_STRING = 8
TAG_LIST = 9
TAG_COMPOUND = 10
TAG_INT_ARRAY = 11
TAG_LONG_ARRAY = 12

_SCALAR_FMT = {
    TAG_BYTE: (">b", 1),
    TAG_SHORT: (">h", 2),
    TAG_INT: (">i", 4),
    TAG_LONG: (">q", 8),
    TAG_FLOAT: (">f", 4),
    TAG_DOUBLE: (">d", 8),
}


# World files are untrusted input. Decompressed chunks and level.dat are
# capped well above anything Minecraft writes, and NBT nesting stops far
# below Python's recursion limit (real chunks nest a few dozen levels), so a
# crafted file fails fast instead of exhausting memory, recursion or time.
MAX_CHUNK_BYTES = 32 * 1024 * 1024
MAX_LEVEL_DAT_BYTES = 16 * 1024 * 1024
MAX_NBT_DEPTH = 128


def decompress_bounded(payload: bytes, *, gzip_container: bool, limit: int) -> bytes:
    decoder = zlib.decompressobj(zlib.MAX_WBITS | 16 if gzip_container else zlib.MAX_WBITS)
    raw = decoder.decompress(payload, limit)
    if decoder.unconsumed_tail or len(raw) >= limit:
        raise ValueError(f"decompressed data exceeds {limit:,} bytes")
    return raw


class _NbtReader:
    # Minimal cursor-based NBT reader; array tags come back as numpy views.
    # Every length is checked against the bytes that remain, so a negative or
    # oversized count raises instead of moving the cursor backwards or
    # allocating for data that is not there.
    def __init__(self, payload: bytes) -> None:
        self.data = payload
        self.pos = 0
        self.depth = 0

    def _take(self, length: int) -> bytes:
        if length < 0 or self.pos + length > len(self.data):
            raise ValueError(f"NBT length {length} at offset {self.pos} exceeds the payload")
        raw = self.data[self.pos : self.pos + length]
        self.pos += length
        return raw

    def _scalar(self, tag: int):
        fmt, width = _SCALAR_FMT[tag]
        value = struct.unpack_from(fmt, self.data, self.pos)[0]
        self.pos += width
        return value

    def _string(self) -> str:
        length = struct.unpack_from(">H", self.data, self.pos)[0]
        self.pos += 2
        return self._take(length).decode("utf-8", errors="replace")

    def _array(self, tag: int):
        count = struct.unpack_from(">i", self.data, self.pos)[0]
        self.pos += 4
        if tag == TAG_BYTE_ARRAY:
            width, dtype = 1, np.int8
        elif tag == TAG_INT_ARRAY:
            width, dtype = 4, ">i4"
        else:
            width, dtype = 8, ">i8"
        return np.frombuffer(self._take(count * width), dtype=dtype)

    def payload(self, tag: int):
        self.depth += 1
        if self.depth > MAX_NBT_DEPTH:
            raise ValueError(f"NBT nesting exceeds {MAX_NBT_DEPTH} levels")
        try:
            return self._payload(tag)
        finally:
            self.depth -= 1

    def _payload(self, tag: int):
        if tag in _SCALAR_FMT:
            return self._scalar(tag)
        if tag == TAG_STRING:
            return self._string()
        if tag in (TAG_BYTE_ARRAY, TAG_INT_ARRAY, TAG_LONG_ARRAY):
            return self._array(tag)
        if tag == TAG_LIST:
            item_tag = self.data[self.pos]
            self.pos += 1
            count = struct.unpack_from(">i", self.data, self.pos)[0]
            self.pos += 4
            # Each listed item takes at least one byte, except TAG_End, which
            # only an empty list may name.
            remaining = len(self.data) - self.pos
            if count < 0 or count > remaining or (item_tag == TAG_END and count != 0):
                raise ValueError(f"invalid NBT list of {count} items at offset {self.pos}")
            return [self.payload(item_tag) for _ in range(count)]
        if tag == TAG_COMPOUND:
            out: dict[str, object] = {}
            while True:
                child_tag = self.data[self.pos]
                self.pos += 1
                if child_tag == TAG_END:
                    return out
                name = self._string()
                out[name] = self.payload(child_tag)
        raise ValueError(f"unsupported NBT tag {tag}")


def parse_nbt(payload: bytes) -> dict:
    reader = _NbtReader(payload)
    root_tag = payload[0]
    reader.pos = 1
    reader._string()  # root name, always empty for chunks
    result = reader.payload(root_tag)
    if not isinstance(result, dict):
        raise ValueError("chunk root is not a compound tag")
    return result


# ---------------------------------------------------------------------------
# Block classification (minecraft:name -> warpcraft block id)
# ---------------------------------------------------------------------------

_EXACT_NAME_MAP = {
    # The bamboo plant by name: "bamboo" as a token would also catch bamboo
    # planks, mosaic, stairs, slabs, fences and doors.
    "bamboo": BLOCK_REEDS,
    "bamboo_sapling": BLOCK_REEDS,
    "bamboo_mosaic": BLOCK_PLANKS,
    "bamboo_block": BLOCK_WOOD,
    "stripped_bamboo_block": BLOCK_WOOD,
    # terrain
    "air": BLOCK_AIR,
    "cave_air": BLOCK_AIR,
    "void_air": BLOCK_AIR,
    "grass_block": BLOCK_GRASS,
    "dirt": BLOCK_DIRT,
    "coarse_dirt": BLOCK_COARSE_DIRT,
    "rooted_dirt": BLOCK_DIRT,
    "farmland": BLOCK_DIRT,
    "dirt_path": BLOCK_COARSE_DIRT,
    "grass_path": BLOCK_COARSE_DIRT,
    "podzol": BLOCK_PODZOL,
    "mycelium": BLOCK_MYCELIUM,
    "stone": BLOCK_STONE,
    "smooth_stone": BLOCK_STONE,
    "granite": BLOCK_GRANITE,
    "polished_granite": BLOCK_GRANITE,
    "diorite": BLOCK_DIORITE,
    "polished_diorite": BLOCK_DIORITE,
    "andesite": BLOCK_ANDESITE,
    "polished_andesite": BLOCK_ANDESITE,
    "cobblestone": BLOCK_COBBLESTONE,
    "mossy_cobblestone": BLOCK_MOSSY_COBBLESTONE,
    "bedrock": BLOCK_BEDROCK,
    "sand": BLOCK_SAND,
    "red_sand": BLOCK_SAND,
    "gravel": BLOCK_GRAVEL,
    "clay": BLOCK_CLAY,
    "obsidian": BLOCK_OBSIDIAN,
    "crying_obsidian": BLOCK_OBSIDIAN,
    "water": BLOCK_WATER,
    "bubble_column": BLOCK_WATER,
    "kelp": BLOCK_WATER,
    "kelp_plant": BLOCK_WATER,
    "seagrass": BLOCK_WATER,
    "tall_seagrass": BLOCK_WATER,
    "lava": BLOCK_LAVA,
    "ice": BLOCK_ICE,
    "packed_ice": BLOCK_PACKED_ICE,
    "blue_ice": BLOCK_PACKED_ICE,
    "frosted_ice": BLOCK_ICE,
    "snow": BLOCK_SNOW_LAYER,
    "snow_block": BLOCK_SNOW,
    "powder_snow": BLOCK_SNOW,
    # ores
    "coal_ore": BLOCK_COAL_ORE,
    "iron_ore": BLOCK_IRON_ORE,
    "gold_ore": BLOCK_GOLD_ORE,
    "diamond_ore": BLOCK_DIAMOND_ORE,
    "redstone_ore": BLOCK_REDSTONE_ORE,
    "lapis_ore": BLOCK_LAPIS_ORE,
    "emerald_ore": BLOCK_EMERALD_ORE,
    "coal_block": BLOCK_OBSIDIAN,
    "iron_block": BLOCK_DIORITE,
    "gold_block": BLOCK_STAINED_CLAY_YELLOW,
    "diamond_block": BLOCK_ICE,
    "redstone_block": BLOCK_STAINED_CLAY_RED,
    "lapis_block": BLOCK_LAPIS_ORE,
    "emerald_block": BLOCK_EMERALD_ORE,
    # city construction: full-cube approximations
    "glass": BLOCK_ICE,
    "tinted_glass": BLOCK_ICE,
    "bricks": BLOCK_STAINED_CLAY_RED,
    "stone_bricks": BLOCK_STONE,
    "mossy_stone_bricks": BLOCK_MOSSY_COBBLESTONE,
    "cracked_stone_bricks": BLOCK_STONE,
    "chiseled_stone_bricks": BLOCK_STONE,
    "sandstone": BLOCK_SAND,
    "smooth_sandstone": BLOCK_SAND,
    "cut_sandstone": BLOCK_SAND,
    "chiseled_sandstone": BLOCK_SAND,
    "red_sandstone": BLOCK_STAINED_CLAY_ORANGE,
    "smooth_red_sandstone": BLOCK_STAINED_CLAY_ORANGE,
    "cut_red_sandstone": BLOCK_STAINED_CLAY_ORANGE,
    "chiseled_red_sandstone": BLOCK_STAINED_CLAY_ORANGE,
    "quartz_block": BLOCK_DIORITE,
    "smooth_quartz": BLOCK_DIORITE,
    "quartz_bricks": BLOCK_DIORITE,
    "chiseled_quartz_block": BLOCK_DIORITE,
    "quartz_pillar": BLOCK_DIORITE,
    "terracotta": BLOCK_HARDENED_CLAY,
    "bone_block": BLOCK_DIORITE,
    "netherrack": BLOCK_STAINED_CLAY_RED,
    "nether_bricks": BLOCK_STAINED_CLAY_BROWN,
    "prismarine": BLOCK_ICE,
    "prismarine_bricks": BLOCK_ICE,
    "dark_prismarine": BLOCK_PACKED_ICE,
    "sea_lantern": BLOCK_DIORITE,
    "glowstone": BLOCK_STAINED_CLAY_YELLOW,
    "sponge": BLOCK_STAINED_CLAY_YELLOW,
    "wet_sponge": BLOCK_STAINED_CLAY_YELLOW,
    "hay_block": BLOCK_STAINED_CLAY_YELLOW,
    "melon": BLOCK_MELON,
    "pumpkin": BLOCK_STAINED_CLAY_ORANGE,
    "carved_pumpkin": BLOCK_STAINED_CLAY_ORANGE,
    "jack_o_lantern": BLOCK_STAINED_CLAY_ORANGE,
    "bookshelf": BLOCK_PLANKS,
    "crafting_table": BLOCK_CRAFTING_TABLE,
    "furnace": BLOCK_FURNACE,
    "blast_furnace": BLOCK_FURNACE,
    "smoker": BLOCK_FURNACE,
    "dried_kelp_block": BLOCK_STAINED_CLAY_BROWN,
    "cactus": BLOCK_CACTUS,
    "sugar_cane": BLOCK_REEDS,
    "vine": BLOCK_VINE,
    "lily_pad": BLOCK_LILY_PAD,
    "dead_bush": BLOCK_DEAD_BUSH,
    "fern": BLOCK_FERN,
    "large_fern": BLOCK_FERN,
    "grass": BLOCK_TALLGRASS,
    "tall_grass": BLOCK_TALLGRASS,
    "brown_mushroom": BLOCK_BROWN_MUSHROOM,
    "red_mushroom": BLOCK_RED_MUSHROOM,
    "brown_mushroom_block": BLOCK_STAINED_CLAY_BROWN,
    "red_mushroom_block": BLOCK_STAINED_CLAY_RED,
    "mushroom_stem": BLOCK_DIORITE,
    # city-build oddities observed in Greenfield
    "purpur_block": BLOCK_CLAY,
    "purpur_pillar": BLOCK_CLAY,
    "tnt": BLOCK_STAINED_CLAY_RED,
    "dropper": BLOCK_ANDESITE,
    "dispenser": BLOCK_ANDESITE,
    "observer": BLOCK_ANDESITE,
    "piston": BLOCK_ANDESITE,
    "sticky_piston": BLOCK_ANDESITE,
    "piston_head": BLOCK_AIR,
    "moving_piston": BLOCK_AIR,
    "dead_fire_coral_block": BLOCK_GRAVEL,
    "dead_tube_coral_block": BLOCK_GRAVEL,
    "dead_horn_coral_block": BLOCK_GRAVEL,
    "dead_brain_coral_block": BLOCK_GRAVEL,
    "dead_bubble_coral_block": BLOCK_GRAVEL,
    "nether_wart_block": BLOCK_STAINED_CLAY_RED,
    "warped_wart_block": BLOCK_EMERALD_ORE,
    "note_block": BLOCK_PLANKS,
    "jukebox": BLOCK_PLANKS,
    "slime_block": BLOCK_EMERALD_ORE,
    "honey_block": BLOCK_STAINED_CLAY_YELLOW,
    "honeycomb_block": BLOCK_STAINED_CLAY_YELLOW,
    "command_block": BLOCK_STAINED_CLAY_ORANGE,
    "chain_command_block": BLOCK_EMERALD_ORE,
    "repeating_command_block": BLOCK_LAPIS_ORE,
    "beacon": BLOCK_ICE,
    "raw_iron_block": BLOCK_IRON_ORE,
    "raw_gold_block": BLOCK_GOLD_ORE,
    "raw_copper_block": BLOCK_STAINED_CLAY_ORANGE,
    "copper_block": BLOCK_STAINED_CLAY_ORANGE,
    "cut_copper": BLOCK_STAINED_CLAY_ORANGE,
    "target": BLOCK_STAINED_CLAY_WHITE,
    "lodestone": BLOCK_ANDESITE,
    "respawn_anchor": BLOCK_OBSIDIAN,
    "magma_block": BLOCK_LAVA,
    "shroomlight": BLOCK_STAINED_CLAY_ORANGE,
    "soul_sand": BLOCK_STAINED_CLAY_BROWN,
    "soul_soil": BLOCK_STAINED_CLAY_BROWN,
    "basalt": BLOCK_ANDESITE,
    "polished_basalt": BLOCK_ANDESITE,
    "smooth_basalt": BLOCK_ANDESITE,
    "calcite": BLOCK_DIORITE,
    "tuff": BLOCK_ANDESITE,
    "dripstone_block": BLOCK_HARDENED_CLAY,
    "amethyst_block": BLOCK_LAPIS_ORE,
    "end_stone": BLOCK_SAND,
}

# Wood family -> (log, leaves, planks-ish)
_WOOD_LOG = {
    "oak": BLOCK_WOOD,
    "birch": BLOCK_BIRCH_LOG,
    "spruce": BLOCK_SPRUCE_LOG,
    "jungle": BLOCK_JUNGLE_LOG,
    "acacia": BLOCK_ACACIA_LOG,
    "dark_oak": BLOCK_DARK_OAK_LOG,
    "crimson": BLOCK_STAINED_CLAY_RED,
    "warped": BLOCK_SPRUCE_LOG,
}
# Species whose stairs, slabs, fences, doors and trapdoors are planks.
_PLANK_SHAPE_WOODS = frozenset((*_WOOD_LOG, "mangrove", "cherry", "bamboo", "pale_oak"))
_WOOD_LEAVES = {
    "oak": BLOCK_LEAVES,
    "birch": BLOCK_BIRCH_LEAVES,
    "spruce": BLOCK_SPRUCE_LEAVES,
    "jungle": BLOCK_JUNGLE_LEAVES,
    "acacia": BLOCK_ACACIA_LEAVES,
    "dark_oak": BLOCK_DARK_OAK_LEAVES,
    "azalea": BLOCK_LEAVES,
    "flowering_azalea": BLOCK_LEAVES,
}

# 16 dye colors -> closest engine block (city buildings live and die on these)
_COLOR_BLOCK = {
    "white": BLOCK_STAINED_CLAY_WHITE,
    "light_gray": BLOCK_DIORITE,
    "gray": BLOCK_ANDESITE,
    "black": BLOCK_OBSIDIAN,
    "brown": BLOCK_STAINED_CLAY_BROWN,
    "red": BLOCK_STAINED_CLAY_RED,
    "orange": BLOCK_STAINED_CLAY_ORANGE,
    "yellow": BLOCK_STAINED_CLAY_YELLOW,
    "lime": BLOCK_EMERALD_ORE,
    "green": BLOCK_EMERALD_ORE,
    "cyan": BLOCK_ICE,
    "light_blue": BLOCK_ICE,
    "blue": BLOCK_LAPIS_ORE,
    "purple": BLOCK_LAPIS_ORE,
    "magenta": BLOCK_STAINED_CLAY_RED,
    "pink": BLOCK_STAINED_CLAY_RED,
}

# Suffixes for colored family blocks; value False means "thin, drop to air".
_COLOR_FAMILY_SUFFIXES = {
    "_wool": True,
    "_concrete": True,
    "_concrete_powder": True,
    "_terracotta": True,
    "_glazed_terracotta": True,
    "_stained_glass": True,
    "_stained_glass_pane": True,
    "_carpet": False,
    "_bed": False,
    "_banner": False,
    "_wall_banner": False,
    "_shulker_box": True,
    "_candle": False,
    "_candle_cake": False,
}

# Anything matching these tokens is decoration too thin to matter: make it air.
_THIN_DECO_TOKENS = (
    "torch",
    "rail",
    "sign",
    "button",
    "pressure_plate",
    "lever",
    "tripwire",
    "redstone_wire",
    "repeater",
    "comparator",
    "ladder",
    "chain",
    "lantern",
    "candle",
    "flower_pot",
    "potted_",
    "skull",
    "head",
    "banner",
    "carpet",
    "string",
    "cobweb",
    "scaffolding",
    "iron_bars",
    "barrier",
    "structure_void",
    "structure_block",
    "light",
    "end_rod",
    "bell",
    "conduit",
    "campfire",
    "brewing_stand",
    "grindstone",
    "stonecutter",
    "lectern",
    "bee_nest",
    "beehive",
    "turtle_egg",
    "sea_pickle",
    "dragon_egg",
    "cake",
    "sweet_berry_bush",
)

# Crop/plant tokens: render as a small flower/grass cross or air.
_PLANT_TO_BLOCK = (
    ("rose", BLOCK_RED_FLOWER),
    ("tulip", BLOCK_RED_FLOWER),
    ("poppy", BLOCK_RED_FLOWER),
    ("azure_bluet", BLOCK_YELLOW_FLOWER),
    ("daisy", BLOCK_YELLOW_FLOWER),
    ("dandelion", BLOCK_YELLOW_FLOWER),
    ("orchid", BLOCK_RED_FLOWER),
    ("allium", BLOCK_RED_FLOWER),
    ("lilac", BLOCK_RED_FLOWER),
    ("peony", BLOCK_RED_FLOWER),
    ("sunflower", BLOCK_YELLOW_FLOWER),
    ("cornflower", BLOCK_RED_FLOWER),
    ("lily_of_the_valley", BLOCK_YELLOW_FLOWER),
    ("wither_rose", BLOCK_DEAD_BUSH),
    ("sapling", BLOCK_TALLGRASS),
    ("wheat", BLOCK_TALLGRASS),
    ("carrots", BLOCK_TALLGRASS),
    ("potatoes", BLOCK_TALLGRASS),
    ("beetroots", BLOCK_TALLGRASS),
    ("melon_stem", BLOCK_TALLGRASS),
    ("pumpkin_stem", BLOCK_TALLGRASS),
    ("azalea", BLOCK_LEAVES),
    ("moss_carpet", BLOCK_GRASS),
    ("moss_block", BLOCK_GRASS),
    ("vine", BLOCK_VINE),
)

# Structural shape suffixes rewritten to the base material name.
_SHAPE_SUFFIX_TO_BASE = (
    ("_stairs", ""),
    ("_slab", ""),
    ("_wall", ""),
    ("_fence_gate", ""),
    ("_fence", ""),
    ("_trapdoor", ""),
    ("_door", ""),
    ("_pane", ""),
)

# Base-material rewrites used after stripping a shape suffix.
_BASE_REWRITES = {
    "stone_brick": "stone_bricks",
    "mossy_stone_brick": "mossy_stone_bricks",
    "brick": "bricks",
    "nether_brick": "nether_bricks",
    "red_nether_brick": "nether_bricks",
    "quartz": "quartz_block",
    "smooth_quartz": "smooth_quartz",
    "cobblestone": "cobblestone",
    "mossy_cobblestone": "mossy_cobblestone",
    "sandstone": "sandstone",
    "red_sandstone": "red_sandstone",
    "prismarine_brick": "prismarine_bricks",
    "purpur": "quartz_block",
    "end_stone_brick": "sandstone",
    "polished_blackstone_brick": "obsidian",
    "blackstone": "obsidian",
    "polished_blackstone": "obsidian",
    "glass": "glass",
    "iron": "iron_block",
}


def classify_minecraft_name(name: str) -> tuple[int, bool]:
    # Map a minecraft block name into one warpcraft block id plus fallback flag.
    lname = name.lower()
    if lname.startswith("minecraft:"):
        lname = lname[len("minecraft:") :]

    exact = _EXACT_NAME_MAP.get(lname)
    if exact is not None:
        return exact, False

    # Colored families (wool/concrete/terracotta/glass/beds/...).
    for suffix, keep in _COLOR_FAMILY_SUFFIXES.items():
        if lname.endswith(suffix):
            color = lname[: -len(suffix)]
            if not keep:
                return BLOCK_AIR, False
            if suffix in ("_stained_glass", "_stained_glass_pane"):
                return BLOCK_ICE, False
            block = _COLOR_BLOCK.get(color)
            if block is not None:
                return block, False

    # Wood family blocks.
    for wood, log_block in _WOOD_LOG.items():
        if lname in (
            f"{wood}_log",
            f"{wood}_wood",
            f"stripped_{wood}_log",
            f"stripped_{wood}_wood",
            f"{wood}_stem",
            f"stripped_{wood}_stem",
            f"{wood}_hyphae",
            f"stripped_{wood}_hyphae",
        ):
            return log_block, False
        if lname == f"{wood}_planks":
            return BLOCK_PLANKS, False
    for wood, leaves_block in _WOOD_LEAVES.items():
        if lname == f"{wood}_leaves":
            return leaves_block, False

    # Thin decoration: drop entirely.
    for token in _THIN_DECO_TOKENS:
        if token in lname:
            return BLOCK_AIR, False

    # Plants and crops.
    for token, block in _PLANT_TO_BLOCK:
        if token in lname:
            return block, False

    # Structural variants (stairs/slab/wall/fence/door/pane): use base material.
    for suffix, _ in _SHAPE_SUFFIX_TO_BASE:
        if lname.endswith(suffix):
            base = lname[: -len(suffix)]
            # Wooden shapes are named after the species ("oak_stairs"), which is
            # not a block name of its own, so they take the species' planks.
            if base in _PLANK_SHAPE_WOODS:
                return BLOCK_PLANKS, False
            base = _BASE_REWRITES.get(base, base)
            block, fallback = classify_minecraft_name(base)
            if block != BLOCK_AIR:
                return block, fallback
            # A passable base (e.g. oak door) falls back to planks for fences.
            if suffix in ("_fence", "_fence_gate", "_trapdoor", "_door"):
                return BLOCK_PLANKS, False
            return BLOCK_STONE, False

    # Token heuristics, roughly mirroring the luanti importer's fallbacks.
    if "water" in lname:
        return BLOCK_WATER, False
    if "glass" in lname:
        return BLOCK_ICE, False
    if "concrete" in lname or "terracotta" in lname:
        return BLOCK_HARDENED_CLAY, False
    if "wool" in lname:
        return BLOCK_STAINED_CLAY_WHITE, False
    if "leaves" in lname or "leaf" in lname:
        return BLOCK_LEAVES, False
    if "log" in lname or "wood" in lname:
        return BLOCK_WOOD, False
    if "plank" in lname:
        return BLOCK_PLANKS, False
    if "sand" in lname:
        return BLOCK_SAND, False
    if "brick" in lname:
        return BLOCK_STAINED_CLAY_RED, False
    if "snow" in lname:
        return BLOCK_SNOW, False
    if "chest" in lname or "barrel" in lname:
        return BLOCK_PLANKS, False
    if "anvil" in lname or "cauldron" in lname or "hopper" in lname:
        return BLOCK_ANDESITE, False
    if "sculk" in lname:
        return BLOCK_OBSIDIAN, False
    if "stone" in lname or "cobble" in lname or "ore" in lname or "deepslate" in lname:
        return BLOCK_STONE, False

    return BLOCK_STONE, True


# ---------------------------------------------------------------------------
# Anvil region / chunk decoding
# ---------------------------------------------------------------------------


@dataclass
class ImportStats:
    name_counts: dict[str, int]
    unknown_name_counts: dict[str, int]
    block_counts: dict[int, int]


def read_region_chunk(data: bytes, cx_local: int, cz_local: int) -> dict | None:
    # Return the parsed NBT root for one chunk in a region file, or None.
    # Region files can be empty placeholders (0 bytes) or truncated; treat any
    # out-of-bounds sector reference as "chunk absent" rather than crashing.
    if len(data) < 2 * SECTOR_BYTES:
        return None
    header_index = 4 * (cx_local + REGION_CHUNKS * cz_local)
    entry = struct.unpack_from(">I", data, header_index)[0]
    sector_offset = entry >> 8
    sector_count = entry & 0xFF
    if sector_offset == 0 or sector_count == 0:
        return None
    base = sector_offset * SECTOR_BYTES
    if base + 5 > len(data):
        return None
    length = struct.unpack_from(">I", data, base)[0]
    if length < 2 or base + 4 + length > len(data):
        return None
    compression = data[base + 4]
    payload = data[base + 5 : base + 4 + length]
    if compression in (1, 2):
        raw = decompress_bounded(payload, gzip_container=compression == 1, limit=MAX_CHUNK_BYTES)
    else:
        raise ValueError(f"unsupported chunk compression {compression}")
    return parse_nbt(raw)


def decode_section_indices(block_states: np.ndarray, palette_size: int) -> np.ndarray:
    # Unpack one section's 4,096 palette indices. Since 1.16 each 64-bit long
    # holds a whole number of indices and pads the rest; 1.13-1.15 packs the
    # indices back to back, so one can straddle two longs. The two layouts
    # need different long counts unless the index width divides 64, in which
    # case they are the same bits, so the count tells them apart.
    bits = max(4, int(palette_size - 1).bit_length())
    longs = block_states.astype(np.int64).view(np.uint64)
    vals_per_long = 64 // bits
    padded_longs = -(-SECTION_VOLUME // vals_per_long)
    packed_longs = SECTION_VOLUME * bits // 64
    if longs.size == padded_longs:
        shifts = (np.arange(vals_per_long, dtype=np.uint64) * np.uint64(bits))[None, :]
        mask = np.uint64((1 << bits) - 1)
        idx = (longs[:, None] >> shifts) & mask
        return idx.reshape(-1)[:SECTION_VOLUME].astype(np.int64)
    if longs.size == packed_longs:
        # Bit i of the stream is bit (i % 64) of long (i // 64), low bits first.
        stream = np.unpackbits(longs.astype("<u8").view(np.uint8), bitorder="little")
        weights = np.left_shift(np.int64(1), np.arange(bits, dtype=np.int64))
        return stream.reshape(SECTION_VOLUME, bits).astype(np.int64) @ weights
    raise ValueError(
        f"section has {longs.size} block-state longs; {bits}-bit indices need "
        f"{padded_longs} (1.16+) or {packed_longs} (1.13-1.15)"
    )


def section_palette_indices(section: dict) -> tuple[list[dict], np.ndarray] | None:
    # Return one section's palette and its 4,096 indices, or None for a section
    # without blocks (light-only sections before 1.18). 1.18+ nests both under
    # `block_states` and omits the index array when the palette has a single
    # entry, which is how it stores every all-air or all-stone section.
    states = section.get("block_states")
    if isinstance(states, dict):
        palette, packed = states.get("palette"), states.get("data")
    else:
        palette, packed = section.get("Palette"), section.get("BlockStates")
    if not palette:
        return None
    if not isinstance(palette, list) or not all(isinstance(entry, dict) for entry in palette):
        raise ValueError("section palette is not a list of block-state compounds")
    if packed is None:
        if len(palette) != 1:
            raise ValueError(f"section has a {len(palette)}-entry palette but no block-state indices")
        return palette, np.zeros(SECTION_VOLUME, dtype=np.int64)
    idx = decode_section_indices(np.asarray(packed), len(palette))
    # A corrupt or crafted chunk can index past its palette.
    if int(idx.max()) >= len(palette):
        raise ValueError(f"section indexes entry {int(idx.max())} of a {len(palette)}-entry palette")
    return palette, idx


def palette_to_block_ids(palette: list[dict], stats: ImportStats, section_counts: np.ndarray) -> np.ndarray:
    # Classify each palette entry once; also feed the reporting counters.
    ids = np.zeros(len(palette), dtype=np.uint8)
    for i, entry in enumerate(palette):
        name = str(entry.get("Name", "minecraft:air"))
        block, fallback = classify_minecraft_name(name)
        ids[i] = block
        count = int(section_counts[i])
        if count == 0:
            continue
        stats.name_counts[name] = stats.name_counts.get(name, 0) + count
        stats.block_counts[block] = stats.block_counts.get(block, 0) + count
        if fallback:
            stats.unknown_name_counts[name] = stats.unknown_name_counts.get(name, 0) + count
    return ids


def _import_one_region(
    region_path_str: str,
    shm_name: str,
    shape: tuple[int, int, int],
    bounds: tuple[int, int, int, int, int, int],
) -> tuple[int, dict[str, int], dict[str, int], dict[int, int]]:
    # Worker: decode every chunk of one region that intersects the import box
    # and write blocks straight into the shared dense voxel array.
    x0, z0, y0, x1, z1, y1 = bounds
    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        voxels = np.ndarray(shape, dtype=np.uint8, buffer=shm.buf)
        stats = ImportStats(name_counts={}, unknown_name_counts={}, block_counts={})
        region_path = Path(region_path_str)
        rx, rz = (int(v) for v in region_path.stem.split(".")[1:3])
        data = region_path.read_bytes()

        chunk_x0, chunk_x1 = x0 >> 4, (x1 - 1) >> 4
        chunk_z0, chunk_z1 = z0 >> 4, (z1 - 1) >> 4
        num_chunks = 0
        for cz in range(max(chunk_z0, rz * 32), min(chunk_z1, rz * 32 + 31) + 1):
            for cx in range(max(chunk_x0, rx * 32), min(chunk_x1, rx * 32 + 31) + 1):
                root = read_region_chunk(data, cx & 31, cz & 31)
                if root is None:
                    continue
                level = root.get("Level", root)
                sections = level.get("Sections") or level.get("sections") or []
                if not sections:
                    continue
                num_chunks += 1
                for section in sections:
                    if not isinstance(section, dict):
                        continue
                    sy = int(section["Y"]) * CHUNK_SIDE
                    if sy + CHUNK_SIDE <= y0 or sy >= y1:
                        continue
                    try:
                        decoded = section_palette_indices(section)
                    except ValueError as exc:
                        raise ValueError(f"{region_path.name} chunk ({cx}, {cz}) section Y={section['Y']}: {exc}") from exc
                    if decoded is None:
                        continue
                    palette, idx = decoded
                    counts = np.bincount(idx, minlength=len(palette))
                    ids = palette_to_block_ids(palette, stats, counts)
                    # Section order is YZX; transpose to warpcraft XZY(z-up).
                    section_blocks = ids[idx].reshape(CHUNK_SIDE, CHUNK_SIDE, CHUNK_SIDE)
                    section_wc = section_blocks.transpose(2, 1, 0)  # -> [x, z_mc, y_mc]
                    wx0 = cx * CHUNK_SIDE - x0
                    wy0 = cz * CHUNK_SIDE - z0
                    wz0 = sy - y0
                    sx0 = max(0, -wx0)
                    sy0_ = max(0, -wy0)
                    sz0 = max(0, -wz0)
                    sx1 = min(CHUNK_SIDE, shape[0] - wx0)
                    sy1_ = min(CHUNK_SIDE, shape[1] - wy0)
                    sz1 = min(CHUNK_SIDE, shape[2] - wz0)
                    if sx0 >= sx1 or sy0_ >= sy1_ or sz0 >= sz1:
                        continue
                    voxels[
                        wx0 + sx0 : wx0 + sx1,
                        wy0 + sy0_ : wy0 + sy1_,
                        wz0 + sz0 : wz0 + sz1,
                    ] = section_wc[sx0:sx1, sy0_:sy1_, sz0:sz1]
        return num_chunks, stats.name_counts, stats.unknown_name_counts, stats.block_counts
    finally:
        shm.close()


def import_world(
    world_dir: Path,
    *,
    center_xz: tuple[int, int],
    size_xz: tuple[int, int],
    y_range: tuple[int, int],
    workers: int = 16,
) -> tuple[np.ndarray, dict]:
    region_dir = world_dir / "region"
    x0 = center_xz[0] - size_xz[0] // 2
    z0 = center_xz[1] - size_xz[1] // 2
    x1 = x0 + size_xz[0]
    z1 = z0 + size_xz[1]
    y0, y1 = y_range

    # warpcraft axes: (x, y, z) = (mc_x, mc_z, mc_y-up)
    shape = (size_xz[0], size_xz[1], y1 - y0)
    stats = ImportStats(name_counts={}, unknown_name_counts={}, block_counts={})

    chunk_x0, chunk_x1 = x0 >> 4, (x1 - 1) >> 4
    chunk_z0, chunk_z1 = z0 >> 4, (z1 - 1) >> 4
    region_paths = [
        region_dir / f"r.{rx}.{rz}.mca"
        for rx in range((chunk_x0 >> 5), (chunk_x1 >> 5) + 1)
        for rz in range((chunk_z0 >> 5), (chunk_z1 >> 5) + 1)
    ]
    region_paths = [p for p in region_paths if p.exists()]

    shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shape)))
    try:
        voxels_shared = np.ndarray(shape, dtype=np.uint8, buffer=shm.buf)
        voxels_shared[:] = 0
        bounds = (x0, z0, y0, x1, z1, y1)
        num_chunks = 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_import_one_region, str(p), shm.name, shape, bounds)
                for p in region_paths
            ]
            for i, future in enumerate(futures):
                chunks, names, unknown, blocks = future.result()
                num_chunks += chunks
                for k, v in names.items():
                    stats.name_counts[k] = stats.name_counts.get(k, 0) + v
                for k, v in unknown.items():
                    stats.unknown_name_counts[k] = stats.unknown_name_counts.get(k, 0) + v
                for k, v in blocks.items():
                    stats.block_counts[k] = stats.block_counts.get(k, 0) + v
                print(f"  region {i + 1}/{len(region_paths)} done ({chunks} chunks)", flush=True)
        voxels = voxels_shared.copy()
    finally:
        shm.close()
        shm.unlink()

    metadata = {
        "source_world_dir": str(world_dir),
        "world_name": world_dir.name,
        "num_chunks": num_chunks,
        "coordinate_system": "z_up",
        "origin_block_coords": [x0, z0, y0],
        "window_shape": list(voxels.shape),
        "minecraft_bounds": {"x": [x0, x1], "z": [z0, z1], "y": [y0, y1]},
        "name_counts": dict(sorted(stats.name_counts.items(), key=lambda kv: -kv[1])),
        "unknown_name_counts": dict(sorted(stats.unknown_name_counts.items(), key=lambda kv: -kv[1])),
        "block_counts": {str(k): int(v) for k, v in sorted(stats.block_counts.items())},
    }
    return voxels, metadata


def read_level_spawn(world_dir: Path) -> tuple[int, int, int] | None:
    # Pull SpawnX/Y/Z out of level.dat so the export can carry a spawn hint.
    level_dat = world_dir / "level.dat"
    if not level_dat.exists():
        return None
    data = decompress_bounded(level_dat.read_bytes(), gzip_container=True, limit=MAX_LEVEL_DAT_BYTES)
    # The world spawn is `Data.SpawnX/Y/Z`. Searching the raw bytes instead
    # finds whichever `SpawnX` comes first, such as the player's bed spawn.
    level = parse_nbt(data).get("Data")
    if not isinstance(level, dict):
        return None
    values = [level.get(key) for key in ("SpawnX", "SpawnY", "SpawnZ")]
    if not all(isinstance(value, int) for value in values):
        return None
    return values[0], values[1], values[2]


def export_world(
    world_dir: Path,
    output_prefix: Path,
    *,
    center_xz: tuple[int, int],
    size_xz: tuple[int, int],
    y_range: tuple[int, int],
    workers: int = 16,
) -> None:
    voxels, metadata = import_world(
        world_dir, center_xz=center_xz, size_xz=size_xz, y_range=y_range, workers=workers
    )
    spawn = read_level_spawn(world_dir)
    if spawn is not None:
        sx, sy, sz = spawn
        # Exported metadata is z-up: (x, y, z) = (mc_x, mc_z, mc_y).
        metadata["spawn_block_coords"] = [sx, sz, sy]
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    voxels_path, metadata_path = exported_world_paths(output_prefix)
    np.savez_compressed(voxels_path, voxels=voxels)
    metadata_path.write_text(json.dumps(metadata, indent=2))
    non_air = int((voxels != BLOCK_AIR).sum())
    print(f"chunks read:      {metadata['num_chunks']}")
    print(f"voxel shape:      {voxels.shape} ({voxels.nbytes / 1e6:.0f} MB dense)")
    print(f"non-air voxels:   {non_air} ({100.0 * non_air / voxels.size:.1f}%)")
    top_unknown = list(metadata["unknown_name_counts"].items())[:15]
    if top_unknown:
        print("top unmapped names (fallback=stone):")
        for name, count in top_unknown:
            print(f"  {count:>10}  {name}")
    print(f"wrote {voxels_path} and {metadata_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import a Minecraft Java (anvil, 1.13+) world into a dense warpcraft voxel grid."
    )
    parser.add_argument("world_dir", type=Path, help="Path to the world save (contains region/)")
    parser.add_argument("output_prefix", type=Path, help="Output prefix; writes <prefix>.npz and <prefix>.json")
    parser.add_argument("--center", type=int, nargs=2, default=(0, 0), metavar=("X", "Z"), help="Center of import box in minecraft block coords")
    parser.add_argument("--size", type=int, nargs=2, default=(512, 512), metavar=("SX", "SZ"), help="Import box size in blocks (x, z)")
    parser.add_argument("--y-range", type=int, nargs=2, default=(0, 256), metavar=("Y0", "Y1"), help="Vertical slice to import")
    parser.add_argument("--workers", type=int, default=16, help="Parallel region decoder processes")
    args = parser.parse_args()

    export_world(
        args.world_dir,
        args.output_prefix,
        center_xz=tuple(args.center),
        size_xz=tuple(args.size),
        y_range=tuple(args.y_range),
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
