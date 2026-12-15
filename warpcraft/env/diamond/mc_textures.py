from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from warpcraft.engine.constants import (
    ALL_FACES,
    BLOCK_ACACIA_LEAVES,
    BLOCK_ACACIA_LOG,
    BLOCK_BEDROCK,
    BLOCK_BIRCH_LEAVES,
    BLOCK_BIRCH_LOG,
    BLOCK_BROWN_MUSHROOM,
    BLOCK_CACTUS,
    BLOCK_CLAY,
    BLOCK_COAL_ORE,
    BLOCK_COARSE_DIRT,
    BLOCK_COBBLESTONE,
    BLOCK_COCOA,
    BLOCK_CRAFTING_TABLE,
    BLOCK_ANDESITE,
    BLOCK_DIORITE,
    BLOCK_GRANITE,
    BLOCK_DARK_OAK_LEAVES,
    BLOCK_DARK_OAK_LOG,
    BLOCK_DEAD_BUSH,
    BLOCK_DIAMOND_ORE,
    BLOCK_DIRT,
    BLOCK_EMERALD_ORE,
    BLOCK_FERN,
    BLOCK_FURNACE,
    BLOCK_GOLD_ORE,
    BLOCK_GRASS,
    BLOCK_GRAVEL,
    BLOCK_HARDENED_CLAY,
    BLOCK_HUGE_BROWN_MUSHROOM_CAP,
    BLOCK_HUGE_MUSHROOM_CAP,
    BLOCK_HUGE_MUSHROOM_STEM,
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
    BLOCK_REDSTONE_ORE,
    BLOCK_RED_FLOWER,
    BLOCK_RED_MUSHROOM,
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
    FACE_NEG_X,
    FACE_NEG_Y,
    FACE_NEG_Z,
    FACE_POS_X,
    FACE_POS_Y,
    FACE_POS_Z,
    SIDE_FACES,
)
from warpcraft.engine.material_tables import FACE_COLOR_TABLE_SIZE
from warpcraft.engine.texture_atlas import TEXTURE_SIZE, build_face_texture_index, build_texture_atlas_rgba
from warpcraft.resources import ResourceId
from warpcraft.resources.asset_directory import load_visual_texture


DEFAULT_MC_TEXTURES_ANCHOR = "warpcraft.env.diamond"
DEFAULT_MC_TEXTURES_DIR = "mc_textures_assets/blocks"


GRASS_TINT = (145, 189, 89)
OAK_FOLIAGE_TINT = (96, 161, 52)
BIRCH_FOLIAGE_TINT = (128, 167, 85)
SPRUCE_FOLIAGE_TINT = (97, 153, 97)
JUNGLE_FOLIAGE_TINT = (48, 160, 32)
ACACIA_FOLIAGE_TINT = (123, 135, 38)
DARK_OAK_FOLIAGE_TINT = (66, 104, 32)
REEDS_TINT = (130, 168, 80)
LILY_PAD_TINT = (32, 120, 40)


def _first_frame(arr: np.ndarray) -> np.ndarray:
    # water_still / lava_still are vertical strips of square frames.
    h, w = arr.shape[0], arr.shape[1]
    if h > w and h % w == 0:
        return arr[:w]
    return arr


def _resize_nearest(arr: np.ndarray) -> np.ndarray:
    if arr.shape[0] == TEXTURE_SIZE and arr.shape[1] == TEXTURE_SIZE:
        return arr
    image = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8))
    return np.asarray(image.resize((TEXTURE_SIZE, TEXTURE_SIZE), Image.Resampling.NEAREST))


def _apply_tint(arr: np.ndarray, rgb: tuple[int, int, int]) -> np.ndarray:
    out = arr.astype(np.float32)
    out[..., 0] *= rgb[0] / 255.0
    out[..., 1] *= rgb[1] / 255.0
    out[..., 2] *= rgb[2] / 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


class _Pack:
    def __init__(self, asset_directory: Path) -> None:
        self.asset_directory = asset_directory

    def load(self, name: str, *, tint=None, frame0: bool = False, opaque: bool = True) -> np.ndarray:
        arr = load_visual_texture(_block_texture(name), self.asset_directory)
        if frame0:
            arr = _first_frame(arr)
        arr = _resize_nearest(arr)
        if tint is not None:
            arr = _apply_tint(arr, tint)
        if opaque:
            arr = arr.copy()
            arr[..., 3] = 255
        return arr

    def grass_side(self) -> np.ndarray:
        base = self.load("grass_side", opaque=True)
        ov = _resize_nearest(load_visual_texture(_block_texture("grass_side_overlay"), self.asset_directory))
        tinted = _apply_tint(ov, GRASS_TINT)
        mask = ov[..., 3] > 0
        res = base.copy()
        res[mask, 0:3] = tinted[mask, 0:3]
        res[..., 3] = 255
        return res


def _block_texture(name: str) -> ResourceId:
    return ResourceId(DEFAULT_MC_TEXTURES_ANCHOR, f"{DEFAULT_MC_TEXTURES_DIR}/{name}.png")


# The Minecraft-style block atlas reads each tile from `asset_directory` at
# env/diamond/mc_textures_assets/blocks/<name>.png and generates the tiles the
# pack leaves out. Diamond passes the process pack; a caller that builds its
# own MaterialTables passes the pack it ships, so its art reaches only the
# worlds created from those tables.
def build_minecraft_texture_tables(asset_directory: Path) -> tuple[np.ndarray, np.ndarray]:
    pack = _Pack(asset_directory)
    textures: list[np.ndarray] = []
    face_assignments: dict[int, dict[int, int]] = {}

    def _add(block_id: int, faces: tuple[int, ...], tex: np.ndarray) -> None:
        tex_id = len(textures)
        textures.append(tex)
        face_assignments.setdefault(block_id, {})
        for f in faces:
            face_assignments[block_id][f] = tex_id

    L = pack.load

    _add(BLOCK_DIRT, ALL_FACES, L("dirt"))
    _add(BLOCK_GRASS, SIDE_FACES, pack.grass_side())
    _add(BLOCK_GRASS, (FACE_POS_Z,), L("grass_top", tint=GRASS_TINT))
    _add(BLOCK_GRASS, (FACE_NEG_Z,), L("dirt"))
    _add(BLOCK_STONE, ALL_FACES, L("stone"))
    _add(BLOCK_GRANITE, ALL_FACES, L("stone_granite"))
    _add(BLOCK_DIORITE, ALL_FACES, L("stone_diorite"))
    _add(BLOCK_ANDESITE, ALL_FACES, L("stone_andesite"))
    _add(BLOCK_BEDROCK, ALL_FACES, L("bedrock"))
    _add(BLOCK_SAND, ALL_FACES, L("sand"))
    _add(BLOCK_WATER, ALL_FACES, L("water_still", frame0=True))
    _add(BLOCK_LEAVES, ALL_FACES, L("leaves_oak", tint=OAK_FOLIAGE_TINT))
    _add(BLOCK_SNOW, ALL_FACES, L("snow"))
    _add(BLOCK_GRAVEL, ALL_FACES, L("gravel"))
    _add(BLOCK_CLAY, ALL_FACES, L("clay"))
    _add(BLOCK_MYCELIUM, SIDE_FACES, L("mycelium_side"))
    _add(BLOCK_MYCELIUM, (FACE_POS_Z,), L("mycelium_top"))
    _add(BLOCK_MYCELIUM, (FACE_NEG_Z,), L("dirt"))
    _add(BLOCK_PODZOL, SIDE_FACES, L("dirt_podzol_side"))
    _add(BLOCK_PODZOL, (FACE_POS_Z,), L("dirt_podzol_top"))
    _add(BLOCK_PODZOL, (FACE_NEG_Z,), L("dirt"))
    _add(BLOCK_ICE, ALL_FACES, L("ice"))
    _add(BLOCK_PACKED_ICE, ALL_FACES, L("ice_packed"))
    _add(BLOCK_OBSIDIAN, ALL_FACES, L("obsidian"))

    _add(BLOCK_WOOD, SIDE_FACES, L("log_oak"))
    _add(BLOCK_WOOD, (FACE_POS_Z, FACE_NEG_Z), L("log_oak_top"))
    _add(BLOCK_PLANKS, ALL_FACES, L("planks_oak"))
    _add(BLOCK_COBBLESTONE, ALL_FACES, L("cobblestone"))

    _add(BLOCK_COAL_ORE, ALL_FACES, L("coal_ore"))
    _add(BLOCK_IRON_ORE, ALL_FACES, L("iron_ore"))
    _add(BLOCK_DIAMOND_ORE, ALL_FACES, L("diamond_ore"))
    _add(BLOCK_GOLD_ORE, ALL_FACES, L("gold_ore"))
    _add(BLOCK_REDSTONE_ORE, ALL_FACES, L("redstone_ore"))
    _add(BLOCK_LAPIS_ORE, ALL_FACES, L("lapis_ore"))
    _add(BLOCK_EMERALD_ORE, ALL_FACES, L("emerald_ore"))

    _add(BLOCK_CRAFTING_TABLE, SIDE_FACES, L("crafting_table_side"))
    _add(BLOCK_CRAFTING_TABLE, (FACE_POS_Z,), L("crafting_table_top"))
    _add(BLOCK_CRAFTING_TABLE, (FACE_NEG_Z,), L("planks_oak"))

    _add(BLOCK_FURNACE, (FACE_POS_X,), L("furnace_front_off"))
    _add(BLOCK_FURNACE, (FACE_NEG_X, FACE_POS_Y, FACE_NEG_Y), L("furnace_side"))
    _add(BLOCK_FURNACE, (FACE_POS_Z,), L("furnace_top"))
    _add(BLOCK_FURNACE, (FACE_NEG_Z,), L("furnace_side"))

    _add(BLOCK_TALLGRASS, ALL_FACES, L("tallgrass", tint=GRASS_TINT, opaque=False))
    _add(BLOCK_RED_FLOWER, ALL_FACES, L("flower_rose", opaque=False))
    _add(BLOCK_YELLOW_FLOWER, ALL_FACES, L("flower_dandelion", opaque=False))
    _add(BLOCK_BROWN_MUSHROOM, ALL_FACES, L("mushroom_brown", opaque=False))
    _add(BLOCK_RED_MUSHROOM, ALL_FACES, L("mushroom_red", opaque=False))
    _add(BLOCK_CACTUS, SIDE_FACES, L("cactus_side"))
    _add(BLOCK_CACTUS, (FACE_POS_Z, FACE_NEG_Z), L("cactus_top"))
    _add(BLOCK_REEDS, ALL_FACES, L("reeds", tint=REEDS_TINT, opaque=False))
    _add(BLOCK_VINE, ALL_FACES, L("vine", tint=OAK_FOLIAGE_TINT, opaque=False))
    _add(BLOCK_LAVA, ALL_FACES, L("lava_still", frame0=True))

    _add(BLOCK_BIRCH_LOG, SIDE_FACES, L("log_birch"))
    _add(BLOCK_BIRCH_LOG, (FACE_POS_Z, FACE_NEG_Z), L("log_birch_top"))
    _add(BLOCK_BIRCH_LEAVES, ALL_FACES, L("leaves_birch", tint=BIRCH_FOLIAGE_TINT))
    _add(BLOCK_SPRUCE_LOG, SIDE_FACES, L("log_spruce"))
    _add(BLOCK_SPRUCE_LOG, (FACE_POS_Z, FACE_NEG_Z), L("log_spruce_top"))
    _add(BLOCK_SPRUCE_LEAVES, ALL_FACES, L("leaves_spruce", tint=SPRUCE_FOLIAGE_TINT))
    _add(BLOCK_JUNGLE_LOG, SIDE_FACES, L("log_jungle"))
    _add(BLOCK_JUNGLE_LOG, (FACE_POS_Z, FACE_NEG_Z), L("log_jungle_top"))
    _add(BLOCK_JUNGLE_LEAVES, ALL_FACES, L("leaves_jungle", tint=JUNGLE_FOLIAGE_TINT))
    _add(BLOCK_ACACIA_LOG, SIDE_FACES, L("log_acacia"))
    _add(BLOCK_ACACIA_LOG, (FACE_POS_Z, FACE_NEG_Z), L("log_acacia_top"))
    _add(BLOCK_ACACIA_LEAVES, ALL_FACES, L("leaves_acacia", tint=ACACIA_FOLIAGE_TINT))
    _add(BLOCK_DARK_OAK_LOG, SIDE_FACES, L("log_big_oak"))
    _add(BLOCK_DARK_OAK_LOG, (FACE_POS_Z, FACE_NEG_Z), L("log_big_oak_top"))
    _add(BLOCK_DARK_OAK_LEAVES, ALL_FACES, L("leaves_big_oak", tint=DARK_OAK_FOLIAGE_TINT))

    _add(BLOCK_SNOW_LAYER, ALL_FACES, L("snow"))
    _add(BLOCK_COARSE_DIRT, ALL_FACES, L("coarse_dirt"))
    _add(BLOCK_HARDENED_CLAY, ALL_FACES, L("hardened_clay"))
    _add(BLOCK_STAINED_CLAY_ORANGE, ALL_FACES, L("hardened_clay_stained_orange"))
    _add(BLOCK_STAINED_CLAY_YELLOW, ALL_FACES, L("hardened_clay_stained_yellow"))
    _add(BLOCK_STAINED_CLAY_RED, ALL_FACES, L("hardened_clay_stained_red"))
    _add(BLOCK_STAINED_CLAY_WHITE, ALL_FACES, L("hardened_clay_stained_white"))
    _add(BLOCK_STAINED_CLAY_BROWN, ALL_FACES, L("hardened_clay_stained_brown"))

    _add(BLOCK_MOSSY_COBBLESTONE, ALL_FACES, L("cobblestone_mossy"))
    _add(BLOCK_MELON, SIDE_FACES, L("melon_side"))
    _add(BLOCK_MELON, (FACE_POS_Z, FACE_NEG_Z), L("melon_top"))
    _add(BLOCK_HUGE_MUSHROOM_STEM, ALL_FACES, L("mushroom_block_skin_stem"))
    _add(BLOCK_HUGE_MUSHROOM_CAP, ALL_FACES, L("mushroom_block_skin_red"))
    _add(BLOCK_HUGE_BROWN_MUSHROOM_CAP, ALL_FACES, L("mushroom_block_skin_brown"))

    atlas = build_texture_atlas_rgba(tuple(textures))
    face_index = build_face_texture_index((FACE_COLOR_TABLE_SIZE, 6), face_assignments)
    return atlas, face_index


def build_minecraft_xcross_tables(asset_directory: Path) -> tuple[np.ndarray, np.ndarray]:
    pack = _Pack(asset_directory)
    textures: list[np.ndarray] = []
    block_index = np.full((FACE_COLOR_TABLE_SIZE,), -1, dtype=np.int32)

    def _add(block_id: int, tex: np.ndarray) -> None:
        block_index[block_id] = len(textures)
        textures.append(tex)

    L = pack.load
    _add(BLOCK_TALLGRASS, L("tallgrass", tint=GRASS_TINT, opaque=False))
    _add(BLOCK_RED_FLOWER, L("flower_rose", opaque=False))
    _add(BLOCK_YELLOW_FLOWER, L("flower_dandelion", opaque=False))
    _add(BLOCK_BROWN_MUSHROOM, L("mushroom_brown", opaque=False))
    _add(BLOCK_RED_MUSHROOM, L("mushroom_red", opaque=False))
    _add(BLOCK_REEDS, L("reeds", tint=REEDS_TINT, opaque=False))
    _add(BLOCK_VINE, L("vine", tint=OAK_FOLIAGE_TINT, opaque=False))
    _add(BLOCK_DEAD_BUSH, L("deadbush", opaque=False))
    _add(BLOCK_FERN, L("fern", tint=GRASS_TINT, opaque=False))
    _add(BLOCK_LILY_PAD, L("waterlily", tint=LILY_PAD_TINT, opaque=False))
    _add(BLOCK_COCOA, L("cocoa_stage_2", opaque=False))

    atlas = build_texture_atlas_rgba(tuple(textures))
    return atlas, block_index
