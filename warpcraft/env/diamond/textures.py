# Procedural Minecraft-style textures for diamond environment blocks.
#
# Each function returns a (128, 128, 4) uint8 RGBA numpy array matching
# the engine's TEXTURE_SIZE. Textures mimic the classic 16x16 Minecraft
# pixel-art aesthetic upscaled to 128x128 (8x nearest-neighbor).
import numpy as np

from warpcraft.engine.constants import (
    ALL_FACES,
    BLOCK_ACACIA_LEAVES,
    BLOCK_ACACIA_LOG,
    BLOCK_ANDESITE,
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

# Work at 16x16 pixel-art resolution, then upscale to 128x128.
TILE = 16
SCALE = TEXTURE_SIZE // TILE  # 8

from warpcraft.resources.voxel_textures import (
    generate_bedrock_texture,
    generate_brown_mushroom_texture,
    generate_coal_ore_texture,
    generate_diamond_ore_texture,
    generate_dirt_texture,
    generate_emerald_ore_texture,
    fill_opaque_texture,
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
    add_texture_noise,
    generate_red_flower_texture,
    generate_red_mushroom_texture,
    generate_redstone_ore_texture,
    make_opaque_rgba,
    generate_sand_texture,
    scatter_texture_pixels,
    generate_snow_texture,
    generate_stone_texture,
    generate_tallgrass_texture,
    upscale_pixel_art_texture,
    generate_water_texture,
    generate_yellow_flower_texture,
)


# --- Individual block textures ---

def _planks(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 188, 152, 98)
    add_texture_noise(tile, rng, 6)
    # Horizontal plank lines.
    for y in [3, 7, 11, 15]:
        tile[y, :, :3] = np.clip(tile[y, :, :3].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    # Vertical grain.
    for x in range(0, TILE, 4):
        tile[:, x, :3] = np.clip(tile[:, x, :3].astype(np.int16) - 10, 0, 255).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def _cobblestone(seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 122, 122, 122)
    add_texture_noise(tile, rng, 12)
    # Irregular stone blocks with dark mortar lines.
    mortar_y = [0, 4, 8, 12]
    mortar_x = [0, 5, 10, 14]
    for y in mortar_y:
        if y < TILE:
            tile[y, :, :3] = np.clip(tile[y, :, :3].astype(np.int16) - 30, 0, 255).astype(np.uint8)
    for x in mortar_x:
        if x < TILE:
            tile[:, x, :3] = np.clip(tile[:, x, :3].astype(np.int16) - 30, 0, 255).astype(np.uint8)
    # Offset mortar for brickwork look.
    for y in range(5, 8):
        for x in [3, 8, 13]:
            if x < TILE:
                tile[y, x, :3] = np.clip(tile[y, x, :3].astype(np.int16) - 25, 0, 255).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def _crafting_table_top(seed: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 160, 96, 48)
    add_texture_noise(tile, rng, 5)
    # 4x4 grid.
    for i in [4, 8, 12]:
        tile[i, :, :3] = np.clip(tile[i, :, :3].astype(np.int16) - 30, 0, 255).astype(np.uint8)
        tile[:, i, :3] = np.clip(tile[:, i, :3].astype(np.int16) - 30, 0, 255).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def _crafting_table_side(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 139, 90, 43)
    add_texture_noise(tile, rng, 5)
    # Horizontal plank lines.
    for y in [4, 8, 12]:
        tile[y, :, :3] = np.clip(tile[y, :, :3].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    # Saw/tool marks on the side.
    tile[2, 4:12, :3] = make_opaque_rgba(110, 70, 30)[:3]
    tile[6, 3:10, :3] = make_opaque_rgba(110, 70, 30)[:3]
    return upscale_pixel_art_texture(tile)


def _furnace_side(seed: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 128, 128, 128)
    add_texture_noise(tile, rng, 8)
    # Cobblestone-like mortar.
    for y in [0, 4, 8, 12]:
        tile[y, :, :3] = np.clip(tile[y, :, :3].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    for x in [0, 5, 10]:
        tile[:, x, :3] = np.clip(tile[:, x, :3].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def _furnace_front(seed: int = 9) -> np.ndarray:
    tile = _furnace_side(seed=seed + 100)
    # Downscale back to work at 16x16.
    tile16 = tile[::SCALE, ::SCALE].copy()
    # Dark opening.
    tile16[8:14, 4:12, :3] = make_opaque_rgba(34, 34, 34)[:3]
    # Fire glow inside.
    tile16[11:13, 5:11, :3] = make_opaque_rgba(200, 80, 20)[:3]
    tile16[10:11, 6:10, :3] = make_opaque_rgba(255, 160, 40)[:3]
    tile16[12:13, 7:9, :3] = make_opaque_rgba(255, 200, 60)[:3]
    return upscale_pixel_art_texture(tile16)


def _furnace_top(seed: int = 10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 110, 110, 110)
    add_texture_noise(tile, rng, 6)
    # Dark center vent.
    tile[5:11, 5:11, :3] = make_opaque_rgba(60, 60, 60)[:3]
    tile[6:10, 6:10, :3] = make_opaque_rgba(40, 40, 40)[:3]
    return upscale_pixel_art_texture(tile)


# --- Natural world blocks ---


# Generated stone variants use distinct base colors and a shared speckled
# style. Optional block texture overrides can replace these authored defaults.
def _granite(seed: int = 60) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 152, 105, 88)  # warm pinkish granite
    add_texture_noise(tile, rng, 12)
    scatter_texture_pixels(tile, rng, (118, 74, 62), 10)   # dark flecks
    scatter_texture_pixels(tile, rng, (188, 150, 138), 8)  # light pink specks
    return upscale_pixel_art_texture(tile)


def _diorite(seed: int = 61) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 188, 188, 190)  # pale, near-white diorite
    add_texture_noise(tile, rng, 14)
    scatter_texture_pixels(tile, rng, (72, 72, 74), 12)     # dark specks
    scatter_texture_pixels(tile, rng, (226, 226, 228), 8)   # white specks
    return upscale_pixel_art_texture(tile)


def _andesite(seed: int = 62) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 133, 135, 138)  # cool grey andesite
    add_texture_noise(tile, rng, 10)
    scatter_texture_pixels(tile, rng, (104, 106, 110), 10)  # darker grey
    scatter_texture_pixels(tile, rng, (162, 164, 167), 8)   # lighter grey
    return upscale_pixel_art_texture(tile)


def _clay(seed: int = 31) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 160, 160, 180)
    add_texture_noise(tile, rng, 6)
    # Smooth with subtle streaks.
    for y in [4, 9, 13]:
        tile[y, :, :3] = np.clip(tile[y, :, :3].astype(np.int16) - 10, 0, 255).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def _mycelium_top(seed: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 109, 96, 98)
    add_texture_noise(tile, rng, 8)
    # Fungal specks — purple/gray dots.
    scatter_texture_pixels(tile, rng, (130, 110, 120), 8)
    scatter_texture_pixels(tile, rng, (90, 80, 85), 5)
    return upscale_pixel_art_texture(tile)


def _podzol_top(seed: int = 33) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 107, 80, 50)
    add_texture_noise(tile, rng, 8)
    scatter_texture_pixels(tile, rng, (90, 65, 35), 6)
    scatter_texture_pixels(tile, rng, (125, 95, 60), 4)
    return upscale_pixel_art_texture(tile)


def _ice(seed: int = 34) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 160, 200, 240)
    add_texture_noise(tile, rng, 6)
    # Crack lines.
    for _ in range(3):
        x = rng.integers(2, TILE - 2)
        for y in range(TILE):
            if rng.random() < 0.7:
                tile[y, x, :3] = np.clip(tile[y, x, :3].astype(np.int16) + 20, 0, 255).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def _packed_ice(seed: int = 35) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 140, 170, 220)
    add_texture_noise(tile, rng, 5)
    # Denser, more solid look — fewer cracks.
    scatter_texture_pixels(tile, rng, (155, 185, 235), 4)
    return upscale_pixel_art_texture(tile)


def _obsidian(seed: int = 36) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 26, 10, 46)
    add_texture_noise(tile, rng, 5)
    # Purple-black sheen highlights.
    scatter_texture_pixels(tile, rng, (40, 20, 60), 6)
    scatter_texture_pixels(tile, rng, (50, 30, 80), 3)
    return upscale_pixel_art_texture(tile)


def _cactus_side(seed: int = 46) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 74, 122, 40)
    add_texture_noise(tile, rng, 6)
    # Vertical ridges.
    for x in [3, 7, 11]:
        tile[:, x, :3] = np.clip(tile[:, x, :3].astype(np.int16) - 15, 0, 255).astype(np.uint8)
    # Spine dots.
    for y in range(1, TILE, 4):
        for x in [2, 6, 10, 14]:
            if x < TILE:
                tile[y, x, :3] = np.array([180, 180, 140], dtype=np.uint8)
    return upscale_pixel_art_texture(tile)


def _cactus_top(seed: int = 47) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 90, 140, 50)
    add_texture_noise(tile, rng, 6)
    # Concentric darker center.
    center = TILE // 2
    for y in range(TILE):
        for x in range(TILE):
            dist = abs(x - center) + abs(y - center)
            if dist < 3:
                tile[y, x, :3] = np.clip(tile[y, x, :3].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def _reeds(seed: int = 48) -> np.ndarray:
    tile = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    # Vertical green reed segments with joints.
    for x in [5, 7, 9, 11]:
        for y in range(TILE):
            tile[y, x, :] = [90, 160, 50, 255]
            tile[y, x + 1, :] = [100, 170, 60, 255] if x + 1 < TILE else tile[y, x, :]
        # Joint rings.
        for y in [3, 7, 11]:
            tile[y, x, :] = [70, 130, 35, 255]
    return upscale_pixel_art_texture(tile)


def _vine(seed: int = 49) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    # Hanging vine strands.
    for x in range(1, TILE - 1, 3):
        length = rng.integers(8, TILE)
        shade = rng.integers(40, 70)
        for y in range(length):
            tile[y, x, :] = [shade, shade + 60, shade - 10, 255]
            # Leaf blobs.
            if rng.random() < 0.3 and x + 1 < TILE:
                tile[y, x + 1, :] = [shade + 5, shade + 65, shade - 5, 255]
    return upscale_pixel_art_texture(tile)


# --- Biome block textures ---

def _log_side_tinted(r: int, g: int, b: int, seed: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, r, g, b)
    add_texture_noise(tile, rng, 8)
    for y in [0, 4, 8, 12]:
        tile[y, :, :3] = np.clip(tile[y, :, :3].astype(np.int16) - 15, 0, 255).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def _log_top_tinted(r: int, g: int, b: int, seed: int = 101) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, r - 20, g - 15, b - 10)
    add_texture_noise(tile, rng, 6)
    cx, cy = TILE // 2, TILE // 2
    for y in range(TILE):
        for x in range(TILE):
            dist = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
            if dist < 3:
                tile[y, x, :3] = np.clip(np.array([r + 20, g + 15, b + 10], dtype=np.int16), 0, 255).astype(np.uint8)
            elif dist < 5:
                tile[y, x, :3] = np.clip(np.array([r - 10, g - 10, b - 10], dtype=np.int16), 0, 255).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def _leaves_tinted(r: int, g: int, b: int, seed: int = 102) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, r, g, b)
    add_texture_noise(tile, rng, 15)
    scatter_texture_pixels(tile, rng, (r + 30, g + 30, b + 10), 20)
    scatter_texture_pixels(tile, rng, (r - 20, g - 10, b - 15), 15)
    return upscale_pixel_art_texture(tile)


def _birch_log_side(seed: int = 110) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 213, 201, 163)
    add_texture_noise(tile, rng, 5)
    # Dark birch bark patches.
    for _ in range(8):
        x, y = rng.integers(0, TILE, size=2)
        w = rng.integers(2, 5)
        for dx in range(w):
            xx = min(x + dx, TILE - 1)
            tile[y, xx, :3] = np.clip(tile[y, xx, :3].astype(np.int16) - 40, 0, 255).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def _stained_clay(r: int, g: int, b: int, seed: int = 120) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, r, g, b)
    add_texture_noise(tile, rng, 6)
    return upscale_pixel_art_texture(tile)


def _snow_layer_tex(seed: int = 130) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 240, 248, 255)
    add_texture_noise(tile, rng, 4)
    return upscale_pixel_art_texture(tile)


def _coarse_dirt(seed: int = 131) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 122, 91, 61)
    add_texture_noise(tile, rng, 10)
    scatter_texture_pixels(tile, rng, (90, 65, 40), 20)
    return upscale_pixel_art_texture(tile)


def _hardened_clay_tex(seed: int = 132) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 154, 100, 72)
    add_texture_noise(tile, rng, 6)
    return upscale_pixel_art_texture(tile)


def _dead_bush_tex(seed: int = 140) -> np.ndarray:
    tile = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    brown = make_opaque_rgba(107, 88, 48)
    # Simple branching stick shape.
    cx = TILE // 2
    for y in range(3, TILE - 1):
        tile[y, cx, :] = brown
    for y in range(5, 9):
        tile[y, cx - 2, :] = brown
        tile[y, cx + 2, :] = brown
    for y in range(7, 11):
        tile[y, cx - 4, :] = brown
        tile[y, cx + 3, :] = brown
    return upscale_pixel_art_texture(tile)


def _fern_tex(seed: int = 141) -> np.ndarray:
    tile = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    green = make_opaque_rgba(74, 122, 32)
    dark_green = make_opaque_rgba(50, 90, 20)
    cx = TILE // 2
    # Stem.
    for y in range(2, TILE - 1):
        tile[y, cx, :] = dark_green
    # Fronds.
    for y in range(3, 13):
        spread = (y - 3) // 2 + 1
        for dx in range(-spread, spread + 1):
            x = cx + dx
            if 0 <= x < TILE:
                tile[y, x, :] = green
    return upscale_pixel_art_texture(tile)


def _lily_pad_tex(seed: int = 142) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    green = make_opaque_rgba(32, 120, 40)
    cx, cy = TILE // 2, TILE // 2
    for y in range(TILE):
        for x in range(TILE):
            dist = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
            if dist < 5 and not (x > cx and y == cy):
                tile[y, x, :] = green
    add_texture_noise(tile, rng, 8)
    # Fix alpha for non-green pixels.
    for y in range(TILE):
        for x in range(TILE):
            if tile[y, x, 3] == 0:
                tile[y, x, :3] = 0
    return upscale_pixel_art_texture(tile)


def _cocoa_tex(seed: int = 143) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    brown = make_opaque_rgba(128, 72, 32)
    cx, cy = TILE // 2, TILE // 2
    for y in range(TILE):
        for x in range(TILE):
            if ((x - cx) ** 2 + (y - cy) ** 2) < 20:
                tile[y, x, :] = brown
    add_texture_noise(tile, rng, 6)
    for y in range(TILE):
        for x in range(TILE):
            if tile[y, x, 3] == 0:
                tile[y, x, :3] = 0
    return upscale_pixel_art_texture(tile)


def _melon_side(seed: int = 150) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 106, 136, 48)
    add_texture_noise(tile, rng, 8)
    # Vertical stripes.
    for x in [0, 4, 8, 12]:
        tile[:, x, :3] = np.clip(tile[:, x, :3].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def _melon_top(seed: int = 151) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 120, 150, 50)
    add_texture_noise(tile, rng, 8)
    # Stem in center.
    tile[7:9, 7:9, :3] = np.array([80, 100, 30], dtype=np.uint8)
    return upscale_pixel_art_texture(tile)


def _mossy_cobblestone_tex(seed: int = 160) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 106, 122, 90)
    add_texture_noise(tile, rng, 10)
    mortar_y = [0, 4, 8, 12]
    for y in mortar_y:
        if y < TILE:
            tile[y, :, :3] = np.clip(tile[y, :, :3].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    # Green moss patches.
    scatter_texture_pixels(tile, rng, (60, 110, 40), 15)
    return upscale_pixel_art_texture(tile)


def _mushroom_stem_tex(seed: int = 170) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 200, 184, 160)
    add_texture_noise(tile, rng, 5)
    return upscale_pixel_art_texture(tile)


def _mushroom_cap_tex(r: int, g: int, b: int, seed: int = 171) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, r, g, b)
    add_texture_noise(tile, rng, 8)
    # White spots.
    scatter_texture_pixels(tile, rng, (220, 210, 200), 8)
    return upscale_pixel_art_texture(tile)


# --- Build atlas and face index for diamond env ---



def build_diamond_texture_tables() -> tuple[np.ndarray, np.ndarray]:
    # Build the RGBA texture atlas and face_texture_index for diamond blocks.
    # Returns (atlas_rgba, face_texture_index) to be merged with the default atlas.
    textures = []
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
    _add(BLOCK_GRANITE, ALL_FACES, _granite())
    _add(BLOCK_DIORITE, ALL_FACES, _diorite())
    _add(BLOCK_ANDESITE, ALL_FACES, _andesite())
    _add(BLOCK_BEDROCK, ALL_FACES, generate_bedrock_texture())
    _add(BLOCK_SAND, ALL_FACES, generate_sand_texture())
    _add(BLOCK_WATER, ALL_FACES, generate_water_texture())
    _add(BLOCK_LEAVES, ALL_FACES, generate_leaves_texture())
    _add(BLOCK_SNOW, ALL_FACES, generate_snow_texture())
    _add(BLOCK_GRAVEL, ALL_FACES, generate_gravel_texture())
    _add(BLOCK_CLAY, ALL_FACES, _clay())
    _add(BLOCK_MYCELIUM, SIDE_FACES, generate_dirt_texture(seed=50))
    _add(BLOCK_MYCELIUM, (FACE_POS_Z,), _mycelium_top())
    _add(BLOCK_MYCELIUM, (FACE_NEG_Z,), generate_dirt_texture(seed=51))
    _add(BLOCK_PODZOL, SIDE_FACES, generate_dirt_texture(seed=52))
    _add(BLOCK_PODZOL, (FACE_POS_Z,), _podzol_top())
    _add(BLOCK_PODZOL, (FACE_NEG_Z,), generate_dirt_texture(seed=53))
    _add(BLOCK_ICE, ALL_FACES, _ice())
    _add(BLOCK_PACKED_ICE, ALL_FACES, _packed_ice())
    _add(BLOCK_OBSIDIAN, ALL_FACES, _obsidian())

    # Log (BLOCK_WOOD).
    _add(BLOCK_WOOD, SIDE_FACES, generate_log_side_texture())
    _add(BLOCK_WOOD, (FACE_POS_Z, FACE_NEG_Z), generate_log_top_texture())

    # Planks.
    _add(BLOCK_PLANKS, ALL_FACES, _planks())

    # Cobblestone.
    _add(BLOCK_COBBLESTONE, ALL_FACES, _cobblestone())

    # Ores.
    _add(BLOCK_COAL_ORE, ALL_FACES, generate_coal_ore_texture())
    _add(BLOCK_IRON_ORE, ALL_FACES, generate_iron_ore_texture())
    _add(BLOCK_DIAMOND_ORE, ALL_FACES, generate_diamond_ore_texture())
    _add(BLOCK_GOLD_ORE, ALL_FACES, generate_gold_ore_texture())
    _add(BLOCK_REDSTONE_ORE, ALL_FACES, generate_redstone_ore_texture())
    _add(BLOCK_LAPIS_ORE, ALL_FACES, generate_lapis_ore_texture())
    _add(BLOCK_EMERALD_ORE, ALL_FACES, generate_emerald_ore_texture())

    # Crafting table.
    _add(BLOCK_CRAFTING_TABLE, SIDE_FACES, _crafting_table_side())
    _add(BLOCK_CRAFTING_TABLE, (FACE_POS_Z,), _crafting_table_top())
    _add(BLOCK_CRAFTING_TABLE, (FACE_NEG_Z,), _planks(seed=20))

    # Furnace.
    _add(BLOCK_FURNACE, (FACE_POS_X,), _furnace_front())
    _add(BLOCK_FURNACE, (FACE_NEG_X, FACE_POS_Y, FACE_NEG_Y), _furnace_side())
    _add(BLOCK_FURNACE, (FACE_POS_Z,), _furnace_top())
    _add(BLOCK_FURNACE, (FACE_NEG_Z,), _furnace_side(seed=30))

    # Vegetation
    _add(BLOCK_TALLGRASS, ALL_FACES, generate_tallgrass_texture())
    _add(BLOCK_RED_FLOWER, ALL_FACES, generate_red_flower_texture())
    _add(BLOCK_YELLOW_FLOWER, ALL_FACES, generate_yellow_flower_texture())
    _add(BLOCK_BROWN_MUSHROOM, ALL_FACES, generate_brown_mushroom_texture())
    _add(BLOCK_RED_MUSHROOM, ALL_FACES, generate_red_mushroom_texture())
    _add(BLOCK_CACTUS, SIDE_FACES, _cactus_side())
    _add(BLOCK_CACTUS, (FACE_POS_Z, FACE_NEG_Z), _cactus_top())
    _add(BLOCK_REEDS, ALL_FACES, _reeds())
    _add(BLOCK_VINE, ALL_FACES, _vine())
    _add(BLOCK_LAVA, ALL_FACES, generate_lava_texture())

    # Biome wood/leaves variants.
    _add(BLOCK_BIRCH_LOG, SIDE_FACES, _birch_log_side())
    _add(BLOCK_BIRCH_LOG, (FACE_POS_Z, FACE_NEG_Z), _log_top_tinted(213, 201, 163, seed=111))
    _add(BLOCK_BIRCH_LEAVES, ALL_FACES, _leaves_tinted(107, 140, 58, seed=112))

    _add(BLOCK_SPRUCE_LOG, SIDE_FACES, _log_side_tinted(74, 50, 34, seed=113))
    _add(BLOCK_SPRUCE_LOG, (FACE_POS_Z, FACE_NEG_Z), _log_top_tinted(74, 50, 34, seed=114))
    _add(BLOCK_SPRUCE_LEAVES, ALL_FACES, _leaves_tinted(46, 80, 40, seed=115))

    _add(BLOCK_JUNGLE_LOG, SIDE_FACES, _log_side_tinted(107, 90, 50, seed=116))
    _add(BLOCK_JUNGLE_LOG, (FACE_POS_Z, FACE_NEG_Z), _log_top_tinted(107, 90, 50, seed=117))
    _add(BLOCK_JUNGLE_LEAVES, ALL_FACES, _leaves_tinted(48, 160, 32, seed=118))

    _add(BLOCK_ACACIA_LOG, SIDE_FACES, _log_side_tinted(107, 80, 48, seed=119))
    _add(BLOCK_ACACIA_LOG, (FACE_POS_Z, FACE_NEG_Z), _log_top_tinted(107, 80, 48, seed=120))
    _add(BLOCK_ACACIA_LEAVES, ALL_FACES, _leaves_tinted(106, 140, 26, seed=121))

    _add(BLOCK_DARK_OAK_LOG, SIDE_FACES, _log_side_tinted(58, 40, 18, seed=122))
    _add(BLOCK_DARK_OAK_LOG, (FACE_POS_Z, FACE_NEG_Z), _log_top_tinted(58, 40, 18, seed=123))
    _add(BLOCK_DARK_OAK_LEAVES, ALL_FACES, _leaves_tinted(42, 100, 16, seed=124))

    # Biome surface/terrain blocks.
    _add(BLOCK_SNOW_LAYER, ALL_FACES, _snow_layer_tex())
    _add(BLOCK_COARSE_DIRT, ALL_FACES, _coarse_dirt())
    _add(BLOCK_HARDENED_CLAY, ALL_FACES, _hardened_clay_tex())
    _add(BLOCK_STAINED_CLAY_ORANGE, ALL_FACES, _stained_clay(162, 84, 40, seed=133))
    _add(BLOCK_STAINED_CLAY_YELLOW, ALL_FACES, _stained_clay(184, 149, 46, seed=134))
    _add(BLOCK_STAINED_CLAY_RED, ALL_FACES, _stained_clay(142, 56, 40, seed=135))
    _add(BLOCK_STAINED_CLAY_WHITE, ALL_FACES, _stained_clay(209, 185, 160, seed=136))
    _add(BLOCK_STAINED_CLAY_BROWN, ALL_FACES, _stained_clay(96, 64, 40, seed=137))

    # Biome detail blocks.
    _add(BLOCK_MOSSY_COBBLESTONE, ALL_FACES, _mossy_cobblestone_tex())
    _add(BLOCK_MELON, SIDE_FACES, _melon_side())
    _add(BLOCK_MELON, (FACE_POS_Z, FACE_NEG_Z), _melon_top())
    _add(BLOCK_HUGE_MUSHROOM_STEM, ALL_FACES, _mushroom_stem_tex())
    _add(BLOCK_HUGE_MUSHROOM_CAP, ALL_FACES, _mushroom_cap_tex(140, 48, 32))
    _add(BLOCK_HUGE_BROWN_MUSHROOM_CAP, ALL_FACES, _mushroom_cap_tex(140, 110, 80, seed=172))

    atlas = build_texture_atlas_rgba(tuple(textures))
    face_index = build_face_texture_index((FACE_COLOR_TABLE_SIZE, 6), face_assignments)
    return atlas, face_index


def build_diamond_xcross_tables() -> tuple[np.ndarray, np.ndarray]:
    # Build the xcross texture atlas and per-block index for vegetation.
    # Returns (xcross_atlas_rgba, xcross_block_index).
    textures = []
    block_index = np.full((FACE_COLOR_TABLE_SIZE,), -1, dtype=np.int32)

    def _add_xcross(block_id: int, tex: np.ndarray) -> None:
        tex_id = len(textures)
        textures.append(tex)
        block_index[block_id] = tex_id

    _add_xcross(BLOCK_TALLGRASS, generate_tallgrass_texture())
    _add_xcross(BLOCK_RED_FLOWER, generate_red_flower_texture())
    _add_xcross(BLOCK_YELLOW_FLOWER, generate_yellow_flower_texture())
    _add_xcross(BLOCK_BROWN_MUSHROOM, generate_brown_mushroom_texture())
    _add_xcross(BLOCK_RED_MUSHROOM, generate_red_mushroom_texture())
    _add_xcross(BLOCK_REEDS, _reeds())
    _add_xcross(BLOCK_VINE, _vine())
    _add_xcross(BLOCK_DEAD_BUSH, _dead_bush_tex())
    _add_xcross(BLOCK_FERN, _fern_tex())
    _add_xcross(BLOCK_LILY_PAD, _lily_pad_tex())
    _add_xcross(BLOCK_COCOA, _cocoa_tex())

    atlas = build_texture_atlas_rgba(tuple(textures))
    return atlas, block_index
