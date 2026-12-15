from __future__ import annotations

# Procedural voxel textures shared by the built-in terrain environments.
#
# These deterministic image generators know no block IDs or environment
# manifests. Each returns RGBA pixels; the environment chooses which faces
# or sprites use them. Pixel-art generation happens once at construction.
import numpy as np

from warpcraft.engine.texture_atlas import TEXTURE_SIZE

TILE = 16
SCALE = TEXTURE_SIZE // TILE


def upscale_pixel_art_texture(tile: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(tile, SCALE, axis=0), SCALE, axis=1)


def make_opaque_rgba(r: int, g: int, b: int) -> np.ndarray:
    return np.array([r, g, b, 255], dtype=np.uint8)


def fill_opaque_texture(tile: np.ndarray, r: int, g: int, b: int) -> None:
    tile[:, :] = make_opaque_rgba(r, g, b)


def add_texture_noise(tile: np.ndarray, rng: np.random.Generator, amount: int = 8) -> None:
    noise = rng.integers(-amount, amount + 1, size=(TILE, TILE, 3))
    tile[:, :, :3] = np.clip(tile[:, :, :3].astype(np.int16) + noise, 0, 255).astype(np.uint8)


def scatter_texture_pixels(tile: np.ndarray, rng: np.random.Generator, color, count: int) -> None:
    for _ in range(count):
        x, y = rng.integers(0, TILE, size=2)
        tile[y, x, :3] = np.array(color[:3], dtype=np.uint8)


def generate_ore_base_texture(rng: np.random.Generator) -> np.ndarray:
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 128, 128, 128)
    add_texture_noise(tile, rng, 10)
    # Cracks.
    for _ in range(6):
        x, y = rng.integers(1, TILE - 1, size=2)
        tile[y, x, :3] = np.clip(tile[y, x, :3].astype(np.int16) - 25, 0, 255).astype(np.uint8)
    return tile


def add_ore_specks(tile: np.ndarray, rng: np.random.Generator, color, count: int = 12) -> None:
    for _ in range(count):
        cx, cy = rng.integers(2, TILE - 2, size=2)
        # 2x2 speck.
        for dx in range(2):
            for dy in range(2):
                x = min(cx + dx, TILE - 1)
                y = min(cy + dy, TILE - 1)
                tile[y, x, :3] = np.array(color[:3], dtype=np.uint8)


def generate_coal_ore_texture(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = generate_ore_base_texture(rng)
    add_ore_specks(tile, rng, (30, 30, 30), count=10)
    # Shiny coal highlights.
    scatter_texture_pixels(tile, rng, (60, 60, 60), 4)
    return upscale_pixel_art_texture(tile)


def generate_iron_ore_texture(seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = generate_ore_base_texture(rng)
    add_ore_specks(tile, rng, (196, 168, 130), count=10)
    # Lighter ore highlights.
    scatter_texture_pixels(tile, rng, (216, 190, 155), 4)
    return upscale_pixel_art_texture(tile)


def generate_diamond_ore_texture(seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = generate_ore_base_texture(rng)
    add_ore_specks(tile, rng, (94, 205, 200), count=8)
    # Bright diamond sparkle.
    scatter_texture_pixels(tile, rng, (140, 230, 225), 3)
    return upscale_pixel_art_texture(tile)


def generate_log_side_texture(seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 107, 66, 38)
    add_texture_noise(tile, rng, 6)
    # Vertical bark lines.
    for x in [2, 5, 9, 13]:
        tile[:, x, :3] = np.clip(tile[:, x, :3].astype(np.int16) - 15, 0, 255).astype(np.uint8)
    # Horizontal knots.
    tile[4, 3:7, :3] = np.clip(tile[4, 3:7, :3].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    tile[10, 8:13, :3] = np.clip(tile[10, 8:13, :3].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def generate_log_top_texture(seed: int = 12) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 107, 66, 38)
    add_texture_noise(tile, rng, 4)
    # Tree rings (concentric lighter circles).
    center = TILE // 2
    for y in range(TILE):
        for x in range(TILE):
            dist = ((x - center) ** 2 + (y - center) ** 2) ** 0.5
            if 2 < dist < 4 or 5 < dist < 6:
                tile[y, x, :3] = np.clip(tile[y, x, :3].astype(np.int16) + 15, 0, 255).astype(np.uint8)
    # Inner light wood.
    for y in range(TILE):
        for x in range(TILE):
            dist = ((x - center) ** 2 + (y - center) ** 2) ** 0.5
            if dist < 2:
                tile[y, x, :3] = make_opaque_rgba(140, 100, 60)[:3]
    return upscale_pixel_art_texture(tile)


def generate_dirt_texture(seed: int = 20) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 155, 107, 61)
    add_texture_noise(tile, rng, 10)
    # Small pebble specks.
    scatter_texture_pixels(tile, rng, (130, 90, 50), 6)
    scatter_texture_pixels(tile, rng, (170, 120, 75), 4)
    return upscale_pixel_art_texture(tile)


def generate_grass_top_texture(seed: int = 21) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 92, 179, 56)
    add_texture_noise(tile, rng, 12)
    # Darker grass blades.
    scatter_texture_pixels(tile, rng, (70, 150, 40), 8)
    scatter_texture_pixels(tile, rng, (110, 200, 70), 6)
    return upscale_pixel_art_texture(tile)


def generate_grass_side_texture(seed: int = 22) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    # Bottom 3/4 is dirt.
    fill_opaque_texture(tile, 155, 107, 61)
    add_texture_noise(tile, rng, 8)
    # Top strip is green grass.
    tile[0:4, :, :3] = make_opaque_rgba(92, 179, 56)[:3]
    # Ragged grass edge.
    for x in range(TILE):
        depth = rng.integers(0, 3)
        for dy in range(depth):
            if 4 + dy < TILE:
                tile[4 + dy, x, :3] = make_opaque_rgba(82, 160, 46)[:3]
    # Variation in green top.
    for _ in range(3):
        x = rng.integers(0, TILE)
        y = rng.integers(0, 4)
        tile[y, x, :3] = np.array([70, 150, 40], dtype=np.uint8)
    return upscale_pixel_art_texture(tile)


def generate_stone_texture(seed: int = 23) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 140, 140, 140)
    add_texture_noise(tile, rng, 10)
    # Dark cracks.
    for _ in range(8):
        x, y = rng.integers(1, TILE - 1, size=2)
        tile[y, x, :3] = np.clip(tile[y, x, :3].astype(np.int16) - 25, 0, 255).astype(np.uint8)
    # Light specks.
    scatter_texture_pixels(tile, rng, (160, 160, 160), 5)
    return upscale_pixel_art_texture(tile)


def generate_bedrock_texture(seed: int = 24) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 74, 74, 74)
    add_texture_noise(tile, rng, 8)
    # Irregular dark patches.
    for _ in range(12):
        x, y = rng.integers(0, TILE, size=2)
        tile[y, x, :3] = np.clip(tile[y, x, :3].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    # Very dark spots.
    scatter_texture_pixels(tile, rng, (40, 40, 40), 6)
    return upscale_pixel_art_texture(tile)


def generate_sand_texture(seed: int = 25) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 212, 184, 106)
    add_texture_noise(tile, rng, 8)
    scatter_texture_pixels(tile, rng, (200, 172, 96), 6)
    scatter_texture_pixels(tile, rng, (224, 196, 118), 4)
    return upscale_pixel_art_texture(tile)


def generate_water_texture(seed: int = 26) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 59, 125, 216)
    add_texture_noise(tile, rng, 8)
    # Light ripple highlights.
    for y in [3, 7, 12]:
        for x in range(0, TILE, 3):
            w = rng.integers(1, 4)
            for dx in range(w):
                if x + dx < TILE:
                    tile[y, x + dx, :3] = np.clip(
                        tile[y, x + dx, :3].astype(np.int16) + 25, 0, 255
                    ).astype(np.uint8)
    return upscale_pixel_art_texture(tile)


def generate_leaves_texture(seed: int = 27) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 61, 140, 46)
    add_texture_noise(tile, rng, 15)
    # Leaf cluster pattern — lighter and darker spots.
    scatter_texture_pixels(tile, rng, (45, 110, 30), 10)
    scatter_texture_pixels(tile, rng, (80, 170, 60), 8)
    # Tiny gaps (dark).
    scatter_texture_pixels(tile, rng, (30, 80, 20), 4)
    return upscale_pixel_art_texture(tile)


def generate_snow_texture(seed: int = 28) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 232, 240, 255)
    add_texture_noise(tile, rng, 5)
    # Subtle shadow speckles.
    scatter_texture_pixels(tile, rng, (215, 225, 240), 6)
    return upscale_pixel_art_texture(tile)


def generate_gravel_texture(seed: int = 30) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 133, 123, 123)
    add_texture_noise(tile, rng, 12)
    # Pebble spots — lighter and darker.
    scatter_texture_pixels(tile, rng, (155, 145, 145), 8)
    scatter_texture_pixels(tile, rng, (110, 100, 100), 6)
    return upscale_pixel_art_texture(tile)


def generate_gold_ore_texture(seed: int = 37) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = generate_ore_base_texture(rng)
    add_ore_specks(tile, rng, (252, 219, 90), count=10)
    scatter_texture_pixels(tile, rng, (255, 240, 120), 3)
    return upscale_pixel_art_texture(tile)


def generate_redstone_ore_texture(seed: int = 38) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = generate_ore_base_texture(rng)
    add_ore_specks(tile, rng, (170, 0, 0), count=10)
    scatter_texture_pixels(tile, rng, (220, 30, 30), 4)
    return upscale_pixel_art_texture(tile)


def generate_lapis_ore_texture(seed: int = 39) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = generate_ore_base_texture(rng)
    add_ore_specks(tile, rng, (37, 70, 168), count=10)
    scatter_texture_pixels(tile, rng, (60, 100, 200), 3)
    return upscale_pixel_art_texture(tile)


def generate_emerald_ore_texture(seed: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = generate_ore_base_texture(rng)
    add_ore_specks(tile, rng, (27, 156, 58), count=8)
    scatter_texture_pixels(tile, rng, (50, 200, 80), 3)
    return upscale_pixel_art_texture(tile)


def generate_tallgrass_texture(seed: int = 41) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    # Transparent background, green grass blades.
    for x in range(0, TILE, 2):
        h = rng.integers(6, TILE)
        shade = rng.integers(70, 110)
        for y in range(TILE - h, TILE):
            tile[y, x, :] = [shade, shade + 40, shade - 30, 255]
            if x + 1 < TILE:
                tile[y, x + 1, :] = [shade - 10, shade + 30, shade - 40, 255]
    return upscale_pixel_art_texture(tile)


def generate_red_flower_texture(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    # Green stem.
    for y in range(8, TILE):
        tile[y, 7, :] = [40, 120, 30, 255]
        tile[y, 8, :] = [50, 140, 40, 255]
    # Red petals.
    for dy in range(-3, 3):
        for dx in range(-3, 3):
            if dx * dx + dy * dy <= 6:
                py, px = 5 + dy, 8 + dx
                if 0 <= py < TILE and 0 <= px < TILE:
                    tile[py, px, :] = [220, 30 + rng.integers(0, 30), 30, 255]
    # Yellow center.
    tile[5, 8, :] = [240, 220, 40, 255]
    tile[5, 7, :] = [240, 220, 40, 255]
    return upscale_pixel_art_texture(tile)


def generate_yellow_flower_texture(seed: int = 43) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    # Green stem.
    for y in range(8, TILE):
        tile[y, 7, :] = [40, 120, 30, 255]
        tile[y, 8, :] = [50, 140, 40, 255]
    # Yellow petals.
    for dy in range(-3, 3):
        for dx in range(-3, 3):
            if dx * dx + dy * dy <= 6:
                py, px = 5 + dy, 8 + dx
                if 0 <= py < TILE and 0 <= px < TILE:
                    tile[py, px, :] = [230, 210 + rng.integers(0, 20), 30, 255]
    # Dark center.
    tile[5, 8, :] = [140, 100, 20, 255]
    tile[5, 7, :] = [140, 100, 20, 255]
    return upscale_pixel_art_texture(tile)


def generate_brown_mushroom_texture(seed: int = 44) -> np.ndarray:
    tile = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    # Stem.
    for y in range(8, TILE):
        tile[y, 7, :] = [200, 190, 170, 255]
        tile[y, 8, :] = [190, 180, 160, 255]
    # Brown cap — dome shape.
    for dy in range(-3, 1):
        for dx in range(-4, 5):
            if dx * dx + (dy * 2) ** 2 <= 20:
                py, px = 6 + dy, 8 + dx
                if 0 <= py < TILE and 0 <= px < TILE:
                    tile[py, px, :] = [140, 110, 80, 255]
    return upscale_pixel_art_texture(tile)


def generate_red_mushroom_texture(seed: int = 45) -> np.ndarray:
    tile = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    # Stem.
    for y in range(8, TILE):
        tile[y, 7, :] = [200, 190, 170, 255]
        tile[y, 8, :] = [190, 180, 160, 255]
    # Red cap with white spots.
    for dy in range(-3, 1):
        for dx in range(-4, 5):
            if dx * dx + (dy * 2) ** 2 <= 20:
                py, px = 6 + dy, 8 + dx
                if 0 <= py < TILE and 0 <= px < TILE:
                    tile[py, px, :] = [200, 40, 40, 255]
    # White spots.
    for py, px in [(4, 7), (5, 10), (5, 5)]:
        if 0 <= py < TILE and 0 <= px < TILE:
            tile[py, px, :] = [240, 240, 240, 255]
    return upscale_pixel_art_texture(tile)


def generate_lava_texture(seed: int = 60) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = np.empty((TILE, TILE, 4), dtype=np.uint8)
    fill_opaque_texture(tile, 212, 80, 10)
    add_texture_noise(tile, rng, 15)
    # Bright hotspots.
    scatter_texture_pixels(tile, rng, (255, 180, 40), 8)
    scatter_texture_pixels(tile, rng, (255, 220, 80), 4)
    # Dark crust.
    scatter_texture_pixels(tile, rng, (140, 40, 5), 6)
    return upscale_pixel_art_texture(tile)
