from __future__ import annotations

# Original geometric art for resources which previously needed PNG files.
# All randomness is local, seeded from a stable resource key, and runs only
# during construction. No third-party pixels or mesh geometry are sampled.
import hashlib
from pathlib import PurePosixPath

import numpy as np

from .generated_globo_textures import GLOBO_TEXTURE_PAINTERS, generate_globo_texture

GLOBO_MAIN_TEXTURE_PREFIX = "warpcraft.env.globo/main/textures/"

# Slots drawn as X-cross sprites (Diamond's plants) or as a billboard mob:
# their generated art has a transparent margin. Every other generated
# texture is opaque, and Globo's painted main-mod art draws its own alpha.
# Globo's generated nodes_nature plant tiles stay opaque squares on
# purpose: as sprites, rays pass through Globo's dense flora and its
# throughput falls about 11% (0.1796 to 0.1603 M SPS on an H200). The list
# is what Diamond's X-cross atlas loads, plus the firepuffin billboard;
# tests/test_asset_directory checks it against that atlas. Guessing from the
# name used to cut holes in cubes and leave most Diamond plants opaque.
SPRITE_TEXTURE_KEYS = frozenset((
    *(f"warpcraft.env.diamond/mc_textures_assets/blocks/{name}" for name in (
        "cocoa_stage_2.png", "deadbush.png", "fern.png", "flower_dandelion.png", "flower_rose.png",
        "mushroom_brown.png", "mushroom_red.png", "reeds.png", "tallgrass.png", "vine.png",
        "waterlily.png",
    )),
    *(f"warpcraft.resources/textures/{name}" for name in (
        "firepuffin.png",
    )),
))


def generate_resource_texture(key: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    name = PurePosixPath(key).stem
    if name == "crack_atlas":
        return generate_crack_texture()
    # Globo's main-mod sprites, blocks and HUD icons have hand-built stand-ins.
    if key.startswith(GLOBO_MAIN_TEXTURE_PREFIX) and name in GLOBO_TEXTURE_PAINTERS:
        return generate_globo_texture(key, name)
    size = 512 if name == "duststorm" else 16
    y, x = np.indices((size, size))
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    if "snowflake" in name:
        mask = ((x == 8) & (abs(y - 8) <= 2)) | ((y == 8) & (abs(x - 8) <= 2))
        pixels[mask] = (238, 247, 255, 255)
    elif "raindrop" in name:
        pixels[2:14, 7:9] = (123, 165, 213, 220)
    elif name == "duststorm":
        pixels[rng.random((size, size)) < 0.04] = (219, 181, 119, 180)
    else:
        color = rng.integers(60, 211, size=3)
        noise = rng.integers(-16, 17, size=(size, size, 1))
        pixels[..., :3] = np.clip(color + noise, 0, 255)
        pixels[..., 3] = 255
        if key in SPRITE_TEXTURE_KEYS:
            # A stem and a round crown on a transparent margin.
            mask = ((abs(x - 8) <= 1) & (y >= 6)) | (
                ((x - 8) ** 2 + (y - 6) ** 2 < 24) & (y < 11)
            )
            pixels[..., 3] = np.where(mask, 255, 0)
        elif name == "grass_side_overlay":
            # Grass hangs over the top of the dirt side; the rest shows the
            # side texture under it.
            pixels[..., 3] = np.where(y < 3 + (x * 7 + 3) % 3, 255, 0)
    return pixels


def generate_crack_texture() -> np.ndarray:
    atlas = np.zeros((160, 16, 4), dtype=np.uint8)
    rng = np.random.default_rng(921)
    points = [(8, 8)]
    for stage in range(10):
        for _ in range(8):
            x, y = points[int(rng.integers(len(points)))]
            dx, dy = rng.integers(-1, 2, size=2)
            points.append((int(np.clip(x + dx, 0, 15)), int(np.clip(y + dy, 0, 15))))
        for x, y in points:
            atlas[stage * 16 + y, x] = (24, 20, 29, 210)
    return atlas


def generate_mob_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # A small body, head and four legs in the importer's Y-up pixel space.
    # The caller applies the same visual-height normalization as imported art.
    vertices, uvs, triangles = [], [], []
    boxes = [(-4, 5, -6, 4, 11, 5), (-3, 9, -9, 3, 15, -3)]
    boxes += [(x, 0, z, x + 2, 6, z + 2) for x in (-4, 2) for z in (-5, 2)]
    faces = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5))
    for x0, y0, z0, x1, y1, z1 in boxes:
        corners = ((x0,y0,z0), (x1,y0,z0), (x1,y1,z0), (x0,y1,z0),
                   (x0,y0,z1), (x1,y0,z1), (x1,y1,z1), (x0,y1,z1))
        for face in faces:
            offset = len(vertices)
            vertices.extend(corners[i] for i in face)
            uvs.extend(((0,0), (1,0), (1,1), (0,1)))
            triangles.extend(((offset, offset+1, offset+2), (offset, offset+2, offset+3)))
    return (np.asarray(vertices, dtype=np.float32), np.asarray(uvs, dtype=np.float32),
            np.asarray(triangles, dtype=np.uint32))
