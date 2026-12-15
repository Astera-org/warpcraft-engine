from __future__ import annotations

# Explicit BOAD texture import for callers providing an asset directory.
#
# This is the env layer's knowledge of which PNGs map to which block faces.
# Runtime defaults use the engine palette. This optional importer reads only
# the directory the caller supplies, never a neighboring checkout.
from pathlib import Path

import numpy as np

from warpcraft.engine.constants import (
    ALL_FACES,
    BLOCK_APPLE,
    BLOCK_BEDROCK,
    BLOCK_DIRT,
    BLOCK_GRASS,
    BLOCK_ROSE,
    BLOCK_SAND,
    BLOCK_SNOW,
    BLOCK_STONE,
    BLOCK_WATER,
    BLOCK_WOOD,
    FACE_NEG_Z,
    FACE_POS_Z,
    SIDE_FACES,
)
from warpcraft.engine.texture_atlas import (
    NO_TEXTURE,
    TEXTURE_SIZE,
    build_face_texture_index,
    build_texture_atlas_rgba,
    composite_texture_rgba,
    fit_alpha_bounds_rgba,
    load_texture_rgba,
    load_tinted_texture_rgba,
)
from warpcraft.engine.material_tables import COLOR_ROSE_PURPLE, FACE_COLOR_TABLE_SIZE, TintedTextureSpec


TextureSpec = str | tuple[str, str] | TintedTextureSpec
_APPLE_SCALE1_TARGET_WIDTH = 88
_APPLE_SCALE1_TARGET_HEIGHT = 116


def _build_default_block_texture_manifest(texture_dir: Path) -> list[tuple[int, dict[int, TextureSpec]]]:
    grass_top = "default_grass.png" if (texture_dir / "default_grass.png").is_file() else "dirt_with_grass/default_grass.png"
    grass_side: TextureSpec = (
        ("default_dirt.png", "dirt_with_grass/default_grass_side.png")
        if (texture_dir / "dirt_with_grass/default_grass_side.png").is_file()
        else grass_top
    )
    grass_bottom: TextureSpec = (
        ("default_dirt.png", "main_dirt_with_grass_bottom.png")
        if (texture_dir / "main_dirt_with_grass_bottom.png").is_file()
        else "default_dirt.png"
    )
    return [
        (BLOCK_DIRT, {face: "default_dirt.png" for face in ALL_FACES}),
        (
            BLOCK_GRASS,
            {
                **{face: grass_side for face in SIDE_FACES},
                FACE_POS_Z: grass_top,
                FACE_NEG_Z: grass_bottom,
            },
        ),
        (BLOCK_STONE, {face: "default_stone.png" for face in ALL_FACES}),
        (BLOCK_BEDROCK, {face: "default_cobble.png" for face in ALL_FACES}),
        (BLOCK_SAND, {face: "default_sand.png" for face in ALL_FACES}),
        (BLOCK_WATER, {face: "default_water.png" for face in ALL_FACES}),
        (
            BLOCK_WOOD,
            {
                **{face: "default_tree.png" for face in SIDE_FACES},
                FACE_POS_Z: "default_tree_top.png",
                FACE_NEG_Z: "default_tree_top.png",
            },
        ),
        (BLOCK_SNOW, {face: "default_snow.png" for face in ALL_FACES}),
    ]


def _load_texture_spec_rgba(texture_dir: Path, spec: TextureSpec) -> np.ndarray | None:
    if isinstance(spec, tuple):
        base_path = texture_dir / spec[0]
        overlay_path = texture_dir / spec[1]
        if not base_path.is_file() or not overlay_path.is_file():
            return None
        return composite_texture_rgba(base_path, overlay_path)
    if isinstance(spec, TintedTextureSpec):
        texture_path = texture_dir / spec.path
        if not texture_path.is_file():
            return None
        return load_tinted_texture_rgba(texture_path, spec.tint_rgb)
    texture_path = texture_dir / spec
    if not texture_path.is_file():
        return None
    return load_texture_rgba(texture_path)


def build_boad_texture_tables_rgba(
    texture_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    # Build RGBA atlas image + face_texture_index for wp.Texture2D consumption.
    #
    # Returns:
    #   atlas_rgba: (atlas_height, atlas_width, 4) uint8
    #   face_texture_index: (256, 6) int32
    resolved_dir = Path(texture_dir)
    if not resolved_dir.is_dir():
        return (
            np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8),
            np.full((FACE_COLOR_TABLE_SIZE, 6), NO_TEXTURE, dtype=np.int32),
        )

    texture_ids: dict[TextureSpec, int] = {}
    rgba_textures: list[np.ndarray] = []
    face_assignments: dict[int, dict[int, int]] = {}
    for block_id, face_specs in _build_default_block_texture_manifest(resolved_dir):
        block_faces: dict[int, int] = {}
        for face_id, spec in face_specs.items():
            tex_id = texture_ids.get(spec)
            if tex_id is None:
                pixels = _load_texture_spec_rgba(resolved_dir, spec)
                if pixels is None:
                    continue
                tex_id = len(rgba_textures)
                texture_ids[spec] = tex_id
                rgba_textures.append(pixels)
            block_faces[int(face_id)] = int(tex_id)
        if block_faces:
            face_assignments[int(block_id)] = block_faces

    atlas_rgba = build_texture_atlas_rgba(tuple(rgba_textures))
    face_index = build_face_texture_index((FACE_COLOR_TABLE_SIZE, 6), face_assignments)
    return atlas_rgba, face_index




def build_boad_xcross_texture_tables_rgba(
    texture_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    # Build the stock RGBA atlas for scale-1 xcross blocks such as roses.
    resolved_dir = Path(texture_dir)
    has_texture_dir = resolved_dir.is_dir()

    texture_ids: dict[TextureSpec, int] = {}
    rgba_textures: list[np.ndarray] = []
    block_index = np.full((FACE_COLOR_TABLE_SIZE,), NO_TEXTURE, dtype=np.int32)

    # File-based textures (only if texture directory exists).
    if has_texture_dir:
        for block_id, spec in (
            (BLOCK_APPLE, "default_apple.png"),
            (BLOCK_ROSE, TintedTextureSpec("rose.png", COLOR_ROSE_PURPLE)),
        ):
            texture_key = spec
            texture_pixels = _load_texture_spec_rgba(resolved_dir, spec)
            if texture_pixels is None:
                continue
            if int(block_id) == BLOCK_APPLE:
                texture_pixels = fit_alpha_bounds_rgba(
                    texture_pixels,
                    target_width=_APPLE_SCALE1_TARGET_WIDTH,
                    target_height=_APPLE_SCALE1_TARGET_HEIGHT,
                )
            tex_id = texture_ids.get(texture_key)
            if tex_id is None:
                tex_id = len(rgba_textures)
                texture_ids[texture_key] = tex_id
                rgba_textures.append(texture_pixels)
            block_index[int(block_id)] = int(tex_id)

    if not rgba_textures:
        return (
            np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8),
            np.full((FACE_COLOR_TABLE_SIZE,), NO_TEXTURE, dtype=np.int32),
        )

    atlas_rgba = build_texture_atlas_rgba(tuple(rgba_textures))
    return atlas_rgba, block_index
