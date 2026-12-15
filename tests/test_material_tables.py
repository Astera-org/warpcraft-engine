from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_APPLE, BLOCK_DIRT, BLOCK_GRASS, BLOCK_ROSE, FACE_POS_X, FACE_POS_Z
from warpcraft.engine.material_tables import (
    COLOR_ROSE_PURPLE,
    DRAWTYPE_CUBE,
    DRAWTYPE_XCROSS,
    build_default_material_tables,
)
from warpcraft.engine.texture_atlas import NO_TEXTURE, TEXTURE_SIZE
from warpcraft.env.boad.textures import (
    build_boad_texture_tables_rgba,
    build_boad_xcross_texture_tables_rgba,
)


def _explicit_boad_texture_dir() -> Path:
    import os

    path = os.environ.get("WARPCRAFT_BOAD_TEXTURE_DIR")
    if path is None:
        pytest.skip("set WARPCRAFT_BOAD_TEXTURE_DIR to test explicit BOAD asset importing")
    return Path(path)


def test_default_material_tables_include_texture_state() -> None:
    materials = build_default_material_tables()

    assert materials.texture_atlas_rgba is not None
    assert materials.face_texture_index is not None
    assert materials.drawtype is not None
    assert materials.xcross_texture_atlas_rgba is not None
    assert materials.xcross_texture_index is not None
    assert materials.texture_atlas_rgba.shape[1] == TEXTURE_SIZE
    assert materials.texture_atlas_rgba.shape[2] == 4
    assert materials.texture_atlas_rgba.dtype == np.uint8
    assert materials.face_texture_index.shape == (256, 6)
    assert materials.drawtype.shape == (256,)
    assert materials.drawtype.dtype == np.uint8
    assert materials.drawtype[BLOCK_AIR] == DRAWTYPE_CUBE
    assert materials.drawtype[BLOCK_APPLE] == DRAWTYPE_XCROSS
    assert materials.drawtype[BLOCK_ROSE] == DRAWTYPE_XCROSS
    assert materials.collision_solid[BLOCK_APPLE] == 0
    assert materials.collision_solid[BLOCK_ROSE] == 0
    assert materials.xcross_texture_atlas_rgba.shape[1] == TEXTURE_SIZE
    assert materials.xcross_texture_atlas_rgba.shape[2] == 4
    assert materials.xcross_texture_atlas_rgba.dtype == np.uint8
    assert materials.xcross_texture_index.shape == (256,)
    assert materials.xcross_texture_index.dtype == np.int32


def test_build_default_xcross_texture_tables_returns_fallback_when_texture_dir_missing() -> None:
    atlas_rgba, block_index = build_boad_xcross_texture_tables_rgba(Path("/definitely/missing/texture_dir"))

    assert atlas_rgba.shape == (TEXTURE_SIZE, TEXTURE_SIZE, 4)
    assert atlas_rgba.dtype == np.uint8
    assert np.all(block_index == NO_TEXTURE)


def test_build_default_texture_tables_returns_fallback_when_texture_dir_missing() -> None:
    atlas_rgba, face_index = build_boad_texture_tables_rgba(Path("/definitely/missing/texture_dir"))

    assert atlas_rgba.shape == (TEXTURE_SIZE, TEXTURE_SIZE, 4)
    assert atlas_rgba.dtype == np.uint8
    assert np.all(face_index == NO_TEXTURE)


@pytest.mark.slow
def test_build_default_texture_tables_textures_stock_cube_blocks() -> None:
    boad_dir = _explicit_boad_texture_dir()
    if not boad_dir.is_dir():
        pytest.skip("BOAD textures not available")

    atlas_rgba, face_index = build_boad_texture_tables_rgba(boad_dir)

    assert np.all(face_index[BLOCK_AIR, :] == NO_TEXTURE)
    assert np.all(face_index[BLOCK_DIRT, :] >= 0)
    assert int(face_index[BLOCK_GRASS, FACE_POS_Z]) >= 0
    assert int(face_index[BLOCK_GRASS, FACE_POS_X]) >= 0
    assert int(face_index[BLOCK_GRASS, FACE_POS_Z]) != int(face_index[BLOCK_GRASS, FACE_POS_X])
    grass_top_id = int(face_index[BLOCK_GRASS, FACE_POS_Z])
    grass_side_id = int(face_index[BLOCK_GRASS, FACE_POS_X])
    grass_top = atlas_rgba[grass_top_id * TEXTURE_SIZE : (grass_top_id + 1) * TEXTURE_SIZE]
    grass_side = atlas_rgba[grass_side_id * TEXTURE_SIZE : (grass_side_id + 1) * TEXTURE_SIZE]
    assert not np.array_equal(grass_top, grass_side)


def test_build_default_texture_tables_prefers_top_level_grass_top(tmp_path: Path) -> None:
    texture_dir = tmp_path / "textures"
    (texture_dir / "dirt_with_grass").mkdir(parents=True)

    clean_grass = np.full((TEXTURE_SIZE, TEXTURE_SIZE, 4), (10, 200, 10, 255), dtype=np.uint8)
    striped_grass = np.full((TEXTURE_SIZE, TEXTURE_SIZE, 4), (200, 10, 10, 255), dtype=np.uint8)
    dirt = np.full((TEXTURE_SIZE, TEXTURE_SIZE, 4), (90, 60, 30, 255), dtype=np.uint8)
    grass_side_overlay = np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8)
    grass_side_overlay[:4, :, :] = (20, 220, 20, 255)

    Image.fromarray(clean_grass).save(texture_dir / "default_grass.png")
    Image.fromarray(striped_grass).save(texture_dir / "dirt_with_grass" / "default_grass.png")
    Image.fromarray(dirt).save(texture_dir / "default_dirt.png")
    Image.fromarray(grass_side_overlay).save(texture_dir / "dirt_with_grass" / "default_grass_side.png")

    atlas_rgba, face_index = build_boad_texture_tables_rgba(texture_dir)

    grass_top_id = int(face_index[BLOCK_GRASS, FACE_POS_Z])
    grass_side_id = int(face_index[BLOCK_GRASS, FACE_POS_X])
    grass_top = atlas_rgba[grass_top_id * TEXTURE_SIZE : (grass_top_id + 1) * TEXTURE_SIZE]
    grass_side = atlas_rgba[grass_side_id * TEXTURE_SIZE : (grass_side_id + 1) * TEXTURE_SIZE]

    assert grass_top[0, 0, 0] == 10  # R
    assert grass_top[0, 0, 1] == 200  # G
    assert not np.array_equal(grass_top, grass_side)


def test_build_default_xcross_texture_tables_tints_rose_texture(tmp_path: Path) -> None:
    texture_dir = tmp_path / "textures"
    texture_dir.mkdir(parents=True)
    rose = np.full((TEXTURE_SIZE, TEXTURE_SIZE, 4), (200, 200, 200, 255), dtype=np.uint8)
    Image.fromarray(rose).save(texture_dir / "rose.png")

    atlas_rgba, block_index = build_boad_xcross_texture_tables_rgba(texture_dir)

    assert int(block_index[BLOCK_ROSE]) >= 0
    rose_texture_id = int(block_index[BLOCK_ROSE])
    rose_texture = atlas_rgba[rose_texture_id * TEXTURE_SIZE : (rose_texture_id + 1) * TEXTURE_SIZE]
    tint = np.array(
        [
            (COLOR_ROSE_PURPLE >> 16) & 0xFF,
            (COLOR_ROSE_PURPLE >> 8) & 0xFF,
            COLOR_ROSE_PURPLE & 0xFF,
        ],
        dtype=np.float32,
    ) / 255.0
    expected_rgb = np.rint(np.array([200.0, 200.0, 200.0], dtype=np.float32) * tint).astype(np.uint8)

    assert np.all(rose_texture[:, :, 0] == expected_rgb[0])
    assert np.all(rose_texture[:, :, 1] == expected_rgb[1])
    assert np.all(rose_texture[:, :, 2] == expected_rgb[2])
    assert np.all(rose_texture[:, :, 3] == 255)


def test_build_default_xcross_texture_tables_assigns_apple_texture(tmp_path: Path) -> None:
    texture_dir = tmp_path / "textures"
    texture_dir.mkdir(parents=True)
    apple = np.full((TEXTURE_SIZE, TEXTURE_SIZE, 4), (220, 40, 40, 255), dtype=np.uint8)
    Image.fromarray(apple).save(texture_dir / "default_apple.png")

    atlas_rgba, block_index = build_boad_xcross_texture_tables_rgba(texture_dir)

    assert int(block_index[BLOCK_APPLE]) >= 0
    apple_texture_id = int(block_index[BLOCK_APPLE])
    apple_texture = atlas_rgba[apple_texture_id * TEXTURE_SIZE : (apple_texture_id + 1) * TEXTURE_SIZE]
    assert np.all(apple_texture == apple)


@pytest.mark.slow
def test_build_default_xcross_texture_tables_expands_real_apple_alpha_bounds_for_scale1_rendering() -> None:
    boad_dir = _explicit_boad_texture_dir()
    if not boad_dir.is_dir():
        pytest.skip("BOAD textures not available")

    atlas_rgba, block_index = build_boad_xcross_texture_tables_rgba(boad_dir)

    apple_texture_id = int(block_index[BLOCK_APPLE])
    assert apple_texture_id >= 0
    apple_texture = atlas_rgba[apple_texture_id * TEXTURE_SIZE : (apple_texture_id + 1) * TEXTURE_SIZE]
    alpha = apple_texture[:, :, 3]
    ys, xs = np.where(alpha > 0)
    assert xs.size > 0
    assert int(xs.max() - xs.min() + 1) >= 80
    assert int(ys.max() - ys.min() + 1) >= 100
