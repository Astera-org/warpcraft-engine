from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from warpcraft.engine.texture_atlas import (
    NO_TEXTURE,
    TEXTURE_SIZE,
    _resize_rgba_alpha_aware,
    build_face_texture_index,
    build_texture_atlas_rgba,
    composite_texture_rgba,
    complete_atlas_with_solid_colors,
    load_texture_rgba,
    solid_color_texture_rgba,
)


def test_texture_size_matches_main_and_luanti_contract() -> None:
    assert TEXTURE_SIZE == 128


def _write_rgba_png(path: Path, rgba: np.ndarray) -> None:
    Image.fromarray(np.asarray(rgba, dtype=np.uint8)).save(path)


def test_load_texture_rgba_resizes_and_returns_rgba(tmp_path: Path) -> None:
    path = tmp_path / "checker.png"
    rgba = np.zeros((TEXTURE_SIZE * 2, TEXTURE_SIZE * 2, 4), dtype=np.uint8)
    rgba[: TEXTURE_SIZE, : TEXTURE_SIZE] = np.array([0xAA, 0x11, 0x22, 0xFF], dtype=np.uint8)
    rgba[TEXTURE_SIZE :, TEXTURE_SIZE :] = np.array([0x33, 0xCC, 0x44, 0xFF], dtype=np.uint8)
    _write_rgba_png(path, rgba)

    pixels = load_texture_rgba(path)

    assert pixels.shape == (TEXTURE_SIZE, TEXTURE_SIZE, 4)
    assert pixels.dtype == np.uint8
    assert pixels[0, 0, 0] == 0xAA
    assert pixels[0, 0, 1] == 0x11
    assert pixels[0, 0, 2] == 0x22


def test_resize_rgba_alpha_aware_preserves_opaque_color_over_transparent_neighbors() -> None:
    rgba = np.array(
        [
            [[255, 0, 0, 255], [0, 255, 0, 0]],
            [[0, 0, 255, 0], [0, 0, 0, 0]],
        ],
        dtype=np.uint8,
    )

    resized = _resize_rgba_alpha_aware(rgba, width=2, height=2, texture_size=1)

    assert resized.shape == (1, 1, 4)
    assert resized[0, 0, 0] == 255
    assert resized[0, 0, 1] == 0
    assert resized[0, 0, 2] == 0
    assert resized[0, 0, 3] == 255


def test_composite_texture_rgba_applies_overlay_alpha(tmp_path: Path) -> None:
    base_path = tmp_path / "base.png"
    overlay_path = tmp_path / "overlay.png"

    base = np.full((TEXTURE_SIZE, TEXTURE_SIZE, 4), [0x20, 0x40, 0x60, 0xFF], dtype=np.uint8)
    overlay = np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8)
    overlay[:, :] = np.array([0xFF, 0x00, 0x00, 0x80], dtype=np.uint8)
    _write_rgba_png(base_path, base)
    _write_rgba_png(overlay_path, overlay)

    pixels = composite_texture_rgba(base_path, overlay_path)

    assert pixels.shape == (TEXTURE_SIZE, TEXTURE_SIZE, 4)
    center = pixels[TEXTURE_SIZE // 2, TEXTURE_SIZE // 2]
    assert center[0] > center[1]  # red channel dominant
    assert center[0] > center[2]


def test_build_texture_atlas_rgba_and_face_texture_index() -> None:
    tex_a = solid_color_texture_rgba(0x11, 0x22, 0x33)
    tex_b = solid_color_texture_rgba(0x44, 0x55, 0x66)

    atlas = build_texture_atlas_rgba((tex_a, tex_b))
    face_index = build_face_texture_index(
        (256, 6),
        {2: {0: 0, 1: 0, 2: 0, 3: 0, 4: 1, 5: 1}},
    )

    assert atlas.shape == (2 * TEXTURE_SIZE, TEXTURE_SIZE, 4)
    assert atlas.dtype == np.uint8
    assert face_index.shape == (256, 6)
    assert int(face_index[2, 0]) == 0
    assert int(face_index[2, 4]) == 1
    assert int(face_index[0, 0]) == NO_TEXTURE


def test_complete_atlas_with_solid_colors_fills_all_faces() -> None:
    face_colors = np.full((256, 6), 0x8C8C8C, dtype=np.int32)
    face_colors[1, :] = 0xFF0000  # red

    atlas = np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8)
    face_index = np.full((256, 6), NO_TEXTURE, dtype=np.int32)

    completed_atlas, completed_index = complete_atlas_with_solid_colors(face_colors, atlas, face_index)

    # Every face should now have a valid texture id
    assert np.all(completed_index >= 0)
    # Red block's texture should be red
    red_tex_id = int(completed_index[1, 0])
    red_row = completed_atlas[red_tex_id * TEXTURE_SIZE]
    assert red_row[0, 0] == 0xFF
    assert red_row[0, 1] == 0x00
    assert red_row[0, 2] == 0x00
