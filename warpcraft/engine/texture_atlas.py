from __future__ import annotations

from os import PathLike
from typing import BinaryIO, Sequence

import numpy as np
from PIL import Image


TEXTURE_SIZE = 128
NO_TEXTURE = -1
ImageSource = str | PathLike[str] | BinaryIO


def _resize_rgba_alpha_aware(
    rgba: np.ndarray,
    *,
    width: int,
    height: int,
    texture_size: int = TEXTURE_SIZE,
    output_width: int | None = None,
    output_height: int | None = None,
) -> np.ndarray:
    target_width = int(texture_size if output_width is None else output_width)
    target_height = int(texture_size if output_height is None else output_height)

    if width == target_width and height == target_height:
        return np.asarray(rgba, dtype=np.uint8).reshape(target_height, target_width, 4).copy()

    if target_width % width == 0 and target_height % height == 0:
        scale_x = target_width // width
        scale_y = target_height // height
        pixels = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)
        return np.repeat(np.repeat(pixels, scale_y, axis=0), scale_x, axis=1).copy()

    source = np.asarray(rgba, dtype=np.float32).reshape(height, width, 4)
    resized = np.empty((target_height, target_width, 4), dtype=np.uint8)

    for out_y in range(target_height):
        src_y0 = int(np.floor((out_y * height) / target_height))
        src_y1 = int(np.floor(((out_y + 1) * height) / target_height))
        if src_y1 <= src_y0:
            src_y1 = min(src_y0 + 1, height)
        for out_x in range(target_width):
            src_x0 = int(np.floor((out_x * width) / target_width))
            src_x1 = int(np.floor(((out_x + 1) * width) / target_width))
            if src_x1 <= src_x0:
                src_x1 = min(src_x0 + 1, width)
            region = source[src_y0:src_y1, src_x0:src_x1]
            alpha = region[:, :, 3]
            alpha_sum = float(alpha.sum())
            if alpha_sum > 0.0:
                rgb = (region[:, :, :3] * alpha[:, :, None]).sum(axis=(0, 1)) / alpha_sum
                out_alpha = float(alpha.max())
            else:
                rgb = region[:, :, :3].mean(axis=(0, 1))
                out_alpha = 0.0
            resized[out_y, out_x, :3] = np.rint(rgb).astype(np.uint8)
            resized[out_y, out_x, 3] = np.uint8(np.clip(np.rint(out_alpha), 0.0, 255.0))

    return resized


def fit_alpha_bounds_rgba(
    rgba: np.ndarray,
    *,
    target_width: int,
    target_height: int,
    canvas_size: int = TEXTURE_SIZE,
    bottom_margin: int = 0,
) -> np.ndarray:
    pixels = np.asarray(rgba, dtype=np.uint8).reshape(canvas_size, canvas_size, 4)
    alpha = pixels[:, :, 3]
    ys, xs = np.where(alpha > 0)
    if xs.size == 0:
        return pixels.copy()

    current_width = int(xs.max() - xs.min() + 1)
    current_height = int(ys.max() - ys.min() + 1)
    if current_width >= target_width and current_height >= target_height:
        return pixels.copy()

    crop = pixels[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    resized = _resize_rgba_alpha_aware(
        crop,
        width=int(crop.shape[1]),
        height=int(crop.shape[0]),
        output_width=target_width,
        output_height=target_height,
    )
    canvas = np.zeros_like(pixels)
    dest_x = max((canvas_size - target_width) // 2, 0)
    dest_y = max(canvas_size - bottom_margin - target_height, 0)
    canvas[dest_y : dest_y + target_height, dest_x : dest_x + target_width] = resized
    return canvas


def _apply_rgb_tint(rgba: np.ndarray, tint_rgb: int) -> np.ndarray:
    tinted = np.asarray(rgba, dtype=np.uint8).copy()
    tint = np.array(
        [
            (int(tint_rgb) >> 16) & 0xFF,
            (int(tint_rgb) >> 8) & 0xFF,
            int(tint_rgb) & 0xFF,
        ],
        dtype=np.float32,
    ) / 255.0
    tinted[:, :, :3] = np.rint(tinted[:, :, :3].astype(np.float32) * tint[None, None, :]).astype(np.uint8)
    return tinted


def load_texture_rgba(source: ImageSource) -> np.ndarray:
    # Load a PNG as (TEXTURE_SIZE, TEXTURE_SIZE, 4) uint8 RGBA.
    with Image.open(source) as image:
        rgba = image.convert("RGBA")
        pixels = np.asarray(rgba, dtype=np.uint8)
    return _resize_rgba_alpha_aware(pixels, width=rgba.size[0], height=rgba.size[1])


def load_tinted_texture_rgba(source: ImageSource, tint_rgb: int) -> np.ndarray:
    # Load a PNG as RGBA, resize with alpha-aware filtering, then apply RGB tint.
    return _apply_rgb_tint(load_texture_rgba(source), tint_rgb)


def composite_texture_rgba(base_source: ImageSource, overlay_source: ImageSource) -> np.ndarray:
    # Alpha-composite two PNGs and return (TEXTURE_SIZE, TEXTURE_SIZE, 4) uint8.
    with Image.open(base_source) as base_image, Image.open(overlay_source) as overlay_image:
        base = base_image.convert("RGBA")
        overlay = overlay_image.convert("RGBA")
        composited = Image.alpha_composite(base, overlay)
        pixels = np.asarray(composited, dtype=np.uint8)
    return _resize_rgba_alpha_aware(pixels, width=composited.size[0], height=composited.size[1])


def solid_color_texture_rgba(r: int, g: int, b: int, a: int = 255) -> np.ndarray:
    # Create a solid-color (TEXTURE_SIZE, TEXTURE_SIZE, 4) uint8 texture.
    tex = np.empty((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8)
    tex[:, :] = [r, g, b, a]
    return tex


def build_texture_atlas_rgba(textures: Sequence[np.ndarray]) -> np.ndarray:
    if len(textures) == 0:
        return np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8)
    tiles = [np.asarray(t, dtype=np.uint8).reshape(TEXTURE_SIZE, TEXTURE_SIZE, 4) for t in textures]
    atlas = np.concatenate(tiles, axis=0)
    return np.ascontiguousarray(atlas)


def build_face_texture_index(
    table_shape: tuple[int, int],
    face_assignments: dict[int, dict[int, int]],
) -> np.ndarray:
    index = np.full(table_shape, NO_TEXTURE, dtype=np.int32)
    for block_id, face_map in face_assignments.items():
        for face_id, texture_id in face_map.items():
            index[int(block_id), int(face_id)] = int(texture_id)
    return index


def complete_atlas_with_solid_colors(
    face_colors: np.ndarray,
    atlas_rgba: np.ndarray,
    face_texture_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    color_to_tex_id: dict[int, int] = {}
    new_textures: list[np.ndarray] = []
    new_index = face_texture_index.copy()
    next_id = atlas_rgba.shape[0] // TEXTURE_SIZE

    for block_id in range(face_colors.shape[0]):
        for face_id in range(face_colors.shape[1]):
            if new_index[block_id, face_id] != NO_TEXTURE:
                continue
            hex_color = int(face_colors[block_id, face_id])
            if hex_color not in color_to_tex_id:
                r = (hex_color >> 16) & 0xFF
                g = (hex_color >> 8) & 0xFF
                b = hex_color & 0xFF
                color_to_tex_id[hex_color] = next_id
                new_textures.append(solid_color_texture_rgba(r, g, b))
                next_id += 1
            new_index[block_id, face_id] = color_to_tex_id[hex_color]

    if new_textures:
        extra = np.concatenate(new_textures, axis=0)
        atlas_rgba = np.concatenate([atlas_rgba, extra], axis=0)

    return np.ascontiguousarray(atlas_rgba), new_index
