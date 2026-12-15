from __future__ import annotations

import numpy as np

from .material_tables import DRAWTYPE_XCROSS
from .texture_atlas import TEXTURE_SIZE

_FACE_POS_X = 0
_FACE_POS_Y = 2
_FACE_POS_Z = 4

_BRIGHTNESS_TOP   = 1.00
_BRIGHTNESS_LEFT  = 0.80
_BRIGHTNESS_RIGHT = 0.60

ICON_SIZE: int = 64


def _icon_corners(icon_size: int):
    s   = icon_size / 64.0
    cx  = icon_size / 2.0
    PT  = (cx,           0.0 * s)
    PR  = (cx + 32 * s, 16.0 * s)
    PC  = (cx,          32.0 * s)
    PL  = (cx - 32 * s, 16.0 * s)
    PBR = (cx + 32 * s, 48.0 * s)
    PLB = (cx - 32 * s, 48.0 * s)
    return PT, PR, PC, PL, PBR, PLB


def _fill_quad(
    canvas:       np.ndarray,
    P0, P1, P3,
    atlas_rgba:   np.ndarray,
    tid:          int,
    brightness:   float,
) -> None:
    if tid < 0:
        return

    d1x = P1[0] - P0[0];  d1y = P1[1] - P0[1]
    d3x = P3[0] - P0[0];  d3y = P3[1] - P0[1]
    det = d1x * d3y - d1y * d3x
    if abs(det) < 1e-9:
        return
    inv_det = 1.0 / det

    P2 = (P1[0] + P3[0] - P0[0], P1[1] + P3[1] - P0[1])
    x_min = max(0, int(min(P0[0], P1[0], P2[0], P3[0])))
    x_max = min(canvas.shape[1] - 1, int(np.ceil(max(P0[0], P1[0], P2[0], P3[0]))))
    y_min = max(0, int(min(P0[1], P1[1], P2[1], P3[1])))
    y_max = min(canvas.shape[0] - 1, int(np.ceil(max(P0[1], P1[1], P2[1], P3[1]))))
    if x_min > x_max or y_min > y_max:
        return

    pxs = np.arange(x_min, x_max + 1, dtype=np.float32) + 0.5
    pys = np.arange(y_min, y_max + 1, dtype=np.float32) + 0.5
    PX, PY = np.meshgrid(pxs, pys)  # (H_tile, W_tile)
    DX = PX - P0[0]
    DY = PY - P0[1]

    U = (DX * d3y - DY * d3x) * inv_det
    V = (d1x * DY - d1y * DX) * inv_det
    mask = (U >= 0.0) & (U <= 1.0) & (V >= 0.0) & (V <= 1.0)
    if not mask.any():
        return

    TX = np.clip((U * TEXTURE_SIZE).astype(np.int32), 0, TEXTURE_SIZE - 1)
    TY = np.clip((V * TEXTURE_SIZE).astype(np.int32), 0, TEXTURE_SIZE - 1)

    row_start = tid * TEXTURE_SIZE
    rgba = atlas_rgba[row_start + TY, TX]  # (H_tile, W_tile, 4) uint8

    rgb_scaled = (rgba[..., :3].astype(np.float32) * brightness).clip(0, 255).astype(np.uint8)

    dest = canvas[y_min : y_max + 1, x_min : x_max + 1]
    dest[..., :3][mask] = rgb_scaled[mask]
    dest[...,  3][mask] = rgba[..., 3][mask]


def _fill_flat(canvas: np.ndarray, atlas_rgba_np: np.ndarray, tid: int) -> None:
    if tid < 0:
        return
    h, w = canvas.shape[:2]
    xs = np.clip((np.arange(w, dtype=np.float32) + 0.5) / w * TEXTURE_SIZE, 0, TEXTURE_SIZE - 1).astype(np.int32)
    ys = np.clip((np.arange(h, dtype=np.float32) + 0.5) / h * TEXTURE_SIZE, 0, TEXTURE_SIZE - 1).astype(np.int32)
    TY, TX = np.meshgrid(ys, xs, indexing="ij")
    canvas[:] = atlas_rgba_np[tid * TEXTURE_SIZE + TY, TX]


def compute_item_icon_atlas(
    face_texture_index_np: np.ndarray,
    atlas_rgba_np:         np.ndarray,
    drawtype_np:           np.ndarray | None = None,
    icon_size:             int = ICON_SIZE,
) -> np.ndarray:
    """Pre-compute a per-block item icon atlas.

    Solid blocks get a 2:1 dimetric isometric cube projection.
    xcross/plantlike blocks get a flat 2D sprite (their texture displayed upright).

    Args:
        face_texture_index_np: [256, 6] int32 — block × face → texture ID.
        atlas_rgba_np:         [T*128, 128, 4] uint8 — main texture atlas.
        drawtype_np:           [256] uint8 — per-block drawtype; None = all cube.
        icon_size:             Pixel side of each square icon (default 64).

    Returns:
        [256 * icon_size, icon_size, 4] uint8 vertical-strip atlas.
    """
    num_blocks = face_texture_index_np.shape[0]   # 256
    out = np.zeros((num_blocks * icon_size, icon_size, 4), dtype=np.uint8)

    PT, PR, PC, PL, PBR, PLB = _icon_corners(icon_size)

    for b in range(num_blocks):
        tid_top   = int(face_texture_index_np[b, _FACE_POS_Z])
        tid_left  = int(face_texture_index_np[b, _FACE_POS_Y])
        tid_right = int(face_texture_index_np[b, _FACE_POS_X])

        if tid_top < 0 and tid_left < 0 and tid_right < 0:
            continue   # no visible texture → leave icon fully transparent

        canvas = out[b * icon_size : (b + 1) * icon_size]

        if drawtype_np is not None and int(drawtype_np[b]) == DRAWTYPE_XCROSS:
            tid = tid_top if tid_top >= 0 else tid_right
            _fill_flat(canvas, atlas_rgba_np, tid)
        else:
            _fill_quad(canvas, PR, PC, PBR, atlas_rgba_np, tid_right, _BRIGHTNESS_RIGHT)
            _fill_quad(canvas, PL, PC, PLB, atlas_rgba_np, tid_left,  _BRIGHTNESS_LEFT)
            _fill_quad(canvas, PT, PR, PL,  atlas_rgba_np, tid_top,   _BRIGHTNESS_TOP)

    return out


__all__ = ["compute_item_icon_atlas", "ICON_SIZE"]
