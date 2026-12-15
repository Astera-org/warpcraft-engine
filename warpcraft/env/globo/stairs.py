from __future__ import annotations

import numpy as np

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_WATER
from warpcraft.engine.material_tables import MaterialTables, set_block_nodebox

from .blocks import (
    BLOCK_DUNELAND_SOIL,
    BLOCK_DUNELAND_SOIL_STAIR,
    BLOCK_GRASSLAND_BARREN_SOIL,
    BLOCK_GRASSLAND_BARREN_SOIL_STAIR,
    BLOCK_GRASSLAND_SOIL,
    BLOCK_GRASSLAND_SOIL_STAIR,
    BLOCK_HIGHLAND_SOIL,
    BLOCK_HIGHLAND_SOIL_STAIR,
    BLOCK_MARSHLAND_SOIL,
    BLOCK_MARSHLAND_SOIL_STAIR,
    BLOCK_SILT,
    BLOCK_SILT_STAIR,
    BLOCK_WOODLAND_SOIL,
    BLOCK_WOODLAND_SOIL_STAIR,
)

# ---------------------------------------------------------------------------
# surface block → stair block mapping
# ---------------------------------------------------------------------------

# Indexed by surface block id (uint8); zero means "no stair for this surface".
_SURFACE_TO_STAIR: np.ndarray = np.zeros(256, dtype=np.uint8)
_SURFACE_TO_STAIR[BLOCK_GRASSLAND_SOIL]        = BLOCK_GRASSLAND_SOIL_STAIR
_SURFACE_TO_STAIR[BLOCK_WOODLAND_SOIL]         = BLOCK_WOODLAND_SOIL_STAIR
_SURFACE_TO_STAIR[BLOCK_MARSHLAND_SOIL]        = BLOCK_MARSHLAND_SOIL_STAIR
_SURFACE_TO_STAIR[BLOCK_DUNELAND_SOIL]         = BLOCK_DUNELAND_SOIL_STAIR
_SURFACE_TO_STAIR[BLOCK_HIGHLAND_SOIL]         = BLOCK_HIGHLAND_SOIL_STAIR
_SURFACE_TO_STAIR[BLOCK_GRASSLAND_BARREN_SOIL] = BLOCK_GRASSLAND_BARREN_SOIL_STAIR
_SURFACE_TO_STAIR[BLOCK_SILT]                  = BLOCK_SILT_STAIR

# ---------------------------------------------------------------------------
# Material registration
# ---------------------------------------------------------------------------

_STAIR_BLOCKS = (
    BLOCK_GRASSLAND_SOIL_STAIR,
    BLOCK_WOODLAND_SOIL_STAIR,
    BLOCK_MARSHLAND_SOIL_STAIR,
    BLOCK_DUNELAND_SOIL_STAIR,
    BLOCK_HIGHLAND_SOIL_STAIR,
    BLOCK_GRASSLAND_BARREN_SOIL_STAIR,
    BLOCK_SILT_STAIR,
)

# Fallback face colors per stair block (actual display uses textures.py).
_STAIR_FALLBACK_COLORS = {
    BLOCK_GRASSLAND_SOIL_STAIR:        0x5A4A2A,
    BLOCK_WOODLAND_SOIL_STAIR:         0x4A3820,
    BLOCK_MARSHLAND_SOIL_STAIR:        0x3A4A30,
    BLOCK_DUNELAND_SOIL_STAIR:         0xC8A870,
    BLOCK_HIGHLAND_SOIL_STAIR:         0x706050,
    BLOCK_GRASSLAND_BARREN_SOIL_STAIR: 0x8A7A60,
    BLOCK_SILT_STAIR:                  0xA0A090,
}


def register_stair_material_tables(tables: MaterialTables) -> None:
    for bid in _STAIR_BLOCKS:
        set_block_nodebox(tables, bid, aabb_min=(0.0, 0.0, 0.0), aabb_max=(1.0, 1.0, 0.5))
        tables.face_colors[bid, :] = _STAIR_FALLBACK_COLORS[bid]
        tables.collision_solid[bid] = 1
        tables.gravity_affected[bid] = 0


# ---------------------------------------------------------------------------
# Terrain placement
# ---------------------------------------------------------------------------

def _eligible_mask(
    voxels: np.ndarray,
    heightmap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Mirrors naturalslopeslib logic: a surface block is eligible when at
    # least one same-height horizontal neighbour is air, i.e. the terrain
    # drops there.  The stair replaces the surface block itself (at h).
    size_x, size_y, size_z = voxels.shape
    xs = np.arange(size_x)[:, None]
    ys = np.arange(size_y)[None, :]
    h = heightmap.astype(np.int32)

    surface = voxels[xs, ys, np.clip(h, 0, size_z - 1)]
    is_terrain = (surface != BLOCK_AIR) & (surface != BLOCK_WATER)

    h_pad = np.pad(h, 1, mode="edge")
    has_lower_neighbor = (
        (h_pad[2:,  1:-1] < h) |  # +Y
        (h_pad[:-2, 1:-1] < h) |  # -Y
        (h_pad[1:-1, 2:]  < h) |  # +X
        (h_pad[1:-1, :-2] < h)    # -X
    )

    # Don't place a stair where the block directly above the surface is
    # occupied (e.g. node_dust snow painted by biomes): the half-height
    # stair would leave a visual gap below that block.
    z_above = np.clip(h + 1, 0, size_z - 1)
    above_is_air = (voxels[xs, ys, z_above] == BLOCK_AIR) | (h + 1 >= size_z)

    eligible = is_terrain & has_lower_neighbor & above_is_air
    return eligible, h


def place_stairs(
    voxels: np.ndarray,
    heightmap: np.ndarray,
) -> int:
    # Replace each eligible surface block with its matching stair block.
    eligible, h_map = _eligible_mask(voxels, heightmap)
    xs, ys = np.where(eligible)
    zs = h_map[xs, ys]
    surface = voxels[xs, ys, zs]
    stair = _SURFACE_TO_STAIR[surface]
    placed = stair != 0
    voxels[xs[placed], ys[placed], zs[placed]] = stair[placed]
    return int(placed.sum())


__all__ = [
    "BLOCK_GRASSLAND_SOIL_STAIR",
    "BLOCK_WOODLAND_SOIL_STAIR",
    "BLOCK_MARSHLAND_SOIL_STAIR",
    "BLOCK_DUNELAND_SOIL_STAIR",
    "BLOCK_HIGHLAND_SOIL_STAIR",
    "BLOCK_GRASSLAND_BARREN_SOIL_STAIR",
    "BLOCK_SILT_STAIR",
    "place_stairs",
    "register_stair_material_tables",
]
