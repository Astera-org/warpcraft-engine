from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_SNOW
from warpcraft.env.globo.blocks import BLOCK_GRASSLAND_SOIL, BLOCK_GRASSLAND_SOIL_STAIR
from warpcraft.env.globo.stairs import place_stairs


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _flat_voxels(size_x: int, size_y: int, size_z: int, surface_z: int, surface_block: int) -> np.ndarray:
    """All-air grid with a flat solid layer at surface_z."""
    v = np.zeros((size_x, size_y, size_z), dtype=np.uint8)
    v[:, :, :surface_z] = 1          # stone fill below
    v[:, :, surface_z] = np.uint8(surface_block)
    return v


def _heightmap(size_x: int, size_y: int, z: int) -> np.ndarray:
    return np.full((size_x, size_y), z, dtype=np.int32)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_stair_placed_at_terrain_step() -> None:
    # 3×3 grid. Column (1,1) sits one block higher than its neighbours so
    # it has a lower horizontal neighbour and qualifies for a stair.
    # All other columns are at the same height — no eligible edges.
    size_x, size_y, size_z = 3, 3, 16
    surface_z = 5

    v = np.zeros((size_x, size_y, size_z), dtype=np.uint8)
    # Fill everything below the raised column with stone
    v[:, :, :surface_z - 1] = 1
    # Neighbours sit at surface_z - 1 (one block lower)
    v[:, :, surface_z - 1] = np.uint8(BLOCK_GRASSLAND_SOIL)
    # Centre column is one block higher
    v[1, 1, surface_z - 1] = 1        # stone (below centre)
    v[1, 1, surface_z] = np.uint8(BLOCK_GRASSLAND_SOIL)

    hm = np.full((size_x, size_y), surface_z - 1, dtype=np.int32)
    hm[1, 1] = surface_z

    count = place_stairs(v, hm)

    assert count == 1, f"expected 1 stair placed, got {count}"
    assert int(v[1, 1, surface_z]) == BLOCK_GRASSLAND_SOIL_STAIR, (
        "centre column should have been replaced by a stair block"
    )
    # Neighbours are unmodified
    assert int(v[0, 1, surface_z - 1]) == BLOCK_GRASSLAND_SOIL


def test_stair_not_placed_when_dust_above() -> None:
    # Same single-step geometry, but node_dust (BLOCK_SNOW) is sitting on
    # hm+1 of the raised column.  place_stairs must skip that column so the
    # snow is never left floating above a half-height visual gap.
    size_x, size_y, size_z = 3, 3, 16
    surface_z = 5

    v = np.zeros((size_x, size_y, size_z), dtype=np.uint8)
    v[:, :, :surface_z - 1] = 1
    v[:, :, surface_z - 1] = np.uint8(BLOCK_GRASSLAND_SOIL)
    v[1, 1, surface_z - 1] = 1
    v[1, 1, surface_z] = np.uint8(BLOCK_GRASSLAND_SOIL)
    v[1, 1, surface_z + 1] = np.uint8(BLOCK_SNOW)   # snow dust on top of the soil

    hm = np.full((size_x, size_y), surface_z - 1, dtype=np.int32)
    hm[1, 1] = surface_z

    count = place_stairs(v, hm)

    assert count == 0, "stair must not be placed when dust occupies hm+1"
    assert int(v[1, 1, surface_z]) == BLOCK_GRASSLAND_SOIL, (
        "original surface block must be preserved"
    )
    assert int(v[1, 1, surface_z + 1]) == BLOCK_SNOW, (
        "snow block must be untouched"
    )


def test_no_stairs_on_flat_terrain() -> None:
    # Perfectly flat surface: every column has the same height so no column
    # has a lower horizontal neighbour.  Zero stairs expected.
    size_x, size_y, size_z = 8, 8, 16
    surface_z = 6

    v = _flat_voxels(size_x, size_y, size_z, surface_z, BLOCK_GRASSLAND_SOIL)
    hm = _heightmap(size_x, size_y, surface_z)

    count = place_stairs(v, hm)

    assert count == 0, "flat terrain should produce no stairs"
    assert np.all(v[:, :, surface_z] == np.uint8(BLOCK_GRASSLAND_SOIL)), (
        "surface layer must be unchanged on flat terrain"
    )
