# BOAD importer parity test module.
"""Parity test: verify BOAD Luanti import matches the raw database."""
from __future__ import annotations

# BOAD importer parity tests.
#
# These tests treat the raw Luanti database as the source of truth and verify
# that the offline importer preserved geometry and counts.
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.slow

pytest.importorskip("zstandard")

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from warpcraft.engine.constants import BLOCK_APPLE, BLOCK_ROSE, BLOCK_SNOW
from warpcraft.engine.world_converters import (
    convert_exported_world_to_source_world,
    load_exported_world,
)

DB_PATH = Path.home() / "Library/Application Support/minetest/worlds/boad_world/map.sqlite"
IMPORT_PREFIX = Path.home() / ".cache/warpcraft/boad_import"

BOAD_ARENA_SIZE = 60
BOAD_ARENA_HALF = BOAD_ARENA_SIZE // 2

LEGACY_ITEM_BLOCKS = {12, 13, 14}
CURRENT_ITEM_BLOCKS = {BLOCK_APPLE, BLOCK_SNOW, BLOCK_ROSE}


def assert_current_item_block_ids(voxels: np.ndarray) -> None:
    unique_blocks = {int(block_id) for block_id in np.unique(voxels)}
    stale_blocks = sorted(LEGACY_ITEM_BLOCKS & unique_blocks)
    assert not stale_blocks, f"stale imported BOAD world still uses legacy item block ids: {stale_blocks}"


@pytest.fixture(scope="module")
def raw_luanti_blocks():
    """Parse raw Luanti database into (name, luanti_x, luanti_y, luanti_z) tuples."""
    if not DB_PATH.exists():
        pytest.skip("BOAD map.sqlite not found")
    import import_luanti_world as ilu

    blocks = ilu.iter_mapblocks(DB_PATH)
    result = []
    for block in blocks:
        bx, by, bz = block.position
        for idx, content_id in enumerate(block.param0):
            name = block.names.get(int(content_id), "ignore")
            if name in ("air", "ignore"):
                continue
            local_x = idx % ilu.CHUNK_SIDE
            local_y = (idx // ilu.CHUNK_SIDE) % ilu.CHUNK_SIDE
            local_z = idx // (ilu.CHUNK_SIDE * ilu.CHUNK_SIDE)
            world_x = bx * ilu.CHUNK_SIDE + local_x
            world_y = by * ilu.CHUNK_SIDE + local_y
            world_z = bz * ilu.CHUNK_SIDE + local_z
            wc_block = ilu.luanti_name_to_warpcraft_block(name)
            result.append((name, wc_block, world_x, world_y, world_z))
    return result


@pytest.fixture(scope="module")
def warpcraft_world():
    """Load the warpcraft-imported world."""
    if not IMPORT_PREFIX.with_suffix(".npz").exists():
        pytest.skip("Run scripts/run_boad.py first")

    voxels, metadata = load_exported_world(IMPORT_PREFIX)
    assert_current_item_block_ids(voxels)
    prepared = convert_exported_world_to_source_world(voxels, metadata)
    return prepared


def test_assert_current_item_block_ids_rejects_legacy_values():
    voxels = np.array([[[12]]], dtype=np.uint8)

    with pytest.raises(AssertionError, match="legacy item block ids"):
        assert_current_item_block_ids(voxels)


def test_assert_current_item_block_ids_accepts_current_values():
    voxels = np.array([[[next(iter(CURRENT_ITEM_BLOCKS))]]], dtype=np.uint8)

    assert_current_item_block_ids(voxels)


def test_block_counts_match(raw_luanti_blocks, warpcraft_world):
    """Total non-air blocks in raw DB must match the imported world."""
    raw_count = len(raw_luanti_blocks)
    wc_count = int(np.count_nonzero(warpcraft_world.voxels))
    assert raw_count == wc_count, (
        f"raw DB has {raw_count:,} non-air blocks, "
        f"warpcraft import has {wc_count:,}"
    )


def test_block_type_counts_match(raw_luanti_blocks, warpcraft_world):
    """Per-block-type counts must match between raw DB and import."""
    raw_counts: dict[int, int] = {}
    for _, wc_block, *_ in raw_luanti_blocks:
        raw_counts[wc_block] = raw_counts.get(wc_block, 0) + 1

    v = warpcraft_world.voxels
    wc_counts: dict[int, int] = {}
    for bid in np.unique(v):
        if bid == 0:
            continue
        wc_counts[int(bid)] = int(np.count_nonzero(v == bid))

    assert raw_counts == wc_counts, (
        f"Block type count mismatch.\n"
        f"  Raw: {raw_counts}\n"
        f"  WC:  {wc_counts}"
    )


def test_every_block_position_matches(raw_luanti_blocks, warpcraft_world):
    """Every non-air block in the raw DB must appear at the correct
    coordinate in the warpcraft import (after y-up to z-up conversion)."""
    v = warpcraft_world.voxels
    ox, oy, oz = warpcraft_world.origin_block_coords
    mismatches = []

    for name, wc_block, lx, ly, lz in raw_luanti_blocks:
        # Luanti y-up -> warpcraft z-up: (x, y, z) -> (x, z, y)
        wcx, wcy, wcz = lx, lz, ly
        local_x = wcx - ox
        local_y = wcy - oy
        local_z = wcz - oz

        if not (0 <= local_x < v.shape[0] and
                0 <= local_y < v.shape[1] and
                0 <= local_z < v.shape[2]):
            mismatches.append(
                f"OOB: {name} at luanti({lx},{ly},{lz}) -> wc({wcx},{wcy},{wcz}) "
                f"local({local_x},{local_y},{local_z})"
            )
            continue

        actual = int(v[local_x, local_y, local_z])
        if actual != wc_block:
            mismatches.append(
                f"MISMATCH: {name} at wc({wcx},{wcy},{wcz}): "
                f"expected block {wc_block}, got {actual}"
            )

    assert not mismatches, (
        f"{len(mismatches)} block position mismatches:\n"
        + "\n".join(mismatches[:20])
    )


def test_arena_items_within_bounds(warpcraft_world):
    """Apples, snow, and roses must all be within the 60x60 arena."""
    v = warpcraft_world.voxels
    ox, oy, _ = warpcraft_world.origin_block_coords
    item_blocks = {BLOCK_APPLE, BLOCK_SNOW, BLOCK_ROSE}

    for bid in item_blocks:
        locs = np.argwhere(v == bid)
        if len(locs) == 0:
            continue
        world_x = locs[:, 0] + ox
        world_y = locs[:, 1] + oy
        assert world_x.min() >= -BOAD_ARENA_HALF, (
            f"block {bid} x min {world_x.min()} < -{BOAD_ARENA_HALF}"
        )
        assert world_x.max() <= BOAD_ARENA_HALF, (
            f"block {bid} x max {world_x.max()} > {BOAD_ARENA_HALF}"
        )
        assert world_y.min() >= -BOAD_ARENA_HALF, (
            f"block {bid} y min {world_y.min()} < -{BOAD_ARENA_HALF}"
        )
        assert world_y.max() <= BOAD_ARENA_HALF, (
            f"block {bid} y max {world_y.max()} > {BOAD_ARENA_HALF}"
        )


def test_arena_walls_present(warpcraft_world):
    """Arena boundary walls must exist at x/y = +-30."""
    v = warpcraft_world.voxels
    ox, oy, _ = warpcraft_world.origin_block_coords
    STONE = 3

    stone_locs = np.argwhere(v == STONE)
    world_x = stone_locs[:, 0] + ox
    world_y = stone_locs[:, 1] + oy

    # Walls at x=-30 and x=30
    wall_neg_x = stone_locs[(world_x == -BOAD_ARENA_HALF)]
    wall_pos_x = stone_locs[(world_x == BOAD_ARENA_HALF)]
    assert len(wall_neg_x) > 0, "No wall at x=-30"
    assert len(wall_pos_x) > 0, "No wall at x=30"

    # Walls at y=-30 and y=30
    wall_neg_y = stone_locs[(world_y == -BOAD_ARENA_HALF)]
    wall_pos_y = stone_locs[(world_y == BOAD_ARENA_HALF)]
    assert len(wall_neg_y) > 0, "No wall at y=-30"
    assert len(wall_pos_y) > 0, "No wall at y=30"


def test_item_counts_match_expected(warpcraft_world):
    """BOAD default config: ~10 apples, ~10 snow, some roses."""
    v = warpcraft_world.voxels
    apple_count = int(np.count_nonzero(v == BLOCK_APPLE))
    snow_count = int(np.count_nonzero(v == BLOCK_SNOW))
    rose_count = int(np.count_nonzero(v == BLOCK_ROSE))

    # BOAD defaults: NUM_APPLE=10, NUM_SNOW=10, but actual counts vary
    # due to for-loop being 0..N (N+1 items) and multiple sessions
    assert apple_count > 0, "No apples found"
    assert snow_count > 0, "No snow blocks found"
    assert rose_count > 0, "No roses found"
    print(f"Items: {apple_count} apples, {snow_count} snow, {rose_count} roses")
