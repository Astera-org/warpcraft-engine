"""Regression tests for the 3x3 spawn-footprint check in the reset spawn search.

The live reset reaches it through `maybe_reset_finalize_kernel` and
`reset_kernels._reset_spawn_and_state_for_world`.

Context:
    Before this fix the reset kernel picked a standable floor by
    scanning the *single* centre column of the window and placed the
    player at that column's `(x + 0.5, y + 0.5, floor_z)`.  With
    `PLAYER_HALF_WIDTH = 0.60` the player's AABB actually straddles
    1.2 blocks in every horizontal axis, so it leaks 0.1 blocks into
    every adjacent column.  If a neighbour had a solid block at the
    player's feet Z — e.g. a one-block terrace step, a tree trunk,
    or a fence post — the player spawned embedded in that voxel and
    the next step's collision check locked it in place.

These tests pin down the fix by building a deterministic 1-world
window on CPU and exercising the two `@wp.func`s that make up the
new search:

    `_find_standable_floor_z`    — per-column floor + headroom scan
    `_spawn_footprint_clear`     — 3x3 AABB clearance at `(cx, cy, floor_z)`

A tiny probe kernel wraps each helper, writes its result into an
output array, and lets Python assert on the expected behaviour.  No
torch, no full runtime packet — we exercise the logic in isolation
so the tests stay fast (~1 s) and independent of env plumbing.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

wp.init()

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_GRASS, BLOCK_STONE
from warpcraft.engine.grid_types import grid_shape, window_voxel_view
from warpcraft.engine.kernel_components import BlockRules, PersistentEditOverlay, WorldStorage
from warpcraft.engine.reset_kernels import _find_standable_floor_z, _spawn_footprint_clear


DEVICE = "cpu"


def _build_window_from_voxels(voxels_np: np.ndarray) -> tuple[WorldStorage, tuple[int, int, int]]:
    """Wrap a dense (wx, wy, wz) voxel array in a one-world WorldStorage.

    The reset helpers only touch `storage.voxels` via
    `window_voxel_view`, so `source_world`, `placed_mask`, and
    persistent-edit scaffolding can be minimally stubbed.
    """
    wx, wy, wz = voxels_np.shape
    voxels4 = np.zeros((1, wx, wy, wz), dtype=np.uint8)
    voxels4[0] = voxels_np
    storage = WorldStorage()
    storage.source_world = wp.zeros((wx, wy, wz), dtype=wp.uint8, device=DEVICE)
    storage.voxels = wp.array(voxels4, dtype=wp.uint8, device=DEVICE)
    storage.placed_mask = wp.zeros(voxels4.shape, dtype=wp.uint8, device=DEVICE)
    edits = PersistentEditOverlay()
    edits.count = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    edits.source_x = wp.zeros((1, 1), dtype=wp.int32, device=DEVICE)
    edits.source_y = wp.zeros((1, 1), dtype=wp.int32, device=DEVICE)
    edits.source_z = wp.zeros((1, 1), dtype=wp.int32, device=DEVICE)
    edits.value = wp.zeros((1, 1), dtype=wp.uint8, device=DEVICE)
    edits.placed = wp.zeros((1, 1), dtype=wp.uint8, device=DEVICE)
    edits.hash_slot = wp.zeros((1, 1), dtype=wp.int32, device=DEVICE)
    edits.capacity = 1
    edits.hash_capacity = 1
    storage.edits = edits
    return storage, (wx, wy, wz)


def _default_block_rules() -> BlockRules:
    rules = BlockRules()
    rules.collision_solid = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.pushable = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.gravity_affected = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.light_emission = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.is_drownable = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.liquid_drag = wp.zeros(256, dtype=wp.float32, device=DEVICE)
    rules.replaceable = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.damage_per_second = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.climbable = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.drawtype = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.aabb_min = wp.zeros((256, 3), dtype=wp.float32, device=DEVICE)
    rules.aabb_max = wp.zeros((256, 3), dtype=wp.float32, device=DEVICE)
    rules.food_for_grazing = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.floor_attached = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.flammable_level = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.drop_item_id = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.mine_level = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.loot_stack_max = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.break_ticks_needed = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    rules.spawn_passable = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    return rules


@wp.kernel
def _probe_floor_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    sliding_enabled: wp.array(dtype=wp.int32),
    ring_base_px: wp.array(dtype=wp.int32),
    ring_base_py: wp.array(dtype=wp.int32),
    out_floor: wp.array(dtype=wp.int32),
    cx: int,
    cy: int,
    window_x: int,
    window_y: int,
    window_z: int,
    from_top: int,
):
    tid = wp.tid()
    if tid != 0:
        return
    # Single-world probe (world 0); sliding is disabled so the view
    # becomes a direct dense read over `storage.voxels[0]`.
    view = window_voxel_view(
        storage.voxels,
        sliding_enabled,
        ring_base_px,
        ring_base_py,
    )
    shape = grid_shape(window_x, window_y, window_z)
    out_floor[0] = _find_standable_floor_z(
        view, materials, 0, shape, cx, cy, window_z, from_top,
    )


@wp.kernel
def _probe_clear_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    sliding_enabled: wp.array(dtype=wp.int32),
    ring_base_px: wp.array(dtype=wp.int32),
    ring_base_py: wp.array(dtype=wp.int32),
    out_clear: wp.array(dtype=wp.int32),
    cx: int,
    cy: int,
    base_z: int,
    window_x: int,
    window_y: int,
    window_z: int,
    from_top: int,
):
    tid = wp.tid()
    if tid != 0:
        return
    view = window_voxel_view(
        storage.voxels,
        sliding_enabled,
        ring_base_px,
        ring_base_py,
    )
    shape = grid_shape(window_x, window_y, window_z)
    out_clear[0] = _spawn_footprint_clear(
        view, materials, 0, shape, cx, cy, base_z, window_z, from_top,
    )


def _sliding_zeros():
    # Zero arrays in sliding-disabled mode route `window_voxel_view`
    # through the direct-dense path, which is what we want for a
    # deterministic probe — no page-ring math in the way.
    return (
        wp.zeros(1, dtype=wp.int32, device=DEVICE),
        wp.zeros(1, dtype=wp.int32, device=DEVICE),
        wp.zeros(1, dtype=wp.int32, device=DEVICE),
    )


def _probe_floor(voxels_np: np.ndarray, cx: int, cy: int, *, from_top: bool = True) -> int:
    storage, (wx, wy, wz) = _build_window_from_voxels(voxels_np)
    materials = _default_block_rules()
    sliding_enabled, rpx, rpy = _sliding_zeros()
    out = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    wp.launch(
        _probe_floor_kernel,
        dim=1,
        inputs=[storage, materials, sliding_enabled, rpx, rpy, out, cx, cy, wx, wy, wz, int(from_top)],
        device=DEVICE,
    )
    wp.synchronize_device(DEVICE)
    return int(out.numpy()[0])


def _probe_clear(voxels_np: np.ndarray, cx: int, cy: int, base_z: int, *, from_top: bool = True) -> int:
    storage, (wx, wy, wz) = _build_window_from_voxels(voxels_np)
    materials = _default_block_rules()
    sliding_enabled, rpx, rpy = _sliding_zeros()
    out = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    wp.launch(
        _probe_clear_kernel,
        dim=1,
        inputs=[storage, materials, sliding_enabled, rpx, rpy, out, cx, cy, base_z, wx, wy, wz, int(from_top)],
        device=DEVICE,
    )
    wp.synchronize_device(DEVICE)
    return int(out.numpy()[0])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def _empty_room_voxels(wx: int = 8, wy: int = 8, wz: int = 8) -> np.ndarray:
    """GRASS floor at z=0, AIR above — the baseline clean spawn."""
    v = np.zeros((wx, wy, wz), dtype=np.uint8)
    v[:, :, 0] = BLOCK_GRASS
    return v


def test_floor_scan_reports_standable_z_on_flat_ground() -> None:
    v = _empty_room_voxels()
    z = _probe_floor(v, cx=4, cy=4, from_top=True)
    # Feet Z = floor z + 1; with floor at z=0 that means 1.
    assert z == 1, f"expected feet z=1 on flat grass, got {z}"


def test_footprint_clear_on_flat_ground() -> None:
    v = _empty_room_voxels()
    ok = _probe_clear(v, cx=4, cy=4, base_z=1, from_top=True)
    assert ok == 1, "3x3 footprint over flat grass must be clear"


def test_footprint_rejects_step_up_neighbour() -> None:
    # Classic "spawn stuck against a terrace step" bug: the centre
    # column is clear, but x+1 has a stone block at feet level.
    # Without the 3x3 check the old spawn logic would happily plant
    # the player here; with it, `_spawn_footprint_clear` returns 0.
    v = _empty_room_voxels()
    v[5, 4, 1] = BLOCK_STONE
    ok = _probe_clear(v, cx=4, cy=4, base_z=1, from_top=True)
    assert ok == 0, "adjacent step-up stone must fail footprint check"
    # The neighbouring column itself is still clear — two blocks
    # over from the step, the footprint opens up again.  This is
    # what the reset spiral will land on.
    ok_neighbour = _probe_clear(v, cx=3, cy=4, base_z=1, from_top=True)
    assert ok_neighbour == 1, "column two blocks away from the step must be clear"


def test_footprint_rejects_head_clipping_block() -> None:
    # Feet are fine but the 3x3 ring has a block at head height —
    # a classic low tunnel situation.  PLAYER_HEIGHT = 2.30 so the
    # top voxel covered is `feet_z + 2` (floor(feet_z + 2.30 - eps)).
    v = _empty_room_voxels(wz=16)
    v[5, 4, 3] = BLOCK_STONE  # at feet_z + 2 = 3
    ok = _probe_clear(v, cx=4, cy=4, base_z=1, from_top=True)
    assert ok == 0, "overhead stone in neighbour column must fail footprint check"


def test_footprint_accepts_wide_open_tunnel() -> None:
    # Sanity: 5x5 xy of clear air + floor below, nothing in the 3x3
    # window — footprint must report clear.
    v = np.zeros((16, 16, 16), dtype=np.uint8)
    v[:, :, 0] = BLOCK_GRASS
    ok = _probe_clear(v, cx=8, cy=8, base_z=1, from_top=True)
    assert ok == 1
