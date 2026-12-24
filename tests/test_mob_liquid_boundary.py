"""Regression tests for mob footprint liquid avoidance across all four corners.

`_mob_dest_blocked_liquid` must inspect all four corners of the mob's
horizontal footprint, matching `_mob_aabb_blocked_solid`, so a mob cannot walk
into liquid along the (+x, -y) or (-x, +y) corners while avoiding the other two.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

from warpcraft.engine.constants import (
    BLOCK_GRASS,
    BLOCK_WATER,
    MAX_MOBS,
    MOB_AI_WALK,
    SIMULATION_DT,
)
from warpcraft.engine.kernel_components import (
    BlockRules,
    MobStorage,
    PersistentEditOverlay,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from warpcraft.engine.mob_specs import build_species_table
from warpcraft.engine.mobs.step_kernels import (
    capture_mob_tick_kernel,
    make_mob_config,
    step_mobs_kernel,
)
from warpcraft.engine.mobs.tick_state import allocate_mob_tick_snapshot
from warpcraft.env.globo.mob_catalog import COW_FEMALE, GLOBO_MOB_CATALOG

_DEVICES = ["cpu"]
if wp.is_cuda_available():
    _DEVICES.append("cuda")


def _empty_persistent_edits(device: str) -> PersistentEditOverlay:
    edits = PersistentEditOverlay()
    edits.count = wp.zeros(1, dtype=wp.int32, device=device)
    edits.source_x = wp.zeros((1, 1), dtype=wp.int32, device=device)
    edits.source_y = wp.zeros((1, 1), dtype=wp.int32, device=device)
    edits.source_z = wp.zeros((1, 1), dtype=wp.int32, device=device)
    edits.value = wp.zeros((1, 1), dtype=wp.uint8, device=device)
    edits.placed = wp.zeros((1, 1), dtype=wp.uint8, device=device)
    edits.hash_slot = wp.zeros((1, 1), dtype=wp.int32, device=device)
    edits.capacity = 1
    edits.hash_capacity = 1
    return edits


def _step_cow_toward_corner(
    *,
    device: str,
    start_x: float,
    start_y: float,
    yaw: float,
    water_xy: tuple[int, int] | None,
    num_ticks: int = 5,
) -> tuple[float, float]:
    wx, wy, wz = 32, 32, 8
    voxels_np = np.zeros((1, wx, wy, wz), dtype=np.uint8)
    voxels_np[:, :, :, 0] = BLOCK_GRASS
    if water_xy is not None:
        voxels_np[0, water_xy[0], water_xy[1], 0] = BLOCK_WATER

    storage = WorldStorage()
    storage.source_world = wp.zeros((wx, wy, wz), dtype=wp.uint8, device=device)
    storage.voxels = wp.array(voxels_np, dtype=wp.uint8, device=device)
    storage.placed_mask = wp.zeros(voxels_np.shape, dtype=wp.uint8, device=device)
    storage.edits = _empty_persistent_edits(device)

    solid = np.zeros(256, dtype=np.uint8)
    solid[BLOCK_GRASS] = 1
    drownable = np.zeros(256, dtype=np.uint8)
    drownable[BLOCK_WATER] = 1
    rules = BlockRules()
    rules.collision_solid = wp.array(solid, dtype=wp.uint8, device=device)
    rules.pushable = wp.zeros(256, dtype=wp.uint8, device=device)
    rules.gravity_affected = wp.zeros(256, dtype=wp.uint8, device=device)
    rules.light_emission = wp.zeros(256, dtype=wp.uint8, device=device)
    rules.is_drownable = wp.array(drownable, dtype=wp.uint8, device=device)
    rules.food_for_grazing = wp.zeros(256, dtype=wp.uint8, device=device)

    sliding = SlidingWindowState()
    sliding.sliding_enabled = wp.zeros(1, dtype=wp.int32, device=device)
    sliding.window_origin_x = wp.zeros(1, dtype=wp.int32, device=device)
    sliding.window_origin_y = wp.zeros(1, dtype=wp.int32, device=device)
    sliding.ring_base_px = wp.zeros(1, dtype=wp.int32, device=device)
    sliding.ring_base_py = wp.zeros(1, dtype=wp.int32, device=device)
    sliding.pending_shift_dx_page = wp.zeros(1, dtype=wp.int32, device=device)
    sliding.pending_shift_dy_page = wp.zeros(1, dtype=wp.int32, device=device)

    layout = WorldLayout()
    layout.window_x = wx
    layout.window_y = wy
    layout.window_z = wz
    layout.source_origin_x = 0
    layout.source_origin_y = 0
    layout.source_window_z_start = 0
    layout.window_origin_z = 0
    layout.source_x = wx
    layout.source_y = wy
    layout.source_z = wz

    mx = MAX_MOBS
    pos_np = np.zeros((1, mx, 3), dtype=np.float32)
    pos_np[0, 0] = (start_x, start_y, 1.0)
    yaw_np = np.zeros((1, mx), dtype=np.float32)
    yaw_np[0, 0] = yaw
    alive_np = np.zeros((1, mx), dtype=np.int32)
    alive_np[0, 0] = 1
    on_ground_np = np.zeros((1, mx), dtype=np.int32)
    on_ground_np[0, 0] = 1
    ai_state_np = np.zeros((1, mx), dtype=np.int32)
    ai_state_np[0, 0] = MOB_AI_WALK
    ai_timer_np = np.zeros((1, mx), dtype=np.float32)
    ai_timer_np[0, 0] = 5.0
    species_np = np.zeros((1, mx), dtype=np.int32)
    species_np[0, 0] = COW_FEMALE.species_id
    hp_np = np.zeros((1, mx), dtype=np.float32)
    hp_np[0, 0] = 1600.0
    energy_np = np.zeros((1, mx), dtype=np.float32)
    energy_np[0, 0] = 8000.0

    mobs = MobStorage()
    mobs.pos = wp.array(pos_np, dtype=wp.float32, device=device)
    mobs.vel = wp.zeros((1, mx, 3), dtype=wp.float32, device=device)
    mobs.yaw = wp.array(yaw_np, dtype=wp.float32, device=device)
    mobs.target_yaw = wp.array(yaw_np, dtype=wp.float32, device=device)
    mobs.alive = wp.array(alive_np, dtype=wp.int32, device=device)
    mobs.on_ground = wp.array(on_ground_np, dtype=wp.int32, device=device)
    mobs.ai_state = wp.array(ai_state_np, dtype=wp.int32, device=device)
    mobs.ai_timer = wp.array(ai_timer_np, dtype=wp.float32, device=device)
    mobs.species_id = wp.array(species_np, dtype=wp.int32, device=device)
    mobs.hp = wp.array(hp_np, dtype=wp.float32, device=device)
    mobs.attack_timer = wp.zeros((1, mx), dtype=wp.float32, device=device)
    mobs.energy = wp.array(energy_np, dtype=wp.float32, device=device)
    mobs.age = wp.zeros((1, mx), dtype=wp.float32, device=device)
    mobs.fuse_timer = wp.zeros((1, mx), dtype=wp.float32, device=device)
    mobs.max_mobs = mx

    species = build_species_table(GLOBO_MOB_CATALOG, device=device)
    cfg = make_mob_config(
        max_mobs=MAX_MOBS, walk_speed=1.5, gravity=-9.81, dt=SIMULATION_DT, random_seed=1,
    )
    player_pos = wp.array(
        np.asarray([[1000.0, 1000.0, 10.0]], dtype=np.float32),
        dtype=wp.float32,
        device=device,
    )
    step_count = wp.zeros(1, dtype=wp.int32, device=device)
    time_of_day = wp.array(np.asarray([0.5], dtype=np.float32), dtype=wp.float32, device=device)
    in_window_idx = wp.zeros((1, mx), dtype=wp.int32, device=device)
    in_window_cnt = wp.array(np.asarray([1], dtype=np.int32), dtype=wp.int32, device=device)
    mob_active_count = wp.array(np.asarray([1], dtype=np.int32), dtype=wp.int32, device=device)
    tick_snapshot = allocate_mob_tick_snapshot(mobs)
    home_species = wp.zeros((1, mx), dtype=wp.int32, device=device)
    home_sx = wp.zeros((1, mx), dtype=wp.int32, device=device)
    home_sy = wp.zeros((1, mx), dtype=wp.int32, device=device)
    home_sz = wp.zeros((1, mx), dtype=wp.int32, device=device)

    for _ in range(num_ticks):
        wp.launch(
            capture_mob_tick_kernel,
            dim=1,
            inputs=[mobs, tick_snapshot, species, cfg, step_count, in_window_idx, in_window_cnt, mob_active_count],
            device=device,
        )
        wp.launch(
            step_mobs_kernel,
            dim=(1, 1),
            inputs=[
                mobs, tick_snapshot, storage, rules, sliding, layout, cfg, species,
                step_count, player_pos, in_window_idx, in_window_cnt, time_of_day,
                home_species, home_sx, home_sy, home_sz,
            ],
            device=device,
        )
    wp.synchronize_device(device)
    pos_after = mobs.pos.numpy()[0, 0]
    return float(pos_after[0]), float(pos_after[1])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("corner", "start_x", "start_y", "yaw", "water_xy"),
    [
        ("x_lo_y_lo", 10.44, 10.46, math.pi, (9, 9)),
        ("x_hi_y_lo", 10.56, 10.46, math.pi, (11, 9)),
        ("x_lo_y_hi", 10.44, 10.54, 0.0, (9, 11)),
        ("x_hi_y_hi", 10.56, 10.54, 0.0, (11, 11)),
    ],
)
def test_mob_stops_for_liquid_at_every_footprint_corner(
    device: str,
    corner: str,
    start_x: float,
    start_y: float,
    yaw: float,
    water_xy: tuple[int, int],
) -> None:
    _, clear_y = _step_cow_toward_corner(
        device=device, start_x=start_x, start_y=start_y, yaw=yaw, water_xy=None,
    )
    assert abs(clear_y - start_y) > 0.05, f"expected unobstructed movement for {corner}"

    _, blocked_y = _step_cow_toward_corner(
        device=device, start_x=start_x, start_y=start_y, yaw=yaw, water_xy=water_xy,
    )
    assert abs(blocked_y - start_y) < 1.0e-5, (
        f"mob stepped into liquid via corner {corner}: start_y={start_y}, blocked_y={blocked_y}"
    )
