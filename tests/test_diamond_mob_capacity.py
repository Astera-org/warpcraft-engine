from __future__ import annotations

from functools import partial

import numpy as np
import pytest
import torch

from warpcraft.engine.constants import BLOCK_STONE, MAX_MOBS
from warpcraft.engine.mobs.constants import MAX_PROJECTILES
from warpcraft.engine.player_position import read_player_pose, set_player_position
from warpcraft.engine.source_world import SourceWorld, SpawnPose
from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.diamond import create_diamond_env, mob_runtime


def _assert_storage(runtime, passives, hostiles):
    reserved = passives + hostiles
    width = max(1, reserved)
    shape = (runtime.env.num_worlds, width)
    assert runtime._passive_count == runtime._hostile_slot_start == passives
    assert runtime._hostile_slot_count == hostiles
    assert runtime._mob_render_count == reserved
    assert (runtime._mob_active_count == reserved).all()
    assert runtime._mob_storage.max_mobs == runtime._cached_mob_config.max_mobs == width
    assert runtime._tile_bins.tile_rect.shape == shape

    tensors = list(vars(runtime.mobs).values()) + [
        runtime._initial_sx, runtime._initial_sy, runtime._initial_sz,
        runtime._initial_species, runtime._initial_hp, runtime._initial_alive,
        runtime._home_sx, runtime._home_sy, runtime._home_sz, runtime._home_species,
        runtime._passive_freelist, runtime._mob_in_window_indices,
    ]
    for tensor in tensors:
        assert tensor.shape[:2] == shape
    for name, tensor in vars(runtime.mobs).items():
        assert getattr(runtime._mob_storage, name).shape == tensor.shape
    tick = runtime._mob_tick_snapshot
    snapshots = (tick.pos, tick.alive, tick.ai_state, tick.species_id, tick.birth_slot)
    for array in snapshots:
        assert array.shape[:2] == shape
    # Count backing bytes for live state, auxiliary tensors and tick snapshots.
    # Checking shapes alone would allow a slice of the old pool to pass.
    allocated = sum(t.untyped_storage().nbytes() for t in tensors) + sum(a.capacity for a in snapshots)
    assert allocated == shape[0] * width * (72 + 48 + 28)
    assert runtime.projectiles.alive.shape == (shape[0], MAX_PROJECTILES)
    assert runtime._projectile_storage.max_projectiles == MAX_PROJECTILES


@pytest.mark.parametrize("caps, expected", [
    ({}, (256, 18)),
    ({"passive_cap": 5, "hostile_cap": 2}, (5, 2)),
    ({"passive_cap": MAX_MOBS}, (MAX_MOBS - 18, 18)),
    ({"hostile_cap": MAX_MOBS + 1}, (0, MAX_MOBS)),
])
def test_generated_mob_storage_reserves_unoccupied_slots(execution_mode, monkeypatch, caps, expected):
    if caps:
        monkeypatch.setattr(mob_runtime, "DiamondMobRuntime", partial(mob_runtime.DiamondMobRuntime, **caps))
    env = create_diamond_env(
        world_gen_mode=WorldGenMode.STABLE_COMMON, world_seed=0,
        world_size=(64, 64, 64), world_shape=(32, 32, 64), spawn_xy_jitter_radius=0,
        num_worlds=2, exec_mode=execution_mode, auto_reset=False, render_width=16, render_height=16,
    )
    try:
        runtime = env._mob_runtime
        passives, hostiles = expected
        _assert_storage(runtime, passives, hostiles)
        assert runtime._passive_candidates.alive.shape == (2, 4096)
        assert runtime._mob_seed_queue.capacity == 4096
        if passives:
            assert (runtime.mobs.hp[:, :5] > 0).all()
        assert not runtime.mobs.hp[:, passives:].any()
        env.step()
        env.render(force=True)
        if not caps:
            assert 0 < int(runtime._mob_in_window_count[0]) < passives
    finally:
        env.close()


def _provided_env(execution_mode, positions):
    voxels = np.zeros((192, 96, 32), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    source = SourceWorld(voxels, spawn=SpawnPose(40.5, 40.5, 4.0), metadata={"mob_positions": positions})
    return create_diamond_env(
        world_gen_mode=WorldGenMode.PROVIDED, source_world=source,
        world_shape=(80, 80, 32), spawn_xy_jitter_radius=0,
        num_worlds=2, exec_mode=execution_mode, auto_reset=False, render_width=32, render_height=32,
    )


@pytest.mark.parametrize("hostiles", [18, 0])
def test_empty_metadata_resets_the_whole_projectile_pool_selectively(execution_mode, monkeypatch, hostiles):
    if hostiles == 0:
        monkeypatch.setattr(mob_runtime.DiamondMobRuntime, "_DEFAULT_HOSTILE_CAP", 0)
    env = _provided_env(execution_mode, [])
    try:
        runtime = env._mob_runtime
        _assert_storage(runtime, 0, hostiles)
        arrows = runtime.projectiles
        arrows.alive.fill_(1)
        arrows.spawn_head.fill_(MAX_PROJECTILES - 1)
        runtime.mobs.hp[:, -1] = 13.0
        epochs = runtime._hostile_reset_epoch.clone()
        env.reset([1])
        assert arrows.alive[:, -1].tolist() == [1, 0]
        assert arrows.alive[0].all() and not arrows.alive[1].any()
        assert arrows.spawn_head.tolist() == [MAX_PROJECTILES - 1, 0]
        assert runtime.mobs.hp[:, -1].tolist() == [13.0, 0.0]
        assert (runtime._hostile_reset_epoch - epochs).tolist() == [0, 1]

        env.reset()
        env.time_of_day.zero_()
        for _ in range(32):
            env.step()
        env.render(force=True)
        assert runtime.mobs.alive[:, -1].bool().tolist() == [bool(hostiles)] * 2
        assert runtime._mob_in_window_count.tolist() == [hostiles] * 2
    finally:
        env.close()


@pytest.mark.parametrize("count, retained", [(300, 300), (MAX_MOBS + 10, MAX_MOBS - 18)])
def test_large_metadata_preserves_last_passive_slot_across_slides(execution_mode, count, retained):
    # Only the first and last retained records enter either window.
    positions = [dict(sx=180, sy=20, sz=4, species_id=7)] * count
    last = retained - 1
    positions[0] = dict(sx=111, sy=43, sz=4, species_id=8)
    positions[last] = dict(sx=40, sy=43, sz=4, species_id=9)
    env = _provided_env(execution_mode, positions)
    try:
        runtime = env._mob_runtime
        _assert_storage(runtime, retained, 18)
        mobs = runtime.mobs
        assert not mobs.hp[:, retained:].any()
        mobs.alive[:, last] = 0
        mobs.hp[:, last] = 0.0
        env.reset([1])
        for x, slot, species in ((40.5, last, 9), (111.5, 0, 8), (40.5, last, 9)):
            set_player_position(env, pos=(x, 40.5, 4.0))
            env.step()
            env.render(force=True)
            assert read_player_pose(env).pos.tolist() == [[x, 40.5, 4.0]] * 2
            assert runtime._mob_in_window_count.tolist() == [int(slot == 0), 1]
            assert int(runtime._mob_in_window_indices[1, 0]) == slot
            assert int(mobs.species_id[1, slot]) == species
            assert mobs.hp[1, slot] == runtime._initial_hp[1, slot] > 0
            assert not mobs.alive[0, last] and mobs.hp[0, last] == 0
            if slot == last:
                assert not torch.equal(env.frame.rgba[0], env.frame.rgba[1])
    finally:
        env.close()
