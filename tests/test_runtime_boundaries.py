from __future__ import annotations

# Boundary checks drive the real edit, refill, step and render paths. Small
# capacities expose probe-chain failures without requiring large GPU worlds.
import gc
import weakref

import numpy as np
import pytest
import torch
import warp as wp

from warpcraft.engine.constants import BLOCK_STONE
from warpcraft.engine.grid_types import grid_coord
from warpcraft.engine.kernel_components import WorldStorage, SlidingWindowState, WorldLayout
from warpcraft.engine.runtime_packets import build_standard_step_inputs
from warpcraft.engine.persistent_edit_kernels import apply_window_edit
from warpcraft.engine.player_position import set_player_position
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.source_world import SourceWorld, SpawnPose


@wp.kernel
def write_gameplay_edit(storage: WorldStorage, sliding: SlidingWindowState,
                        geometry: WorldLayout, x: int):
    apply_window_edit(storage, sliding, geometry, 0, grid_coord(x, 4, 4), 3, 1)


def arena():
    voxels = np.zeros((128, 64, 16), dtype=np.uint8)
    voxels[:, :, :2] = BLOCK_STONE
    return SourceWorld(voxels, spawn=SpawnPose(16.5, 16.5, 2.0))


def make_world(execution_mode, **kwargs):
    return create_world(source_world=arena(), world_shape=(32, 32, 16),
                        num_worlds=1, exec_mode=execution_mode, auto_reset=False,
                        render_width=8, render_height=8, **kwargs)


def test_overlay_fifo_eviction_preserves_collisions_across_recenter(execution_mode):
    env = make_world(execution_mode, edit_capacity=3)
    try:
        buckets = {}
        for x in range(1, 32):
            bucket = ((x * 73856093) ^ (4 * 19349663) ^ (4 * 83492791)) % 8
            buckets.setdefault(bucket, []).append(x)
        coordinates = [buckets[0][0], buckets[1][0], buckets[0][1], buckets[4][0]]
        for _ in range(10):
            env.reset()
            context = build_standard_step_inputs(env)
            for x in coordinates:
                wp.launch(write_gameplay_edit, dim=1,
                          inputs=[context.world_storage, context.sliding_window, context.world_layout, x],
                          device=env.device)
                env.step()
                env.render(force=True)
            assert int(env.world.edit_count[0]) == 4
            for position in ([100.5, 16.5, 2.], [16.5, 16.5, 2.]):
                set_player_position(env, pos=position)
                env.step()
                env.render(force=True)
            assert int(env.world.voxels[0, coordinates[0], 4, 4]) == 0
            for x in coordinates[1:]:
                assert int(env.world.voxels[0, x, 4, 4]) == BLOCK_STONE
            env.world.edit_count[0] = 2147483646
            for x in (24,25,26,27):
                wp.launch(write_gameplay_edit,dim=1,
                    inputs=[context.world_storage,context.sliding_window,context.world_layout,x],device=env.device)
                env.step()
                env.render(force=True)
            assert 3 <= int(env.world.edit_count[0]) < 2147483647
    finally:
        env.close()


def test_lighting_and_storage_belong_to_each_environment(execution_mode):
    for _ in range(10):
        night, day = make_world(execution_mode), make_world(execution_mode)
        try:
            for env, time in ((night, 0.), (day, .5)):
                env.time_of_day = torch.full((1,), time, device=env.torch_device)
                env._time_of_day_wp = wp.from_torch(env.time_of_day, dtype=wp.float32)
            night.step()
            night.render(force=True)
            night_light = wp.to_torch(night.render_lighting.lighting.brightness).clone()
            day.step()
            day.render(force=True)
            assert torch.equal(wp.to_torch(night.render_lighting.lighting.brightness), night_light)
            assert not torch.equal(day.frame.rgba, night.frame.rgba)
            storage = weakref.ref(night.world.voxels)
            night.close()
            night.close()
            gc.collect()
            assert storage() is None
            for operation in (night.step, night.render, night.reset):
                with pytest.raises(RuntimeError, match="closed"):
                    operation()
            day.step()
            day.render(force=True)
            assert torch.isfinite(day.player.pos).all()
        finally:
            night.close()
            day.close()


def test_invalid_pose_is_rejected_before_mutating_a_live_world(execution_mode):
    from warpcraft.engine.camera_views import CameraPoses, render_views
    env = make_world(execution_mode)
    try:
        for _ in range(10):
            before = env.player.pos.clone()
            for pose in (dict(pos=[float('nan'), 1., 2.]),
                         dict(pos=[100., 10., 2.], yaw=float('inf')),
                         dict(pos=[1., 2.])):
                with pytest.raises(ValueError):
                    set_player_position(env, **pose)
                assert torch.equal(env.player.pos, before)
            with pytest.raises(ValueError, match="world indices"):
                env.reset([-1])
            view_before = env.view_camera.pos.clone()
            for eye, yaw in (([float('nan'), 1., 2.], 0.), ([100., 10., 2.], float('inf'))):
                with pytest.raises(ValueError):
                    render_views(env, CameraPoses(eye=eye, yaw=yaw, pitch=0.))
                assert torch.equal(env.view_camera.pos, view_before)
            env.step()
            env.render(force=True)
    finally:
        env.close()


def test_rejected_construction_does_not_poison_a_live_environment(execution_mode):
    env = make_world(execution_mode)
    try:
        for invalid in ({'num_worlds':0},{'render_width':0},{'render_height':-1},
                        {'world_shape':(0,32,16)},{'edit_capacity':-1},{'max_episode_steps':-1}):
            options = dict(world_shape=(32,32,16),num_worlds=1,exec_mode=execution_mode,render_width=8,render_height=8)
            options.update(invalid)
            with pytest.raises(ValueError):
                create_world(source_world=arena(),**options)
            env.step()
            env.render(force=True)
            assert torch.isfinite(env.player.pos).all()
    finally:
        env.close()


def test_globo_saturated_flora_indices_remain_bounded(monkeypatch, execution_mode):
    from warpcraft.env.globo import Globo,GloboConfig,create_globo
    from warpcraft.env.globo.flora import BLOCK_PULSE_BLOSSOM
    from warpcraft.engine.constants import BLOCK_LAVA
    monkeypatch.setattr(Globo,'_MAX_HEAT_SOURCES_PER_WORLD',4)
    monkeypatch.setattr(Globo,'_MAX_PULSE_BLOSSOMS_PER_WORLD',4)
    env = create_globo(GloboConfig(world_seed=0,world_size=(64,64,64),world_shape=(32,32,64),
        weather_dynamic=False),num_worlds=1,exec_mode=execution_mode,auto_reset=False,render_width=8,render_height=8)
    try:
        for _ in range(10):
            env.reset()
            env.world.voxels.zero_()
            env.world.voxels[:,:,:,:4] = BLOCK_STONE
            env.world.voxels[0,8:16,10,4] = BLOCK_PULSE_BLOSSOM
            env.world.voxels[0,8:16,11,4] = BLOCK_LAVA
            env._scan_special_blocks_batched(torch.tensor([0],dtype=torch.int32))
            assert int(env._heat_source_count[0]) == 4
            assert int(env._pb_count[0]) == 4
            env.step()
            env.render(force=True)
            assert int(env._heat_source_count[0]) <= 4
            assert int(env._pb_count[0]) <= 4
            assert torch.isfinite(env.player.health).all()
    finally:
        env.close()


def test_diamond_full_mob_pool_steps_and_renders_safely(monkeypatch, execution_mode):
    from warpcraft.env.diamond import create_diamond_env
    from warpcraft.env.diamond import mob_runtime
    from warpcraft.engine.worldgen_noise import WorldGenMode
    monkeypatch.setattr(mob_runtime,'MAX_MOBS',8)
    monkeypatch.setattr(mob_runtime.DiamondMobRuntime,'_DEFAULT_HOSTILE_CAP',2)
    source = arena()
    source.metadata['mob_positions'] = [{'sx':18,'sy':18,'sz':2,'species_id':7} for _ in range(12)]
    env = create_diamond_env(source_world=source,world_gen_mode=WorldGenMode.PROVIDED,
        world_shape=(32,32,16),num_worlds=1,exec_mode=execution_mode,auto_reset=False,
        render_width=8,render_height=8,spawn_xy_jitter_radius=0)
    try:
        for _ in range(10):
            env.reset()
            assert env._mob_runtime._passive_count == 6
            env.step()
            env.render(force=True)
            assert 0 <= int(env._mob_runtime._mob_in_window_count[0]) <= 8
            assert torch.isfinite(env._mob_runtime.mobs.pos).all()
    finally:
        env.close()
