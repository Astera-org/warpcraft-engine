from __future__ import annotations

# Interacting actors must see a completed population state, including when a
# different physical CUDA grid visits actor rows in a different order. These
# traces run the full environment, recenter its window and render every tick.
import numpy as np
import torch
import warp as wp

from warpcraft.engine.constants import BLOCK_STONE, MOB_AI_FLEE
from warpcraft.engine.mobs.step_kernels import capture_mob_tick_kernel, step_mobs_kernel
from warpcraft.engine.player_position import set_player_position
from warpcraft.engine.source_world import SourceWorld, SpawnPose
from warpcraft.engine.system_list import invalidate_graph_capture
from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.diamond import create_diamond_env
from warpcraft.env.globo import GloboConfig, create_globo


def _read_actor_trace(environment):
    mobs = environment._mob_runtime.mobs
    active = mobs.alive != 0
    return {
        "alive": active.clone(),
        **{name: getattr(mobs, name)[active].clone() for name in (
            "pos", "vel", "yaw", "target_yaw", "species_id", "ai_state",
            "ai_timer", "attack_timer", "hp", "energy", "age", "on_ground",
        )},
        "player": environment.player.pos.clone(),
        "health": environment.player.health.clone(),
        "rgba": environment.frame.rgba.clone(),
        "depth": environment.frame.depth.clone(),
    }


def test_interacting_actors_repeat_across_schedules_capture_and_recentering(execution_mode, request, monkeypatch):
    voxels = np.zeros((128, 64, 32), dtype=np.uint8)
    voxels[:, :, :8] = BLOCK_STONE
    actors = [(30, 34, 9), (34, 34, 15), (33, 37, 10), (28, 37, 7), (29, 40, 7)]
    source = SourceWorld(voxels, spawn=SpawnPose(32.5, 26.5, 8.0), metadata={
        "mob_positions": [{"sx": x, "sy": y, "sz": 8, "species_id": species}
                          for x, y, species in actors],
    })
    environment = create_diamond_env(
        source_world=source, world_gen_mode=WorldGenMode.PROVIDED,
        world_shape=(32, 32, 32), spawn_xy_jitter_radius=0,
        num_worlds=request.config.getoption("--actor-worlds"), auto_reset=False,
        exec_mode=execution_mode, render_width=16, render_height=16,
    )
    runtime = environment._mob_runtime
    runtime._hostile_slot_count = 0
    # Cows exercise the independent flock query; sheep/chickens flee a wolf.
    wp.to_torch(runtime._species_table.friend_mask)[7] = 1 << 7
    wp.to_torch(runtime._species_table.predator_mask)[7] = 0
    wp.to_torch(runtime._species_table.flock_min_dist_sq)[7] = 1.0
    wp.to_torch(runtime._species_table.flock_chance_per_second)[7] = 100.0
    original_step = runtime.step
    original_launch = wp.launch
    schedules = [(256, runtime._mob_step_max_blocks, False)]
    if execution_mode == 1:
        schedules += [(64, 4, False), (128, 1, True), (256, 0, True)]
    expected = None
    try:
        for block_dim, max_blocks, captured in schedules:
            def launch(kernel, *args, **kwargs):
                if kernel in (capture_mob_tick_kernel, step_mobs_kernel):
                    kwargs["block_dim"] = block_dim
                    kwargs["max_blocks"] = max_blocks
                return original_launch(kernel, *args, **kwargs)

            with monkeypatch.context() as context:
                context.setattr(wp, "launch", launch)
                for _ in range(10):
                    runtime.step = original_step
                    environment.use_graph_capture = captured
                    invalidate_graph_capture(environment)
                    environment.reset()
                    environment.episode.action.zero_()
                    for _ in range(3):
                        environment.step()
                        environment.render(force=True)
                    assert bool((runtime.mobs.ai_state == MOB_AI_FLEE).any())
                    if captured:
                        with wp.ScopedCapture(device=environment.device) as capture:
                            original_step()
                        runtime.step = lambda: wp.capture_launch(capture.graph)
                    trace = []
                    for tick in range(8):
                        if tick in (2, 4):
                            x = 80.5 if tick == 2 else 32.5
                            set_player_position(environment, pos=(x, 26.5, 8.0))
                        environment.step()
                        environment.render(force=True)
                        if tick in (0, 3, 7):
                            trace.append(_read_actor_trace(environment))
                    if expected is None:
                        expected = trace
                    else:
                        for actual, reference in zip(trace, expected, strict=True):
                            for name in actual:
                                assert torch.equal(actual[name], reference[name]), (block_dim, max_blocks, captured, name)
    finally:
        runtime.step = original_step
        environment.close()


def test_simultaneous_births_use_stable_slots_and_respect_capacity(execution_mode, request, monkeypatch):
    environment = create_globo(
        GloboConfig(world_seed=7, world_size=(32, 32, 32), world_shape=(32, 32, 32),
                    seed_mode=WorldGenMode.STABLE_COMMON, weather_dynamic=False),
        num_worlds=request.config.getoption("--actor-worlds"), auto_reset=False,
        exec_mode=execution_mode, render_width=16, render_height=16,
    )
    mobs = environment.mobs
    # Two fertile mothers contend for one remaining slot. Both rolls succeed;
    # the stable compact order gives slot 2 to mother 0 in every schedule.
    environment._cached_mob_storage.max_mobs = 3
    environment._mob_render_count = 3
    wp.to_torch(environment._species_table.birth_chance_per_second)[0] = 100.0
    original_launch = wp.launch
    original_step = environment._step_mobs
    expected = None
    schedules = [(256, environment._mob_step_max_blocks, False)]
    if execution_mode == 1:
        schedules.append((64, 1, True))
    try:
        for block_dim, max_blocks, captured in schedules:
            def launch(kernel, *args, **kwargs):
                if kernel in (capture_mob_tick_kernel, step_mobs_kernel):
                    kwargs["block_dim"] = block_dim
                    kwargs["max_blocks"] = max_blocks
                return original_launch(kernel, *args, **kwargs)

            with monkeypatch.context() as context:
                context.setattr(wp, "launch", launch)
                for _ in range(10):
                    environment._step_mobs = original_step
                    environment.reset()
                    environment.world.voxels.zero_()
                    environment.world.voxels[:, :, :, :4] = BLOCK_STONE
                    environment._submerged_flora_window.zero_()
                    mobs.alive.zero_()
                    mobs.hp.zero_()
                    mobs.species_id.zero_()
                    mobs.pos.zero_()
                    mobs.vel.zero_()
                    mobs.yaw.zero_()
                    mobs.target_yaw.zero_()
                    mobs.ai_state.zero_()
                    mobs.ai_timer.fill_(2.0)
                    mobs.attack_timer.zero_()
                    mobs.energy.zero_()
                    mobs.age.zero_()
                    mobs.fuse_timer.fill_(9.0)
                    mobs.alive[:, :2] = 1
                    mobs.hp[:, :2] = 1600.0
                    mobs.energy[:, :2] = 8000.0
                    mobs.pos[:, 0] = mobs.pos.new_tensor((12.5, 16.5, 4.0))
                    mobs.pos[:, 1] = mobs.pos.new_tensor((20.5, 16.5, 4.0))
                    environment._mob_active_count.fill_(2)
                    environment._mob_home_species.zero_()
                    environment._mob_home_sx[:, :2] = environment._mob_home_sx.new_tensor((12, 20))
                    environment._mob_home_sy[:, :2] = 16
                    environment._mob_home_sz[:, :2] = 4
                    set_player_position(environment, pos=(16.5, 8.5, 4.0))
                    environment.episode.action.zero_()
                    if captured:
                        with wp.ScopedCapture(device=environment.device) as capture:
                            original_step()
                        environment._step_mobs = lambda: wp.capture_launch(capture.graph)
                    environment.step()
                    environment.render(force=True)
                    assert bool((environment._mob_active_count == 3).all())
                    assert bool((mobs.alive[:, :3] == 1).all())
                    assert bool((mobs.energy[:, 0] < mobs.energy[:, 1]).all())
                    assert torch.equal(mobs.pos[:, 2], mobs.pos.new_tensor((12.5, 16.5, 4.0)).expand(environment.num_worlds, 3))
                    assert bool((mobs.fuse_timer[:, 2] == 0.0).all())
                    for _ in range(3):
                        environment.step()
                        environment.render(force=True)
                    assert bool((environment._mob_active_count == 3).all())
                    actual = {name: getattr(mobs, name)[:, :3].clone() for name in (
                        "alive", "pos", "vel", "yaw", "target_yaw", "hp", "energy", "age", "ai_state",
                    )}
                    actual["rgba"] = environment.frame.rgba.clone()
                    actual["depth"] = environment.frame.depth.clone()
                    if expected is None:
                        expected = actual
                    else:
                        for name in actual:
                            assert torch.equal(actual[name], expected[name]), (block_dim, max_blocks, name)
    finally:
        environment._step_mobs = original_step
        environment.close()
