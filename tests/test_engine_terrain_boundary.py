from __future__ import annotations

# Exercise terrain ownership through actual simulation and rendering. A
# presentation switch must never change the generated world, and palette
# defaults must not discover assets beside the caller's working directory.
import numpy as np
from PIL import Image
import pytest
import torch

from benchmarks.profile_globo_step_phases import install_phase_timers
import warpcraft.engine.runtime_api as runtime
from warpcraft.engine.contracts import ActionStep, LocomotionAction
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.source_world import SourceWorld
from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.diamond import create_diamond_env
from warpcraft.env.globo import GloboConfig, create_globo


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))])
def test_streaming_terrain_and_resets_are_independent_of_cave_lighting(exec_mode):
    environments = [
        create_diamond_env(
            world_seed=11, world_gen_mode=WorldGenMode.STABLE_COMMON,
            world_size=(128, 128, 64), world_shape=(32, 32, 64),
            enable_cave_lighting=enabled, spawn_xy_jitter_radius=0,
            num_worlds=2, auto_reset=False, exec_mode=exec_mode,
            render_width=8, render_height=8,
        )
        for enabled in (True, False)
    ]
    try:
        for _ in range(10):
            for environment in environments:
                environment.reset()
            assert torch.equal(environments[0].world.voxels, environments[1].world.voxels)
            for axis in (0, 1, 0, 1):
                for environment in environments:
                    environment.player.pos[:, axis] = environment.window_shape[axis] // 2 + 4
                    environment.episode.action.zero_()
                    environment.step()
                    environment.render()
                left, right = environments
                assert torch.equal(left.sliding.window_origin_x, right.sliding.window_origin_x)
                assert torch.equal(left.sliding.window_origin_y, right.sliding.window_origin_y)
                assert torch.equal(left.world.voxels, right.world.voxels)
                assert torch.equal(left.player.pos, right.player.pos)
            # Reset one world after both have moved. Its sibling retains its
            # terrain, and both provider modes rebuild the same reset window.
            sibling = environments[0].world.voxels[1].clone()
            for environment in environments:
                environment.reset([0])
                environment.step()
                environment.render()
            assert torch.equal(environments[0].world.voxels[1], sibling)
            assert torch.equal(environments[0].world.voxels, environments[1].world.voxels)
    finally:
        for environment in environments:
            environment.close()


def test_engine_palette_render_does_not_depend_on_neighboring_checkout(tmp_path, monkeypatch):
    voxels = np.zeros((16, 16, 16), dtype=np.uint8)
    voxels[:, :, :2] = 2
    worlds = []
    try:
        for with_neighbor in (False, True):
            if with_neighbor:
                textures = tmp_path / "neighbor-checkout/boad/mods/main/textures"
                textures.mkdir(parents=True)
                Image.fromarray(np.full((16, 16, 4), (255, 0, 255, 255), dtype=np.uint8)).save(textures / "default_dirt.png")
                cwd = tmp_path / "consumer"
                cwd.mkdir()
                monkeypatch.chdir(cwd)
            world = create_world(source_world=SourceWorld(voxels), world_shape=voxels.shape,
                                 num_worlds=1, exec_mode=0, auto_reset=False,
                                 render_width=16, render_height=16)
            worlds.append(world)
            for _ in range(3):
                world.step(ActionStep(locomotion=LocomotionAction.FORWARD))
            world.render()
        assert torch.equal(worlds[0].player.pos, worlds[1].player.pos)
        assert torch.equal(worlds[0].frame.rgba, worlds[1].frame.rgba)
        torch.testing.assert_close(worlds[0].frame.depth, worlds[1].frame.depth, atol=1e-6, rtol=1e-6)
    finally:
        for world in worlds:
            world.close()


def test_globo_profiler_hooks_preserve_resets_slides_and_rendering(monkeypatch):
    # Exercise the benchmark's actual instrumentation without a performance
    # loop. Restore its global engine wrapper when this integration test ends.
    monkeypatch.setattr(runtime, "step_world", runtime.step_world)
    config = GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(32, 32, 64),
                         weather="clear", weather_dynamic=False)
    environments = [create_globo(config, num_worlds=2, auto_reset=False, exec_mode=0,
                                  render_width=8, render_height=8) for _ in range(2)]
    reference, profiled = environments
    phase_seconds, counters = install_phase_timers(profiled, lambda: None)
    try:
        for iteration in range(10):
            for env in environments:
                env.reset()
                origin = env.sliding.window_origin_x.clone()
                env.player.pos[:, 0] = env.window_x // 2 + 4
                env.player.pos[:, 1] = env.window_y // 2
                env.episode.action.zero_()
                env.step()
                env.render(force=True)
                assert torch.all(env.sliding.window_origin_x > origin)
                env.reset([0])
                env.player.pos[:, :2] = env.window_x // 2
                env.episode.action.zero_()
                env.step()
                env.render(force=True)
            assert counters == {"reset_calls": 2 * (iteration + 1), "worlds_reset": 3 * (iteration + 1),
                                "slide_calls": iteration + 1, "worlds_slid": 2 * (iteration + 1)}
            assert torch.equal(reference.world.voxels, profiled.world.voxels)
            assert torch.equal(reference.player.pos, profiled.player.pos)
            assert torch.equal(reference.frame.rgba, profiled.frame.rgba)
            torch.testing.assert_close(reference.frame.depth, profiled.frame.depth, atol=1e-6, rtol=1e-6)
        assert {"engine_step", "reset_gen", "slide_refill", "maintain_mobs", "step_mobs", "render"} <= phase_seconds.keys()
    finally:
        for env in environments:
            env.close()
