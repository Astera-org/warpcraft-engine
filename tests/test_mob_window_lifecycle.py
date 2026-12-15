from __future__ import annotations

# Drive the shared mob window mechanics through Diamond's real lifecycle.
# Species policy still decides suspension versus death; the shared engine
# bookkeeping must preserve killed slots while passive mobs leave and reenter.
import numpy as np
import pytest
import torch

from warpcraft.engine.player_position import set_player_position
from warpcraft.engine.source_world import SourceWorld, SpawnPose
from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.diamond import create_diamond_env


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))])
def test_passive_mobs_suspend_reenter_and_keep_dead_slots_dead(exec_mode):
    voxels = np.zeros((64, 64, 32), dtype=np.uint8)
    voxels[:, :, :20] = 3
    source = SourceWorld(voxels, spawn=SpawnPose(32.5, 32.5, 20.0), metadata={
        "mob_positions": [
            {"sx": 32, "sy": 35, "sz": 20, "species_id": 7},
            {"sx": 8, "sy": 12, "sz": 20, "species_id": 7},
            {"sx": 32, "sy": 36, "sz": 20, "species_id": 7},
        ],
    })
    environment = create_diamond_env(
        world_gen_mode=WorldGenMode.PROVIDED, source_world=source,
        world_shape=(32, 32, 32), spawn_xy_jitter_radius=0,
        num_worlds=1, auto_reset=False, exec_mode=exec_mode,
        render_width=16, render_height=16,
    )
    try:
        runtime = environment._mob_runtime
        for _ in range(10):
            environment.reset()
            runtime.mobs.hp[0, 2] = 0.0
            runtime.mobs.alive[0, 2] = 0
            environment.step()
            assert runtime.mobs.alive[0, :3].tolist() == [1, 0, 0]
            set_player_position(environment, pos=(8.5, 12.5, 20.0))
            environment.step()
            assert runtime.mobs.alive[0, :3].tolist() == [0, 1, 0]
            set_player_position(environment, pos=(32.5, 32.5, 20.0))
            environment.step()
            environment.render()
            assert runtime.mobs.alive[0, :3].tolist() == [1, 0, 0]
            assert int(runtime._mob_in_window_count[0]) == 1
            assert int(runtime._mob_in_window_indices[0, 0]) == 0
            assert int(environment.frame.rgba[..., :3].max()) > 0
    finally:
        environment.close()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))])
def test_a_mob_entering_one_world_leaves_other_worlds_mobs_moving(exec_mode):
    # Activation used to clear velocity with `activate.any()`, a single flag
    # over the whole pool: one mob entering the window in any world stopped
    # every mob in every world.
    voxels = np.zeros((64, 64, 32), dtype=np.uint8)
    voxels[:, :, :20] = 3
    source = SourceWorld(voxels, spawn=SpawnPose(32.5, 32.5, 20.0), metadata={
        "mob_positions": [
            {"sx": 32, "sy": 35, "sz": 20, "species_id": 7},
            {"sx": 8, "sy": 12, "sz": 20, "species_id": 7},
        ],
    })
    environment = create_diamond_env(
        world_gen_mode=WorldGenMode.PROVIDED, source_world=source,
        world_shape=(32, 32, 32), spawn_xy_jitter_radius=0,
        num_worlds=2, auto_reset=False, exec_mode=exec_mode,
        render_width=16, render_height=16,
    )
    try:
        runtime = environment._mob_runtime
        environment.step()
        assert runtime.mobs.alive[:, :2].tolist() == [[1, 0], [1, 0]]
        moving = runtime.mobs.vel.new_tensor([0.75, -0.5, 0.0])
        runtime.mobs.vel[1, 0] = moving
        set_player_position(environment, pos=(8.5, 12.5, 20.0), world_indices=[0])
        assert int(runtime.mobs.alive[0, 1]) == 1, "the far mob did not enter world 0's window"
        assert torch.equal(runtime.mobs.vel[0, 1], torch.zeros_like(moving))
        assert torch.equal(runtime.mobs.vel[1, 0], moving)
    finally:
        environment.close()
