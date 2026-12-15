from __future__ import annotations

# Full-window recenter must revisit the same episode terrain and preserve
# other worlds' random streams. Reapply edits before rebuilding aux indices.
import torch
import numpy as np

from warpcraft.engine.player_position import read_player_pose, set_player_position
from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.globo import GloboConfig, create_globo


def test_random_terrain_recenter_keeps_episode_seed_and_partial_reset_streams():
    env = create_globo(GloboConfig(world_seed=3, world_size=(128, 128, 64), world_shape=(32, 32, 64),
                                    seed_mode=WorldGenMode.RANDOM, weather_dynamic=False),
                        num_worlds=2, auto_reset=False, exec_mode=0, render_width=8, render_height=8)
    try:
        for _ in range(10):
            env.reset()
            initial_pose = read_player_pose(env).pos.clone()
            original_center = initial_pose[0].clone()
            original_center[0] = env.sliding.window_origin_x[0] + env.window_x / 2
            original_center[1] = env.sliding.window_origin_y[0] + env.window_y / 2
            env.fill_worlds_from_source([0])
            initial_terrain = env.world.voxels[0].clone()
            seeds = env._terrain_seed_mix.clone()
            counters = env._terrain_episode_counter.clone()
            for target in (original_center + initial_pose.new_tensor([64., 64., 0.]), original_center):
                set_player_position(env, world_indices=[0], pos=target)
                assert torch.equal(env._terrain_seed_mix, seeds)
                assert torch.equal(env._terrain_episode_counter, counters)
                assert torch.equal(env._prev_window_origin_x, env.sliding.window_origin_x)
                assert torch.equal(env._prev_window_origin_y, env.sliding.window_origin_y)
            assert torch.equal(env.world.voxels[0], initial_terrain)
            sibling = env.world.voxels[1].clone()
            env.reset([0])
            assert int(env._terrain_episode_counter[0]) == int(counters[0]) + 1
            assert int(env._terrain_episode_counter[1]) == int(counters[1])
            assert int(env._terrain_seed_mix[1]) == int(seeds[1])
            assert torch.equal(env.world.voxels[1], sibling)
            env.episode.action.zero_()
            env.step()
            env.render(force=True)
    finally:
        env.close()


def test_dense_diamond_recenter_preserves_global_mobs_edits_and_lighting():
    from warpcraft.engine.constants import BLOCK_STONE, BLOCK_LAVA
    from warpcraft.engine.source_world import SourceWorld, SpawnPose
    from warpcraft.env.diamond import create_diamond_env
    voxels = np.zeros((128, 128, 32), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    source = SourceWorld(voxels, origin_x=100, origin_y=-200, origin_z=40,
        spawn=SpawnPose(132.5, -167.5, 44.0), metadata={
            "mob_positions": [{"sx": 134, "sy": -168, "sz": 44, "species_id": 7}]})
    env = create_diamond_env(source_world=source, world_gen_mode=WorldGenMode.PROVIDED,
        world_shape=(32, 32, 32), num_worlds=1, auto_reset=False, exec_mode=0,
        spawn_xy_jitter_radius=0, sky_light_recompute_interval=1, render_width=16, render_height=16)
    try:
        for _ in range(10):
            env.reset()
            mobs = env._mob_runtime.mobs
            assert int(mobs.alive[0, 0]) == 1
            original_origin = mobs.pos.new_tensor([float(env.sliding.window_origin_x[0]),
                                                   float(env.sliding.window_origin_y[0]), env.window_origin_z])
            original_mob = mobs.pos[0, 0].clone() + original_origin
            center = original_origin + original_origin.new_tensor([16., 16., 4.])
            env.edit_voxels([[134, -165, 44]], BLOCK_LAVA)
            set_player_position(env, pos=center + center.new_tensor([64., 64., 0.]))
            set_player_position(env, pos=center)
            assert int(mobs.alive[0, 0]) == 1
            torch.testing.assert_close(mobs.pos[0, 0] + original_origin, original_mob)
            local_x = 134 - int(env.sliding.window_origin_x[0])
            local_y = -165 - int(env.sliding.window_origin_y[0])
            assert int(env.world.voxels[0, local_x, local_y, 4]) == BLOCK_LAVA
            env.episode.action.zero_()
            env.step()
            env.render(force=True)
            assert int(env.point_light.level.max()) > 0
            assert torch.isfinite(env.player.pos).all()
    finally:
        env.close()
