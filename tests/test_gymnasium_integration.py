from __future__ import annotations

# Exercise the public Gymnasium boundary with live simulations and Gymnasium's
# own checker/wrappers. The tensor FPV interface remains independently usable.
from functools import partial

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from gymnasium.vector import AutoresetMode
import numpy as np
import pytest
import torch

from warpcraft.env.new_memory_maze.bank import save_memory_maze_bank
from warpcraft.train.envs import make_legacy_escape_room_env
from warpcraft.train.gymnasium_wrapper import WarpCraftGymnasiumEnv, WarpCraftVectorEnv
from warpcraft.utils.generate_new_memory_maze_bank import build_bank_array


@pytest.mark.parametrize("env_name",["escape_room","legacy_escape_room","many_rooms","memory_maze","new_memory_maze","diamond","globo"])
def test_single_env_spaces_config_seed_and_final_observation(env_name,tmp_path):
    kwargs = {}
    if env_name == "new_memory_maze":
        bank = tmp_path/"bank.npz"
        save_memory_maze_bank(bank,build_bank_array(3,seed=8))
        kwargs["bank_path"] = bank
    env = WarpCraftGymnasiumEnv(env_name,exec_mode=0,render_width=16,render_height=24,
                               max_episode_steps=1,**kwargs)
    try:
        action = env.action_space.sample()
        first = None
        for _ in range(10):
            obs,_ = env.reset(seed=17)
            assert env.observation_space.contains(obs)
            assert obs["image"].shape == (3,24,16)
            assert "action_history" in obs
            assert env.environment.max_episode_steps == 1
            if first is None:
                first = obs
            else:
                for key in obs:
                    np.testing.assert_array_equal(obs[key],first[key])
            obs,reward,terminated,truncated,_ = env.step(action)
            assert env.observation_space.contains(obs)
            assert isinstance(reward,float)
            assert terminated or truncated
            np.testing.assert_array_equal(env.render(),(obs["image"].transpose(1,2,0)*255).round().astype(np.uint8))
            if env_name not in ("diamond","globo"):
                # A discrete table's sampled action can be the all-zero noop.
                assert np.any(obs["action_history"] != 0)
            with pytest.raises(gym.error.ResetNeeded):
                env.step(action)
            original_reset = env._fpv.reset
            def unexpected_reset():
                raise AssertionError("single-env reset must reuse the FPV autoreset observation")
            env._fpv.reset = unexpected_reset
            reset_obs,_ = env.reset()
            env._fpv.reset = original_reset
            assert env.observation_space.contains(reset_obs)
            assert np.all(reset_obs["action_history"] == 0)
        assert env.render().shape == (24,16,3)
    finally:
        env.close()


def test_gymnasium_checker_and_standard_vector_wrapper():
    factory = partial(WarpCraftGymnasiumEnv,"escape_room",exec_mode=0,
                      render_width=16,render_height=24,max_episode_steps=3)
    env = factory()
    try:
        check_env(env)
    finally:
        env.close()
    vector = gym.vector.SyncVectorEnv([factory,factory])
    try:
        obs,_ = vector.reset(seed=23)
        assert vector.observation_space.contains(obs)
        for _ in range(10):
            obs,reward,terminated,truncated,_ = vector.step(vector.action_space.sample())
            assert vector.observation_space.contains(obs)
            assert reward.shape == terminated.shape == truncated.shape == (2,)
    finally:
        vector.close()


@pytest.mark.parametrize("env_name",["escape_room","diamond","globo"])
def test_batched_vector_spaces_masks_and_final_frames(env_name):
    env = WarpCraftVectorEnv(env_name,num_envs=3,exec_mode=0,
        render_width=16,render_height=24,max_episode_steps=2)
    try:
        assert isinstance(env,gym.vector.VectorEnv)
        assert env.metadata["autoreset_mode"] == AutoresetMode.SAME_STEP
        for _ in range(10):
            obs,_ = env.reset(seed=7)
            assert env.observation_space.contains(obs)
            env.environment.player.step_count[0] = 1
            if env_name == "escape_room":
                env.environment.player.pos[1] = env.environment.player.pos.new_tensor([-1.,32.,8.])
            action = env.action_space.sample()
            obs,reward,terminated,truncated,infos = env.step(action)
            assert env.observation_space.contains(obs)
            assert reward.dtype == np.float32
            assert terminated.dtype == truncated.dtype == np.bool_
            done = terminated | truncated
            assert truncated[0]
            assert not done[2]
            if env_name == "escape_room":
                assert terminated[1]
            np.testing.assert_array_equal(infos["_final_obs"],done)
            np.testing.assert_array_equal(infos["_final_info"],done)
            for world in np.flatnonzero(done):
                assert env.single_observation_space.contains(infos["final_obs"][world])
                assert np.all(obs["action_history"][world] == 0)
            obs,_,_,_,_ = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs)
    finally:
        env.close()
    assert env.closed


def test_vector_reset_takes_the_per_world_seed_list_and_render_returns_one_frame_per_world():
    # Gymnasium's VectorEnv contract: reset(seed=[...]) gives each world a seed
    # (an int s expands to [s, s+1, ...]), and render() returns a tuple of
    # frames rather than one batched array.
    env = WarpCraftVectorEnv("escape_room",num_envs=3,exec_mode=0,render_width=16,
                             render_height=24,max_episode_steps=4,render_mode="rgb_array")
    try:
        for _ in range(10):
            by_int,_ = env.reset(seed=5)
            by_list,_ = env.reset(seed=[5,6,7])
            for key in by_int:
                np.testing.assert_array_equal(by_list[key],by_int[key])
            frames = env.render()
            assert isinstance(frames,tuple) and len(frames) == 3
            for world,frame in enumerate(frames):
                assert frame.shape == (24,16,3) and frame.dtype == np.uint8
                np.testing.assert_array_equal(
                    frame,(by_list["image"][world].transpose(1,2,0)*255).round().astype(np.uint8))
            # All None means unseeded: the existing simulation continues.
            continued,_ = env.reset(seed=[None,None,None])
            for key in by_list:
                np.testing.assert_array_equal(continued[key],by_list[key])
            with pytest.raises(ValueError,match="one simulation seed"):
                env.reset(seed=[0,0,0])
            with pytest.raises(ValueError,match="one simulation seed"):
                env.reset(seed=[5,None,7])
    finally:
        env.close()


def test_reused_factory_configs_do_not_share_reward_tuning():
    envs = [make_legacy_escape_room_env(num_envs=1,exec_mode=0,spawn_noise=0,random_yaw=False)
            for _ in range(2)]
    try:
        envs[0].cfg.reward_scales["alive"] = -0.75
        for _ in range(10):
            rewards = []
            for env in envs:
                env.reset()
                _,reward,_,_ = env.step(torch.zeros((1,2)))
                rewards.append(float(reward[0]))
            assert rewards[0] == pytest.approx(-0.75)
            assert rewards[1] == pytest.approx(-0.01)
    finally:
        for env in envs:
            env.close()
