from __future__ import annotations

# Compare real device reset/tick pipelines with the existing CPU authoring
# oracles. Production never copies episode choices back to Python.
import math
import random

import numpy as np
import pytest
import torch

from warpcraft.engine.constants import SIMULATION_DT
from warpcraft.resources import ResourceId


@pytest.mark.parametrize('family',['memory_maze','new_memory_maze'])
@pytest.mark.parametrize('seed',[13,4294967295])
def test_device_maze_reset_matches_cpu_episode_builder_and_isolates_worlds(family,seed,execution_mode):
    if family == 'memory_maze':
        from warpcraft.env.memory_maze import create_memory_maze
        from warpcraft.env.memory_maze.env import build_memory_maze_episode
        env = create_memory_maze(maze_size=9,num_worlds=3,rand_seed=seed,exec_mode=execution_mode,
            auto_reset=False,world_shape=(32,32,16),render_width=8,render_height=8)
        oracle = lambda world,episode: build_memory_maze_episode(9,seed+world,episode,world_shape=env.window_shape)
    else:
        from warpcraft.env.new_memory_maze import create_new_memory_maze
        from warpcraft.env.new_memory_maze.env import build_memory_maze_episode
        with ResourceId('warpcraft.env.new_memory_maze','bank.npz').path() as path:
            env = create_new_memory_maze(bank_path=path,num_worlds=3,rand_seed=seed,exec_mode=execution_mode,
                auto_reset=False,render_width=8,render_height=8)
        oracle = lambda world,episode: build_memory_maze_episode(env.maze_bank,seed+world,episode,world_shape=env.window_shape)
    try:
        for _ in range(10):
            counters = env.env_state.episode_index.clone()
            sibling = env.world.voxels[1].clone()
            env.reset([0,2])
            assert torch.equal(env.world.voxels[1],sibling)
            assert env.env_state.episode_index[1] == counters[1]
            for world in (0,2):
                expected = oracle(world,int(counters[world]))
                np.testing.assert_array_equal(env.world.voxels[world].cpu().numpy(),expected.voxels)
                np.testing.assert_array_equal(env.player.pos[world].cpu().numpy(),expected.spawn_pos)
                np.testing.assert_array_equal(env.env_state.target_pos[world,:len(expected.target_positions)].cpu().numpy(),expected.target_positions)
                assert int(env.env_state.current_target[world]) == expected.current_target
                assert int(env.env_state.layout_seed[world]) == expected.maze_seed
            env.step()
            env.render(force=True)
            assert not torch.isnan(env.frame.depth).any()
    finally:
        env.close()


def test_device_climate_matches_shared_python_markov_oracle(execution_mode):
    from warpcraft.env.globo import GloboConfig,create_globo
    from warpcraft.env.globo.weather import GLOBO_WEATHERS,get_weather
    config = GloboConfig(world_seed=0,world_size=(64,64,64),world_shape=(32,32,64),
        weather_dynamic=True,weather='light_cloud',weather_change_interval_seconds=.5,
        weather_change_jitter_seconds=.2)
    env = create_globo(config,num_worlds=2,rand_seed=13,exec_mode=execution_mode,auto_reset=False,
                        render_width=8,render_height=8)
    rng = random.Random(13^0xc1a11)
    init_weather_idx = min(len(GLOBO_WEATHERS)-1, int(math.floor(len(GLOBO_WEATHERS)*rng.random())))
    walk = min(10., math.floor(21.*rng.random())-10.)
    clock,weather = 0.,GLOBO_WEATHERS[init_weather_idx]
    next_change = 1.0
    last_temp = None

    def temperature():
        days = clock/max(1e-3,config.day_length_seconds)
        seasonal = config.season_amplitude_celsius*math.sin((days-10.)/max(1e-3,config.season_year_days)*2*math.pi)+config.season_mean_celsius
        daily = -config.daily_amplitude_celsius*math.cos(2*math.pi*float(env.time_of_day[0]))
        return seasonal+daily+walk

    last_temp = temperature()

    def advance(dt):
        nonlocal clock,walk,weather,next_change,last_temp
        clock += dt
        if clock >= next_change:
            walk += min(2., math.floor(5.*rng.random())-2.)
            if abs(walk) > config.random_walk_amplitude_celsius:
                walk /= 1.04
            last_temp = temperature()
            zone = (0 if last_temp < config.temperature_freeze_threshold else
                    1 if last_temp < config.temperature_cold_threshold else
                    2 if last_temp < config.temperature_mid_threshold else 3)
            target = weather.name
            for entry in weather.chain:
                if entry[zone+1] > rng.random():
                    target = entry[0]
            weather = get_weather(target)
            next_change = clock+max(.5,config.weather_change_interval_seconds+rng.uniform(-.2,.2))
        assert env._weather_clock_seconds == pytest.approx(clock,abs=1e-12)
        assert env._random_walk_offset == pytest.approx(walk,abs=1e-12)
        assert env._active_temperature == pytest.approx(last_temp,abs=2e-5), (
            clock,float(env.time_of_day[0]),walk,env.active_weather.name,
            float(env.climate.config.day_length),float(env.climate.config.year_days))
        assert env._random_walk_offset == pytest.approx(walk,abs=1e-12)
        assert env.active_weather.name == weather.name
        assert env._weather_clock_seconds == pytest.approx(clock,abs=1e-12)

    try:
        for _ in range(10):
            env.step()
            advance(SIMULATION_DT)
            env._advance_weather_clock(.5)
            advance(.5)
            before = env.climate.clock.clone()
            env.render(force=True)
            assert torch.equal(env.climate.clock,before)
    finally:
        env.close()
