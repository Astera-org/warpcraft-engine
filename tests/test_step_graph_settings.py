from __future__ import annotations

# Settings changed after a CUDA step graph was recorded.
#
# On CUDA, Diamond records its step systems into a graph on the second step
# and replays it after that. The graph bakes in every scalar the step inputs
# pass by value, so the movement settings and the episode limit (both of
# which the web viewer changes live) and Diamond's day length kept their
# recorded values. Each change must take effect on the next step.
from dataclasses import replace

import pytest
import torch

from warpcraft.engine.contracts import ActionChannel, LocomotionAction
from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.diamond import create_diamond_env

EXEC_MODES = [0, pytest.param(1, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))]


def _replaying_diamond(exec_mode: int):
    env = create_diamond_env(world_gen_mode=WorldGenMode.STABLE_COMMON, world_seed=0, world_size=(64, 64, 64),
                             world_shape=(64, 64, 64), num_worlds=1, exec_mode=exec_mode, auto_reset=False,
                             spawn_xy_jitter_radius=0, render_width=8, render_height=8, max_episode_steps=1000)
    env.episode.action.zero_()
    for _ in range(4):  # warm-up, record, then replays
        env.step()
    if exec_mode == 1:
        assert env._systems_capture_state["graph"] is not None
    return env


@pytest.mark.parametrize("exec_mode", EXEC_MODES, ids=["cpu", "cuda"])
def test_an_episode_limit_set_after_recording_ends_the_episode(exec_mode):
    env = _replaying_diamond(exec_mode)
    try:
        env.max_episode_steps = int(env.player.step_count[0]) + 1
        env.step()
        assert bool(env.episode.done[0])
        assert bool(env.episode.time_limit[0])
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", EXEC_MODES, ids=["cpu", "cuda"])
def test_movement_replaced_after_recording_moves_the_player(exec_mode):
    env = _replaying_diamond(exec_mode)
    try:
        env.movement = replace(env.movement, move_speed=0.0, move_inertia_enabled=False)
        start = env.player.pos[0].clone()
        env.episode.action[0, int(ActionChannel.LOCOMOTION)] = int(LocomotionAction.FORWARD)
        for _ in range(5):
            env.step()
        assert torch.equal(env.player.pos[0, :2], start[:2])
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", EXEC_MODES, ids=["cpu", "cuda"])
def test_a_day_length_set_after_recording_sets_the_clock_speed(exec_mode):
    env = _replaying_diamond(exec_mode)
    try:
        before = float(env.time_of_day[0])
        env.step()
        default_advance = float(env.time_of_day[0]) - before
        env.day_length_steps = 100
        before = float(env.time_of_day[0])
        env.step()
        assert float(env.time_of_day[0]) - before == pytest.approx(1.0 / 100, rel=1e-3)
        assert default_advance < 1.0 / 1000
    finally:
        env.close()


def test_a_globo_day_length_set_after_construction_sets_the_clock_speed():
    # Globo builds its rules component once; the day length the viewer sets
    # afterwards never reached the step, which kept the configured day.
    from warpcraft.env.globo import GloboConfig, create_globo

    env = create_globo(GloboConfig(world_seed=6, world_size=(128, 128, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False),
                       num_worlds=1, exec_mode=0, auto_reset=False, render_width=8, render_height=8)
    try:
        env.episode.action.zero_()
        env.day_length_steps = 100
        before = float(env.time_of_day[0])
        env.step()
        assert float(env.time_of_day[0]) - before == pytest.approx(1.0 / 100, rel=1e-3)
    finally:
        env.close()


def test_a_globo_survival_tick_set_after_construction_drives_the_step():
    # The web viewer makes Globo's survival tick once a second; the rules
    # component kept the configured once-a-minute tick, so hunger stood still.
    from warpcraft.env.globo import GloboConfig, create_globo

    env = create_globo(GloboConfig(world_seed=6, world_size=(128, 128, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False),
                       num_worlds=1, exec_mode=0, auto_reset=False, render_width=8, render_height=8)
    try:
        env.episode.action.zero_()
        env.survival_step_seconds = 1.0
        env.survival_tick_interval = 1
        for _ in range(3):
            before = float(env.player.hunger[0])
            env.step()
            assert float(env.player.hunger[0]) < before
    finally:
        env.close()


def test_an_unlimited_globo_episode_does_not_time_out():
    # max_episode_steps = 0 means no limit, but Globo's step ended every
    # episode on its first step.
    from warpcraft.env.globo import GloboConfig, create_globo

    env = create_globo(GloboConfig(world_seed=6, world_size=(128, 128, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False, max_episode_steps=0),
                       num_worlds=1, exec_mode=0, auto_reset=False, render_width=8, render_height=8)
    try:
        env.episode.action.zero_()
        for _ in range(5):
            env.step()
            assert int(env.episode.done[0]) == 0
            assert int(env.episode.time_limit[0]) == 0
    finally:
        env.close()
