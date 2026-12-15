#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from warpcraft.train.configs import (
    make_escape_room_env,
    make_many_rooms_env,
    make_memory_maze_env,
    make_ppo_train_config,
)
from warpcraft.train.jax_ppo import train_jax_ppo
from warpcraft.train.torch_ppo import train_torch_ppo


@pytest.mark.parametrize(
    "factory",
    [
        make_many_rooms_env,
        make_escape_room_env,
        make_memory_maze_env,
    ],
    ids=["many_rooms", "escape_room", "memory_maze"],
)
def test_fpv_env_wrappers_step_across_supported_envs(factory) -> None:
    env = factory(
        num_envs=4,
        exec_mode=0,
    )
    obs = env.reset()

    assert tuple(obs["image"].shape) == (4, 3, 32, 32)
    assert tuple(obs["state"].shape) == (4, 6)
    assert tuple(obs["action_history"].shape) == (4, 40)

    actions = torch.zeros((4, 2), dtype=torch.float32)
    next_obs, reward, done, extras = env.step(actions)

    assert tuple(next_obs["image"].shape) == (4, 3, 32, 32)
    assert tuple(next_obs["state"].shape) == (4, 6)
    assert tuple(reward.shape) == (4,)
    assert tuple(done.shape) == (4,)
    assert isinstance(extras, dict)
    env.close()


def test_torch_ppo_smoke_runs_one_iteration_on_many_rooms() -> None:
    metrics = train_torch_ppo(
        env_name="many_rooms",
        config=make_ppo_train_config(
            num_envs=8,
            num_steps_per_env=4,
            num_learning_epochs=1,
            num_mini_batches=2,
            max_iterations=1,
        ),
        exec_mode=0,
    )

    assert metrics["iterations_completed"] == 1
    assert metrics["total_env_steps"] == 32


def test_jax_ppo_smoke_runs_one_iteration_on_many_rooms() -> None:
    pytest.importorskip("jax")
    pytest.importorskip("flax")
    pytest.importorskip("optax")

    metrics = train_jax_ppo(
        env_name="many_rooms",
        config=make_ppo_train_config(
            num_envs=8,
            num_steps_per_env=4,
            num_learning_epochs=1,
            num_mini_batches=2,
            max_iterations=1,
        ),
        exec_mode=0,
    )

    assert metrics["iterations_completed"] == 1
    assert metrics["total_env_steps"] == 32
