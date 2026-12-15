from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from warpcraft.env.legacy_escape_room import build_legacy_escape_room_spec, create_legacy_escape_room
from warpcraft.train.configs import make_legacy_escape_room_env, make_ppo_train_config
from warpcraft.train.jax_ppo import train_jax_ppo
from warpcraft.train.torch_ppo import train_torch_ppo


def test_legacy_escape_room_spec_and_sim_match_reference_geometry() -> None:
    spec = build_legacy_escape_room_spec()

    assert tuple(int(v) for v in spec.world.voxels.shape) == (30, 10, 8)
    assert spec.escape_x <= 0.5
    assert tuple(int(v) for v in spec.spawn_xyz) == (27, 5, 1)
    assert len(spec.doors) == 3

    environment = create_legacy_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        spawn_noise=0.0,
        random_yaw=False,
    )

    assert not hasattr(environment, "task_name")
    assert environment.env_name == "legacy_escape_room"
    assert environment.window_shape == (30, 10, 8)
    # Proximity doors: no per-door tensor state tracked.
    assert torch.allclose(environment.player.pos[0], torch.tensor([27.0, 5.0, 1.0], dtype=torch.float32))
    assert float(environment.player.yaw[0].item()) == pytest.approx(-torch.pi / 2, abs=1.0e-5)


def test_legacy_escape_room_public_surface_comes_before_import_plumbing() -> None:
    source = (ROOT / "warpcraft" / "env" / "legacy_escape_room" / "env.py").read_text()

    assert source.index("def create_legacy_escape_room(") < source.index("\nimport warpcraft.engine.runtime_api as engine")


def test_legacy_escape_room_fpv_env_matches_genesis_observation_contract() -> None:
    env = make_legacy_escape_room_env(
        num_envs=4,
        exec_mode=0,
        spawn_noise=0.0,
        random_yaw=False,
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


def test_torch_ppo_smoke_runs_one_iteration_on_legacy_escape_room() -> None:
    metrics = train_torch_ppo(
        env_name="legacy_escape_room",
        config=make_ppo_train_config(
            num_envs=8,
            num_steps_per_env=4,
            num_learning_epochs=1,
            num_mini_batches=2,
            max_iterations=1,
        ),
        exec_mode=0,
        spawn_noise=0.0,
        random_yaw=False,
    )

    assert metrics["iterations_completed"] == 1
    assert metrics["total_env_steps"] == 32


def test_jax_ppo_smoke_runs_one_iteration_on_legacy_escape_room() -> None:
    pytest.importorskip("jax")

    metrics = train_jax_ppo(
        env_name="legacy_escape_room",
        config=make_ppo_train_config(
            num_envs=8,
            num_steps_per_env=4,
            num_learning_epochs=1,
            num_mini_batches=2,
            max_iterations=1,
        ),
        exec_mode=0,
        spawn_noise=0.0,
        random_yaw=False,
    )

    assert metrics["iterations_completed"] == 1
    assert metrics["total_env_steps"] == 32


def test_opening_a_door_pays_the_door_reward_in_the_legacy_rl_env() -> None:
    # The door term read a stub that always returned zero, so the legacy
    # lane never rewarded a door. From (23.5, 5.5), clear of the push
    # blocks, walking -x reaches the first door's 1.5-block opening range;
    # with a constant action every other term is the same each step, so that
    # step pays exactly the door scale more.
    from warpcraft.engine.player_position import set_player_position
    env = make_legacy_escape_room_env(num_envs=1, exec_mode=0, spawn_noise=0.0, random_yaw=False)
    try:
        env.reset()
        set_player_position(env.environment, pos=(23.5, 5.5, 1.0), yaw=-torch.pi / 2)
        forward = torch.tensor([[1.0, 0.0]])
        rewards = []
        opened_at = None
        for step in range(200):
            _, reward, done, _ = env.step(forward)
            rewards.append(float(reward[0]))
            if int(env.environment.door_opened_this_step[0]) == 1:
                opened_at = step
                break
            assert not bool(done[0])
        assert opened_at is not None and opened_at > 1, "walking forward never opened the first door"
        assert rewards[opened_at] - rewards[opened_at - 1] == pytest.approx(env.cfg.reward_scales["door_opened"])
    finally:
        env.close()
