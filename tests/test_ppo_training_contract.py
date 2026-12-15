from __future__ import annotations

from pathlib import Path
import re
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from warpcraft.engine.constants import BLOCK_CRAFTING_TABLE
from warpcraft.train.configs import make_ppo_train_config
from warpcraft.train.envs import (
    _diamond_curriculum_done_mask,
    _diamond_workstation_done_mask,
)
from warpcraft.train.jax_ppo import _compute_gae_jax, _parse_args as parse_jax_ppo_args, train_jax_ppo
from warpcraft.train.torch_ppo import _compute_gae, _parse_args as parse_torch_ppo_args, train_torch_ppo


def test_torch_gae_uses_timeout_bootstrap_value_instead_of_post_reset_value() -> None:
    config = make_ppo_train_config(num_steps_per_env=2, gamma=1.0, lam=0.0)
    rollout = {
        "reward": torch.tensor([[0.0], [0.0]], dtype=torch.float32),
        "done": torch.tensor([[1.0], [1.0]], dtype=torch.float32),
        "time_out": torch.tensor([[1.0], [0.0]], dtype=torch.float32),
        "value": torch.tensor([[0.0], [100.0]], dtype=torch.float32),
        "timeout_bootstrap_value": torch.tensor([[7.0], [0.0]], dtype=torch.float32),
        "next_value": torch.tensor([0.0], dtype=torch.float32),
    }

    advantages, returns = _compute_gae(rollout, config)

    assert float(returns[0, 0].item()) == pytest.approx(7.0)
    assert tuple(int(v) for v in advantages.shape) == (2, 1)


def test_jax_gae_uses_timeout_bootstrap_value_instead_of_post_reset_value() -> None:
    config = make_ppo_train_config(num_steps_per_env=2, gamma=1.0, lam=0.0)
    rollout = {
        "reward": np.array([[0.0], [0.0]], dtype=np.float32),
        "done": np.array([[1.0], [1.0]], dtype=np.float32),
        "time_out": np.array([[1.0], [0.0]], dtype=np.float32),
        "value": np.array([[0.0], [100.0]], dtype=np.float32),
        "timeout_bootstrap_value": np.array([[7.0], [0.0]], dtype=np.float32),
        "next_value": np.array([0.0], dtype=np.float32),
    }

    advantages, returns = _compute_gae_jax(rollout, config)

    assert float(returns[0, 0]) == pytest.approx(7.0)
    assert tuple(int(v) for v in advantages.shape) == (2, 1)


def test_train_jax_ppo_advances_rollout_rng_between_iterations(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("jax")

    seen_rng: list[tuple[int, int]] = []

    class FakeEnv:
        device = torch.device("cpu")

        def reset_jax(self):
            pytest.importorskip("jax")
            jnp = pytest.importorskip("jax.numpy")
            return {
                "image": jnp.zeros((1, 3, 32, 32), dtype=jnp.float32),
                "state": jnp.zeros((1, 6), dtype=jnp.float32),
            }

        def close(self) -> None:
            return None

    def fake_collect(env, params, apply_model, rng, obs, config, gaussian_log_prob):
        seen_rng.append(tuple(int(v) for v in np.asarray(rng)))
        rollout = {
            "image": np.zeros((1, 1, 3, 32, 32), dtype=np.float32),
            "state": np.zeros((1, 1, 6), dtype=np.float32),
            "action": np.zeros((1, 1, 2), dtype=np.float32),
            "log_prob": np.zeros((1, 1), dtype=np.float32),
        }
        return rollout, obs, rng + 1

    monkeypatch.setattr("warpcraft.train.jax_ppo.make_legacy_escape_room_env", lambda **_: FakeEnv())
    monkeypatch.setattr("warpcraft.train.jax_ppo._collect_rollout_jax", fake_collect)
    monkeypatch.setattr(
        "warpcraft.train.jax_ppo._compute_gae_jax",
        lambda rollout, config: (
            np.zeros((1, 1), dtype=np.float32),
            np.zeros((1, 1), dtype=np.float32),
        ),
    )

    metrics = train_jax_ppo(
        env_name="legacy_escape_room",
        config=make_ppo_train_config(
            num_envs=1,
            num_steps_per_env=1,
            num_learning_epochs=1,
            num_mini_batches=1,
            max_iterations=2,
        ),
        exec_mode=0,
        spawn_noise=0.0,
        random_yaw=False,
    )

    assert metrics["iterations_completed"] == 2
    assert len(seen_rng) == 2
    assert seen_rng[0] != seen_rng[1]


def test_train_torch_ppo_defaults_to_gpu_exec_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_exec_modes: list[int] = []

    class FakeEnv:
        device = torch.device("cpu")

        def reset(self):
            return {
                "image": torch.zeros((1, 3, 32, 32), dtype=torch.float32),
                "state": torch.zeros((1, 6), dtype=torch.float32),
                "action_history": torch.zeros((1, 40), dtype=torch.float32),
            }

        def close(self) -> None:
            return None

    def fake_make_env(*, exec_mode, **kwargs):
        del kwargs
        seen_exec_modes.append(int(exec_mode))
        return FakeEnv()

    monkeypatch.setattr("warpcraft.train.torch_ppo.make_legacy_escape_room_env", fake_make_env)

    metrics = train_torch_ppo(
        env_name="legacy_escape_room",
        config=make_ppo_train_config(num_envs=1, max_iterations=0),
    )

    assert metrics["iterations_completed"] == 0
    assert seen_exec_modes == [1]


def test_train_jax_ppo_defaults_to_gpu_exec_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    seen_exec_modes: list[int] = []

    class FakeEnv:
        device = torch.device("cpu")

        def reset_jax(self):
            return {
                "image": jnp.zeros((1, 3, 32, 32), dtype=jnp.float32),
                "state": jnp.zeros((1, 6), dtype=jnp.float32),
            }

        def close(self) -> None:
            return None

    def fake_make_env(*, exec_mode, **kwargs):
        del kwargs
        seen_exec_modes.append(int(exec_mode))
        return FakeEnv()

    monkeypatch.setattr("warpcraft.train.jax_ppo.make_legacy_escape_room_env", fake_make_env)

    metrics = train_jax_ppo(
        env_name="legacy_escape_room",
        config=make_ppo_train_config(num_envs=1, max_iterations=0),
    )

    assert metrics["iterations_completed"] == 0
    assert seen_exec_modes == [1]


def test_torch_ppo_cli_defaults_to_gpu_exec_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["warpcraft.train.torch_ppo", "legacy_escape_room"])

    args = parse_torch_ppo_args()

    assert args.exec_mode == 1


def test_jax_ppo_cli_defaults_to_gpu_exec_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["warpcraft.train.jax_ppo", "legacy_escape_room"])

    args = parse_jax_ppo_args()

    assert args.exec_mode == 1


def test_diamond_curriculum_done_mask_tracks_target_milestone() -> None:
    milestones = torch.tensor(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
        ],
        dtype=torch.uint8,
    )

    done = _diamond_curriculum_done_mask(milestones, target_milestone=0)

    assert done.dtype == torch.bool
    assert done.cpu().tolist() == [False, True, True]


def test_diamond_workstation_done_mask_tracks_placed_crafting_table() -> None:
    workstations = torch.zeros((3, 2, 4), dtype=torch.int32)
    workstations[1, 0, 3] = BLOCK_CRAFTING_TABLE
    workstations[2, 1, 3] = BLOCK_CRAFTING_TABLE

    done = _diamond_workstation_done_mask(
        workstations,
        target_workstation_block=BLOCK_CRAFTING_TABLE,
    )

    assert done.dtype == torch.bool
    assert done.cpu().tolist() == [False, True, True]


def test_train_torch_ppo_reports_rollout_reward_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeEnv:
        device = torch.device("cpu")

        def reset(self):
            return {
                "image": torch.zeros((1, 3, 32, 32), dtype=torch.float32),
                "state": torch.zeros((1, 6), dtype=torch.float32),
                "action_history": torch.zeros((1, 40), dtype=torch.float32),
            }

        def close(self) -> None:
            return None

    class FakeModel(torch.nn.Module):
        def __init__(self, config) -> None:
            super().__init__()
            del config
            self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

    monkeypatch.setattr("warpcraft.train.torch_ppo.make_legacy_escape_room_env", lambda **_: FakeEnv())
    monkeypatch.setattr("warpcraft.train.torch_ppo.TorchActorCritic", FakeModel)
    monkeypatch.setattr(
        "warpcraft.train.torch_ppo._collect_rollout",
        lambda env, model, obs, config, sample_fn, **_: {
            "reward": torch.tensor([[0.0], [1.0]], dtype=torch.float32),
            "done": torch.zeros((2, 1), dtype=torch.float32),
            "time_out": torch.zeros((2, 1), dtype=torch.float32),
            "target_milestone_reached": torch.tensor([[0.0], [1.0]], dtype=torch.float32),
            "value": torch.zeros((2, 1), dtype=torch.float32),
            "timeout_bootstrap_value": torch.zeros((2, 1), dtype=torch.float32),
            "next_value": torch.zeros((1,), dtype=torch.float32),
            "next_obs": obs,
        },
    )
    monkeypatch.setattr(
        "warpcraft.train.torch_ppo._compute_gae",
        lambda rollout, config: (
            torch.zeros_like(rollout["reward"]),
            torch.zeros_like(rollout["reward"]),
        ),
    )
    monkeypatch.setattr("warpcraft.train.torch_ppo._ppo_update", lambda *args, **kwargs: 1.25)

    metrics = train_torch_ppo(
        env_name="legacy_escape_room",
        config=make_ppo_train_config(
            num_envs=1,
            num_steps_per_env=2,
            num_learning_epochs=1,
            num_mini_batches=1,
            max_iterations=1,
        ),
        exec_mode=0,
        log_every=0,
    )

    assert metrics["iterations_completed"] == 1
    assert metrics["last_rollout_reward_mean"] == pytest.approx(1.0)
    assert metrics["last_positive_reward_events"] == pytest.approx(1.0)
    assert metrics["last_positive_reward_world_fraction"] == pytest.approx(1.0)
    assert metrics["last_curriculum_target_events"] == pytest.approx(1.0)
    assert metrics["last_curriculum_target_world_fraction"] == pytest.approx(1.0)
    assert metrics["last_target_milestone_events"] == pytest.approx(1.0)
    assert metrics["last_target_milestone_world_fraction"] == pytest.approx(1.0)
    assert metrics["last_loss"] == pytest.approx(1.25)


def test_torch_ppo_cli_parses_diamond_target_milestone_and_checkpoint_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "warpcraft.train.torch_ppo",
            "diamond",
            "--diamond-target-milestone",
            "3",
            "--load-checkpoint",
            "/tmp/in.pt",
            "--save-checkpoint",
            "/tmp/out.pt",
            "--save-best-checkpoint",
            "/tmp/best.pt",
            "--diamond-world-seed",
            "123",
            "--diamond-target-workstation",
            "crafting_table",
        ],
    )

    args = parse_torch_ppo_args()

    assert args.diamond_target_milestone == 3
    assert args.load_checkpoint == "/tmp/in.pt"
    assert args.save_checkpoint == "/tmp/out.pt"
    assert args.save_best_checkpoint == "/tmp/best.pt"
    assert args.diamond_world_seed == 123
    assert args.diamond_target_workstation == "crafting_table"


def test_train_torch_ppo_loads_checkpoint_before_rollout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen_loaded_weights: list[float] = []
    checkpoint_path = tmp_path / "diamond_load.pt"
    torch.save({"model_state_dict": {"weight": torch.tensor([3.5], dtype=torch.float32)}}, checkpoint_path)

    class FakeEnv:
        device = torch.device("cpu")

        def reset(self):
            return {
                "image": torch.zeros((1, 3, 32, 32), dtype=torch.float32),
                "state": torch.zeros((1, 6), dtype=torch.float32),
                "action_history": torch.zeros((1, 40), dtype=torch.float32),
            }

        def close(self) -> None:
            return None

    class FakeModel(torch.nn.Module):
        def __init__(self, config) -> None:
            super().__init__()
            del config
            self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

        def load_state_dict(self, state_dict, strict: bool = True):
            result = super().load_state_dict(state_dict, strict=strict)
            seen_loaded_weights.append(float(self.weight.item()))
            return result

    monkeypatch.setattr("warpcraft.train.torch_ppo.make_legacy_escape_room_env", lambda **_: FakeEnv())
    monkeypatch.setattr("warpcraft.train.torch_ppo.TorchActorCritic", FakeModel)
    monkeypatch.setattr("warpcraft.train.torch_ppo.TorchActorCriticSingleTrunk", FakeModel)

    metrics = train_torch_ppo(
        env_name="legacy_escape_room",
        config=make_ppo_train_config(num_envs=1, max_iterations=0),
        exec_mode=0,
        load_checkpoint_path=checkpoint_path,
    )

    assert metrics["iterations_completed"] == 0
    assert seen_loaded_weights == [3.5]


def test_train_torch_ppo_saves_checkpoint_after_training(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "diamond_save.pt"

    class FakeEnv:
        device = torch.device("cpu")

        def reset(self):
            return {
                "image": torch.zeros((1, 3, 32, 32), dtype=torch.float32),
                "state": torch.zeros((1, 6), dtype=torch.float32),
                "action_history": torch.zeros((1, 40), dtype=torch.float32),
            }

        def close(self) -> None:
            return None

    class FakeModel(torch.nn.Module):
        def __init__(self, config) -> None:
            super().__init__()
            del config
            self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def fake_collect_rollout(env, model, obs, config, sample_fn, **_):
        del env, model, config, sample_fn
        return {
            "reward": torch.zeros((1, 1), dtype=torch.float32),
            "done": torch.zeros((1, 1), dtype=torch.float32),
            "time_out": torch.zeros((1, 1), dtype=torch.float32),
            "target_milestone_reached": torch.zeros((1, 1), dtype=torch.float32),
            "value": torch.zeros((1, 1), dtype=torch.float32),
            "timeout_bootstrap_value": torch.zeros((1, 1), dtype=torch.float32),
            "next_value": torch.zeros((1,), dtype=torch.float32),
            "next_obs": obs,
        }

    def fake_ppo_update(model, optimizer, rollout, advantages, returns, config, *, is_multidiscrete, is_flat_discrete):
        del optimizer, rollout, advantages, returns, config, is_multidiscrete, is_flat_discrete
        with torch.no_grad():
            model.weight.fill_(2.25)
        return 0.0

    monkeypatch.setattr("warpcraft.train.torch_ppo.make_legacy_escape_room_env", lambda **_: FakeEnv())
    monkeypatch.setattr("warpcraft.train.torch_ppo.TorchActorCritic", FakeModel)
    monkeypatch.setattr("warpcraft.train.torch_ppo.TorchActorCriticSingleTrunk", FakeModel)
    monkeypatch.setattr("warpcraft.train.torch_ppo._collect_rollout", fake_collect_rollout)
    monkeypatch.setattr(
        "warpcraft.train.torch_ppo._compute_gae",
        lambda rollout, config: (
            torch.zeros_like(rollout["reward"]),
            torch.zeros_like(rollout["reward"]),
        ),
    )
    monkeypatch.setattr("warpcraft.train.torch_ppo._ppo_update", fake_ppo_update)

    metrics = train_torch_ppo(
        env_name="legacy_escape_room",
        config=make_ppo_train_config(
            num_envs=1,
            num_steps_per_env=1,
            num_learning_epochs=1,
            num_mini_batches=1,
            max_iterations=1,
        ),
        exec_mode=0,
        log_every=0,
        save_checkpoint_path=checkpoint_path,
    )

    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    assert metrics["iterations_completed"] == 1
    assert float(saved["model_state_dict"]["weight"].item()) == pytest.approx(2.25)


def test_train_torch_ppo_saves_best_checkpoint_from_best_rollout_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    best_checkpoint_path = tmp_path / "diamond_best.pt"
    final_checkpoint_path = tmp_path / "diamond_final.pt"

    class FakeEnv:
        device = torch.device("cpu")

        def reset(self):
            return {
                "image": torch.zeros((1, 3, 32, 32), dtype=torch.float32),
                "state": torch.zeros((1, 6), dtype=torch.float32),
                "action_history": torch.zeros((1, 40), dtype=torch.float32),
            }

        def close(self) -> None:
            return None

    class FakeModel(torch.nn.Module):
        def __init__(self, config) -> None:
            super().__init__()
            del config
            self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def fake_collect_rollout(env, model, obs, config, sample_fn, **_):
        del env, config, sample_fn
        target = 1.0 if float(model.weight.item()) == 0.0 else 0.0
        return {
            "reward": torch.zeros((1, 1), dtype=torch.float32),
            "done": torch.zeros((1, 1), dtype=torch.float32),
            "time_out": torch.zeros((1, 1), dtype=torch.float32),
            "target_milestone_reached": torch.tensor([[target]], dtype=torch.float32),
            "value": torch.zeros((1, 1), dtype=torch.float32),
            "timeout_bootstrap_value": torch.zeros((1, 1), dtype=torch.float32),
            "next_value": torch.zeros((1,), dtype=torch.float32),
            "next_obs": obs,
        }

    def fake_ppo_update(model, optimizer, rollout, advantages, returns, config, *, is_multidiscrete, is_flat_discrete):
        del optimizer, rollout, advantages, returns, config, is_multidiscrete, is_flat_discrete
        with torch.no_grad():
            model.weight.add_(1.0)
        return 0.0

    monkeypatch.setattr("warpcraft.train.torch_ppo.make_legacy_escape_room_env", lambda **_: FakeEnv())
    monkeypatch.setattr("warpcraft.train.torch_ppo.TorchActorCritic", FakeModel)
    monkeypatch.setattr("warpcraft.train.torch_ppo.TorchActorCriticSingleTrunk", FakeModel)
    monkeypatch.setattr("warpcraft.train.torch_ppo._collect_rollout", fake_collect_rollout)
    monkeypatch.setattr(
        "warpcraft.train.torch_ppo._compute_gae",
        lambda rollout, config: (
            torch.zeros_like(rollout["reward"]),
            torch.zeros_like(rollout["reward"]),
        ),
    )
    monkeypatch.setattr("warpcraft.train.torch_ppo._ppo_update", fake_ppo_update)

    metrics = train_torch_ppo(
        env_name="legacy_escape_room",
        config=make_ppo_train_config(
            num_envs=1,
            num_steps_per_env=1,
            num_learning_epochs=1,
            num_mini_batches=1,
            max_iterations=2,
        ),
        exec_mode=0,
        log_every=0,
        save_checkpoint_path=final_checkpoint_path,
        save_best_checkpoint_path=best_checkpoint_path,
    )

    best = torch.load(best_checkpoint_path, map_location="cpu", weights_only=True)
    final = torch.load(final_checkpoint_path, map_location="cpu", weights_only=True)

    assert metrics["iterations_completed"] == 2
    assert metrics["best_iteration"] == pytest.approx(1)
    assert metrics["best_curriculum_target_events"] == pytest.approx(1.0)
    assert metrics["best_curriculum_target_world_fraction"] == pytest.approx(1.0)
    assert float(best["model_state_dict"]["weight"].item()) == pytest.approx(0.0)
    assert best["best_iteration"] == 1
    assert best["best_curriculum_target_events"] == pytest.approx(1.0)
    assert best["best_curriculum_target_world_fraction"] == pytest.approx(1.0)
    assert float(final["model_state_dict"]["weight"].item()) == pytest.approx(2.0)


@pytest.mark.parametrize("lane", ["torch_ppo", "torch_ppo_transf", "jax_ppo", "sac", "fast_ppo", "sac_batch"])
def test_trainer_clis_refuse_updates_smaller_than_their_split(lane, monkeypatch, tmp_path):
    # A PPO update splits its samples into num_mini_batches (default 2)
    # minibatches, and a FlashSAC env step adds num_envs transitions to the
    # replay ring. One env timeline, one transformer episode or one JAX
    # rollout step cannot be split in two, fast PPO's BatchNorm needs two
    # samples per minibatch, and a 2-slot ring cannot take 5 transitions;
    # each lane used to crash mid-run (a zero range() step, an empty batch or
    # a replay slice mismatch) and now refuses the configuration by name. A
    # replay smaller than one batch used to run without ever updating.
    if lane == "torch_ppo":
        from warpcraft.train.torch_ppo import main
        argv = ["torch_ppo", "legacy_escape_room", "--recurrent", "--num_envs", "1",
                "--num_steps_per_env", "4", "--max_iterations", "1", "--exec-mode", "0"]
        message = "num_mini_batches"
    elif lane == "torch_ppo_transf":
        from warpcraft.env.new_memory_maze.bank import save_memory_maze_bank
        from warpcraft.train.torch_ppo_transf import main
        from warpcraft.utils.generate_new_memory_maze_bank import build_bank_array
        bank = tmp_path / "bank.npz"
        save_memory_maze_bank(str(bank), build_bank_array(2, seed=7, maze_size=7, n_targets=2))
        argv = ["torch_ppo_transf", "--bank_path", str(bank), "--num_envs", "1",
                "--max_iterations", "1", "--exec-mode", "0", "--transformer-dim", "16",
                "--transformer-heads", "2", "--transformer-layers", "1"]
        message = "num_mini_batches"
    elif lane == "jax_ppo":
        pytest.importorskip("jax")
        from warpcraft.train.jax_ppo import main
        argv = ["jax_ppo", "legacy_escape_room", "--num_envs", "1", "--num_steps_per_env", "1",
                "--max_iterations", "1", "--exec-mode", "0"]
        message = "num_mini_batches"
    elif lane == "fast_ppo":
        # Two envs for two steps are four samples; five minibatches leave none
        # in each (and four would leave one, which BatchNorm cannot normalize).
        from warpcraft.train.ppo.__main__ import main
        argv = ["ppo", "diamond", "--num_envs", "2", "--rollout-horizon", "2", "--max-env-steps", "8",
                "--num-minibatches", "5", "--update-epochs", "1", "--image-size", "32",
                "--compile-mode", "", "--no-amp", "--exec-mode", "0", "--logdir", str(tmp_path / "ppo")]
        message = "num_minibatches"
    elif lane == "sac":
        from warpcraft.train.sac.__main__ import main
        argv = ["sac", "diamond", "--num_envs", "5", "--buffer-size", "2", "--batch-size", "2",
                "--warmup-steps", "0", "--image-size", "32", "--max-env-steps", "10",
                "--utd-denom", "5", "--exec-mode", "0", "--logdir", str(tmp_path / "sac")]
        message = "buffer_size"
    else:
        # An 8-slot replay can never hold a 16-transition batch: the run used
        # to finish without a single update.
        from warpcraft.train.sac.__main__ import main
        argv = ["sac", "diamond", "--num_envs", "2", "--buffer-size", "8", "--batch-size", "16",
                "--warmup-steps", "0", "--image-size", "32", "--max-env-steps", "8",
                "--utd-denom", "2", "--exec-mode", "0", "--logdir", str(tmp_path / "sac")]
        message = "batch_size"
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match=message):
        main()


@pytest.mark.parametrize("lane", ["torch_ppo", "torch_ppo_transf", "jax_ppo"])
def test_gaussian_policies_keep_a_usable_std_however_small_their_log_std(lane, tmp_path):
    # log_std was used unbounded: once it drifted low enough exp() gave a
    # zero std, and the Gaussian log-probs (and the loss) turned NaN or the
    # Normal refused the scale. A policy starting at std 1e-40 shows it. The
    # bound itself passes no gradient past it, so the parameter must also be
    # brought back into range, or the std stays pinned at the bound.
    import math

    from warpcraft.train.configs import LOG_STD_MAX, LOG_STD_MIN

    checkpoint = tmp_path / "policy.pt"
    if lane == "torch_ppo":
        metrics = train_torch_ppo(env_name="legacy_escape_room", exec_mode=0, log_every=0,
                                  config=make_ppo_train_config(num_envs=2, num_steps_per_env=4, num_mini_batches=1,
                                                               num_learning_epochs=1, max_iterations=2,
                                                               init_noise_std=1e-40),
                                  save_checkpoint_path=checkpoint)
    elif lane == "torch_ppo_transf":
        from warpcraft.env.new_memory_maze.bank import save_memory_maze_bank
        from warpcraft.train.torch_ppo_transf import PPOTransformerTrainConfig, train_torch_ppo_transformer
        from warpcraft.utils.generate_new_memory_maze_bank import build_bank_array
        bank = tmp_path / "bank.npz"
        save_memory_maze_bank(str(bank), build_bank_array(2, seed=7, maze_size=7, n_targets=2))
        metrics = train_torch_ppo_transformer(
            config=PPOTransformerTrainConfig(num_envs=2, max_iterations=2, num_learning_epochs=1, num_mini_batches=1,
                                             transformer_dim=16, transformer_heads=2, transformer_layers=1,
                                             init_noise_std=1e-40),
            bank_path=bank, exec_mode=0, log_every=0, new_memory_maze_max_episode_steps=4,
            save_checkpoint_path=checkpoint)
    else:
        pytest.importorskip("jax")
        metrics = train_jax_ppo(env_name="legacy_escape_room", exec_mode=0,
                                config=make_ppo_train_config(num_envs=2, num_steps_per_env=4, num_mini_batches=1,
                                                             num_learning_epochs=1, max_iterations=2,
                                                             init_noise_std=1e-40))
    assert math.isfinite(metrics["last_loss"])
    if lane != "jax_ppo":
        log_std = torch.load(checkpoint, weights_only=True)["model_state_dict"]["log_std"]
        assert bool(((log_std >= LOG_STD_MIN) & (log_std <= LOG_STD_MAX)).all()), log_std


@pytest.mark.parametrize("lane", ["torch_ppo", "torch_ppo_transf"])
def test_a_best_checkpoint_already_at_the_path_is_kept_unless_beaten(lane, tmp_path: Path) -> None:
    # Curriculum stages were often stopped at their peak, leaving only their
    # best checkpoint, which the next stage loads. A rerun started its best
    # score at -1 and overwrote that peak on its first iteration.
    if lane == "torch_ppo":
        def train(best_path):
            train_torch_ppo(env_name="legacy_escape_room", exec_mode=0, log_every=0,
                            config=make_ppo_train_config(num_envs=2, num_steps_per_env=4, num_mini_batches=1,
                                                         num_learning_epochs=1, max_iterations=2),
                            save_best_checkpoint_path=best_path)
    else:
        from warpcraft.env.new_memory_maze.bank import save_memory_maze_bank
        from warpcraft.train.torch_ppo_transf import PPOTransformerTrainConfig, train_torch_ppo_transformer
        from warpcraft.utils.generate_new_memory_maze_bank import build_bank_array
        bank = tmp_path / "bank.npz"
        save_memory_maze_bank(str(bank), build_bank_array(2, seed=7, maze_size=7, n_targets=2))

        def train(best_path):
            train_torch_ppo_transformer(
                config=PPOTransformerTrainConfig(num_envs=2, max_iterations=2, num_learning_epochs=1,
                                                 num_mini_batches=1, transformer_dim=16, transformer_heads=2,
                                                 transformer_layers=1),
                bank_path=bank, exec_mode=0, log_every=0, new_memory_maze_max_episode_steps=4,
                save_best_checkpoint_path=best_path)
    best = tmp_path / "level_2_best.pt"
    torch.save({"marker": "peak", "best_iteration": 36, "best_curriculum_target_events": 4000.0,
                "best_curriculum_target_world_fraction": 0.9988, "model_state_dict": {"w": torch.zeros(100_000)}},
               best)
    train(best)
    assert torch.load(best, weights_only=True)["marker"] == "peak"
    # A file at the path that is not a readable checkpoint is refused by name
    # and left in place: truncated by a crash (torch raises OSError, RuntimeError
    # or EOFError depending on where), text, or a payload that is not a dict.
    peak = best.read_bytes()
    torch.save(torch.zeros(3), tmp_path / "tensor.pt")
    for damaged in (peak[:len(peak) // 20], peak[:40], b"", b"not a checkpoint\n",
                    (tmp_path / "tensor.pt").read_bytes()):
        best.write_bytes(damaged)
        with pytest.raises(ValueError, match=re.escape(str(best))):
            train(best)
        assert best.read_bytes() == damaged
    fresh = tmp_path / "fresh_best.pt"
    train(fresh)
    assert "model_state_dict" in torch.load(fresh, weights_only=True)
