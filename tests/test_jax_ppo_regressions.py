from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

wp = pytest.importorskip("warp")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from warpcraft.train.configs import make_legacy_escape_room_env, make_ppo_train_config
from warpcraft.train.jax_ppo import _collect_rollout_jax, _safe_probability_ratio_jax


class _RecordingEnv:
    def __init__(self) -> None:
        self.seen_actions: list[torch.Tensor] = []

    def step_jax(self, actions):
        jnp = pytest.importorskip("jax.numpy")
        wp.init()

        action_torch = wp.to_torch(wp.from_jax(actions)).clone()
        self.seen_actions.append(action_torch)
        batch = action_torch.shape[0]
        obs = {
            "image": jnp.zeros((batch, 3, 32, 32), dtype=jnp.float32),
            "state": jnp.zeros((batch, 6), dtype=jnp.float32),
            "action_history": jnp.zeros((batch, 40), dtype=jnp.float32),
        }
        reward = jnp.zeros((batch,), dtype=jnp.float32)
        done = jnp.zeros((batch,), dtype=jnp.float32)
        extras = {"time_outs": jnp.zeros((batch,), dtype=jnp.float32)}
        return obs, reward, done, extras


def test_collect_rollout_keeps_raw_sampled_actions_for_jax_log_probs() -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    env = _RecordingEnv()
    obs = {
        "image": jnp.zeros((1, 3, 32, 32), dtype=jnp.float32),
        "state": jnp.zeros((1, 6), dtype=jnp.float32),
        "action_history": jnp.zeros((1, 40), dtype=jnp.float32),
    }
    # One step of one env is a single sample, so one minibatch.
    config = make_ppo_train_config(num_envs=1, num_steps_per_env=1, num_mini_batches=1)

    def apply_model(params, image, state):
        del params, image, state
        return (
            jnp.array([[2.0, 0.5]], dtype=jnp.float32),
            jnp.full((2,), -1000.0, dtype=jnp.float32),
            jnp.zeros((1,), dtype=jnp.float32),
        )

    def gaussian_log_prob(mean, log_std, action):
        del mean, log_std
        return jnp.sum(action, axis=-1)

    rollout, _, _ = _collect_rollout_jax(
        env,
        params=None,
        apply_model=apply_model,
        rng=jax.random.PRNGKey(0),
        obs=obs,
        config=config,
        gaussian_log_prob=gaussian_log_prob,
    )

    assert torch.allclose(env.seen_actions[0].cpu(), torch.tensor([[1.0, 0.5]], dtype=torch.float32))
    assert np.allclose(rollout["action"][0, 0], np.array([2.0, 0.5], dtype=np.float32))
    assert float(rollout["log_prob"][0, 0]) == pytest.approx(2.5)


def test_safe_probability_ratio_jax_stays_finite_for_extreme_log_prob_deltas() -> None:
    jnp = pytest.importorskip("jax.numpy")

    old_log_prob = jnp.array([-1000.0, 1000.0], dtype=jnp.float32)
    new_log_prob = jnp.array([1000.0, -1000.0], dtype=jnp.float32)

    ratio = _safe_probability_ratio_jax(new_log_prob, old_log_prob)

    assert np.isfinite(np.asarray(ratio)).all()
    assert float(np.asarray(ratio).max()) == pytest.approx(float(np.exp(20.0)))
    assert float(np.asarray(ratio).min()) == pytest.approx(float(np.exp(-20.0)))


def test_env_jax_surface_does_not_use_numpy_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    def fail_numpy(self):
        raise AssertionError("torch.Tensor.numpy should not be used by the JAX env surface")

    def fail_from_numpy(*args, **kwargs):
        raise AssertionError("torch.from_numpy should not be used by the JAX env surface")

    env = make_legacy_escape_room_env(
        num_envs=2,
        exec_mode=0,
        spawn_noise=0.0,
        random_yaw=False,
    )
    try:
        monkeypatch.setattr(torch.Tensor, "numpy", fail_numpy)
        monkeypatch.setattr(torch, "from_numpy", fail_from_numpy)
        obs = env.reset_jax()
        next_obs, reward, done, extras = env.step_jax(jnp.zeros((2, 2), dtype=jnp.float32))
    finally:
        env.close()

    assert tuple(obs["image"].shape) == (2, 3, 32, 32)
    assert tuple(next_obs["state"].shape) == (2, 6)
    assert tuple(reward.shape) == (2,)
    assert tuple(done.shape) == (2,)
    assert "time_outs" in extras
