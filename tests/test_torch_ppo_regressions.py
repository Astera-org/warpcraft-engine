from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from warpcraft.train.configs import make_ppo_train_config
from warpcraft.train.torch_ppo import _collect_rollout, _safe_probability_ratio


class _DummyDist:
    def __init__(self, sample: torch.Tensor) -> None:
        self._sample = sample

    def sample(self) -> torch.Tensor:
        return self._sample.clone()

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        return value


class _DummyModel:
    def __init__(self, sample: torch.Tensor) -> None:
        self._sample = sample

    def policy(self, obs: dict[str, torch.Tensor]) -> _DummyDist:
        del obs
        return _DummyDist(self._sample)

    def value(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.zeros((obs["state"].shape[0],), dtype=torch.float32)


class _RecordingEnv:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.seen_actions: list[torch.Tensor] = []

    def step(self, actions: torch.Tensor):
        self.seen_actions.append(actions.clone())
        batch = actions.shape[0]
        obs = {
            "image": torch.zeros((batch, 3, 32, 32), dtype=torch.float32),
            "state": torch.zeros((batch, 6), dtype=torch.float32),
            "action_history": torch.zeros((batch, 40), dtype=torch.float32),
        }
        reward = torch.zeros((batch,), dtype=torch.float32)
        done = torch.zeros((batch,), dtype=torch.float32)
        extras = {"time_outs": torch.zeros((batch,), dtype=torch.float32)}
        return obs, reward, done, extras


def test_collect_rollout_keeps_raw_sampled_actions_for_log_probs() -> None:
    env = _RecordingEnv()
    obs = {
        "image": torch.zeros((1, 3, 32, 32), dtype=torch.float32),
        "state": torch.zeros((1, 6), dtype=torch.float32),
        "action_history": torch.zeros((1, 40), dtype=torch.float32),
    }
    model = _DummyModel(torch.tensor([[2.0, 0.5]], dtype=torch.float32))
    # One step of one env is a single sample, so one minibatch.
    config = make_ppo_train_config(num_envs=1, num_steps_per_env=1, num_mini_batches=1)

    rollout = _collect_rollout(env, model, obs, config)

    assert torch.allclose(env.seen_actions[0], torch.tensor([[1.0, 0.5]], dtype=torch.float32))
    assert torch.allclose(rollout["action"][0, 0], torch.tensor([2.0, 0.5], dtype=torch.float32))
    assert rollout["log_prob"][0, 0].item() == pytest.approx(2.5)


def test_safe_probability_ratio_stays_finite_for_extreme_log_prob_deltas() -> None:
    old_log_prob = torch.tensor([-1000.0, 1000.0], dtype=torch.float32)
    new_log_prob = torch.tensor([1000.0, -1000.0], dtype=torch.float32)

    ratio = _safe_probability_ratio(new_log_prob, old_log_prob)

    assert torch.isfinite(ratio).all()
    assert float(ratio.max().item()) == pytest.approx(float(torch.exp(torch.tensor(20.0)).item()))
    assert float(ratio.min().item()) == pytest.approx(float(torch.exp(torch.tensor(-20.0)).item()))
