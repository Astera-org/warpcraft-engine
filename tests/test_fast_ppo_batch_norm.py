from __future__ import annotations

# The fast PPO trainer's BatchNorm, driven through real Diamond training runs.
#
# The actor and critic trunks normalize with BatchNorm. Rollouts ran them in
# training mode, so an action's log-probability depended on which other
# worlds shared its step, and the update scored it again against a
# different minibatch's statistics: PPO's ratio was not 1 before any
# gradient step. A single world could not act at all (BatchNorm needs two
# samples per batch in training mode).
import json

import pytest
import torch

from warpcraft.env.diamond.rl import make_diamond_env
from warpcraft.train.ppo import agent as ppo_agent
from warpcraft.train.ppo import trainer
from warpcraft.train.ppo.config import PPOConfig

MLP_KEYS = ("state", "action_history")


def _config(*, num_envs: int, recurrent: bool, **overrides) -> PPOConfig:
    settings = dict(
        num_envs=num_envs, image_size=32, impala_channels=(4, 4, 4), impala_n_res_blocks=1,
        embed_dim=8, hidden_dim=16, n_blocks=1, rollout_horizon=4, num_minibatches=2,
        update_epochs=2, max_env_steps=num_envs * 4 * 3, compile_mode="", use_amp=False,
        mem_log_every_iters=0, log_every_iters=1, device="cpu", exec_mode=0,
        recurrent=recurrent,
    )
    settings.update(overrides)
    return PPOConfig(**settings)


def _train(cfg: PPOConfig, logdir) -> list[dict]:
    env = make_diamond_env(num_envs=cfg.num_envs, exec_mode=0, world_seed=0, cam_res=(32, 32))
    try:
        trainer.run(cfg, env, MLP_KEYS, logdir, None, None)
    finally:
        env.close()
    return [json.loads(line) for line in (logdir / "metrics.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("recurrent", [False, True], ids=["feedforward", "recurrent"])
def test_the_update_scores_actions_as_the_rollout_did(recurrent, monkeypatch, tmp_path):
    # With a zero learning rate the policy never changes, so every ratio the
    # update forms must be 1: the update must see each action's rollout
    # log-probability, in every minibatch and epoch, across rollouts.
    gaps: list[float] = []
    probability_ratio = ppo_agent._probability_ratio

    def recording_ratio(new_log_prob, old_log_prob):
        gaps.append(float((new_log_prob - old_log_prob).abs().max()))
        return probability_ratio(new_log_prob, old_log_prob)

    monkeypatch.setattr(ppo_agent, "_probability_ratio", recording_ratio)
    cfg = _config(num_envs=4, recurrent=recurrent, lr_start=0.0, lr_end=0.0)
    _train(cfg, tmp_path / "log")
    assert len(gaps) == 3 * cfg.update_epochs * cfg.num_minibatches
    assert max(gaps) < 1e-4, gaps


@pytest.mark.parametrize("recurrent", [False, True], ids=["feedforward", "recurrent"])
def test_a_single_world_trains(recurrent, tmp_path):
    cfg = _config(num_envs=1, recurrent=recurrent, num_minibatches=1)
    records = _train(cfg, tmp_path / "log")
    updates = [record for record in records if "train/policy_loss" in record]
    assert len(updates) == 3
    assert all(torch.isfinite(torch.tensor(record["train/policy_loss"])) for record in updates)


def test_the_statistics_fold_after_the_iterations_last_gradient_step(monkeypatch, tmp_path):
    # Self-imitation runs gradient steps after the PPO update. Folded inside
    # the update, the statistics the next rollout normalizes with came from
    # trunks the SIL steps then changed.
    events: list[str] = []
    for name, label in (("update", "ppo"), ("sil_update", "sil"), ("fold_normalization_statistics", "fold")):
        method = getattr(ppo_agent.PPOAgent, name)

        def recording(self, *args, _method=method, _label=label, **kwargs):
            events.append(_label)
            return _method(self, *args, **kwargs)

        monkeypatch.setattr(ppo_agent.PPOAgent, name, recording)
    cfg = _config(num_envs=4, recurrent=False, sil_enabled=True, sil_batch_size=8, sil_updates=2)
    _train(cfg, tmp_path / "log")
    iterations = "".join("|" if event == "ppo" else event[0] for event in events).split("|")[1:]
    assert len(iterations) == 3
    assert any("s" in iteration for iteration in iterations)
    assert all(iteration.endswith("f") and iteration.count("f") == 1 for iteration in iterations), events
