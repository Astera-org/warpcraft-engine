from __future__ import annotations

# PPO's count-based exploration, reward normalization and encoder widths,
# driven through real Diamond training runs on the CPU.
#
# The count bonus hashes each reached state (numeric observation plus height)
# into a lifelong and a per-episode visit table and adds the resulting novelty
# to the advantage. Reward normalization divides the training reward by the
# running std of the discounted return. Both are off by default; these runs
# turn them on through the same entry points a training launch, a resume and a
# viewer playback use.
import json
import sys

import pytest
import torch

from warpcraft.env.diamond.rl import make_diamond_env
from warpcraft.train.checkpoint_io import load_training_checkpoint
from warpcraft.train.diamond_options import seed_training_run
from warpcraft.train.ppo import trainer
from warpcraft.train.ppo.__main__ import main as ppo_main
from warpcraft.train.ppo.config import PPOConfig
from warpcraft.utils.viewer_policies import load_viewer_policy

DIAMOND_MLP_KEYS = ("inventory", "equipped", "inventory_max", "health", "hunger", "breath")


def _cli_argv(logdir, checkpoint_path, *, max_env_steps: int, extra: tuple[str, ...] = (),
              without: tuple[str, ...] = ()) -> list[str]:
    # Two worlds for four steps per iteration; every new option away from its
    # default. `extra` appends options (a repeated option's last value wins);
    # `without` drops switches.
    argv = [
        "ppo", "diamond", "--num_envs", "2", "--rollout-horizon", "4", "--max-env-steps", str(max_env_steps),
        "--num-minibatches", "2", "--update-epochs", "1", "--image-size", "32",
        "--compile-mode", "", "--no-amp", "--exec-mode", "0",
        "--impala-channels", "8", "12", "12", "--impala-res-blocks", "1", "--embed-dim", "32", "--hidden-dim", "24",
        "--count-explore", "--count-explore-coef", "0.5", "--count-explore-decay", "0.999",
        "--count-explore-lifelong-hash-bits", "12", "--count-explore-episodic-hash-bits", "8",
        "--count-explore-hash-seed", "3",
        "--reward-norm", "--reward-norm-floor", "0.5",
        "--logdir", str(logdir), "--save-checkpoint", str(checkpoint_path),
    ]
    return [arg for arg in argv if arg not in without] + list(extra)


def _config(**overrides) -> PPOConfig:
    settings = dict(
        num_envs=3, image_size=32, impala_channels=(4, 4, 4), impala_n_res_blocks=1,
        embed_dim=8, hidden_dim=16, n_blocks=1, rollout_horizon=4, num_minibatches=2,
        update_epochs=1, max_env_steps=3 * 4 * 3, compile_mode="", use_amp=False,
        mem_log_every_iters=0, log_every_iters=1, device="cpu", exec_mode=0,
    )
    settings.update(overrides)
    return PPOConfig(**settings)


def _train(cfg: PPOConfig, tmp_path, name: str, *, step_reward: torch.Tensor | None = None) -> dict:
    # Seeded the way the CLI seeds a run, so two runs of one config match.
    # `step_reward`, when given, is added to the env reward on every step.
    seed_training_run(0)
    env = make_diamond_env(num_envs=cfg.num_envs, exec_mode=0, world_seed=0, cam_res=(32, 32), rand_seed=0)
    if step_reward is not None:
        env_step = env.step

        def step_with_reward(action):
            obs, reward, done, extras = env_step(action)
            return obs, reward + step_reward, done, extras

        env.step = step_with_reward
    checkpoint_path = tmp_path / name / "ckpt.pt"
    try:
        trainer.run(cfg, env, DIAMOND_MLP_KEYS, tmp_path / name, checkpoint_path, None)
    finally:
        env.close()
    return load_training_checkpoint(checkpoint_path, model_kind="ppo", device=torch.device("cpu"))


def test_the_cli_trains_saves_resumes_and_plays_back_every_new_option(monkeypatch, tmp_path):
    # Ten iterations write one metrics record (the trainer logs every tenth).
    checkpoint_path = tmp_path / "ppo" / "ckpt.pt"
    monkeypatch.setattr(sys, "argv", _cli_argv(tmp_path / "ppo", checkpoint_path, max_env_steps=80))
    assert ppo_main() == 0

    checkpoint = load_training_checkpoint(checkpoint_path, model_kind="ppo", device=torch.device("cpu"))
    config = checkpoint["config"]
    assert tuple(config["impala_channels"]) == (8, 12, 12)
    assert (config["impala_n_res_blocks"], config["embed_dim"], config["hidden_dim"]) == (1, 32, 24)
    assert (config["count_explore_enabled"], config["count_explore_coef"],
            config["count_explore_decay"]) == (True, 0.5, 0.999)
    assert (config["count_explore_lifelong_hash_bits"], config["count_explore_episodic_hash_bits"],
            config["count_explore_hash_seed"]) == (12, 8, 3)
    assert (config["reward_norm_enabled"], config["reward_norm_floor"]) == (True, 0.5)
    encoder_widths = [tensor.shape[0] for name, tensor in checkpoint["agent"].items()
                      if name.startswith("encoder.") and tensor.dim() == 4]
    assert encoder_widths[0] == 8 and max(encoder_widths) == 12
    count_state = checkpoint["count_explore"]
    assert count_state["counts"].numel() == 2 ** 12
    assert count_state["projection"].shape[1] == 12 and count_state["episodic_projection"].shape[1] == 8
    assert float(count_state["counts"].sum()) > 0.0
    # One return sample per world per step.
    assert float(checkpoint["reward_normalization"]["sample_count"]) == 80.0

    records = [json.loads(line) for line in (tmp_path / "ppo" / "metrics.jsonl").read_text().splitlines()]
    assert len(records) == 1 and records[0]["step"] == 80
    assert records[0]["count_explore/coverage"] >= 1.0
    assert 0.0 < records[0]["count_explore/bonus_mean"] <= 1.0
    assert records[0]["count_explore/episodic_coverage"] >= 1.0
    assert records[0]["rollout/reward_norm_scale"] >= 0.5
    assert all(torch.isfinite(torch.tensor(value)) for value in records[0].values())

    # Playback rebuilds the agent from the saved config alone.
    viewer_env = make_diamond_env(num_envs=1, exec_mode=0, world_seed=0, cam_res=(32, 32))
    try:
        policy = load_viewer_policy(str(checkpoint_path), viewer_env.environment)
        assert len(policy.sample_action(viewer_env.environment)) == 4
    finally:
        viewer_env.close()

    # A resume restores the saved projections and the reward-normalization
    # moments and keeps adding to them: ten more iterations bring the sample
    # count to 160.
    resumed_path = tmp_path / "resumed" / "ckpt.pt"
    monkeypatch.setattr(sys, "argv", _cli_argv(tmp_path / "resumed", resumed_path, max_env_steps=160,
                                               extra=("--load-checkpoint", str(checkpoint_path))))
    assert ppo_main() == 0
    resumed = load_training_checkpoint(resumed_path, model_kind="ppo", device=torch.device("cpu"))
    assert resumed["env_step"] == 160
    assert float(resumed["reward_normalization"]["sample_count"]) == 160.0
    assert torch.equal(resumed["count_explore"]["projection"], count_state["projection"])
    assert torch.equal(resumed["count_explore"]["episodic_projection"], count_state["episodic_projection"])

    # A resume that changes what the checkpoint's agent, critic units or visit
    # table mean is refused by name.
    for changed, field in (
        (dict(extra=("--impala-channels", "16", "32", "32")), "impala_channels"),
        (dict(extra=("--count-explore-hash-seed", "4")), "count_explore_hash_seed"),
        (dict(extra=("--count-explore-lifelong-hash-bits", "13")), "count_explore_lifelong_hash_bits"),
        (dict(without=("--reward-norm",)), "reward_norm_enabled"),
    ):
        argv = _cli_argv(tmp_path / "mismatch", tmp_path / "mismatch" / "ckpt.pt", max_env_steps=240, **changed)
        monkeypatch.setattr(sys, "argv", argv + ["--load-checkpoint", str(checkpoint_path)])
        with pytest.raises(ValueError, match=field):
            ppo_main()

    # A reward-normalization floor of 0 would divide 0 by 0 on a step whose
    # returns are all still 0.
    monkeypatch.setattr(sys, "argv", _cli_argv(tmp_path / "floor", tmp_path / "floor" / "ckpt.pt",
                                               max_env_steps=8, extra=("--reward-norm-floor", "0")))
    with pytest.raises(ValueError, match="reward_norm_floor"):
        ppo_main()


def test_the_count_bonus_coefficient_changes_what_the_agent_learns(tmp_path):
    # Two identical runs train identical weights, so any difference between
    # coefficients comes from the bonus reaching the update.
    bonus_weighted = _train(_config(count_explore_enabled=True, count_explore_coef=0.5), tmp_path, "coef_a")
    bonus_weighted_again = _train(_config(count_explore_enabled=True, count_explore_coef=0.5), tmp_path, "coef_b")
    bonus_zeroed = _train(_config(count_explore_enabled=True, count_explore_coef=0.0), tmp_path, "coef_zero")
    names = list(bonus_weighted["agent"])
    assert all(torch.equal(bonus_weighted["agent"][n], bonus_weighted_again["agent"][n]) for n in names)
    largest_change = max(
        float((bonus_weighted["agent"][n].float() - bonus_zeroed["agent"][n].float()).abs().max())
        for n in names if bonus_weighted["agent"][n].is_floating_point()
    )
    assert largest_change > 1e-4, largest_change


def test_reward_normalization_divides_the_training_reward_by_the_logged_scale(monkeypatch, tmp_path):
    # A deterministic extra reward of 1-2 per step grows each world's return,
    # so the return std passes the floor of 1 within the first rollout. The
    # first rollout acts identically with and without normalization (same
    # seed, no update yet), so at every step the stored training reward times
    # that step's scale must equal the raw run's stored reward.
    stored: dict[str, list[torch.Tensor]] = {"raw": [], "normalized": []}
    scales: list[torch.Tensor] = []
    run_label = ["raw"]

    class RecordingRolloutBuffer(trainer.RolloutBuffer):
        def add(self, **kwargs):
            stored[run_label[0]].append(kwargs["reward"].clone())
            super().add(**kwargs)

    class RecordingRewardNormalization(trainer.RewardNormalizationState):
        def normalize(self, reward, done):
            normalized = super().normalize(reward, done)
            scales.append(self.scale.clone())
            return normalized

    monkeypatch.setattr(trainer, "RolloutBuffer", RecordingRolloutBuffer)
    monkeypatch.setattr(trainer, "RewardNormalizationState", RecordingRewardNormalization)
    step_reward = torch.tensor([1.0, 1.5, 2.0])
    one_rollout = dict(max_env_steps=3 * 4)
    _train(_config(**one_rollout), tmp_path, "raw", step_reward=step_reward)
    run_label[0] = "normalized"
    _train(_config(reward_norm_enabled=True, **one_rollout), tmp_path, "normalized", step_reward=step_reward)

    assert len(stored["raw"]) == len(stored["normalized"]) == len(scales) == 4
    assert float(torch.stack(scales).max()) > 1.0
    for raw, normalized, scale in zip(stored["raw"], stored["normalized"], scales):
        torch.testing.assert_close(normalized * scale, raw, rtol=1e-5, atol=1e-6)


def test_every_step_lands_in_the_lifelong_table_and_each_episode_starts_empty(monkeypatch, tmp_path):
    # With no decay the lifelong table is a plain count: after the run it must
    # hold exactly one visit per world per step. Each world's episodic row
    # counts only the steps of its current episode, so with a 5-step episode
    # cap no row may hold more than 5 of the 12 steps.
    created: list = []
    count_state_type = trainer.CountExploreState

    def recording_count_state(**kwargs):
        state = count_state_type(**kwargs)
        created.append(state)
        return state

    monkeypatch.setattr(trainer, "CountExploreState", recording_count_state)
    num_envs, horizon, iterations = 3, 4, 3
    cfg = _config(count_explore_enabled=True, count_explore_decay=1.0, reward_norm_enabled=True)
    env = make_diamond_env(num_envs=num_envs, exec_mode=0, world_seed=0, cam_res=(32, 32), max_episode_length=5)
    try:
        trainer.run(cfg, env, DIAMOND_MLP_KEYS, tmp_path / "log", None, None)
    finally:
        env.close()

    assert len(created) == 1
    count_state = created[0]
    assert count_state.counts.numel() == 2 ** 20
    assert float(count_state.counts.sum()) == num_envs * horizon * iterations
    episode_visits = count_state.episodic_counts.sum(dim=1)
    assert bool((episode_visits >= 1).all())
    assert bool((episode_visits <= 5).all()), episode_visits

    records = [json.loads(line) for line in (tmp_path / "log" / "metrics.jsonl").read_text().splitlines()]
    assert len(records) == iterations
    coverage = [record["count_explore/coverage"] for record in records]
    assert coverage == sorted(coverage)
