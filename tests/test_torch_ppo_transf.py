from __future__ import annotations

# Integration test for the transformer-policy PPO lane (torch_ppo_transf.py).
#
# This lane's whole design leans on one invariant: every rollout is exactly
# one fixed-length new_memory_maze episode (T == episode_length). These
# tests run the real env + real model + real PPO update end to end (no
# mocks) and check the things that would silently break if that invariant
# were violated: step_count staying in lockstep across all worlds, finite
# losses, and the resolved episode length actually driving the rollout.
import math

import pytest
import torch

pytest.importorskip("warp")

from warpcraft.train.torch_ppo_transf import (
    PPOTransformerTrainConfig,
    _collect_rollout,
    _compute_gae,
    train_torch_ppo_transformer,
)


def _make_small_bank(path) -> None:
    from warpcraft.env.new_memory_maze.bank import save_memory_maze_bank
    from warpcraft.utils.generate_new_memory_maze_bank import build_bank_array

    layouts = build_bank_array(4, seed=7, maze_size=7, n_targets=2)
    save_memory_maze_bank(str(path), layouts)


def test_train_torch_ppo_transformer_runs_full_episodes_with_finite_losses(tmp_path) -> None:
    bank_path = tmp_path / "bank.npz"
    _make_small_bank(bank_path)

    episode_length = 8
    config = PPOTransformerTrainConfig(
        num_envs=6,
        max_iterations=3,
        num_learning_epochs=1,
        num_mini_batches=2,
        transformer_dim=32,
        transformer_heads=4,
        transformer_layers=2,
    )
    metrics = train_torch_ppo_transformer(
        config=config,
        bank_path=bank_path,
        exec_mode=0,
        log_every=0,
        new_memory_maze_max_episode_steps=episode_length,
    )

    # The rollout window is derived from the env, not chosen independently —
    # confirm it actually resolved to the episode length we asked for.
    assert metrics["episode_length"] == pytest.approx(float(episode_length))
    assert metrics["iterations_completed"] == pytest.approx(3.0)
    assert metrics["total_env_steps"] == pytest.approx(3 * 6 * episode_length)
    assert math.isfinite(metrics["last_loss"])
    assert math.isfinite(metrics["last_rollout_reward_mean"])


def test_collect_rollout_keeps_every_world_in_lockstep_for_a_full_episode(tmp_path, execution_mode) -> None:
    # The T == L design assumes every world's step_count is identical at
    # every point in the rollout (see torch_ppo_transf.py's module
    # docstring). If a future change reintroduces per-world staggering or
    # early termination, this is the check that would catch it.
    from warpcraft.train.configs import make_new_memory_maze_env
    from warpcraft.train.torch_ppo_transf import TorchActorCriticTransformer
    from dataclasses import replace

    bank_path = tmp_path / "bank.npz"
    _make_small_bank(bank_path)

    episode_length = 6
    num_envs = 5
    env = make_new_memory_maze_env(
        num_envs=num_envs,
        exec_mode=execution_mode,
        bank_path=bank_path,
        rand_seed=1,
        max_episode_steps=episode_length,
    )
    try:
        obs = env.reset()
        config = replace(
            PPOTransformerTrainConfig(
                num_envs=num_envs,
                transformer_dim=16,
                transformer_heads=2,
                transformer_layers=1,
            ),
            episode_length=episode_length,
            state_dim=int(obs["state"].shape[-1]),
        )
        model = TorchActorCriticTransformer(config).to(env.device)

        seen_step_counts = []
        seen_observations = []
        outgoing_context = []
        final_observations = []
        original_step_recurrent = model.step_recurrent
        original_env_step = env.step

        def record_boundary(action):
            result = original_env_step(action)
            if "timeout_bootstrap_obs" in result[3]:
                final_observations.append({k: v.clone() for k, v in result[3]["timeout_bootstrap_obs"].items()})
            return result

        env.step = record_boundary

        def spy(o, kv_cache, step_count):
            seen_step_counts.append(step_count.clone())
            seen_observations.append({k: v.clone() for k, v in o.items()})
            outgoing_context.append([(k.clone(), v.clone()) for k, v in kv_cache])
            return original_step_recurrent(o, kv_cache, step_count)

        model.step_recurrent = spy
        from warpcraft.train.rnd import RNDState
        initial_rnd_state = obs.get("rnd_state",obs["state"])
        rnd = RNDState(input_dim=int(initial_rnd_state.shape[-1]),device=env.device,coef=0.5)
        rnd_observations = []
        original_score = rnd.score

        def record_rnd(o):
            rnd_observations.append(o.clone())
            return original_score(o)

        rnd.score = record_rnd
        rollout = _collect_rollout(env, model, obs, config,rnd=rnd)

        # One call per rollout step plus one bootstrap call at the end.
        assert len(seen_step_counts) == episode_length + 1
        stacked = torch.stack(seen_step_counts)  # [T+1, N]

        # Every world sees the exact same step_count sequence at every step.
        for n in range(num_envs):
            assert torch.equal(stacked[:, n], stacked[:, 0])

        # The in-rollout sequence is exactly 0..episode_length-1, and the
        # trailing value query uses position L and the outgoing episode context.
        expected = torch.arange(episode_length, device=env.device)
        assert torch.equal(stacked[:episode_length, 0], expected)
        assert stacked[episode_length, 0].item() == episode_length
        assert len(final_observations) == 1
        final_rnd = final_observations[0].get("rnd_state",final_observations[0]["state"])
        torch.testing.assert_close(rnd_observations[-1],final_rnd)
        torch.testing.assert_close(rollout["rnd_state"][-1],final_rnd)
        assert torch.isfinite(rollout["intrinsic_reward"]).all()
        for key in ("image", "state"):
            torch.testing.assert_close(seen_observations[-1][key], final_observations[0][key])
        assert not torch.equal(final_observations[0]["state"], rollout["next_obs"]["state"])
        assert all(k[:, :episode_length].abs().sum() > 0 for k, _ in outgoing_context[-1])
        assert torch.all(rollout["done"][-1] == 1)
        assert torch.all(rollout["time_out"][-1] == 1)
        _, returns = _compute_gae(rollout, config)
        torch.testing.assert_close(returns[-1], rollout["reward"][-1] + config.gamma * rollout["next_value"])
        with torch.no_grad():
            fresh = model.initial_kv_cache(num_envs)
            _, reset_value, _ = original_step_recurrent(rollout["next_obs"], fresh, torch.zeros(num_envs, dtype=torch.long, device=env.device))
        assert not torch.allclose(rollout["next_value"], reset_value)

        assert rollout["image"].shape[0] == episode_length
        assert torch.isfinite(rollout["reward"]).all()
    finally:
        env.close()


@pytest.mark.parametrize("checkpoint_format", ["complete", "wrapped_policy", "bare"])
def test_transformer_training_reloads_policy_and_optimizer_before_continuing(tmp_path, checkpoint_format) -> None:
    bank = tmp_path / "bank.npz"
    _make_small_bank(bank)
    first, second = tmp_path / "first.pt", tmp_path / "second.pt"
    config = PPOTransformerTrainConfig(num_envs=2, max_iterations=1,
        num_learning_epochs=1, num_mini_batches=1,
        transformer_dim=16, transformer_heads=2, transformer_layers=1)
    common = dict(config=config, bank_path=bank, exec_mode=0, log_every=0,
                  new_memory_maze_max_episode_steps=4)
    train_torch_ppo_transformer(**common, save_checkpoint_path=first)
    before = torch.load(first, weights_only=True)
    load_path = first
    if checkpoint_format != "complete":
        load_path = tmp_path / "policy.pt"
        payload = before["model_state_dict"] if checkpoint_format == "bare" else {
            key: value for key, value in before.items() if key != "optimizer_state_dict"
        }
        torch.save(payload, load_path)
    metrics = train_torch_ppo_transformer(**common, load_checkpoint_path=load_path, save_checkpoint_path=second)
    after = torch.load(second, weights_only=True)
    assert math.isfinite(metrics["last_loss"])
    assert any(not torch.equal(v, after["model_state_dict"][k]) for k,v in before["model_state_dict"].items())
    old_steps = [s["step"] for s in before["optimizer_state_dict"]["state"].values()]
    new_steps = [s["step"] for s in after["optimizer_state_dict"]["state"].values()]
    assert old_steps and len(old_steps) == len(new_steps)
    for old, new in zip(old_steps, new_steps, strict=True):
        assert new.item() == (old.item() + 1 if checkpoint_format == "complete" else 1)


def test_torch_ppo_transf_checkpoint_loads_and_drives_the_real_web_viewer(tmp_path) -> None:
    # A torch_ppo_transf.py checkpoint must be loadable by the web viewer's
    # policy_checkpoint path, not just by train_torch_ppo_transformer itself.
    # This drives the exact real objects the viewer uses (a live
    # new_memory_maze runtime, the actual load_viewer_policy dispatcher, the
    # actual sample_action/write_actions/step/render call sequence
    # web_viewer.py's tick loop makes) for more steps than episode_length —
    # the thing most likely to silently break here is the KV-cache/step
    # counter wraparound once the live (never-reset) viewer session runs
    # longer than the model was trained for.
    from warpcraft.env.new_memory_maze import create_new_memory_maze
    from warpcraft.utils.action_tensor_contract import clear_actions
    from warpcraft.utils.web_viewer import (
        WarpCraftFPVEnvTransformerViewerPolicy,
        load_viewer_policy,
        read_checkpoint_env_params,
    )

    bank_path = tmp_path / "bank.npz"
    _make_small_bank(bank_path)
    ckpt_path = tmp_path / "transf_ckpt.pt"

    episode_length = 6
    exec_mode = 1 if torch.cuda.is_available() else 0
    config = PPOTransformerTrainConfig(
        num_envs=4,
        max_iterations=1,
        transformer_dim=32,
        transformer_heads=4,
        transformer_layers=2,
        num_mini_batches=1,
    )
    train_torch_ppo_transformer(
        config=config,
        bank_path=bank_path,
        exec_mode=exec_mode,
        log_every=0,
        new_memory_maze_max_episode_steps=episode_length,
        save_checkpoint_path=ckpt_path,
    )

    ckpt_params = read_checkpoint_env_params(str(ckpt_path))
    assert ckpt_params["env_name"] == "new_memory_maze"

    environment = create_new_memory_maze(
        bank_path=str(bank_path),
        num_worlds=1,
        render_width=64,
        render_height=64,
        exec_mode=exec_mode,
        auto_reset=True,
    )
    try:
        policy = load_viewer_policy(str(ckpt_path), environment)
        assert isinstance(policy, WarpCraftFPVEnvTransformerViewerPolicy)

        from warpcraft.env.new_memory_maze.env import _memory_maze_state

        action_t = environment.episode.action
        episode_indices_seen = []
        for step in range(3 * episode_length + 1):
            # episode_index increments only on a genuine environment reset
            # (_reset_memory_maze_worlds), so this is the ground truth for
            # whether the live world actually restarted, not just the model's
            # KV cache.
            episode_indices_seen.append(int(_memory_maze_state(environment).episode_index[0].item()))
            codes = policy.sample_action(environment)
            assert len(codes) == 4
            clear_actions(action_t)
            policy.write_actions(action_t, codes)
            environment.step()
            environment.render(force=True)
            # Position within the model's fixed horizon must always stay in
            # range — this is what breaks (index out of bounds) if the
            # wraparound soft-reset logic regresses.
            assert 0 <= policy._step_count % episode_length < episode_length

        # The live environment must reset in lockstep with the model's
        # recurrent-state boundary: episode_index should hold steady for
        # episode_length steps, then jump up by exactly one, repeating.
        # episode_indices_seen[i] is read *before* iteration i's
        # sample_action call, but the reset happens *inside* that call —
        # so the bump from iteration i's reset first shows up at i+1, not i.
        for i, idx in enumerate(episode_indices_seen):
            expected_bump = max(0, i - 1) // episode_length
            assert idx == episode_indices_seen[0] + expected_bump, (
                f"step {i}: episode_index={idx}, expected {episode_indices_seen[0] + expected_bump} "
                f"(full sequence: {episode_indices_seen})"
            )

        policy.reset_episode_state()
        assert policy._step_count == 0
        assert all(k.abs().sum().item() == 0 for k, _v in policy._kv_cache)
    finally:
        environment.close()


def test_an_interrupted_checkpoint_save_keeps_the_previous_checkpoint(tmp_path, monkeypatch) -> None:
    # The transformer lane wrote checkpoints with a bare torch.save, so a
    # save cut short (crash, full disk) left a truncated file where the last
    # good checkpoint had been.
    bank = tmp_path / "bank.npz"
    _make_small_bank(bank)
    checkpoint = tmp_path / "policy.pt"
    config = PPOTransformerTrainConfig(num_envs=2, max_iterations=1, num_learning_epochs=1, num_mini_batches=1,
                                       transformer_dim=16, transformer_heads=2, transformer_layers=1)
    common = dict(config=config, bank_path=bank, exec_mode=0, log_every=0, new_memory_maze_max_episode_steps=4)
    train_torch_ppo_transformer(**common, save_checkpoint_path=checkpoint)
    saved = checkpoint.read_bytes()

    def interrupted_save(payload, path):
        with open(path, "wb") as stream:
            stream.write(b"partial checkpoint")
        raise OSError("disk full while saving")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="disk full"):
        train_torch_ppo_transformer(**common, load_checkpoint_path=checkpoint, save_checkpoint_path=checkpoint)
    monkeypatch.undo()
    assert checkpoint.read_bytes() == saved
    assert "model_state_dict" in torch.load(checkpoint, weights_only=True)
