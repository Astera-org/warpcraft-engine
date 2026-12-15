from __future__ import annotations

# Drive real episodes through rollout, advantage estimation, replay insertion
# and optimizer updates. Timeout bootstraps use final observations; traces must
# never continue into reset episodes, including when policy memory is enabled.
import json

import numpy as np
import pytest
import torch

from warpcraft.env.escape_room import create_escape_room
from warpcraft.train.configs import make_ppo_train_config
from warpcraft.train.envs import FPVEnvConfig, WarpCraftFPVEnv, _default_env_reward
from warpcraft.train.jax_ppo import _compute_gae_jax
from warpcraft.train.ppo.agent import PPOAgent
from warpcraft.train.ppo.config import PPOConfig
from warpcraft.train.ppo.rollout import RolloutBuffer
from warpcraft.train.torch_ppo import TorchActorCriticSingleTrunk, _collect_rollout, _compute_gae, _ppo_update


def _make_room(num_envs=3):
    return WarpCraftFPVEnv(create_escape_room, num_envs=num_envs, exec_mode=0,
        env_cfg=FPVEnvConfig(cam_res=(32,32), max_episode_length=2),
        reward_fn=_default_env_reward, reward_component_names=("reward",))


def _start_mixed_episode_boundaries(env):
    env.reset()
    env.environment.player.step_count[0] = 1
    env.environment.player.pos[1] = env.environment.player.pos.new_tensor([-1.0,32.0,8.0])
    env.environment.player.vel.zero_()
    env.environment.render(force=True)
    return env._build_obs()


def test_all_ppo_backends_cut_traces_at_real_timeout_and_terminal_boundaries():
    torch.manual_seed(11)
    env = _make_room()
    cfg = PPOConfig(num_envs=3, image_size=32, num_actions=3, mlp_obs_dim=6,
        impala_channels=(4,4,4), impala_n_res_blocks=1, embed_dim=8, hidden_dim=16,
        n_blocks=1, rollout_horizon=3, num_minibatches=1, update_epochs=1,
        device="cpu", compile_mode="", use_amp=False, gamma=0.9, gae_lambda=0.95)
    agent = PPOAgent(cfg)
    buffer = RolloutBuffer(3,3,(32,32,3),6,torch.device("cpu"))
    actions = torch.tensor([[0.,0.],[1.,0.],[0.,1.]])
    try:
        for _ in range(10):
            obs = _start_mixed_episode_boundaries(env)
            buffer.reset()
            raw_rewards, dones, timeouts, bootstrap_values = [], [], [], []
            for _ in range(3):
                image = (obs["image"].permute(0,2,3,1)*255).round().to(torch.uint8)
                with torch.no_grad():
                    action, log_prob, value = agent.act(image,obs["state"])
                next_obs, reward, done, extras = env.step(actions[action])
                timeout = extras["time_outs"]
                boot = torch.zeros_like(value)
                if "timeout_bootstrap_obs" in extras:
                    final = extras["timeout_bootstrap_obs"]
                    final_image = (final["image"].permute(0,2,3,1)*255).round().to(torch.uint8)
                    with torch.no_grad():
                        boot = agent.value_only(final_image,final["state"])
                raw_rewards.append(reward.clone())
                dones.append(done)
                timeouts.append(timeout)
                bootstrap_values.append(boot)
                buffer.add(image,obs["state"],action,log_prob,value,
                           reward+cfg.gamma*boot*timeout,done*(1-timeout),timeout)
                obs = next_obs
            assert dones[0].tolist() == [1.,1.,0.]
            assert timeouts[0].tolist() == [1.,0.,0.]
            with torch.no_grad():
                last = agent.value_only((obs["image"].permute(0,2,3,1)*255).round().to(torch.uint8),obs["state"])
            buffer.compute_gae(last,cfg.gamma,cfg.gae_lambda)
            returns = buffer.return_.clone()
            legacy = dict(reward=torch.stack(raw_rewards),done=torch.stack(dones),
                          time_out=torch.stack(timeouts),value=buffer.value.clone(),
                          timeout_bootstrap_value=torch.stack(bootstrap_values),next_value=last)
            legacy_cfg = make_ppo_train_config(num_steps_per_env=3,gamma=cfg.gamma,lam=cfg.gae_lambda)
            _, torch_returns = _compute_gae(legacy,legacy_cfg)
            _, jax_returns = _compute_gae_jax({k:v.numpy() for k,v in legacy.items()},legacy_cfg)
            torch.testing.assert_close(torch_returns,returns,atol=1e-5,rtol=1e-5)
            np.testing.assert_allclose(np.asarray(jax_returns),returns.numpy(),atol=1e-5,rtol=1e-5)
            expected = raw_rewards[0] + cfg.gamma*bootstrap_values[0]*timeouts[0]
            torch.testing.assert_close(returns[0,:2],expected[:2])

            # Intervene only in the next episode. Raw returns before the
            # observed boundary must remain exactly independent of it.
            changed = {k:v.clone() for k,v in legacy.items()}
            changed["reward"][1,:2] += 100
            changed["value"][1,:2] += 77
            _, changed_returns = _compute_gae(changed,legacy_cfg)
            torch.testing.assert_close(changed_returns[0,:2],returns[0,:2])
            _, changed_jax = _compute_gae_jax({k:v.numpy() for k,v in changed.items()},legacy_cfg)
            np.testing.assert_allclose(np.asarray(changed_jax)[0,:2],returns[0,:2].numpy(),atol=1e-5)
            original_rewards = buffer.reward.clone()
            buffer.reward[1,:2] += 100
            buffer.compute_gae(last,cfg.gamma,cfg.gae_lambda)
            torch.testing.assert_close(buffer.return_[0,:2],returns[0,:2])
            buffer.reward.copy_(original_rewards)
            buffer.compute_gae(last,cfg.gamma,cfg.gae_lambda)
        before = [p.detach().clone() for p in agent.parameters()]
        metrics = agent.update(buffer,env_step=9)
        assert np.isfinite(metrics.value_loss)
        assert any(not torch.equal(old,new) for old,new in zip(before,agent.parameters()))
    finally:
        env.close()


def test_recurrent_collector_bootstraps_final_frame_before_resetting_memory():
    torch.manual_seed(8)
    env = _make_room()
    cfg = make_ppo_train_config(num_envs=3,num_steps_per_env=3,recurrent=True,lstm_hidden=8,
                               num_learning_epochs=1,num_mini_batches=1)
    model = TorchActorCriticSingleTrunk(cfg)
    original_step = env.step
    recorded = []
    def record_step(actions):
        result = original_step(actions)
        recorded.append(result)
        return result
    env.step = record_step
    try:
        for _ in range(10):
            obs = _start_mixed_episode_boundaries(env)
            hidden = model.initial_hidden(3)
            with torch.no_grad():
                _, _, outgoing = model.step_recurrent(obs,hidden)
            recorded.clear()
            rollout, _ = _collect_rollout(env,model,obs,cfg,hidden=hidden)
            final = recorded[0][3]["timeout_bootstrap_obs"]
            with torch.no_grad():
                _, expected, _ = model.step_recurrent(final,outgoing)
            torch.testing.assert_close(rollout["timeout_bootstrap_value"][0,0],expected[0])
            assert rollout["time_out"][0].tolist() == [1.,0.,0.]
            assert rollout["timeout_bootstrap_value"][0,1:].tolist() == [0.,0.]
        advantages,returns = _compute_gae(rollout,cfg)
        optimizer = torch.optim.Adam(model.parameters(),lr=3e-4)
        before = [p.detach().clone() for p in model.parameters()]
        loss = _ppo_update(model,optimizer,rollout,advantages,returns,cfg)
        assert np.isfinite(loss)
        assert any(not torch.equal(old,new) for old,new in zip(before,model.parameters()))
    finally:
        env.close()


@pytest.mark.parametrize("_repeat", range(10))
def test_sac_trainer_replays_real_final_observations_and_updates_critics(tmp_path, monkeypatch, _repeat):
    from warpcraft.env.diamond.rl import make_diamond_env
    from warpcraft.train.sac import trainer
    from warpcraft.train.sac.config import FlashSACConfig

    torch.manual_seed(19)
    env = make_diamond_env(num_envs=3,exec_mode=0,world_seed=0,
                          cam_res=(32,32),max_episode_length=2,target_milestone=0)
    original_reset, original_step = env.reset, env.step
    transitions, buffers, agents, updates = [], [], [], []
    keys = ("state","action_history")

    def reset_mixed():
        original_reset()
        env.environment.player.step_count[0] = 1
        env.environment.milestones[1,0] = 1
        return env._build_obs()

    def record_step(action):
        result = original_step(action)
        obs,reward,done,extras = result
        transitions.append(({k:v.clone() for k,v in obs.items()},reward.clone(),done.clone(),extras))
        return result

    class RecordingReplay(trainer.SACReplayBuffer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            buffers.append(self)

    class RecordingAgent(trainer.FlashSACAgent):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.initial_actor = [p.detach().clone() for p in self.actor.parameters()]
            agents.append(self)

        def update(self,batch,env_step):
            with torch.no_grad():
                embedded = self._embed(batch.next_image,batch.next_mlp)
                log_probs = self.actor(embedded).log_softmax(-1)
                q = torch.minimum(self.target_critic1(embedded),self.target_critic2(embedded))
                value = (log_probs.exp()*(q-self.cfg.alpha*log_probs)).sum(-1)
                expected_target = batch.reward + self.cfg.gamma*(~batch.done).float()*value
            result = super().update(batch,env_step)
            assert result.target_q_mean == pytest.approx(float(expected_target.mean()),abs=1e-5)
            updates.append(result)
            return result

    env.reset, env.step = reset_mixed, record_step
    monkeypatch.setattr(trainer,"SACReplayBuffer",RecordingReplay)
    monkeypatch.setattr(trainer,"FlashSACAgent",RecordingAgent)
    cfg = FlashSACConfig(num_envs=3,image_size=32,impala_channels=(4,4,4),
        impala_n_res_blocks=1,embed_dim=8,hidden_dim=16,n_blocks=1,
        batch_size=3,buffer_size=16,warmup_steps=0,max_env_steps=12,
        utd_numerator=1,utd_denominator=3,device="cpu",exec_mode=0,
        log_every_updates=1,mem_log_every_updates=0)
    try:
        trainer.run(cfg,env,keys,tmp_path,None,None)
        replay = buffers[0]
        assert transitions[0][2].tolist() == [1.,1.,0.]
        assert transitions[0][3]["time_outs"].tolist() == [1.,0.,0.]
        differs_from_reset = False
        for step,(obs,_,done,extras) in enumerate(transitions):
            final = extras.get("pre_reset_obs",obs)
            final_image = trainer._img_uint8(final)
            next_image = trainer._img_uint8(obs)
            final_state = trainer._flatten_mlp_obs(final,keys)
            next_state = trainer._flatten_mlp_obs(obs,keys)
            for world in range(3):
                row = step*3+world
                expected_image = final_image[world] if done[world] else next_image[world]
                expected_state = final_state[world] if done[world] else next_state[world]
                assert torch.equal(replay._next_image[row],expected_image)
                assert torch.equal(replay._next_mlp[row],expected_state)
                terminal = bool(done[world]) and not bool(extras["time_outs"][world])
                assert bool(replay._done[row]) == terminal
                if done[world] and not torch.equal(final_state[world],next_state[world]):
                    differs_from_reset = True
        assert differs_from_reset
        assert len(updates) == 4
        assert all(np.isfinite(update.critic_loss) for update in updates)
        assert any(not torch.equal(old,new) for old,new in zip(agents[0].initial_actor,agents[0].actor.parameters()))
        assert len([json.loads(line) for line in (tmp_path/"metrics.jsonl").read_text().splitlines()]) == 4
    finally:
        env.close()


def _fast_ppo_rollout(env, agent, cfg, buffer, *, log_prob_offset, reward_value):
    # Three real steps of the escape room with the given reward, storing each
    # action's log-prob shifted by log_prob_offset.
    obs = env.reset()
    buffer.reset()
    for _ in range(cfg.rollout_horizon):
        image = (obs["image"].permute(0,2,3,1)*255).round().to(torch.uint8)
        with torch.no_grad():
            action, log_prob, value = agent.act(image, obs["state"])
        obs, _, done, extras = env.step(torch.zeros(cfg.num_envs, 2))
        timeout = extras["time_outs"]
        buffer.add(image, obs["state"], action, log_prob + log_prob_offset, value,
                   torch.full_like(value, reward_value), done*(1-timeout), timeout)
    with torch.no_grad():
        last = agent.value_only((obs["image"].permute(0,2,3,1)*255).round().to(torch.uint8), obs["state"])
    buffer.compute_gae(last, cfg.gamma, cfg.gae_lambda)


def test_a_fast_ppo_update_survives_a_huge_gap_from_the_behaviour_policy():
    # exp(new - old) overflowed to inf once the log-prob gap passed ~88; with
    # a negative advantage the clipped objective took min(-inf, ...) and the
    # update turned every parameter NaN.
    torch.manual_seed(5)
    env = _make_room()
    cfg = PPOConfig(num_envs=3, image_size=32, num_actions=3, mlp_obs_dim=6,
        impala_channels=(4,4,4), impala_n_res_blocks=1, embed_dim=8, hidden_dim=16,
        n_blocks=1, rollout_horizon=3, num_minibatches=1, update_epochs=1,
        device="cpu", compile_mode="", use_amp=False, normalize_advantage=False)
    agent = PPOAgent(cfg)
    buffer = RolloutBuffer(3,3,(32,32,3),6,torch.device("cpu"))
    try:
        _fast_ppo_rollout(env, agent, cfg, buffer, log_prob_offset=-100.0, reward_value=-1.0)
        assert bool((buffer.advantage < 0).all())
        metrics = agent.update(buffer, env_step=0)
        assert all(np.isfinite(value) for value in (metrics.policy_loss, metrics.value_loss))
        assert all(bool(torch.isfinite(parameter).all()) for parameter in agent.parameters())
    finally:
        env.close()


def test_a_fast_ppo_epoch_trains_on_every_sample_when_minibatches_do_not_divide_it():
    # 9 samples in 4 minibatches: slicing by 9 // 4 used 8 and left one out of
    # every epoch.
    torch.manual_seed(6)
    env = _make_room()
    cfg = PPOConfig(num_envs=3, image_size=32, num_actions=3, mlp_obs_dim=6,
        impala_channels=(4,4,4), impala_n_res_blocks=1, embed_dim=8, hidden_dim=16,
        n_blocks=1, rollout_horizon=3, num_minibatches=4, update_epochs=1,
        device="cpu", compile_mode="", use_amp=False)
    agent = PPOAgent(cfg)
    buffer = RolloutBuffer(3,3,(32,32,3),6,torch.device("cpu"))
    try:
        _fast_ppo_rollout(env, agent, cfg, buffer, log_prob_offset=0.0, reward_value=0.0)
        seen = []
        split = buffer.iter_minibatches

        def counting(num_minibatches):
            for batch in split(num_minibatches):
                seen.append(batch.action.clone())
                yield batch

        buffer.iter_minibatches = counting
        agent.update(buffer, env_step=0)
        assert len(seen) == 4 and sum(int(batch.numel()) for batch in seen) == 9
    finally:
        env.close()


def test_stepping_an_fpv_env_leaves_the_caller_s_actions_untouched():
    # The adapters clamped actions in place, and as_tensor hands back the
    # caller's own tensor when dtype and device match, so stepping rewrote
    # the actions a policy had sampled (and computes its log-probs from).
    from warpcraft.env.diamond.rl import make_diamond_env

    env = _make_room(num_envs=2)
    diamond = make_diamond_env(num_envs=2, exec_mode=0, world_seed=0, cam_res=(32, 32), max_episode_length=4)
    try:
        env.reset()
        continuous = torch.tensor([[2.0, -3.0], [0.5, 1.5]])
        env.step(continuous)
        assert continuous.tolist() == [[2.0, -3.0], [0.5, 1.5]]
        diamond.reset()
        discrete = torch.tensor([10_000, -5], dtype=torch.long)
        diamond.step(discrete)
        assert discrete.tolist() == [10_000, -5]
    finally:
        env.close()
        diamond.close()


def test_a_curriculum_target_reached_on_the_last_step_ends_as_a_success():
    # The engine also raises its time limit on the last step, and the
    # Diamond adapter reported that step as a timeout even when the target
    # was reached on it, so PPO bootstrapped a finished task.
    from warpcraft.env.diamond.rl import make_diamond_env

    env = make_diamond_env(num_envs=2, exec_mode=0, world_seed=0, cam_res=(32, 32), max_episode_length=5,
                           target_milestone=0)
    try:
        env.reset()
        env.environment.player.step_count[:] = 4
        env.environment.milestones[0, 0] = 1
        _, _, done, extras = env.step(torch.zeros(2, dtype=torch.long))
        assert done.tolist() == [1.0, 1.0]
        assert extras["curriculum_target_reached"].tolist() == [1.0, 0.0]
        assert extras["time_outs"].tolist() == [0.0, 1.0]
    finally:
        env.close()
