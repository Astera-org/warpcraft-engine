from __future__ import annotations

# Checkpoint checks collect real environment transitions and run the actual
# optimizer before saving. Loading must preserve learned tensors and optimizer
# moments, then continue training into a second checkpoint.
from dataclasses import replace
import ast
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from warpcraft.env.diamond.rl import make_diamond_env
from warpcraft.train.checkpoint_io import load_training_checkpoint, validate_policy_contract


def test_legacy_diamond_cli_trains_and_resumes_with_default_camera(tmp_path):
    first, second = tmp_path/'first.pt', tmp_path/'continued.pt'
    command = [sys.executable, '-m', 'warpcraft.train.torch_ppo', 'diamond',
               '--num_envs', '2', '--max_iterations', '1',
               '--num_steps_per_env', '8', '--num_learning_epochs', '1',
               '--exec-mode', '0']
    environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1')
    for target, resume in ((first, []), (second, ['--load-checkpoint', str(first)])):
        process = subprocess.run(command + ['--save-checkpoint', str(target)] + resume,
                                 env=environment, capture_output=True, text=True,
                                 check=True)
        metrics = ast.literal_eval(process.stdout.strip().splitlines()[-1])
        assert metrics['total_env_steps'] == 16
        assert math.isfinite(metrics['last_loss'])
    original = torch.load(first, map_location='cpu', weights_only=True)
    continued = torch.load(second, map_location='cpu', weights_only=True)
    assert original['optimizer_state_dict']['state']
    for key, state in original['optimizer_state_dict']['state'].items():
        assert continued['optimizer_state_dict']['state'][key]['step'] > state['step']
    assert all(torch.isfinite(value).all() for value in continued['model_state_dict'].values())
    assert any(not torch.equal(value, continued['model_state_dict'][name])
               for name, value in original['model_state_dict'].items())


@pytest.mark.parametrize('lane', ['ppo', 'sac'])
def test_train_save_load_and_continue_with_optimizer_state(tmp_path, lane, monkeypatch):
    env = make_diamond_env(num_envs=2, exec_mode=0, world_seed=0,
                          cam_res=(32,32), max_episode_length=3)
    common = dict(num_envs=2,image_size=32,impala_channels=(4,4,4),
        impala_n_res_blocks=1,embed_dim=8,hidden_dim=16,n_blocks=1,
        max_env_steps=8,device='cpu',exec_mode=0)
    if lane == 'ppo':
        from warpcraft.train.ppo.config import PPOConfig
        from warpcraft.train.ppo import trainer
        cfg = PPOConfig(**common,rollout_horizon=2,num_minibatches=1,
                        update_epochs=1,compile_mode='',use_amp=False,mem_log_every_iters=0)
        kind, optimizer_key = 'ppo', 'optimizer'
    else:
        from warpcraft.train.sac.config import FlashSACConfig
        from warpcraft.train.sac import trainer
        cfg = FlashSACConfig(**common,batch_size=2,buffer_size=16,warmup_steps=0,
                             utd_numerator=1,utd_denominator=2,mem_log_every_updates=0)
        kind, optimizer_key = 'flashsac', 'critic_optimizer'
    first, second = tmp_path/'nested/first.pt', tmp_path/'continued/second.pt'
    try:
        trainer.run(cfg,env,('state','action_history'),tmp_path/'first',first,None)
        saved = load_training_checkpoint(first,model_kind=kind,device='cpu')
        assert saved[optimizer_key]['state']
        assert all(float(row['step']) > 0 for row in saved[optimizer_key]['state'].values())
        previous_steps = {key: float(value['step']) for key,value in saved[optimizer_key]['state'].items()}
        trainer.run(replace(cfg,max_env_steps=16),env,('state','action_history'),tmp_path/'next',second,first)
        continued = load_training_checkpoint(second,model_kind=kind,device='cpu')
        assert continued['env_step'] > saved['env_step']
        assert all(float(continued[optimizer_key]['state'][key]['step']) > step
                   for key,step in previous_steps.items())
        assert any(not torch.equal(value,continued['agent'][name])
                   for name,value in saved['agent'].items())
        from warpcraft.train.checkpoint_io import save_training_checkpoint
        previous = second.read_bytes()
        def interrupted_save(*args,**kwargs):
            raise OSError('simulated interrupted checkpoint write')
        with monkeypatch.context() as patch:
            patch.setattr(torch,'save',interrupted_save)
            with pytest.raises(OSError,match='interrupted'):
                save_training_checkpoint(continued,second)
        assert second.read_bytes() == previous
        assert load_training_checkpoint(second,model_kind=kind,device='cpu')['env_step'] == continued['env_step']
        with pytest.raises(ValueError, match='image_size'):
            validate_policy_contract(saved,replace(cfg,image_size=64))
        with pytest.raises(ValueError, match='not a'):
            load_training_checkpoint(first,model_kind='dreamerv3',device='cpu')
    finally:
        env.close()


def test_fast_ppo_checkpoints_load_across_compile_and_play_recurrent_policies(tmp_path):
    # A compiled run wraps encoder/actor/critic as `<name>._orig_mod`; its
    # checkpoints must still load into the eager agents the viewer and the
    # MineRL eval build, and eager checkpoints must load into compiled agents.
    # Recurrent checkpoints must step their LSTM in both consumers.
    from warpcraft.train.ppo import trainer
    from warpcraft.train.ppo.agent import PPOAgent
    from warpcraft.train.ppo.config import PPOConfig
    from warpcraft.utils.viewer_policies import load_viewer_policy

    viewer_keys = ("inventory", "equipped", "inventory_max", "health", "hunger", "breath")
    env = make_diamond_env(num_envs=2, exec_mode=0, world_seed=0, cam_res=(32, 32), max_episode_length=3)
    base = PPOConfig(num_envs=2, image_size=32, impala_channels=(4, 4, 4), impala_n_res_blocks=1, embed_dim=8,
                     hidden_dim=16, n_blocks=1, max_env_steps=8, device='cpu', exec_mode=0, rollout_horizon=2,
                     num_minibatches=1, update_epochs=1, compile_mode='', use_amp=False, mem_log_every_iters=0)
    feedforward, recurrent = tmp_path / 'feedforward.pt', tmp_path / 'recurrent.pt'
    try:
        trainer.run(base, env, viewer_keys, tmp_path / 'ff', feedforward, None)
        trainer.run(replace(base, recurrent=True, lstm_hidden=16), env, viewer_keys, tmp_path / 'rec', recurrent, None)

        saved = load_training_checkpoint(feedforward, model_kind='ppo', device='cpu')
        compiled = PPOAgent(PPOConfig(**{**saved['config'], 'compile_mode': 'default'}))
        assert hasattr(compiled.encoder, '_orig_mod')
        compiled.load_state_dict(saved['agent'], strict=True)
        exported = compiled.state_dict()
        assert not any('_orig_mod' in key for key in exported)
        assert all(torch.equal(exported[key], value) for key, value in saved['agent'].items())
        legacy = tmp_path / 'compiled_keys.pt'
        torch.save({**saved, 'agent': {key.replace('encoder.', 'encoder._orig_mod.', 1): value
                                       for key, value in saved['agent'].items()}}, legacy)

        viewer_env = make_diamond_env(num_envs=1, exec_mode=0, world_seed=0, cam_res=(32, 32), max_episode_length=3)
        try:
            for path in (legacy, recurrent):
                policy = load_viewer_policy(str(path), viewer_env.environment)
                policy.sample_action(viewer_env.environment)
                if path == recurrent:
                    assert any(tensor.abs().sum() > 0 for tensor in policy._hidden)
                    policy.reset_episode_state()
                    assert all(tensor.abs().sum() == 0 for tensor in policy._hidden)
        finally:
            viewer_env.close()

        # The MineRL eval script builds its own eager agent. Its observation
        # adapter needs MineRL's OpenCV, so feed the policy step directly.
        scripts = str(Path(__file__).resolve().parents[1] / 'scripts')
        sys.path.insert(0, scripts)
        try:
            import eval_minerl_diamond
        finally:
            sys.path.remove(scripts)
        for path in (legacy, recurrent):
            agent, cfg = eval_minerl_diamond.load_policy(str(path), 'cpu')
            hidden = agent.initial_hidden(1) if agent.recurrent else None
            image, mlp = torch.zeros(1, 3, cfg.image_size, cfg.image_size), torch.zeros(1, cfg.mlp_obs_dim)
            action, hidden = eval_minerl_diamond.choose_action(agent, image, mlp, hidden, deterministic=True)
            assert 0 <= action < cfg.num_actions
            assert (hidden is not None) == (path == recurrent)
    finally:
        env.close()


def test_dreamer_terminal_frame_and_deferred_first_state():
    from warpcraft.train.dreamerv3.batched_env import BatchedDiamondEnv
    adapter = BatchedDiamondEnv(num_envs=3,exec_mode=0,
        env_kwargs=dict(world_seed=0,cam_res=(32,32),max_episode_length=2,target_milestone=0))
    env = adapter._env.environment
    action = torch.zeros((3,adapter.action_space.shape[0]))
    try:
        for _ in range(10):
            # The initial reset transition is returned without consuming input.
            adapter._first_call = True
            first, done = adapter.step(action,torch.zeros(3,dtype=torch.bool))
            assert first['is_first'].all() and not done.any()
            adapter._env.reset()
            env.player.step_count[0] = 1
            env.milestones[1,0] = 1
            terminal, done = adapter.step(action,done)
            assert done.tolist() == [True,True,False]
            assert terminal['is_terminal'].flatten().tolist() == [False,True,False]
            assert terminal['milestone_depth'][1].item() == 1
            assert not terminal['is_first'].any()
            reset, _ = adapter.step(action,done)
            assert reset['is_first'].flatten().tolist() == [True,True,False]
            assert not reset['is_terminal'][:2].any()
    finally:
        adapter._env.close()


def test_dreamer_reset_step_runs_a_noop_and_carries_no_reward():
    # The trainer passes the action it chose from a finished env's terminal
    # frame into the next step, masking only the copy it stores. Warpcraft
    # has already reset that env, so the stale action ran on the new episode,
    # and the reset step's reward reached the `is_first` frame, though the
    # trainer counts no step for it. World 0 finishes; both worlds then send
    # "turn left", and world 0 is starving so its reset step loses health.
    from warpcraft.train.dreamerv3.batched_env import BatchedDiamondEnv
    adapter = BatchedDiamondEnv(num_envs=2,exec_mode=0,
        env_kwargs=dict(world_seed=0,cam_res=(32,32),max_episode_length=4,target_milestone=0))
    env = adapter._env.environment
    turn_left = torch.zeros((2,adapter.action_space.shape[0]))
    turn_left[:,4] = 1.0
    try:
        _, done = adapter.step(turn_left,torch.zeros(2,dtype=torch.bool))
        env.player.step_count[0] = 3
        _, done = adapter.step(turn_left,done)
        assert done.tolist() == [True,False]
        yaw = env.player.yaw.clone()
        env.player.health[0] = 0.5
        env.player.hunger[0] = 0.0
        reset, done = adapter.step(turn_left,done)
        assert reset['is_first'].flatten().tolist() == [True,False]
        assert float(env.player.yaw[0]) == float(yaw[0]), "the terminal frame's action ran on the new episode"
        assert float(env.player.yaw[1]) != float(yaw[1])
        assert float(env.player.health[0]) < 0.5
        assert float(reset['reward'][0]) == 0.0
        nxt, _ = adapter.step(turn_left,done)
        assert not nxt['is_first'].any()
        assert float(nxt['reward'][0]) < 0.0
    finally:
        adapter._env.close()


@pytest.mark.parametrize('_repeat',range(10))
def test_dreamer_world_model_update_checkpoint_roundtrip(tmp_path,_repeat):
    from warpcraft.train.dreamerv3 import _vendored
    from warpcraft.train.dreamerv3.batched_env import BatchedDiamondEnv
    from warpcraft.train.dreamerv3.config import DreamerV3Overrides,build_dreamerv3_config
    from warpcraft.train.dreamerv3.__main__ import _save_state,_restore_state
    torch.manual_seed(42)
    config = build_dreamerv3_config(DreamerV3Overrides(device='cpu',num_envs=2,
        model_size='size3M',batch_size=2,batch_length=2,buffer_size=64,compile=False))
    adapter = BatchedDiamondEnv(num_envs=2,exec_mode=0,
        env_kwargs=dict(world_seed=0,cam_res=(32,32),max_episode_length=100))
    agent = _vendored.Dreamer(config.model,adapter.observation_space,adapter.action_space).to('cpu')
    buffer = _vendored.Buffer(config.buffer)
    state = agent.get_initial_state(2)
    action,done = state['prev_action'],torch.zeros(2,dtype=torch.bool)
    try:
        initial = [param.detach().clone() for param in agent.parameters()]
        for _ in range(8):
            trans,done = adapter.step(action,done)
            action,state = agent.act(trans,state)
            trans['action'],trans['stoch'],trans['deter'] = action,state['stoch'],state['deter']
            trans['episode'] = torch.arange(2)
            buffer.add_transition(trans.detach())
        agent.update(buffer)
        assert all(torch.isfinite(param).all() for param in agent.parameters())
        assert any(not torch.equal(before,after) for before,after in zip(initial,agent.parameters()))
        path = tmp_path/'nested/dreamer.pt'
        _save_state(agent,path,metadata={'model_size':'size3M'})
        payload = load_training_checkpoint(path,model_kind='dreamerv3',device='cpu')
        restored = _vendored.Dreamer(config.model,adapter.observation_space,adapter.action_space).to('cpu')
        _restore_state(restored,payload)
        assert restored._scheduler.last_epoch == agent._scheduler.last_epoch
        assert restored._slow_value_updates == agent._slow_value_updates
        for name,value in agent.state_dict().items():
            assert torch.equal(value,restored.state_dict()[name])
        assert payload['optims_state_dict']
        for _ in range(10):
            torch.manual_seed(42)
            expected,_ = agent.act(trans,agent.get_initial_state(2),eval=True)
            torch.manual_seed(42)
            actual,_ = restored.act(trans,restored.get_initial_state(2),eval=True)
            assert torch.equal(expected,actual)
        restored.update(buffer)
    finally:
        adapter._env.close()


def test_the_viewer_plays_flashsac_and_feed_forward_maze_checkpoints_on_the_environment_device(tmp_path):
    # The viewer put every policy on the first CUDA device whenever one
    # existed, so a CPU environment on a CUDA host (or one on another GPU)
    # got a policy on the wrong device. It had no FlashSAC loader, and a
    # feed-forward new_memory_maze checkpoint raised KeyError looking for an
    # LSTM it does not have.
    from warpcraft.env.new_memory_maze import create_new_memory_maze
    from warpcraft.resources import ResourceId
    from warpcraft.train.configs import PPOTrainConfig
    from warpcraft.train.sac.agent import FlashSACAgent
    from warpcraft.train.sac.config import FlashSACConfig
    from warpcraft.train.sac.trainer import _make_checkpoint
    from warpcraft.train.torch_ppo import TorchActorCriticSingleTrunk
    from warpcraft.utils.viewer_policies import load_viewer_policy

    sac_cfg = FlashSACConfig(num_envs=1, image_size=32, impala_channels=(4, 4, 4), impala_n_res_blocks=1,
                             embed_dim=8, hidden_dim=16, n_blocks=1, mlp_obs_dim=387, device='cpu')
    sac_path = tmp_path / 'flashsac.pt'
    diamond = make_diamond_env(num_envs=1, exec_mode=0, world_seed=0, cam_res=(32, 32), max_episode_length=3)
    torch.save(_make_checkpoint(FlashSACAgent(sac_cfg), sac_cfg, diamond, env_step=0, update_step=0), sac_path)
    try:
        policy = load_viewer_policy(str(sac_path), diamond.environment)
        assert next(policy.model.parameters()).device == diamond.environment.torch_device
        for _ in range(3):
            codes = policy.sample_action(diamond.environment)
            assert len(codes) == 4
    finally:
        diamond.close()

    with ResourceId('warpcraft.env.new_memory_maze', 'bank.npz').path() as bank:
        maze = create_new_memory_maze(bank_path=bank, num_worlds=1, auto_reset=False, exec_mode=0,
                                      render_width=32, render_height=32)
    try:
        for recurrent in (False, True):
            model = TorchActorCriticSingleTrunk(PPOTrainConfig(state_dim=6, recurrent=recurrent, lstm_hidden=16))
            path = tmp_path / f'maze_{recurrent}.pt'
            torch.save({'model_state_dict': model.state_dict(), 'env_name': 'new_memory_maze',
                        'resolved_state_dim': 6}, path)
            policy = load_viewer_policy(str(path), maze)
            assert next(policy.model.parameters()).device == maze.torch_device
            assert policy.sample_action(maze) is not None
    finally:
        maze.close()


@pytest.mark.parametrize('lane', ['ppo', 'sac'])
def test_the_viewer_replays_fast_ppo_and_flashsac_with_their_training_look_and_pitch(tmp_path, lane):
    # Fast PPO and FlashSAC checkpoints recorded none of the Diamond settings
    # they trained under, so the viewer replayed them at the engine's 5 deg
    # look step and 89 deg pitch limit instead of the 15 deg and 60 deg of
    # training: the policy turned at a third of its trained rate.
    import argparse
    from warpcraft.train.diamond_options import DIAMOND_LOOK_DELTA_DEG, DIAMOND_MOVE_SPEED
    from warpcraft.train.envs import DIAMOND_PITCH_MAX_DEG
    from warpcraft.utils.web_viewer import create_environment, diamond_viewer_settings

    env = make_diamond_env(num_envs=2, exec_mode=0, world_seed=3, cam_res=(32, 32), max_episode_length=3,
                           move_speed=DIAMOND_MOVE_SPEED, look_delta_deg=DIAMOND_LOOK_DELTA_DEG)
    common = dict(num_envs=2, image_size=32, impala_channels=(4, 4, 4), impala_n_res_blocks=1, embed_dim=8,
                  hidden_dim=16, n_blocks=1, max_env_steps=4, device='cpu', exec_mode=0)
    checkpoint = tmp_path/'policy.pt'
    try:
        if lane == 'ppo':
            from warpcraft.train.ppo import trainer
            from warpcraft.train.ppo.config import PPOConfig
            cfg = PPOConfig(**common, rollout_horizon=2, num_minibatches=1, update_epochs=1,
                            compile_mode='', use_amp=False, mem_log_every_iters=0)
        else:
            from warpcraft.train.sac import trainer
            from warpcraft.train.sac.config import FlashSACConfig
            cfg = FlashSACConfig(**common, batch_size=2, buffer_size=16, warmup_steps=0,
                                 utd_numerator=1, utd_denominator=2, mem_log_every_updates=0)
        trainer.run(cfg, env, ('state', 'action_history'), tmp_path/'logs', checkpoint, None)
    finally:
        env.close()
    args = argparse.Namespace(policy_checkpoint=str(checkpoint), diamond_world_seed=None, world_seed=None,
                              diamond_move_speed=None, diamond_look_delta_deg=None)
    settings = diamond_viewer_settings(args)
    assert settings == {'world_seed': 3, 'move_speed': DIAMOND_MOVE_SPEED,
                        'look_delta_deg': DIAMOND_LOOK_DELTA_DEG, 'pitch_max_deg': DIAMOND_PITCH_MAX_DEG}
    runtime = create_environment('diamond', None, 0, 0, render_width=32, render_height=32,
                                 diamond_world_seed=settings['world_seed'],
                                 diamond_move_speed=settings['move_speed'],
                                 diamond_look_delta_deg=settings['look_delta_deg'],
                                 diamond_pitch_max_deg=settings['pitch_max_deg'], policy_driven=True)
    try:
        movement = runtime.environment.movement
        assert movement.look_delta_deg == pytest.approx(DIAMOND_LOOK_DELTA_DEG)
        assert movement.pitch_max_deg == pytest.approx(DIAMOND_PITCH_MAX_DEG)
    finally:
        runtime.environment.close()


def test_a_flashsac_update_counts_each_batch_once_and_targets_follow_the_source():
    # The evaluation-only forward passes ran in training mode, so one update
    # folded its batch into the actor's and critics' BatchNorm statistics
    # twice, the target critics kept statistics from their own passes, and
    # the soft update moved weights only.
    import torch.nn as nn
    from warpcraft.train.sac.agent import FlashSACAgent
    from warpcraft.train.sac.config import FlashSACConfig
    from warpcraft.train.sac.replay import ReplaySample

    torch.manual_seed(0)
    cfg = FlashSACConfig(num_envs=1, image_size=16, impala_channels=(4, 4, 4), impala_n_res_blocks=1, embed_dim=8,
                         hidden_dim=16, n_blocks=2, mlp_obs_dim=5, device='cpu', tau=0.25)
    agent = FlashSACAgent(cfg)
    agent.train()
    folds = {}

    def count(name):
        def hook(layer, _inputs):
            if layer.training and layer.momentum != 0.0:
                folds[name] = folds.get(name, 0) + 1
        return hook

    for part in ('actor', 'critic1', 'critic2', 'target_critic1', 'target_critic2'):
        for index, layer in enumerate(m for m in getattr(agent, part).modules() if isinstance(m, nn.BatchNorm1d)):
            layer.register_forward_pre_hook(count(f'{part}.{index}'))
    before = {name: buffer.clone() for name, buffer in agent.target_critic1.named_buffers()}
    batch = ReplaySample(
        image=torch.randint(0, 256, (6, 16, 16, 3), dtype=torch.uint8), mlp=torch.randn(6, 5),
        action=torch.randint(0, cfg.num_actions, (6,)), reward=torch.randn(6),
        next_image=torch.randint(0, 256, (6, 16, 16, 3), dtype=torch.uint8), next_mlp=torch.randn(6, 5),
        done=torch.zeros(6, dtype=torch.bool))
    agent.update(batch, env_step=0)

    for part in ('actor', 'critic1', 'critic2'):
        assert [folds.get(f'{part}.{i}', 0) for i in range(cfg.n_blocks)] == [1] * cfg.n_blocks, (part, folds)
    assert not any(name.startswith('target') for name in folds), folds
    source = dict(agent.critic1.named_buffers())
    for name, buffer in agent.target_critic1.named_buffers():
        if buffer.is_floating_point():
            torch.testing.assert_close(buffer, (1 - cfg.tau) * before[name] + cfg.tau * source[name])
        else:
            assert torch.equal(buffer, source[name])


def test_a_resumed_flashsac_run_refills_its_buffer_before_updating(tmp_path):
    # The replay buffer is not checkpointed. Warm-up counted from env step
    # 0, so a resumed run was already past it and updated on its first
    # batch_size transitions.
    from warpcraft.train.sac import trainer
    from warpcraft.train.sac.config import FlashSACConfig

    env = make_diamond_env(num_envs=2, exec_mode=0, world_seed=0, cam_res=(32, 32), max_episode_length=3)
    cfg = FlashSACConfig(num_envs=2, image_size=32, impala_channels=(4, 4, 4), impala_n_res_blocks=1, embed_dim=8,
                         hidden_dim=16, n_blocks=1, max_env_steps=8, device='cpu', exec_mode=0, batch_size=2,
                         buffer_size=16, warmup_steps=0, utd_numerator=1, utd_denominator=2, mem_log_every_updates=0)
    first, second = tmp_path / 'first.pt', tmp_path / 'second.pt'
    try:
        trainer.run(cfg, env, ('state', 'action_history'), tmp_path / 'a', first, None)
        saved = load_training_checkpoint(first, model_kind='flashsac', device='cpu')
        assert saved['update_step'] > 0
        trainer.run(replace(cfg, max_env_steps=int(saved['env_step']) + 4, warmup_steps=6),
                    env, ('state', 'action_history'), tmp_path / 'b', second, first)
        resumed = load_training_checkpoint(second, model_kind='flashsac', device='cpu')
        assert resumed['env_step'] == saved['env_step'] + 4
        assert resumed['update_step'] == saved['update_step'], "the resumed run updated before refilling"
    finally:
        env.close()


@pytest.mark.parametrize('lane', ['ppo', 'sac'])
def test_the_seed_flag_makes_a_training_run_repeatable(tmp_path, monkeypatch, lane):
    # --seed was stored and never applied: two runs with one seed trained
    # different weights.
    if lane == 'ppo':
        from warpcraft.train.ppo.__main__ import main
        flags = ['diamond', '--num_envs', '2', '--max-env-steps', '8', '--rollout-horizon', '2', '--num-minibatches', '1',
                 '--update-epochs', '1', '--image-size', '32', '--compile-mode', '', '--no-amp']
        command = 'warpcraft.train.ppo'
    else:
        from warpcraft.train.sac.__main__ import main
        flags = ['diamond', '--num_envs', '2', '--max-env-steps', '8', '--image-size', '32', '--batch-size', '2',
                 '--buffer-size', '16', '--warmup-steps', '0', '--utd-num', '1', '--utd-denom', '2']
        command = 'warpcraft.train.sac'

    def train(seed, name):
        path = tmp_path / f'{name}.pt'
        monkeypatch.setattr(sys, 'argv', [command, *flags, '--exec-mode', '0', '--seed', str(seed),
                                          '--logdir', str(tmp_path / name), '--save-checkpoint', str(path)])
        assert main() in (0, None)
        return load_training_checkpoint(path, model_kind='ppo' if lane == 'ppo' else 'flashsac', device='cpu')['agent']

    first, again, other = train(7, 'first'), train(7, 'again'), train(8, 'other')
    assert all(torch.equal(first[name], again[name]) for name in first)
    assert any(not torch.equal(first[name], other[name]) for name in first)


def _rnd_optimizer_steps(rnd_state: dict) -> list[float]:
    return [float(row['step']) for row in rnd_state['optimizer']['state'].values()]


@pytest.mark.parametrize('lane', ['torch_ppo', 'torch_ppo_transf', 'fast_ppo'])
def test_rnd_runs_report_the_task_reward_and_resume_their_rnd_state(tmp_path, monkeypatch, lane):
    # An RND run folds a novelty bonus into the reward it trains on. The
    # reward it reports (the number --save-best-checkpoint-by-reward also
    # ranks by) must stay the task's own, and a resumed run must continue the
    # saved predictor, normalizers and optimizer instead of a fresh draw.
    first, second = tmp_path/'first.pt', tmp_path/'second.pt'
    task_rewards: list[torch.Tensor] = []
    if lane == 'fast_ppo':
        from warpcraft.train.ppo import trainer
        from warpcraft.train.ppo.config import PPOConfig
        from warpcraft.train.ppo.rollout import RolloutBuffer

        class RecordingRolloutBuffer(RolloutBuffer):
            def add(self, **step):
                task_rewards.append(step['reward'].clone())
                super().add(**step)

        monkeypatch.setattr(trainer, 'RolloutBuffer', RecordingRolloutBuffer)
        env = make_diamond_env(num_envs=2, exec_mode=0, world_seed=0,
                               cam_res=(32,32), max_episode_length=3)
        cfg = PPOConfig(num_envs=2, image_size=32, impala_channels=(4,4,4),
                        impala_n_res_blocks=1, embed_dim=8, hidden_dim=16, n_blocks=1,
                        max_env_steps=8, device='cpu', exec_mode=0, rollout_horizon=2,
                        num_minibatches=1, update_epochs=1, compile_mode='', use_amp=False,
                        mem_log_every_iters=0, log_every_iters=1,
                        rnd_enabled=True, rnd_coef=10.0)
        try:
            trainer.run(cfg, env, ('state','action_history'), tmp_path/'first', first, None)
            import json
            logged = json.loads((tmp_path/'first'/'metrics.jsonl').read_text().splitlines()[-1])
            assert logged['rollout/reward_mean'] == pytest.approx(float(torch.stack(task_rewards[-2:]).mean()))
            trainer.run(replace(cfg, max_env_steps=16), env, ('state','action_history'),
                        tmp_path/'next', second, first)
        finally:
            env.close()
        saved = load_training_checkpoint(first, model_kind='ppo', device='cpu')
        continued = load_training_checkpoint(second, model_kind='ppo', device='cpu')
        resumed_iterations, resumed_samples = 2, 8
    else:
        if lane == 'torch_ppo':
            from warpcraft.train import torch_ppo as module
            from warpcraft.train.configs import make_ppo_train_config
            config = make_ppo_train_config(num_envs=2, num_steps_per_env=4, num_learning_epochs=1,
                                           num_mini_batches=1, max_iterations=2)

            def train(config, **paths):
                return module.train_torch_ppo(env_name='legacy_escape_room', config=config,
                                              exec_mode=0, log_every=0,
                                              rnd_enabled=True, rnd_coef=10.0, **paths)
        else:
            from warpcraft.env.new_memory_maze.bank import save_memory_maze_bank
            from warpcraft.train import torch_ppo_transf as module
            from warpcraft.utils.generate_new_memory_maze_bank import build_bank_array
            bank = tmp_path/'bank.npz'
            save_memory_maze_bank(str(bank), build_bank_array(4, seed=7, maze_size=7, n_targets=2))
            config = module.PPOTransformerTrainConfig(num_envs=2, max_iterations=2,
                num_learning_epochs=1, num_mini_batches=1,
                transformer_dim=16, transformer_heads=2, transformer_layers=1)

            def train(config, **paths):
                return module.train_torch_ppo_transformer(config=config, bank_path=bank,
                    exec_mode=0, log_every=0, new_memory_maze_max_episode_steps=4,
                    rnd_enabled=True, rnd_coef=10.0, **paths)
        collect_rollout = module._collect_rollout

        def recording_collect_rollout(*args, **kwargs):
            result = collect_rollout(*args, **kwargs)
            rollout = result[0] if isinstance(result, tuple) else result
            task_rewards.append(rollout['reward'])
            return result

        monkeypatch.setattr(module, '_collect_rollout', recording_collect_rollout)
        metrics = train(config, save_checkpoint_path=first,
                        save_best_checkpoint_by_reward_path=tmp_path/'best.pt')
        assert metrics['last_rollout_reward_mean'] == pytest.approx(
            float(task_rewards[-1].sum(dim=0).mean()))
        train(replace(config, max_iterations=1), load_checkpoint_path=first,
              save_checkpoint_path=second)
        saved = torch.load(first, weights_only=True)
        continued = torch.load(second, weights_only=True)
        resumed_iterations, resumed_samples = 1, 8
    assert continued['rnd']['obs_stats']['count'] == pytest.approx(
        saved['rnd']['obs_stats']['count'] + resumed_samples)
    assert _rnd_optimizer_steps(continued['rnd']) == [
        step + resumed_iterations for step in _rnd_optimizer_steps(saved['rnd'])]


@pytest.mark.parametrize('lane', ['ppo', 'sac', 'dreamerv3'])
def test_the_trainer_clis_close_their_environment_however_the_run_ends(tmp_path, monkeypatch, lane):
    # The fast PPO, FlashSAC and DreamerV3 entry points built an environment
    # and never closed it, holding its device buffers and streams until the
    # process exited. PPO and FlashSAC run a tiny training; DreamerV3's
    # trainer fails at once, which must still close the environment.
    closed = []
    if lane == 'ppo':
        import warpcraft.train.ppo.__main__ as cli
        flags = ['diamond', '--num_envs', '2', '--max-env-steps', '8', '--rollout-horizon', '2', '--num-minibatches', '1',
                 '--update-epochs', '1', '--image-size', '32', '--compile-mode', '', '--no-amp']
    elif lane == 'sac':
        import warpcraft.train.sac.__main__ as cli
        flags = ['diamond', '--num_envs', '2', '--max-env-steps', '8', '--image-size', '32', '--batch-size', '2',
                 '--buffer-size', '16', '--warmup-steps', '0', '--utd-num', '1', '--utd-denom', '2']
    else:
        import warpcraft.train.dreamerv3.__main__ as cli
        flags = ['diamond', '--num_envs', '2', '--max-env-steps', '8', '--model-size', 'size3M', '--batch-size', '2',
                 '--batch-length', '4', '--buffer-size', '64', '--device', 'cpu']

        def failing_begin(self, *args, **kwargs):
            raise RuntimeError('trainer failed')

        monkeypatch.setattr(cli._vendored.OnlineTrainer, 'begin', failing_begin)
    if lane == 'dreamerv3':
        original_close = cli.BatchedDiamondEnv.close

        def recording_close(self):
            closed.append(lane)
            original_close(self)

        monkeypatch.setattr(cli.BatchedDiamondEnv, 'close', recording_close)
    else:
        build = cli.make_diamond_env

        def recording_build(**kwargs):
            env = build(**kwargs)
            close = env.close

            def recording_close():
                closed.append(lane)
                close()

            env.close = recording_close
            return env

        monkeypatch.setattr(cli, 'make_diamond_env', recording_build)
    monkeypatch.setattr(sys, 'argv', [lane, *flags, '--exec-mode', '0', '--logdir', str(tmp_path / 'logs')])
    if lane == 'dreamerv3':
        with pytest.raises(RuntimeError, match='trainer failed'):
            cli.main()
    else:
        assert cli.main() == 0
    assert closed == [lane]


_DREAMER_TINY_FLAGS = ['diamond', '--num_envs', '2', '--max-env-steps', '16', '--model-size', 'size3M',
                       '--batch-size', '2', '--batch-length', '4', '--buffer-size', '64', '--train-ratio', '8',
                       '--device', 'cpu', '--exec-mode', '0', '--no-compile', '--diamond-max-episode-length', '6']


def test_a_loaded_dreamer_run_continues_its_env_step_count(tmp_path, monkeypatch):
    # The DreamerV3 trainer counted env steps from the replay buffer, which a
    # loaded run starts empty, so the count (logs, saves) restarted at 0 and
    # checkpoints did not record it. A loaded run now carries the count on
    # and trains --max-env-steps more on top.
    from warpcraft.train.dreamerv3.__main__ import main

    for name, extra in (('first', []), ('second', ['--load-checkpoint', str(tmp_path / 'first.pt')])):
        monkeypatch.setattr(sys, 'argv', ['dreamerv3', *_DREAMER_TINY_FLAGS, '--logdir', str(tmp_path / name),
                                          '--save-checkpoint', str(tmp_path / f'{name}.pt'), *extra])
        main()
    first = load_training_checkpoint(tmp_path / 'first.pt', model_kind='dreamerv3', device='cpu')
    second = load_training_checkpoint(tmp_path / 'second.pt', model_kind='dreamerv3', device='cpu')
    assert first['env_step'] >= 16
    assert second['env_step'] >= first['env_step'] + 16


def test_a_dreamer_training_video_keeps_only_an_episode_s_opening_frames(tmp_path, monkeypatch):
    # Every frame of world 0's episode went into the training-video cache on
    # the device until the episode ended: ~442 MiB for a 36,000-step Diamond
    # episode. The cache now stops at TRAIN_VIDEO_MAX_FRAMES (patched to 3
    # here; the episodes last 6 steps).
    from warpcraft.train.dreamerv3 import _vendored
    from warpcraft.train.dreamerv3.__main__ import main

    monkeypatch.setattr(_vendored.trainer, 'TRAIN_VIDEO_MAX_FRAMES', 3)
    videos = []
    monkeypatch.setattr(_vendored.tools.Logger, 'video',
                        lambda self, name, value: videos.append((name, tuple(value.shape))))
    monkeypatch.setattr(sys, 'argv', ['dreamerv3', *_DREAMER_TINY_FLAGS, '--logdir', str(tmp_path / 'logs')])
    main()
    train_videos = [shape for name, shape in videos if name == 'train_video']
    assert train_videos and all(shape[1] == 3 for shape in train_videos)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_a_dreamer_agent_moved_to_cuda_normalizes_returns_there():
    # ReturnEMA kept its quantile range as a plain tensor, so .to() left it
    # on the construction device and the update's return normalization
    # failed in torch.quantile. (The rest of the vendored agent records its
    # device when built, so trainers build it on the run device; this checks
    # only that the return statistics follow the module.)
    from warpcraft.train.dreamerv3 import _vendored
    from warpcraft.train.dreamerv3.batched_env import BatchedDiamondEnv
    from warpcraft.train.dreamerv3.config import DreamerV3Overrides, build_dreamerv3_config

    config = build_dreamerv3_config(DreamerV3Overrides(device='cpu', num_envs=2, model_size='size3M',
                                                       batch_size=2, batch_length=2, buffer_size=64, compile=False))
    adapter = BatchedDiamondEnv(num_envs=2, exec_mode=0, env_kwargs=dict(world_seed=0, cam_res=(32, 32),
                                                                         max_episode_length=100))
    try:
        agent = _vendored.Dreamer(config.model, adapter.observation_space, adapter.action_space).to('cuda')
    finally:
        adapter.close()
    returns = torch.linspace(-3.0, 5.0, 64, device='cuda')
    offset, scale = agent.return_ema(returns)
    assert offset.device.type == 'cuda' and scale.device.type == 'cuda'
    assert agent.return_ema.range.device.type == 'cuda'
    assert bool(torch.isfinite(offset)) and float(scale) >= 1.0


@pytest.mark.parametrize('lane', ['ppo', 'sac', 'dreamerv3'])
def test_the_trainer_clis_close_their_environment_when_setup_fails(tmp_path, monkeypatch, lane):
    # A failure between building the environment and starting the run (a
    # missing reward script, a refused config, an agent that cannot be built)
    # skipped the finally block and left the environment open. Every
    # environment a CLI builds must be closed.
    built, closed = [], []
    if lane == 'ppo':
        import warpcraft.train.ppo.__main__ as cli
        flags = ['diamond', '--num_envs', '2', '--max-env-steps', '8', '--rollout-horizon', '2', '--num-minibatches', '1',
                 '--update-epochs', '1', '--image-size', '32', '--compile-mode', '', '--no-amp',
                 '--auxiliary-reward-script', str(tmp_path / 'missing_reward.py')]
        failure = FileNotFoundError
    elif lane == 'sac':
        import warpcraft.train.sac.__main__ as cli
        flags = ['diamond', '--num_envs', '5', '--max-env-steps', '10', '--image-size', '32', '--batch-size', '2',
                 '--buffer-size', '2', '--warmup-steps', '0', '--utd-denom', '5']
        failure = ValueError
    else:
        import warpcraft.train.dreamerv3.__main__ as cli
        flags = ['diamond', '--num_envs', '2', '--max-env-steps', '8', '--model-size', 'size3M', '--batch-size', '2',
                 '--batch-length', '4', '--buffer-size', '64', '--device', 'cpu']
        failure = RuntimeError

        def failing_agent(*args, **kwargs):
            raise RuntimeError('agent failed')

        monkeypatch.setattr(cli._vendored, 'Dreamer', failing_agent)
    if lane == 'dreamerv3':
        original_init, original_close = cli.BatchedDiamondEnv.__init__, cli.BatchedDiamondEnv.close

        def recording_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            built.append(lane)

        def recording_close(self):
            closed.append(lane)
            original_close(self)

        monkeypatch.setattr(cli.BatchedDiamondEnv, '__init__', recording_init)
        monkeypatch.setattr(cli.BatchedDiamondEnv, 'close', recording_close)
    else:
        build = cli.make_diamond_env

        def recording_build(**kwargs):
            env = build(**kwargs)
            built.append(lane)
            close = env.close

            def recording_close():
                closed.append(lane)
                close()

            env.close = recording_close
            return env

        monkeypatch.setattr(cli, 'make_diamond_env', recording_build)
    monkeypatch.setattr(sys, 'argv', [lane, *flags, '--exec-mode', '0', '--logdir', str(tmp_path / 'logs')])
    with pytest.raises(failure):
        cli.main()
    assert closed == built


def test_a_saved_checkpoint_gets_the_permissions_new_files_get(tmp_path):
    # The atomic save wrote through NamedTemporaryFile, which creates 0600
    # files, so teammates and a viewer running as another user could not
    # read checkpoints a plain torch.save had left world-readable.
    import os
    import stat
    from warpcraft.train.checkpoint_io import save_training_checkpoint

    previous = os.umask(0o022)
    try:
        path = tmp_path / 'run' / 'checkpoint.pt'
        save_training_checkpoint({'model_kind': 'ppo', 'weights': torch.ones(3)}, path)
        save_training_checkpoint({'model_kind': 'ppo', 'weights': torch.zeros(3)}, path)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    assert sorted(entry.name for entry in path.parent.iterdir()) == ['checkpoint.pt']
    assert torch.equal(torch.load(path, weights_only=True)['weights'], torch.zeros(3))
