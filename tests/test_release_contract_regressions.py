from __future__ import annotations

# Exercise public camera/command calls and real RL transitions across moving
# windows and resets. The same scenarios run on CPU and CUDA when available.
import functools
import sys

import numpy as np
import pytest
import torch

from warpcraft.engine.camera_views import CameraPoses
from warpcraft.engine.commands import run_command
from warpcraft.engine.constants import BLOCK_STONE, ITEM_IRON_PICKAXE
from warpcraft.engine.player_position import read_player_pose, set_player_position
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.source_world import SourceWorld, SpawnPose
from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.escape_room import create_escape_room
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.train.envs import FPVEnvConfig, WarpCraftFPVEnv, _default_env_reward
from warpcraft.train.observation_manifest import ObservationManifest
from warpcraft.train.ppo.reward_loader import RewardPreviousState, build_reward_state
from warpcraft.train.ppo.trainer import _build_rnd_input


@pytest.fixture(params=[0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
def exec_mode(request):
    return request.param


def _source():
    voxels = np.zeros((128, 128, 16), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    return SourceWorld(voxels, origin_x=100, origin_y=-200, origin_z=40,
                       spawn=SpawnPose(132.5, -167.5, 44.0))


def test_owned_globo_views_preserve_cached_player_render(exec_mode):
    env = create_globo(GloboConfig(world_seed=7, world_size=(32,32,64),
        world_shape=(32,32,64), weather_dynamic=False, seed_mode=WorldGenMode.STABLE_COMMON),
        num_worlds=2, exec_mode=exec_mode, auto_reset=False, render_width=32, render_height=32)
    try:
        for _ in range(10):
            env.reset()
            env.step()
            env.render(force=True)
            rgba, depth = env.frame.rgba.clone(), env.frame.depth.clone()
            cache = env.presentation.voxel_rgba.clone(), env.presentation.voxel_depth.clone()
            dirty = env.episode.render_dirty.clone()
            player_cameras = env.player_camera_poses()
            cameras = CameraPoses(player_cameras.eye[:1].expand(2,-1),
                                 player_cameras.yaw[:1] + player_cameras.yaw.new_tensor([0.,1.]),
                                 player_cameras.pitch.new_tensor([0.,-.5]))
            frames = env.render_camera_frames(cameras, [0,0])
            assert frames.rgba.shape == (2,32,32,4)
            assert not torch.equal(frames.rgba[0], frames.rgba[1])
            assert torch.equal(env.frame.rgba, rgba)
            torch.testing.assert_close(env.frame.depth, depth, equal_nan=True)
            assert torch.equal(env.episode.render_dirty, dirty)
            assert torch.equal(env.presentation.voxel_rgba, cache[0])
            torch.testing.assert_close(env.presentation.voxel_depth, cache[1], equal_nan=True)
            env.render()
            assert torch.equal(env.frame.rgba, rgba)
            torch.testing.assert_close(env.frame.depth, depth, equal_nan=True)
    finally:
        env.close()


def test_rejected_teleports_preserve_sliding_world_and_pose(exec_mode):
    env = create_world(source_world=_source(), world_shape=(32,32,16),
        num_worlds=1, exec_mode=exec_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        for _ in range(10):
            env.reset()
            env.step()
            env.render(force=True)
            pose = read_player_pose(env)
            before = [value.clone() for value in (env.player.pos, env.player.vel,
                env.player.yaw, env.player.pitch, env.sliding.window_origin_x,
                env.sliding.window_origin_y, env.sliding.ring_base_px,
                env.sliding.ring_base_py, env.world.voxels, env.episode.render_dirty)]
            for command in ('tp 180 -120 44 invalid-angle 0', 'tp 180 -120 44 0',
                            'tp ^1 ^2 ^3 nan 0', 'tp 180 -120 44 facing 180 -120 44',
                            'tp 180 -120 44 0 inf'):
                assert not run_command(env,0,command).ok
                for value, saved in zip((env.player.pos, env.player.vel, env.player.yaw,
                    env.player.pitch, env.sliding.window_origin_x, env.sliding.window_origin_y,
                    env.sliding.ring_base_px, env.sliding.ring_base_py, env.world.voxels,
                    env.episode.render_dirty), before):
                    assert torch.equal(value, saved), command
            assert run_command(env,0,'tp 180 -120 44 facing 180 -110 44').ok
            assert not torch.equal(read_player_pose(env).pos, pose.pos)
            assert float(env.player.yaw[0]) == pytest.approx(0.,abs=1e-5)
            env.step()
            env.render(force=True)
            assert torch.isfinite(env.player.pos).all()
    finally:
        env.close()


def test_globo_fire_packets_ignite_and_expire_through_real_steps(exec_mode):
    from warpcraft.engine.constants import BLOCK_AIR
    from warpcraft.env.globo.flora import BLOCK_FLAME
    from warpcraft.env.globo.weather_kernels import _LIGHTNING_BURST_FLASH_AT_A

    env=create_globo(GloboConfig(world_seed=0,world_size=(64,64,64),
        world_shape=(64,64,64),seed_mode=WorldGenMode.STABLE_COMMON,
        weather='thunderstorm',weather_dynamic=False,lightning_strike_damage=0.,
        lightning_ignite_chance_per_strike=1.,lightning_range_horizontal=0.),num_worlds=1,exec_mode=exec_mode,
        auto_reset=False,render_width=16,render_height=16)
    try:
        for _ in range(10):
            env.reset()
            foot_z=env._sea_level_z+5
            env.world.voxels[0,31:34,31:34,foot_z-1]=BLOCK_STONE
            env.world.voxels[0,31:34,31:34,foot_z:]=BLOCK_AIR
            env.player.pos[0]=env.player.pos.new_tensor([32.5,32.5,float(foot_z)])
            env.player.vel.zero_()
            env.player.on_ground.fill_(1)
            env._reset_globo_fire_state()
            env._lightning_burst_counter.fill_(int(_LIGHTNING_BURST_FLASH_AT_A)+1)
            env.episode.action.zero_()
            env.step()
            env.render(force=True)
            assert int(env.world.voxels[0,32,32,foot_z])==int(BLOCK_FLAME)
            assert int(env._flame_count[0])>=1
            env._flame_ttl.fill_(0.001)
            env._lightning_burst_counter.zero_()
            env.step()
            env.render(force=True)
            assert int(env.world.voxels[0,32,32,foot_z])==int(BLOCK_AIR)
            assert int(env.world.voxels[0,32,32,foot_z-1])==int(BLOCK_STONE)
    finally:
        env.close()


# Many flames expiring in one tick enqueue many overlay edits for one world.
# Every expired cell must land in the persistent overlay, not just the live
# window: a parallel CUDA drain once kept one of 64 and lost the rest, which
# only showed after a slide or refill replayed the overlay.
def test_concurrent_fire_edits_all_reach_the_persistent_overlay(exec_mode):
    from warpcraft.engine.constants import BLOCK_AIR
    from warpcraft.env.globo.flora import BLOCK_FLAME

    env=create_globo(GloboConfig(world_seed=0,world_size=(64,64,64),
        world_shape=(64,64,64),seed_mode=WorldGenMode.STABLE_COMMON,
        weather='clear',weather_dynamic=False),num_worlds=1,
        exec_mode=exec_mode,auto_reset=False,render_width=8,render_height=8)
    try:
        for _ in range(10):
            env.reset()
            env.world.voxels[0,15:25,15:25,49]=BLOCK_STONE
            env.world.voxels[0,15:25,15:25,50:55]=BLOCK_AIR
            env.world.voxels[0,31:34,31:34,49]=BLOCK_STONE
            env.world.voxels[0,31:34,31:34,50:55]=BLOCK_AIR
            env.player.pos[0]=env.player.pos.new_tensor([32.5,32.5,50.0])
            env.player.vel.zero_()
            env.player.on_ground.fill_(1)
            env._reset_globo_fire_state()
            env._lava_count.zero_()
            for slot in range(64):
                x,y=16+slot%8,16+slot//8
                env._inject_globo_flame(world=0,local_x=x,local_y=y,local_z=50,
                    source_x=x,source_y=y,source_z=49,ttl=0.001)
            assert int((env.world.voxels[0,16:24,16:24,50]==BLOCK_FLAME).sum())==64
            env.episode.action.zero_()
            env.step()
            env.render(force=True)
            assert int((env.world.voxels[0,16:24,16:24,50]==BLOCK_AIR).sum())==64
            n=min(int(env.world.edit_count[0]),env.edit_capacity)
            source=torch.stack((env.world.edit_source_x[0,:n],env.world.edit_source_y[0,:n],
                env.world.edit_source_z[0,:n]),dim=1)
            flames=((source[:,0]>=16)&(source[:,0]<24)&(source[:,1]>=16)
                &(source[:,1]<24)&(source[:,2]==50))
            assert int(torch.unique(source[flames],dim=0).shape[0])==64
            values=env.world.edit_value[0,:n][flames]
            assert bool((values==BLOCK_AIR).all())
    finally:
        env.close()


# Crossed plants with a fully transparent texture let every ray through. A
# long row of them in front of a stone wall must not turn the wall into sky:
# the deferred shape chain once gave up after 32 cells and wrote background.
def test_long_transparent_plant_chain_still_reaches_the_wall(exec_mode):
    from dataclasses import replace

    from warpcraft.engine.constants import BLOCK_TALLGRASS
    from warpcraft.engine.material_tables import build_default_material_tables

    pixels={}
    for plants in (0,32,33,40):
        voxels=np.zeros((16,64,16),dtype=np.uint8)
        voxels[:,:,0]=BLOCK_STONE
        voxels[:,50,:8]=BLOCK_STONE
        voxels[8,4:4+plants,2]=BLOCK_TALLGRASS
        materials=build_default_material_tables()
        materials=replace(materials,
            xcross_texture_atlas_rgba=np.zeros_like(materials.xcross_texture_atlas_rgba))
        env=create_world(source_world=SourceWorld(voxels,spawn=SpawnPose(8.5,2.5,1.0)),
            world_shape=voxels.shape,num_worlds=1,exec_mode=exec_mode,
            auto_reset=False,render_width=1,render_height=1,material_tables=materials)
        try:
            env.reset()
            env.episode.action.zero_()
            env.step()
            env.render(force=True)
            pixels[plants]=(env.frame.rgba[0,0,0].tolist(),float(env.frame.depth[0,0,0,0]),
                int(env.frame.hit_block[0,0,0,0]))
        finally:
            env.close()
    assert pixels[0][2]==BLOCK_STONE
    for plants in (32,33,40):
        assert pixels[plants]==pixels[0]


# The same world and camera must look the same whether a distant thin nodebox
# sits inside the window or is reached by far continuation. Far continuation
# once shaded every non-plant cell as a full cube, so the ray stopped at the
# snow layer's enclosing cell instead of passing over it to the wall.
def test_far_continuation_passes_over_thin_nodeboxes_like_the_window(exec_mode):
    import math

    from warpcraft.engine.constants import BLOCK_SNOW_LAYER
    from warpcraft.engine.material_tables import build_default_material_tables, set_block_nodebox

    voxels=np.zeros((64,16,16),dtype=np.uint8)
    voxels[:,:,0]=BLOCK_STONE
    voxels[40,:,:8]=BLOCK_STONE
    voxels[24,8,2]=BLOCK_SNOW_LAYER
    voxels[24:27,2:14,1]=BLOCK_SNOW_LAYER
    source=SourceWorld(voxels,spawn=SpawnPose(8.5,8.5,1.0,math.pi/2))
    # Level: the center ray grazes over the raised snow layer to the wall.
    # Tilted: rays land on the snow strip's top faces.
    for pitch in (0.0,-0.12):
        frames={}
        for window in (source.shape,(16,16,16)):
            materials=build_default_material_tables()
            set_block_nodebox(materials,BLOCK_SNOW_LAYER,aabb_min=(0.0,0.0,0.0),aabb_max=(1.0,1.0,0.125))
            env=create_world(source_world=source,world_shape=window,num_worlds=1,
                exec_mode=exec_mode,auto_reset=False,render_width=33,render_height=33,
                material_tables=materials)
            env.far_render_draw_distance=64
            try:
                env.reset()
                env.step()
                set_player_position(env,world_indices=[0],pitch=pitch)
                env.render(force=True)
                frames[window]=(env.frame.rgba[0].clone(),env.frame.depth[0,:,:,0].clone(),
                    env.frame.hit_block[0,:,:,0].clone())
            finally:
                env.close()
        full,windowed=frames[source.shape],frames[(16,16,16)]
        if pitch==0.0:
            assert int(full[2][16,16])==BLOCK_STONE
        else:
            assert int((full[2]==BLOCK_SNOW_LAYER).sum())>0
        assert torch.equal(windowed[0],full[0])
        assert torch.equal(torch.isfinite(windowed[1]),torch.isfinite(full[1]))
        finite=torch.isfinite(full[1])
        assert torch.allclose(windowed[1][finite],full[1][finite],atol=1e-3)


# The wall stands right behind a row of far plants. A ray through a plant's
# open texels resumes just inside the wall's cell, and the far trace gave that
# first cell a fixed upward normal, so the wall was shaded as a top face; a
# ray that only grazed a plant cell's corner ended there as a sky hole.
def test_far_continuation_sees_a_wall_behind_plants_like_the_window(exec_mode):
    import math

    from warpcraft.engine.constants import BLOCK_ROSE

    voxels=np.zeros((64,16,16),dtype=np.uint8)
    voxels[:,:,0]=BLOCK_STONE
    voxels[40,:,:8]=BLOCK_STONE
    voxels[39,:,1:4]=BLOCK_ROSE
    source=SourceWorld(voxels,spawn=SpawnPose(8.5,8.5,1.0,math.pi/2))
    for yaw,pitch in ((math.pi/2,0.0),(math.pi/2+0.2,-0.05),(math.pi/4+0.6,-0.02)):
        frames={}
        for window in (source.shape,(16,16,16)):
            env=create_world(source_world=source,world_shape=window,num_worlds=1,
                exec_mode=exec_mode,auto_reset=False,render_width=33,render_height=33)
            env.far_render_draw_distance=64
            try:
                env.reset()
                env.step()
                set_player_position(env,world_indices=[0],yaw=yaw,pitch=pitch)
                env.render(force=True)
                frames[window]=(env.frame.rgba[0].clone(),env.frame.depth[0,:,:,0].clone())
            finally:
                env.close()
        full,windowed=frames[source.shape],frames[(16,16,16)]
        assert torch.equal(torch.isfinite(windowed[1]),torch.isfinite(full[1]))
        assert torch.equal(windowed[0],full[0])
        finite=torch.isfinite(full[1])
        assert torch.allclose(windowed[1][finite],full[1][finite],atol=1e-3)


def test_rnd_spatial_features_follow_global_pose_across_recentering(exec_mode,monkeypatch):
    import warpcraft.env.diamond.rl as diamond_rl
    monkeypatch.setattr(diamond_rl,'create_diamond_env',functools.partial(
        diamond_rl.create_diamond_env,source_world=_source(),
        world_gen_mode=WorldGenMode.PROVIDED,world_shape=(32,32,16),spawn_xy_jitter_radius=0))
    env=diamond_rl.make_diamond_env(num_envs=1,exec_mode=exec_mode,cam_res=(16,16))
    try:
        for _ in range(10):
            env.reset()
            positions=[]
            for target in ([132.5,-167.5,44.],[164.5,-135.5,44.]):
                set_player_position(env.environment,pos=target)
                obs,_,_,_=env.step(torch.zeros(1,dtype=torch.int32,device=env.device))
                features=_build_rnd_input(env,obs['state'])
                torch.testing.assert_close(features[:,-3:],read_player_pose(env.environment).pos)
                torch.testing.assert_close(obs['rnd_state'][:,-3:],features[:,-3:])
                positions.append(features[:,-3:].clone())
            torch.testing.assert_close(positions[1]-positions[0],positions[0].new_tensor([[32.,32.,0.]]))
    finally:
        env.close()


def test_terminal_reward_state_preserves_outgoing_inventory(exec_mode,monkeypatch):
    import warpcraft.env.diamond.rl as diamond_rl
    original=diamond_rl.create_diamond_env
    monkeypatch.setattr(diamond_rl,'create_diamond_env',functools.partial(original,
        source_world=_source(),world_gen_mode=WorldGenMode.PROVIDED,
        world_shape=(32,32,16),spawn_xy_jitter_radius=0))
    env=diamond_rl.make_diamond_env(num_envs=2,exec_mode=exec_mode,
                                  max_episode_length=2,target_milestone=0,cam_res=(16,16))
    try:
        for _ in range(10):
            env.reset()
            env.environment.player.inventory[:,ITEM_IRON_PICKAXE]=3
            env.environment.player.step_count[0]=1
            env.environment.player.health[1]=7
            env.environment.milestones[1,0]=1
            previous=RewardPreviousState.capture(env.environment)
            _,_,done,extras=env.step(torch.zeros(2,dtype=torch.int32,device=env.device))
            state=build_reward_state(env,0,previous,done.bool(),extras['terminal_state'])
            assert done.tolist()==[1.,1.]
            assert extras['time_outs'].tolist()==[1.,0.]
            assert state['inventory'][:,ITEM_IRON_PICKAXE].tolist()==[3,3]
            assert (state['inventory']-state['inventory_prev']).abs().sum()==0
            assert env.environment.player.inventory[:,ITEM_IRON_PICKAXE].tolist()==[0,0]
            assert not torch.equal(state['health'],env.environment.player.health)
            torch.testing.assert_close(state['position'],extras['terminal_state'].position)
            env.environment.render(force=True)
    finally:
        env.close()


def test_manifest_callbacks_run_once_before_auto_reset(exec_mode):
    calls=[]
    def capture(wrapper):
        calls.append('before')
        return {'steps':wrapper.environment.player.step_count.clone()}
    def telemetry(wrapper,previous):
        calls.append('after')
        return wrapper.environment.player.step_count-previous['steps']
    env=WarpCraftFPVEnv(create_escape_room,num_envs=2,exec_mode=exec_mode,
        env_cfg=FPVEnvConfig(cam_res=(16,16),max_episode_length=2),
        reward_fn=_default_env_reward,reward_component_names=('reward',),
        observation_manifest=ObservationManifest(
            state_builder=lambda wrapper:wrapper.environment.player.vel.clone(),
            pre_step_capturer=capture,step_telemetry_builders={'tick_delta':telemetry}))
    try:
        for _ in range(10):
            env.reset()
            env.environment.player.step_count[0]=1
            calls.clear()
            _,_,done,extras=env.step(torch.zeros((2,2),device=env.device))
            assert calls==['before','after']
            assert extras['tick_delta'].tolist()==[1,1]
            assert done.tolist()==[1.,0.]
            assert env.environment.player.step_count.tolist()==[0,1]
            env.environment.render(force=True)
    finally:
        env.close()


@pytest.mark.parametrize("gamma", [0.0, 2.2])
def test_ppo_script_transitions_and_gamma_survive_checkpoint_playback(exec_mode,monkeypatch,tmp_path,gamma):
    import warpcraft.env.diamond.rl as diamond_rl
    from warpcraft.train.ppo.config import PPOConfig
    from warpcraft.train.ppo.reward_loader import RewardScript
    from warpcraft.train.ppo.trainer import run
    from warpcraft.utils.viewer_policies import load_viewer_policy
    from warpcraft.utils import web_viewer as viewer

    source = _source()
    source.voxels[:, :, 10] = BLOCK_STONE
    source.voxels[:, 40, 4:10] = BLOCK_STONE
    monkeypatch.setattr(diamond_rl,'create_diamond_env',functools.partial(
        diamond_rl.create_diamond_env,source_world=source,
        world_gen_mode=WorldGenMode.PROVIDED,world_shape=(32,32,16),spawn_xy_jitter_radius=0))
    env=diamond_rl.make_diamond_env(num_envs=2,exec_mode=exec_mode,
                                  max_episode_length=2,cam_res=(32,32))
    original_reset=env.reset
    def reset_with_inventory():
        original_reset()
        env.environment.player.inventory[:,ITEM_IRON_PICKAXE]=3
        return env._build_obs()
    env.reset=reset_with_inventory
    script=tmp_path/'reward.py'
    script.write_text('''def compute_reward(state, memory):
    memory['calls'] = memory.get('calls', 0) + 1
    delta = state['inventory'] - state['inventory_prev']
    assert not (delta < 0).any(), 'auto-reset entered the outgoing transition'
    memory['terminal'] = memory.get('terminal', 0) + int(state['done'].sum())
    return delta.float().sum(dim=-1)
''')
    reward=RewardScript(script,2,env.device,strict=True)
    cfg=PPOConfig(num_envs=2,image_size=32,impala_channels=(4,4,4),
        impala_n_res_blocks=1,embed_dim=8,hidden_dim=16,n_blocks=1,
        max_env_steps=4,rollout_horizon=2,num_minibatches=1,update_epochs=1,
        device=str(env.device),exec_mode=exec_mode,compile_mode='',use_amp=False,
        mem_log_every_iters=0,render_gamma=gamma,allowed_actions=(0,))
    checkpoint=tmp_path/'policy.pt'
    try:
        run(cfg,env,('inventory','equipped','inventory_max','health','hunger','breath'),
            tmp_path/'training',checkpoint,None,reward)
        assert reward.memory['calls']==2
        assert reward.memory['terminal']==2
        assert env.environment.cave_light_gamma==gamma
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert saved['optimizer']['state']
        assert saved['config']['render_gamma']==gamma
        # Loading the saved policy restores the same rendering option even
        # after an operator changed it, and its observations match the wrapper.
        playback=diamond_rl.make_diamond_env(num_envs=1,exec_mode=exec_mode,cam_res=(32,32))
        try:
            for _ in range(10):
                playback.reset()
                playback.environment.cave_light_gamma=1.
                policy=load_viewer_policy(str(checkpoint),playback.environment)
                assert playback.environment.cave_light_gamma==gamma
                playback.environment.render(force=True)
                observed=policy._build_obs(playback.environment)
                torch.testing.assert_close(observed['image'].to(playback.device),playback._build_obs()['image'])
                codes=policy.sample_action(playback.environment)
                policy.write_actions(playback.environment.episode.action,codes)
                playback.environment.step()
                playback.environment.render(force=True)
                assert torch.isfinite(playback.environment.player.pos).all()
        finally:
            playback.close()

        # Environments without cave light take the checkpoint's gamma only
        # when it keeps the default lightmap (0.0 or 1.0).
        from warpcraft.env.escape_room import create_escape_room
        from warpcraft.train.diamond_options import configure_cave_light_gamma
        other = create_escape_room(num_worlds=1, exec_mode=exec_mode, auto_reset=False,
                                   render_width=16, render_height=16)
        try:
            if gamma == 0.0:
                configure_cave_light_gamma(other, saved['config']['render_gamma'])
            else:
                with pytest.raises(ValueError, match="requires a Diamond environment"):
                    configure_cave_light_gamma(other, saved['config']['render_gamma'])
            other.step()
            other.render(force=True)
        finally:
            other.close()

        # Exercise actual CLI/checkpoint precedence without opening a network
        # listener. World creation and the observer still step and render the sim.
        def create_named(env_name, exec_mode, gpu_id, **kwargs):
            return diamond_rl.create_diamond_env(num_worlds=1, exec_mode=exec_mode,
                gpu_id=gpu_id, auto_reset=False, render_width=kwargs['render_width'],
                render_height=kwargs['render_height'])

        observed_startups = []
        async def observe(host, port, ws_port, runtime, *, target_fps):
            environment = runtime.environment
            assert environment.cave_light_gamma == expected_gamma
            startup_frame = environment.frame.rgba.clone()
            environment.render(force=True)
            assert torch.equal(startup_frame, environment.frame.rgba)
            for _ in range(3):
                codes = runtime.policy.sample_action(environment)
                runtime.policy.write_actions(environment.episode.action, codes)
                environment.step()
                environment.render(force=True)
            assert torch.isfinite(environment.player.pos).all()
            observed_startups.append(environment.cave_light_gamma)

        monkeypatch.setattr(viewer, '_create_named_env_world', create_named)
        monkeypatch.setattr(viewer, 'run_server', observe)
        monkeypatch.setattr(sys, 'argv', ['web_viewer.py', '--env', 'diamond',
            '--exec-mode', str(exec_mode), '--gpu-id', '0', '--render-width', '32',
            '--render-height', '32', '--policy-checkpoint', str(checkpoint)])
        for variable in ('WARPCRAFT_RENDER_GAMMA', 'WARPCRAFT_LIGHT_FLOOR',
                         'WARPCRAFT_DAY_LENGTH'):
            monkeypatch.delenv(variable, raising=False)
        for override in (None, '0.0', '0.25'):
            expected_gamma = gamma if override is None else float(override)
            if override is None:
                monkeypatch.delenv('WARPCRAFT_LIGHT_GAMMA', raising=False)
            else:
                monkeypatch.setenv('WARPCRAFT_LIGHT_GAMMA', override)
            for _ in range(10):
                viewer.main()
        assert len(observed_startups) == 30
    finally:
        env.close()


@pytest.mark.parametrize("environment_name", ["diamond", "globo"])
def test_coincident_mob_crowd_renders_the_same_frame_every_time(exec_mode, environment_name):
    # Mobs hit at exactly the same distance were drawn in the order CUDA
    # atomics filled a screen tile's list, so identical renders disagreed. A
    # crowd of coincident mobs of two species, larger than one tile holds, must
    # give the same frame on every render and in a second identical
    # environment. Every tile list holds ascending mob slots, and an
    # overflowing tile keeps the lowest ones. Globo spreads the crowd over
    # slots 0-4,700 so the lists come from several summary words.
    from warpcraft.engine.constants import BLOCK_AIR
    from warpcraft.engine.mobs.constants import MAX_MOBS_PER_TILE
    from warpcraft.env.diamond import create_diamond_env

    crowd = MAX_MOBS_PER_TILE + 8
    spacing = 1 if environment_name == "diamond" else 100
    slots = torch.arange(crowd) * spacing

    def build():
        runtime = dict(num_worlds=4, exec_mode=exec_mode, auto_reset=False, render_width=32, render_height=32)
        if environment_name == "diamond":
            env = create_diamond_env(world_seed=7, world_size=(64, 64, 64), world_shape=(32, 32, 64), **runtime)
            owner = env._mob_runtime
        else:
            env = create_globo(GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(64, 64, 64),
                                           weather_dynamic=False), **runtime)
            owner = env
        env.world.voxels.fill_(BLOCK_AIR)
        env.world.voxels[:, :, :, 0:4] = BLOCK_STONE
        env.player.pos[:] = env.player.pos.new_tensor([16.5, 16.5, 4.0])
        env.player.vel.zero_()
        env.player.yaw.zero_()
        env.player.pitch.zero_()
        assert owner._mob_render_count > int(slots[-1])
        mobs = owner.mobs
        mobs.alive.zero_()
        mobs.alive[:, slots] = 1
        # Alternate species 0 and 1 so tied pixels have two colors.
        mobs.species_id[:, slots] = (torch.arange(crowd) % 2).to(mobs.species_id.dtype).to(mobs.species_id.device)
        # Three cells straight ahead: yaw 0 looks along +y.
        mobs.pos[:, slots] = mobs.pos.new_tensor([16.5, 19.5, 4.0])
        mobs.yaw[:, slots] = 0.0
        mobs.ai_state[:, slots] = 0
        mobs.hp[:, slots] = 20.0
        return env, owner

    environments = [build(), build()]
    try:
        frames = []
        for env, _ in environments:
            for _ in range(8):
                env.render(force=True)
                frames.append(env.frame.rgba.clone())
        for frame in frames[1:]:
            assert torch.equal(frame, frames[0])

        bins = environments[0][1]._tile_bins
        counts = bins.count.numpy()
        lists = bins.indices.numpy().reshape(counts.shape[0], counts.shape[1], MAX_MOBS_PER_TILE)
        assert int(counts.max()) == MAX_MOBS_PER_TILE
        for world, tile in zip(*np.nonzero(counts)):
            stored = lists[world, tile, :counts[world, tile]].tolist()
            assert stored == sorted(set(stored))
            assert set(stored) <= set(slots.tolist())
            if counts[world, tile] == MAX_MOBS_PER_TILE:
                assert stored == slots[:MAX_MOBS_PER_TILE].tolist()

        # The crowd is actually drawn.
        env, owner = environments[1]
        owner.mobs.alive.zero_()
        env.render(force=True)
        assert not torch.equal(env.frame.rgba, frames[0])
    finally:
        for env, _ in environments:
            env.close()


def test_a_billboard_mobs_transparent_texels_do_not_hide_a_mob_behind(exec_mode):
    # Firepuffins are billboard sprites with transparent margins. The mob
    # overlay kept the nearest triangle hit and only then tested its texel,
    # so a near sprite's transparent margin blanked the far mob behind it.
    # Rendered together, every pixel the near sprite does not draw on its own
    # must match the far mob drawn alone.
    from warpcraft.engine.constants import BLOCK_AIR

    env = create_globo(GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False),
                       num_worlds=1, exec_mode=exec_mode, auto_reset=False, render_width=32, render_height=32)
    try:
        firepuffin = int(env._species_id_for_name("firepuffin"))
        env.world.voxels[0, 16:48, 16:48, 39] = BLOCK_STONE
        env.world.voxels[0, 16:48, 16:48, 40:52] = BLOCK_AIR
        env.player.pos[0] = env.player.pos.new_tensor([32.5, 26.0, 40.0])
        env.player.vel.zero_()
        env.player.yaw.zero_()
        env.player.pitch.zero_()
        mobs = env.mobs

        def render(near, far):
            mobs.alive.zero_()
            for slot, wanted, position in ((0, near, [33.4, 30.0, 40.0]), (1, far, [32.5, 36.0, 40.0])):
                if wanted:
                    mobs.alive[0, slot] = 1
                    mobs.species_id[0, slot] = firepuffin
                    mobs.hp[0, slot] = 100.0
                    mobs.ai_state[0, slot] = 0
                    mobs.pos[0, slot] = mobs.pos.new_tensor(position)
            env.render(force=True)
            return env.frame.rgba[0, :, :, :3].clone()

        empty, far_only, near_only, both = render(False, False), render(False, True), render(True, False), render(True, True)
        near_drawn = (near_only != empty).any(-1)
        far_drawn = (far_only != empty).any(-1)
        assert int((far_drawn & ~near_drawn).sum()) > 0
        assert int((far_drawn & near_drawn).sum()) > 0
        assert torch.equal(both[~near_drawn], far_only[~near_drawn])
    finally:
        env.close()


def test_globo_reset_point_light_is_the_engine_propagation(exec_mode):
    # Globo used to bake its own point light after a reset, with more
    # passes and a different solid-face rule than the engine propagation that
    # runs after every edit, so a lava glow shrank after the first edit. Reset
    # light now comes from the engine propagation, which runs as many passes
    # as the brightest emitter shines.
    from warpcraft.engine.light_state import update_point_light

    env = create_globo(GloboConfig(world_seed=0, world_size=(128, 128, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False),
                       num_worlds=2, exec_mode=exec_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        emission = np.asarray(env.material_tables.light_emission)
        assert env.max_light_emission == int(emission.max()) == 15
        env.reset()
        update_point_light(env)
        after_reset = env.point_light.level.clone()
        assert int(after_reset.max()) == 15  # the generated windows contain lava
        env.point_light.dirty.fill_(1)
        env.point_light.needs_update = True
        update_point_light(env)
        assert torch.equal(env.point_light.level, after_reset)
    finally:
        env.close()


def test_globo_camera_underwater_check_follows_the_slid_window(exec_mode):
    # The camera-underwater mask wrapped page indices over the logical
    # window instead of the storage, so after the window slid it read another
    # cell than the engine. Water at the camera's real head cell must count.
    from warpcraft.engine.constants import BLOCK_AIR, BLOCK_WATER
    from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_axis_to_physical_axis

    env = create_globo(GloboConfig(world_seed=0, world_size=(512, 512, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False),
                       num_worlds=1, exec_mode=exec_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        page = int(WINDOW_PAGE_SIZE_XY)
        for _ in range(40):
            if int(env.sliding.ring_base_px[0]) >= 8:
                break
            env.player.pos[0, 0] = 32.0 + page + 1.0
            env.player.pos[0, 2] = float(env.window_z - 4)
            env.player.vel.zero_()
            env.episode.action.zero_()
            env.step()
        ring_x, ring_y = int(env.sliding.ring_base_px[0]), int(env.sliding.ring_base_py[0])
        assert ring_x >= 8
        storage_x, storage_y = int(env.world.voxels.shape[1]), int(env.world.voxels.shape[2])

        env.player.pos[0] = env.player.pos.new_tensor([33.5, 33.5, 40.0])
        head_z = int(40.0 + float(env.movement.eye_height))
        head_x = page_ring_local_axis_to_physical_axis(33, ring_base_page=ring_x, world_extent=storage_x)
        head_y = page_ring_local_axis_to_physical_axis(33, ring_base_page=ring_y, world_extent=storage_y)
        # The cell the old logical-window wrap read; keep it dry.
        old_x = ((33 // page + ring_x) % (env.window_x // page)) * page + 33 % page
        assert old_x != head_x
        env.world.voxels[0, old_x, head_y, head_z] = BLOCK_AIR

        env.world.voxels[0, head_x, head_y, head_z] = BLOCK_WATER
        env._update_camera_submerged_mask()
        assert int(env._camera_submerged_mask[0]) == 1
        env.world.voxels[0, head_x, head_y, head_z] = BLOCK_AIR
        env._update_camera_submerged_mask()
        assert int(env._camera_submerged_mask[0]) == 0
    finally:
        env.close()


def test_globo_point_light_after_slides_matches_a_full_recompute(exec_mode):
    # A slide refilled one page of the window but left the point light of
    # the page that scrolled out, and emitters that scrolled in stayed dark
    # until an edit recomputed the world. After every slide, including one
    # along both axes in the same step, the light inside the window must equal
    # a full recompute. The storage halo outside the window is never read.
    # In this world some slides leave the window edges dark, so the update
    # skips them, and the others run the band update.
    from warpcraft.engine.light_state import update_point_light
    from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY

    env = create_globo(GloboConfig(world_seed=6, world_size=(512, 512, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False),
                       num_worlds=2, exec_mode=exec_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        page = int(WINDOW_PAGE_SIZE_XY)
        storage_x, storage_y = int(env.world.voxels.shape[1]), int(env.world.voxels.shape[2])
        physical_x = torch.arange(storage_x, device=env.world.voxels.device)
        physical_y = torch.arange(storage_y, device=env.world.voxels.device)

        def window_cells():
            ring_x = env.sliding.ring_base_px.long()[:, None]
            ring_y = env.sliding.ring_base_py.long()[:, None]
            local_x = ((physical_x // page - ring_x) % (storage_x // page)) * page + physical_x % page
            local_y = ((physical_y // page - ring_y) % (storage_y // page)) * page + physical_y % page
            inside = (local_x < env.window_x)[:, :, None] & (local_y < env.window_y)[:, None, :]
            return inside[..., None].expand_as(env.point_light.level)

        update_point_light(env)
        lit_band_cells = 0
        band_updates = 0
        skipped_updates = 0
        for dx, dy in [(1, 0), (1, 0), (0, 1), (0, 1), (1, 1), (-1, -1), (-1, 0)]:
            ring_before = (env.sliding.ring_base_px.clone(), env.sliding.ring_base_py.clone())
            env.player.pos[:, 0] = env.window_x / 2.0 + dx * 5.0
            env.player.pos[:, 1] = env.window_y / 2.0 + dy * 5.0
            env.player.pos[:, 2] = float(env.window_z - 4)
            env.player.vel.zero_()
            env.episode.action.zero_()
            env.step()
            assert torch.equal(env.sliding.ring_base_px - ring_before[0], torch.full_like(ring_before[0], dx))
            assert torch.equal(env.sliding.ring_base_py - ring_before[1], torch.full_like(ring_before[1], dy))
            produced = env.point_light.level.clone()
            env.point_light.dirty.fill_(1)
            env.point_light.needs_update = True
            update_point_light(env)
            inside = window_cells()
            assert torch.equal(produced[inside], env.point_light.level[inside])
            lit_band_cells += int((env.point_light.level[inside] > 0).sum())
            band_worlds = int((env.point_light.slide_light_worlds >= 0).sum())
            band_updates += band_worlds
            skipped_updates += env.num_worlds - band_worlds
        assert lit_band_cells > 0  # the slid windows contain lit cells
        assert band_updates > 0 and skipped_updates > 0
    finally:
        env.close()


def test_globo_point_light_after_blocks_fall_through_a_break_matches_a_full_recompute(exec_mode):
    # Breaking a block that overhangs a drop lets the sand on it fall
    # through the broken cell, here 36 cells down next to lava. The light
    # where the sand lands changes far below the break and must still equal a
    # full recompute after every step.
    from warpcraft.engine.constants import BLOCK_AIR, BLOCK_LAVA, BLOCK_SAND
    from warpcraft.engine.contracts import ActionChannel, InteractAction
    from warpcraft.engine.light_state import update_point_light
    from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_axis_to_physical_axis
    from warpcraft.env.globo.blocks import BLOCK_LOAM

    env = create_globo(GloboConfig(world_seed=6, world_size=(512, 512, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False),
                       num_worlds=1, exec_mode=exec_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        device = env.world.voxels.device
        page = int(WINDOW_PAGE_SIZE_XY)
        storage_x, storage_y = int(env.world.voxels.shape[1]), int(env.world.voxels.shape[2])
        ring_x, ring_y = int(env.sliding.ring_base_px[0]), int(env.sliding.ring_base_py[0])

        def cell(x, y):
            return (page_ring_local_axis_to_physical_axis(x, ring_base_page=ring_x, world_extent=storage_x),
                    page_ring_local_axis_to_physical_axis(y, ring_base_page=ring_y, world_extent=storage_y))

        floor = 5
        xs = torch.tensor([cell(x, 0)[0] for x in range(6, 60)], device=device)
        ys = torch.tensor([cell(0, y)[1] for y in range(6, 58)], device=device)
        env.world.voxels[0, xs[:, None], ys[None, :], 1:] = BLOCK_AIR
        env.world.voxels[0, xs[:, None], ys[None, :], floor] = BLOCK_LOAM
        for x in range(30, 37):
            for y in range(30, 36):
                env.world.voxels[0, cell(x, y)[0], cell(x, y)[1], 40] = BLOCK_LOAM  # ledge under the player
        target = cell(33, 36)
        env.world.voxels[0, target[0], target[1], 42] = BLOCK_LOAM  # overhangs the drop
        env.world.voxels[0, target[0], target[1], 43] = BLOCK_SAND
        lava = cell(34, 36)
        env.world.voxels[0, lava[0], lava[1], floor + 1] = BLOCK_LAVA
        env.player.pos[0] = env.player.pos.new_tensor([33.5, 34.5, 41.0])
        env.player.vel.zero_()
        env.player.yaw.zero_()
        env.player.pitch.zero_()
        env.point_light.dirty.fill_(1)
        update_point_light(env)

        for _ in range(70):
            env.episode.action.zero_()
            env.episode.action[:, ActionChannel.INTERACT] = int(InteractAction.BREAK_BLOCK)
            env.step()
            produced = env.point_light.level.clone()
            env.point_light.dirty.fill_(1)
            update_point_light(env)
            assert torch.equal(produced[0, xs[:, None], ys[None, :]], env.point_light.level[0, xs[:, None], ys[None, :]])
            if int(env.world.voxels[0, target[0], target[1], 42]) != BLOCK_LOAM:
                break
        assert int(env.world.voxels[0, target[0], target[1], floor + 1]) == BLOCK_SAND  # landed 36 cells down
    finally:
        env.close()


def test_globo_point_light_after_a_firepuffin_blast_matches_a_full_recompute(exec_mode):
    # A firepuffin blast replaces the plants around it with air, but it
    # left the world's light alone, so blasted sun berries kept glowing. After
    # the step and its render the light must equal a full recompute.
    import warp as wp
    from warpcraft.engine.constants import BLOCK_AIR
    from warpcraft.engine.light_state import update_point_light
    from warpcraft.engine.window_page_ring import page_ring_local_axis_to_physical_axis
    from warpcraft.env.globo.blocks import BLOCK_LOAM, BLOCK_SUN_BERRY

    env = create_globo(GloboConfig(world_seed=6, world_size=(512, 512, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False),
                       num_worlds=1, exec_mode=exec_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        device = env.world.voxels.device
        storage_x, storage_y = int(env.world.voxels.shape[1]), int(env.world.voxels.shape[2])
        ring_x, ring_y = int(env.sliding.ring_base_px[0]), int(env.sliding.ring_base_py[0])
        xs = torch.tensor([page_ring_local_axis_to_physical_axis(x, ring_base_page=ring_x, world_extent=storage_x)
                           for x in range(0, 64)], device=device)
        ys = torch.tensor([page_ring_local_axis_to_physical_axis(y, ring_base_page=ring_y, world_extent=storage_y)
                           for y in range(0, 64)], device=device)
        floor = 30
        env.world.voxels[0, xs[:, None], ys[None, :], floor + 1:] = BLOCK_AIR
        env.world.voxels[0, xs[:, None], ys[None, :], floor] = BLOCK_LOAM
        berries = [(40 + dx, 40 + dy) for dx in (-2, 2) for dy in (-2, 2)]
        for x, y in berries:
            env.world.voxels[0, xs[x], ys[y], floor + 1] = BLOCK_SUN_BERRY
        env.player.pos[0] = env.player.pos.new_tensor([10.5, 10.5, floor + 1.0])
        env.player.vel.zero_()

        firepuffin = env._species_id_for_name("firepuffin")
        species = env._species_table
        wp.to_torch(species.blast_chance_per_second)[firepuffin] = 1.0e6  # blast this step
        wp.to_torch(species.emission_chance_per_second)[firepuffin] = 0.0  # no embers
        env.mobs.alive[0, 0] = 1
        env.mobs.species_id[0, 0] = firepuffin
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([40.5, 40.5, floor + 1.0])
        env.mobs.hp[0, 0] = 1000.0
        env.point_light.dirty.fill_(1)
        update_point_light(env)
        window = (xs[:, None], ys[None, :])
        lit_before = int((env.point_light.level[0][window] > 0).sum())

        env.episode.action.zero_()
        env.step()
        env.render()
        assert all(int(env.world.voxels[0, xs[x], ys[y], floor + 1]) == BLOCK_AIR for x, y in berries)
        produced = env.point_light.level.clone()
        env.point_light.dirty.fill_(1)
        update_point_light(env)
        assert lit_before > 0
        assert torch.equal(produced[0][window], env.point_light.level[0][window])
    finally:
        env.close()


def test_globo_point_light_after_gameplay_edits_matches_a_full_recompute(exec_mode):
    # Breaking or placing a block changed the world but not its point
    # light, so a broken glowing plant kept glowing and placed lava stayed
    # dark until something else recomputed the world. The player stacks two
    # loam blocks, places lava, places a sun berry next to the lava and breaks
    # it, which floods the cell with lava, then mines the loam. Last, standing
    # on an open floor past the slide threshold, the player places a sun berry
    # in the step that slides the window. After every step the light inside
    # the window must equal a full recompute.
    from warpcraft.engine.constants import BLOCK_AIR, BLOCK_LAVA
    from warpcraft.engine.contracts import ActionChannel, InteractAction, LookAction
    from warpcraft.engine.light_state import update_point_light
    from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_axis_to_physical_axis
    from warpcraft.env.globo.blocks import BLOCK_LOAM, BLOCK_SUN_BERRY

    env = create_globo(GloboConfig(world_seed=6, world_size=(512, 512, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False),
                       num_worlds=2, exec_mode=exec_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        device = env.world.voxels.device
        page = int(WINDOW_PAGE_SIZE_XY)
        storage_x, storage_y = int(env.world.voxels.shape[1]), int(env.world.voxels.shape[2])
        physical_x = torch.arange(storage_x, device=device)
        physical_y = torch.arange(storage_y, device=device)

        def window_cells():
            ring_x = env.sliding.ring_base_px.long()[:, None]
            ring_y = env.sliding.ring_base_py.long()[:, None]
            local_x = ((physical_x // page - ring_x) % (storage_x // page)) * page + physical_x % page
            local_y = ((physical_y // page - ring_y) % (storage_y // page)) * page + physical_y % page
            inside = (local_x < env.window_x)[:, :, None] & (local_y < env.window_y)[:, None, :]
            return inside[..., None].expand_as(env.point_light.level)

        def step_and_compare(interact, block, look) -> bool:
            env._selected_hotbar_slot.zero_()
            env._loot_block_id[:, 0] = block or BLOCK_LOAM
            env._loot_count[:, 0] = 8
            env.episode.action.zero_()
            env.episode.action[:, ActionChannel.INTERACT] = interact
            env.episode.action[:, ActionChannel.LOOK] = look
            light_before = env.point_light.level.clone()
            env.step()
            produced = env.point_light.level.clone()
            env.point_light.dirty.fill_(1)
            update_point_light(env)
            inside = window_cells()
            assert torch.equal(produced[inside], env.point_light.level[inside])
            return not torch.equal(light_before[inside], produced[inside])

        place, mine = int(InteractAction.PLACE_BLOCK), int(InteractAction.BREAK_BLOCK)
        left, right = int(LookAction.LOOK_LEFT), int(LookAction.LOOK_RIGHT)
        loam_ticks = int(env.material_tables.break_ticks_needed[BLOCK_LOAM]) + 2
        berry_ticks = int(env.material_tables.break_ticks_needed[BLOCK_SUN_BERRY]) + 2
        # Place lava at (-1, +1), then sun berry at (0, +1) beside it, break the
        # sun berry so lava floods into (0, +1), then mine the loam wall behind.
        plan = ([(0, 0, left)] * 6 + [(place, BLOCK_LAVA, 0)]
                + [(0, 0, right)] * 6 + [(place, BLOCK_SUN_BERRY, 0)]
                + [(mine, 0, 0)] * berry_ticks
                + [(0, 0, right)] * 6 + [(mine, 0, 0)] * loam_ticks)
        # Position a reachable target wall right in front of world 0 (within
        # Globo's 2.3-block reach); world 1 edits nothing.
        ring_x0, ring_y0 = int(env.sliding.ring_base_px[0]), int(env.sliding.ring_base_py[0])
        p0x = int(torch.floor(env.player.pos[0, 0]).item())
        p0y = int(torch.floor(env.player.pos[0, 1]).item())
        p0z = int(torch.floor(env.player.pos[0, 2]).item())
        for dx in range(-2, 3):
            for dy in range(0, 4):
                px = page_ring_local_axis_to_physical_axis(p0x + dx, ring_base_page=ring_x0, world_extent=storage_x)
                py = page_ring_local_axis_to_physical_axis(p0y + dy, ring_base_page=ring_y0, world_extent=storage_y)
                env.world.voxels[0, px, py, p0z - 1] = BLOCK_LOAM
                env.world.voxels[0, px, py, p0z : p0z + 5] = BLOCK_AIR
        for dx in range(-2, 3):
            px = page_ring_local_axis_to_physical_axis(p0x + dx, ring_base_page=ring_x0, world_extent=storage_x)
            py1 = page_ring_local_axis_to_physical_axis(p0y + 1, ring_base_page=ring_y0, world_extent=storage_y)
            py2 = page_ring_local_axis_to_physical_axis(p0y + 2, ring_base_page=ring_y0, world_extent=storage_y)
            env.world.voxels[0, px, py1, p0z] = BLOCK_LOAM
            env.world.voxels[0, px, py2, p0z : p0z + 4] = BLOCK_LOAM
        env.player.pos[0] = env.player.pos.new_tensor([p0x + 0.5, p0y + 0.5, float(p0z)])
        env.player.vel[0].zero_()
        env.player.yaw[0] = 0.0
        env.player.pitch[0] = 0.0
        env.player.pitch[1] = 1.4  # skyward so world 1 edits nothing
        env.point_light.dirty.fill_(1)
        update_point_light(env)
        lava_before = int((env.world.voxels == BLOCK_LAVA).sum())
        steps_changing_light = sum(step_and_compare(*entry) for entry in plan)
        # Lava, the sun berry's flood and the mined loam all changed light.
        assert steps_changing_light >= 3
        assert int((env.world.voxels == BLOCK_LAVA).sum()) > lava_before + 1

        # The window slides before the step's interactions, so the edit lies in
        # the slid window; the update must look there and not a page back.
        floor = env.window_z - 20
        heights = torch.arange(floor + 1, env.window_z, device=device)
        for world in range(env.num_worlds):
            ring_x, ring_y = int(env.sliding.ring_base_px[world]), int(env.sliding.ring_base_py[world])
            xs = torch.tensor([page_ring_local_axis_to_physical_axis(x, ring_base_page=ring_x, world_extent=storage_x)
                               for x in range(6, 60)], device=device)
            ys = torch.tensor([page_ring_local_axis_to_physical_axis(y, ring_base_page=ring_y, world_extent=storage_y)
                               for y in range(6, 58)], device=device)
            env.world.voxels[world, xs[:, None], ys[None, :], floor] = BLOCK_LOAM
            env.world.voxels[world, xs[:, None, None], ys[None, :, None], heights[None, None, :]] = BLOCK_AIR
        env.player.pos[:] = env.player.pos.new_tensor([34.5, 32.5, floor + 1.0])
        env.player.vel.zero_()
        env.player.pitch.fill_(-0.9)  # look down at the floor within 2.3-block reach
        env.point_light.dirty.fill_(1)
        update_point_light(env)
        ring_before = env.sliding.ring_base_px.clone()
        berries_before = int((env.world.voxels == BLOCK_SUN_BERRY).sum())
        assert step_and_compare(place, BLOCK_SUN_BERRY, 0)
        assert torch.equal(env.sliding.ring_base_px - ring_before, torch.ones_like(ring_before))
        assert int((env.world.voxels == BLOCK_SUN_BERRY).sum()) == berries_before + env.num_worlds
    finally:
        env.close()


def test_globo_eggs_hatch_where_they_were_laid_after_window_slides(exec_mode):
    # Eggs kept window cells, which a slide moves by a page, so an egg that
    # hatched after a slide was looked up a page away and stayed in the world.
    # An egg that hatches inside the slid window must vanish from its own
    # cell, and one that hatches after the window scrolled past it must not
    # come back when the window returns.
    from warpcraft.engine.constants import BLOCK_AIR
    from warpcraft.engine.contracts import ActionChannel, InteractAction
    from warpcraft.engine.window_page_ring import page_ring_local_axis_to_physical_axis
    from warpcraft.env.globo.blocks import BLOCK_EGG, BLOCK_LOAM
    from warpcraft.env.globo.hud_kernels import HOTBAR_SLOT_EGG

    env = create_globo(GloboConfig(world_seed=6, world_size=(512, 512, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False, egg_despawn_seconds=0.5),
                       num_worlds=1, exec_mode=exec_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        device = env.world.voxels.device
        storage_x, storage_y = int(env.world.voxels.shape[1]), int(env.world.voxels.shape[2])
        floor = env.window_z - 20

        def physical(local_x, local_y):
            return (page_ring_local_axis_to_physical_axis(local_x, ring_base_page=int(env.sliding.ring_base_px[0]),
                                                          world_extent=storage_x),
                    page_ring_local_axis_to_physical_axis(local_y, ring_base_page=int(env.sliding.ring_base_py[0]),
                                                          world_extent=storage_y))

        def lay_egg() -> tuple[int, int, int]:
            xs = torch.tensor([physical(x, 0)[0] for x in range(6, 60)], device=device)
            ys = torch.tensor([physical(0, y)[1] for y in range(6, 58)], device=device)
            env.world.voxels[0, xs[:, None], ys[None, :], floor] = BLOCK_LOAM
            env.world.voxels[0, xs[:, None], ys[None, :], floor + 1:] = BLOCK_AIR
            env.player.pos[0] = env.player.pos.new_tensor([32.5, 32.5, floor + 1.0])
            env.player.vel.zero_()
            env.player.pitch.fill_(-0.6)
            env.player.hunger.fill_(1000.0)
            env.player.energy.fill_(1000.0)
            env._selected_hotbar_slot.fill_(HOTBAR_SLOT_EGG)
            eggs_before = env.world.voxels[0] == BLOCK_EGG
            env.episode.action.zero_()
            env.episode.action[:, ActionChannel.INTERACT] = int(InteractAction.PLACE_BLOCK)
            env.step()
            env.episode.action.zero_()
            laid = torch.nonzero((env.world.voxels[0] == BLOCK_EGG) & ~eggs_before)
            assert int(laid.shape[0]) == 1
            x, y, z = (int(v) for v in laid[0])
            egg = (int(env.sliding.window_origin_x[0]) + local(x, int(env.sliding.ring_base_px[0]), storage_x),
                   int(env.sliding.window_origin_y[0]) + local(y, int(env.sliding.ring_base_py[0]), storage_y), z)
            assert block_at(egg) == BLOCK_EGG
            return egg

        def local(physical_axis: int, ring_base: int, extent: int) -> int:
            page = 4
            return ((physical_axis // page - ring_base) % (extent // page)) * page + physical_axis % page

        def block_at(egg) -> int:
            local_x = egg[0] - int(env.sliding.window_origin_x[0])
            local_y = egg[1] - int(env.sliding.window_origin_y[0])
            assert 0 <= local_x < env.window_x and 0 <= local_y < env.window_y
            x, y = physical(local_x, local_y)
            return int(env.world.voxels[0, x, y, egg[2]])

        def slide(pages: int) -> None:
            # Standing past the window's centre band slides it one page a step.
            for _ in range(abs(pages)):
                origin = int(env.sliding.window_origin_x[0])
                env.player.pos[0] = env.player.pos.new_tensor([32.5 + (5.0 if pages > 0 else -5.0), 32.5,
                                                               float(env.window_z - 4)])
                env.player.vel.zero_()
                env.step()
                assert int(env.sliding.window_origin_x[0]) == origin + (4 if pages > 0 else -4)

        def wait(steps: int) -> None:
            for _ in range(steps):
                env.player.pos[0, 0] = 32.0
                env.player.pos[0, 1] = 32.0
                env.player.vel.zero_()
                env.step()

        egg = lay_egg()
        slide(1)
        assert block_at(egg) == BLOCK_EGG  # the window moved; the egg did not
        wait(int(env._egg_despawn_steps))
        assert int(env._egg_timer[0].max()) == 0
        assert block_at(egg) == BLOCK_AIR

        egg = lay_egg()
        slide(20)  # 80 cells: the egg's page left the window
        wait(int(env._egg_despawn_steps))
        assert int(env._egg_timer[0].max()) == 0
        slide(-20)
        assert block_at(egg) == BLOCK_AIR
    finally:
        env.close()
