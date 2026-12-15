from __future__ import annotations

# Small authored scenes exercise lit terrain, generated flora/mob art, weather
# and edits. These add scenes; the existing approved goldens stay unchanged.
import numpy as np
import torch

from tests.render_golden_utils import encode_array
from warpcraft.engine.constants import BLOCK_STONE,BLOCK_LAVA,BLOCK_RED_FLOWER
from warpcraft.engine.player_position import set_player_position
from warpcraft.engine.source_world import SourceWorld,SpawnPose
from warpcraft.engine.worldgen_noise import WorldGenMode


def build_terrain_scene(name,exec_mode):
    if name == 'diamond_lit':
        from warpcraft.env.diamond import create_diamond_env
        voxels = np.zeros((128,64,32),dtype=np.uint8)
        voxels[:,:,:4] = BLOCK_STONE
        voxels[12:24,25,4:10] = BLOCK_STONE
        voxels[15,21,4] = BLOCK_RED_FLOWER
        env = create_diamond_env(source_world=SourceWorld(voxels,spawn=SpawnPose(16.5,16.5,4.),
            metadata={'mob_positions':[{'sx':18,'sy':22,'sz':4,'species_id':7}]}),
            world_gen_mode=WorldGenMode.PROVIDED,world_shape=(32,32,32),
            num_worlds=1,auto_reset=False,exec_mode=exec_mode,spawn_xy_jitter_radius=0,
            render_width=24,render_height=24)
    elif name == 'globo_weather_flora':
        from warpcraft.env.globo import GloboConfig,create_globo
        env = create_globo(GloboConfig(world_seed=0,world_size=(64,64,64),world_shape=(32,32,64),
            weather='snowstorm',weather_dynamic=False,lightning_strike_damage=0.),
            num_worlds=1,auto_reset=False,exec_mode=exec_mode,render_width=24,render_height=24)
        env.world.voxels.zero_()
        env.world.voxels[:,:,:,:4] = BLOCK_STONE
        env.world.voxels[0,12:24,25,4:10] = BLOCK_STONE
        env.world.voxels[0,15,21,4] = BLOCK_RED_FLOWER
        env._submerged_flora_window.zero_()
        env._scan_special_blocks_batched(torch.tensor([0],dtype=torch.int32))
        # The engine recomputes this world's point light from the painted voxels.
        env.point_light.dirty[0] = 1
        env.point_light.needs_update = True
    else:
        raise ValueError(name)
    origin = [int(env.sliding.window_origin_x[0]),int(env.sliding.window_origin_y[0]),env.window_origin_z]
    set_player_position(env,pos=[origin[0]+16.5,origin[1]+16.5,origin[2]+4.],yaw=0.,pitch=0.)
    return env,origin


def terrain_trace(name,exec_mode):
    env,origin = build_terrain_scene(name,exec_mode)
    try:
        env.step()
        env.render(force=True)
        yield 'initial',env
        env.edit_voxels([[origin[0]+20,origin[1]+20,origin[2]+4]],BLOCK_LAVA)
        env.step()
        env.render(force=True)
        yield 'edited_light',env
        if name == 'diamond_lit':
            for x in (origin[0]+80.,origin[0]+16.):
                set_player_position(env,pos=[x,origin[1]+16.,origin[2]+4.],yaw=0.,pitch=0.)
                env.step()
        else:
            from warpcraft.env.globo.weather import get_weather
            env._swap_active_weather(get_weather('thunderstorm'))
            env._lightning_burst_counter.fill_(8)
            env.step()
        env.render(force=True)
        yield 'revisited_or_storm',env
    finally:
        env.close()


def capture_terrain_goldens():
    scenes = {}
    for name in ('diamond_lit','globo_weather_flora'):
        scenes[name] = [{'name':stage,'rgba':encode_array(env.frame.rgba[0].numpy()),
                         'depth':encode_array(env.frame.depth[0].numpy())}
                        for stage,env in terrain_trace(name,0)]
    return {'format_version':1,'acceptance':'CPU headless; CUDA pixel parity pending','scenes':scenes}
