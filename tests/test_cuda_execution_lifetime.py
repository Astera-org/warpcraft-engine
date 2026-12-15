from __future__ import annotations

# Exercise the public simulation lifecycle across caller streams, captured
# steps and repeated ownership teardown. Allocator reserves are caches; these
# checks measure live allocations and actual outputs after GPU completion.
import gc
import math
import weakref

import numpy as np
import pytest
import torch
import warp as wp

from warpcraft.engine.constants import BLOCK_STONE, WINDOW_PAGE_SIZE_XY, SIMULATION_DT
from warpcraft.engine.contracts import ActionChannel, ActionStep, LocomotionAction
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.source_world import SourceWorld, SpawnPose

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


def make_runtime():
    voxels = np.zeros((128,64,16), dtype=np.uint8)
    voxels[:,:,:2] = BLOCK_STONE
    return create_world(source_world=SourceWorld(voxels, spawn=SpawnPose(16.5,16.5,2.0)),
                        world_shape=(32,32,16), num_worlds=3, exec_mode=1,
                        auto_reset=False, render_width=12, render_height=8, edit_capacity=16)



def make_acceptance_runtime(family):
    if family == 'dense':
        return make_runtime()
    common = dict(num_worlds=3,auto_reset=False,exec_mode=1,render_width=12,render_height=8)
    if family == 'many_rooms':
        from warpcraft.env.many_rooms import create_many_rooms
        return create_many_rooms(**common)
    if family == 'boad':
        from warpcraft.env.boad import create_boad
        return create_boad(**common)
    if family == 'legacy_escape_room':
        from warpcraft.env.legacy_escape_room import create_legacy_escape_room
        return create_legacy_escape_room(**common)
    if family == 'memory_maze':
        from warpcraft.env.memory_maze import create_memory_maze
        return create_memory_maze(maze_size=9,world_shape=(32,32,16),**common)
    if family == 'new_memory_maze':
        from warpcraft.env.new_memory_maze import create_new_memory_maze
        from warpcraft.resources import ResourceId
        with ResourceId('warpcraft.env.new_memory_maze','bank.npz').path() as path:
            return create_new_memory_maze(bank_path=path,**common)
    from warpcraft.engine.worldgen_noise import WorldGenMode
    if family == 'diamond':
        from warpcraft.env.diamond import create_diamond_env
        return create_diamond_env(world_size=(128,128,32),world_shape=(32,32,32),
            world_gen_mode=WorldGenMode.RANDOM,world_seed=3,spawn_xy_jitter_radius=0,
            num_worlds=3,auto_reset=False,exec_mode=1,render_width=12,render_height=8)
    from warpcraft.env.globo import GloboConfig,create_globo
    return create_globo(GloboConfig(world_seed=3,world_size=(128,128,64),world_shape=(32,32,64),
            seed_mode=WorldGenMode.RANDOM,weather_dynamic=False),
            num_worlds=3,auto_reset=False,exec_mode=1,render_width=12,render_height=8)

def assert_same_runtime(actual, expected):
    for state, fields in (
        ('player', ('pos','vel','yaw','pitch','step_count','health')),
        ('episode', ('reward','done','time_limit')),
        ('sliding', ('window_origin_x','window_origin_y','ring_base_px','ring_base_py')),
        ('world', ('voxels','placed_mask','edit_count','edit_hash_slot','edit_source_x',
                   'edit_source_y','edit_source_z','edit_value','edit_placed')),
        ('frame', ('rgba',)),
    ):
        for field in fields:
            assert torch.equal(getattr(getattr(actual,state),field),
                               getattr(getattr(expected,state),field)), (state,field)
    torch.testing.assert_close(actual.frame.depth, expected.frame.depth, atol=1e-6, rtol=1e-6)
    if actual.point_light is not None:
        for field in ('level','dirty'):
            assert torch.equal(getattr(actual.point_light,field),getattr(expected.point_light,field)),field
    if hasattr(actual,'sky_light_level'):
        for field in ('sky_light_level','sky_top_z'):
            assert torch.equal(getattr(actual,field),getattr(expected,field)),field


def drive_runtime(environment, iteration):
    environment.episode.action.zero_()
    environment.episode.action[:,ActionChannel.LOCOMOTION] = int(LocomotionAction.STRAFE_RIGHT)
    if iteration in (2,7):
        environment.episode.reset[0] = 1
    if iteration == 4:
        environment.reset([1])
    environment.step()
    environment.render()


@pytest.mark.parametrize('family',['dense','diamond','globo'])
def test_independent_caller_streams_match_serial_worlds_and_survive_sibling_close(family):
    references = [make_acceptance_runtime(family),make_acceptance_runtime(family)]
    streams = [torch.cuda.Stream(),torch.cuda.Stream()]
    environments = []
    try:
        # Construction itself runs on each caller stream, not only stepping.
        for stream in streams:
            with torch.cuda.stream(stream):
                environments.append(make_acceptance_runtime(family))
        for environment in (*references,*environments):
            environment.use_graph_capture = True
            for _ in range(2):
                environment.step()
                environment.render(force=True)
            environment.player.pos[:,0] = environment.window_x//2 + WINDOW_PAGE_SIZE_XY
            environment.player.pos[:,2] = environment.window_z - 3.0
        initial_origin = references[0].sliding.window_origin_x.clone()
        for iteration in range(10):
            for index in range(2):
                if index == 0 and iteration >= 6:
                    continue
                drive_runtime(references[index],iteration)
                with torch.cuda.stream(streams[index]):
                    caller_device = torch.cuda.current_device()
                    warp_device = wp.get_device()
                    warp_stream = wp.get_stream('cuda:0')
                    drive_runtime(environments[index],iteration)
                    if iteration == 0:
                        with pytest.raises(IndexError):
                            environments[index].step(ActionStep(),world_idx=environments[index].num_worlds)
                    assert torch.cuda.current_stream().cuda_stream == streams[index].cuda_stream
                    assert torch.cuda.current_device() == caller_device
                    assert wp.get_device() == warp_device
                    assert wp.get_stream('cuda:0') == warp_stream
            for stream in streams:
                stream.synchronize()
            for index in range(2):
                if index != 0 or iteration < 6:
                    assert_same_runtime(environments[index],references[index])
            if iteration == 5:
                environments[0].close()
                environments[0].close()
                with pytest.raises(RuntimeError,match='closed'):
                    environments[0].step()
        assert torch.any(references[1].sliding.window_origin_x > initial_origin)
        assert environments[1]._systems_capture_state['graph'] is not None
    finally:
        for environment in (*references,*environments):
            environment.close()


@pytest.mark.parametrize('family',['dense','diamond','globo'])
def test_repeated_captured_simulation_close_releases_live_allocations(family):
    torch_live, warp_live = [], []
    for cycle in range(13):
        environment = make_acceptance_runtime(family)
        environment.use_graph_capture = True
        for iteration in range(4):
            drive_runtime(environment,iteration)
        assert torch.isfinite(environment.player.pos).all()
        assert environment._systems_capture_state['graph'] is not None
        storage = weakref.ref(environment.world.voxels)
        environment.close()
        del environment
        gc.collect()
        torch.cuda.synchronize()
        wp.synchronize_device('cuda:0')
        assert storage() is None
        if cycle >= 3:
            torch_live.append(torch.cuda.memory_allocated())
            warp_live.append(wp.get_mempool_used_mem_current('cuda:0'))
    assert max(torch_live)-min(torch_live) <= 64*1024, torch_live
    assert max(warp_live)-min(warp_live) <= 256*1024, warp_live


def test_passive_mob_slot_assignment_repeats_with_identical_seed_and_partial_reset():
    from warpcraft.env.diamond import create_diamond_env
    from warpcraft.engine.worldgen_noise import WorldGenMode
    for _ in range(10):
        environments = [create_diamond_env(world_size=(128,128,32),world_shape=(32,32,32),
                            world_gen_mode=WorldGenMode.RANDOM,world_seed=3,
                            spawn_xy_jitter_radius=0,num_worlds=2,auto_reset=False,exec_mode=1,
                            render_width=4,render_height=4) for _ in range(2)]
        try:
            environments[1].use_graph_capture = True
            for iteration in range(4):
                for environment in environments:
                    if iteration == 2:
                        environment.episode.reset[1] = 1
                    environment.step()
                    environment.render()
                for field in ('_initial_sx','_initial_sy','_initial_sz','_initial_species','_initial_hp'):
                    assert torch.equal(getattr(environments[0]._mob_runtime,field),
                                       getattr(environments[1]._mob_runtime,field)),field
                assert_same_runtime(environments[0],environments[1])
        finally:
            for environment in environments:
                environment.close()


def test_long_climate_capture_matches_eager_across_transitions_and_partial_resets():
    from warpcraft.env.globo import GloboConfig, create_globo
    config = GloboConfig(world_seed=0,world_size=(64,64,64),world_shape=(32,32,64),
                         weather='light_cloud',weather_dynamic=True,health_max=1_000_000.,
                         max_episode_steps=0)
    eager, captured = [create_globo(config,num_worlds=2,exec_mode=1,rand_seed=13,
                                    auto_reset=False,
                                    render_width=4,render_height=4) for _ in range(2)]
    captured.use_graph_capture = True
    try:
        first_transition = eager.climate.next_change.clone()
        previous_transition = float(first_transition[0])
        transitions = 0
        duration = 2*(config.weather_change_interval_seconds + config.weather_change_jitter_seconds) + 1
        steps = math.ceil(duration/SIMULATION_DT)
        for iteration in range(steps):
            for environment in (eager,captured):
                if iteration in (128,1024,2200):
                    environment.episode.reset[iteration%2] = 1
                environment.episode.action.zero_()
                environment.step()
                if iteration%32 == 0:
                    environment.render()
            if iteration%128 == 0:
                next_transition = float(eager.climate.next_change[0])
                transitions += int(next_transition != previous_transition)
                previous_transition = next_transition
                assert torch.equal(captured.climate.clock,eager.climate.clock)
                assert torch.equal(captured.climate.weather_id,eager.climate.weather_id)
                assert torch.equal(captured.climate.walk,eager.climate.walk)
                assert torch.equal(captured.climate.next_change,eager.climate.next_change)
        for environment in (eager,captured):
            environment.render(force=True)
        assert eager.climate.clock[0] >= duration - SIMULATION_DT
        assert torch.all(eager.climate.next_change > first_transition)
        assert transitions >= 2
        assert captured._systems_capture_state['graph'] is not None
        assert_same_runtime(captured,eager)
        torch.testing.assert_close(captured.climate.temperature,eager.climate.temperature,atol=0,rtol=0)
    finally:
        eager.close()
        captured.close()


@pytest.mark.parametrize('family',['diamond','globo'])
def test_captured_generated_terrain_matches_eager_after_edits_resets_and_recenter(family):
    from warpcraft.engine.player_position import read_player_pose,set_player_position
    from warpcraft.engine.worldgen_noise import WorldGenMode
    if family == 'diamond':
        from warpcraft.env.diamond import create_diamond_env
        environments = [create_diamond_env(world_size=(128,128,32),world_shape=(32,32,32),
                            world_gen_mode=WorldGenMode.RANDOM,world_seed=3,
                            spawn_xy_jitter_radius=0,num_worlds=2,auto_reset=False,exec_mode=1,
                            render_width=8,render_height=8) for _ in range(2)]
    else:
        from warpcraft.env.globo import GloboConfig,create_globo
        config = GloboConfig(world_seed=3,world_size=(128,128,64),world_shape=(32,32,64),
                             seed_mode=WorldGenMode.RANDOM,weather_dynamic=False)
        environments = [create_globo(config,num_worlds=2,auto_reset=False,exec_mode=1,
                                      render_width=8,render_height=8) for _ in range(2)]
    eager,captured = environments
    captured.use_graph_capture = True
    try:
        for iteration in range(10):
            for environment in environments:
                if iteration in (2,7):
                    environment.episode.reset[1] = 1
                if iteration in (4,5):
                    pose = read_player_pose(environment).pos[0].clone()
                    pose[0] += 64. if iteration == 4 else -64.
                    pose[1] += 64. if iteration == 4 else -64.
                    set_player_position(environment,world_indices=[0],pos=pose)
                if iteration == 6:
                    origin = environment.sliding.window_origin_x[0].item(),environment.sliding.window_origin_y[0].item()
                    environment.edit_voxels([[int(origin[0])+4,int(origin[1])+4,
                                               environment.window_origin_z+8]],BLOCK_STONE,world_indices=[0])
                environment.episode.action.zero_()
                environment.episode.action[:,ActionChannel.LOCOMOTION] = int(LocomotionAction.FORWARD)
                environment.step()
                environment.render(force=True)
            assert_same_runtime(captured,eager)
            runtime = captured._mob_runtime if family == 'diamond' else captured
            reference = eager._mob_runtime if family == 'diamond' else eager
            for field in ('pos','alive','species_id','hp'):
                assert torch.equal(getattr(runtime.mobs,field),getattr(reference.mobs,field)),field
        assert captured._systems_capture_state['graph'] is not None
    finally:
        for environment in environments:
            environment.close()


@pytest.mark.parametrize('split_axes',[False,True],ids=['diagonal','different-worlds-per-axis'])
def test_generated_chunks_preserve_partial_worlds_rng_and_diagonal_refills(monkeypatch,split_axes):
    from warpcraft.env.globo import streaming_terrain
    # Exercise the default vertical terrain extent and several per-agent seeds;
    # short windows can omit the tree bands that reveal stale refill metadata.
    from warpcraft.env.globo import GloboConfig,create_globo
    def create():
        return create_globo(GloboConfig(world_seed=17),num_worlds=65,auto_reset=False,
                            exec_mode=1,render_width=12,render_height=8)
    monkeypatch.setattr(streaming_terrain,'GENERATION_BATCH_CAPACITY',65)
    full = create()
    monkeypatch.setattr(streaming_terrain,'GENERATION_BATCH_CAPACITY',8)
    chunked = create()
    try:
        for iteration in range(10):
            for environment in (full,chunked):
                if iteration%2 == 0:
                    environment.reset([0,64])
                else:
                    environment.reset([1])
                environment.player.pos[:,0] = environment.window_x//2
                environment.player.pos[:,1] = environment.window_y//2
                # IDs 0 and 64 occupy different original chunks but fit together
                # in one packed batch; world 1 must keep its existing window.
                if split_axes:
                    environment.player.pos[::2,0] += 4
                    environment.player.pos[1::2,1] += 4
                else:
                    environment.player.pos[[0,64],0] += 4
                    environment.player.pos[[0,64],1] += 4
                environment.player.pos[:,2] = environment.window_z-3.
                environment.episode.action.zero_()
                environment.step()
                environment.render(force=True)
            assert_same_runtime(chunked,full)
            for field in ('_terrain_episode_counter','_terrain_seed_mix','_pb_reset_seed','_tree_basez'):
                assert torch.equal(getattr(chunked,field),getattr(full,field)),field
            for field in ('alive','pos','species_id','hp'):
                assert torch.equal(getattr(chunked.mobs,field),getattr(full.mobs,field)),field
    finally:
        full.close()
        chunked.close()


def test_tree_cache_validation_and_flip_diagnostics_preserve_simulation(monkeypatch):
    reference = make_acceptance_runtime('globo')
    monkeypatch.setenv('GLOBO_VALIDATE_TREE_CACHE','1')
    monkeypatch.setenv('GLOBO_FLIP_PROFILE','1')
    diagnostic = make_acceptance_runtime('globo')
    try:
        for _ in range(10):
            for environment in (reference,diagnostic):
                environment.player.pos[:,0] = environment.window_x//2+4
                environment.player.pos[:,1] = environment.window_y//2+4
                environment.player.pos[:,2] = environment.window_z-3.
                environment.episode.action.zero_()
                environment.step()
                environment.render(force=True)
            assert_same_runtime(diagnostic,reference)
        assert diagnostic._flip_prof['n'] >= 10
        assert diagnostic._flip_prof['front'] > 0.
        assert diagnostic.streaming_terrain.validation_errors.numpy()[0] == 0
    finally:
        reference.close()
        diagnostic.close()


def test_night_spawns_are_owned_by_each_environment_and_repeat_ten_times():
    from warpcraft.env.diamond import create_diamond_env
    from warpcraft.engine.worldgen_noise import WorldGenMode
    voxels = np.zeros((64,64,16),dtype=np.uint8)
    voxels[:,:,:4] = BLOCK_STONE
    source = SourceWorld(voxels,spawn=SpawnPose(32.5,32.5,4.0))
    for _ in range(10):
        environments = [create_diamond_env(source_world=source,world_gen_mode=WorldGenMode.PROVIDED,
            world_shape=(64,64,16),world_size=(64,64,16),num_worlds=2,exec_mode=1,
            spawn_xy_jitter_radius=0,day_start_time=0.,auto_reset=False,
            render_width=4,render_height=4) for _ in range(2)]
        try:
            for iteration in range(10):
                for environment in environments:
                    # External CUDA randomness is deliberately unrelated to
                    # the simulation's device RNG and cannot shift its draw.
                    torch.rand(17+iteration,device='cuda')
                    environment.episode.action.zero_()
                    environment.step()
                    environment.render(force=True)
                assert_same_runtime(environments[0],environments[1])
                for field in ('alive','species_id','pos','hp'):
                    assert torch.equal(getattr(environments[0]._mob_runtime.mobs,field),
                                       getattr(environments[1]._mob_runtime.mobs,field)),field
            runtime = environments[0]._mob_runtime
            first = runtime._hostile_slot_start
            assert torch.any(runtime.mobs.alive[:,first:first+runtime._hostile_slot_count] != 0)
            # Cached rendering must preserve both an entirely clean batch
            # and an unselected sibling when another world's frame is dirty.
            for environment in environments:
                pixels,depth = environment.frame.rgba.clone(),environment.frame.depth.clone()
                for _ in range(10):
                    environment.render()
                    assert torch.equal(environment.frame.rgba,pixels)
                    assert torch.equal(environment.frame.depth,depth)
                environment.episode.render_dirty[0] = 1
                environment.render()
                assert torch.equal(environment.frame.rgba[1],pixels[1])
                assert torch.equal(environment.frame.depth[1],depth[1])
        finally:
            for environment in environments:
                environment.close()


@pytest.mark.parametrize('family',['dense','diamond','globo','many_rooms','boad',
                                    'legacy_escape_room','memory_maze','new_memory_maze'])
def test_live_device_reset_refill_and_render_do_not_read_tensors_on_host(family,monkeypatch):
    environment = make_acceptance_runtime(family)
    try:
        environment.use_graph_capture = True
        for _ in range(3):
            environment.step()
            environment.render()
        def reject_read(original):
            def checked(tensor,*args,**kwargs):
                if tensor.is_cuda:
                    raise AssertionError('live simulation requested a CUDA tensor readback')
                return original(tensor,*args,**kwargs)
            return checked
        with monkeypatch.context() as patch:
            for name in ('item','tolist','cpu','numpy','__bool__'):
                patch.setattr(torch.Tensor,name,reject_read(getattr(torch.Tensor,name)))
            patch.setattr(torch,'nonzero',reject_read(torch.nonzero))
            for iteration in range(10):
                if iteration%3 == 0:
                    environment.episode.reset[1] = 1
                environment.player.pos[0,0] = environment.window_x//2+4
                environment.player.pos[0,2] = environment.window_z-3.
                environment.episode.action.zero_()
                environment.step()
                environment.render()
        assert torch.isfinite(environment.player.pos).all()
        assert not torch.isnan(environment.frame.depth).any()
        assert environment._systems_capture_state['graph'] is not None
    finally:
        environment.close()


def test_device_population_includes_newborns_after_capture_slide_and_partial_reset():
    environment = make_acceptance_runtime('globo')
    environment.use_graph_capture = True
    try:
        species = environment._species_table
        eligible = (wp.to_torch(species.egg_block_id)>0) & (wp.to_torch(species.birth_chance_per_second)>0)
        parent_species = int(torch.nonzero(eligible).flatten()[0])
        wp.to_torch(species.birth_chance_per_second)[parent_species] = 2./SIMULATION_DT
        runtime = environment._mob_window_state.homes
        for _ in range(10):
            environment.reset()
            environment.world.voxels.zero_()
            environment.world.voxels[:,:,:,:4] = BLOCK_STONE
            environment.mobs.alive.zero_()
            environment.mobs.hp.zero_()
            environment.player.pos[:] = environment.player.pos.new_tensor([16.5,16.5,4.0])
            environment.mobs.pos[0,0] = environment.mobs.pos.new_tensor([16.5,18.5,4.0])
            environment.mobs.alive[0,0] = 1
            environment.mobs.vel[0,0].zero_()
            environment.mobs.ai_state[0,0] = 0
            environment.mobs.ai_timer[0,0] = 0.0
            environment.mobs.on_ground[0,0] = 1
            environment.mobs.hp[0,0] = wp.to_torch(species.max_hp)[parent_species]
            environment.mobs.energy[0,0] = wp.to_torch(species.energy_max)[parent_species]
            environment.mobs.species_id[0,0] = parent_species
            wp.to_torch(runtime.species)[0,0] = parent_species
            baby = environment._mob_home_count
            environment.episode.action.zero_()
            environment.step()
            environment.render(force=True)
            assert environment._mob_active_count[0] > baby
            assert environment.mobs.alive[0,baby] != 0
            before = environment.mobs.pos[0,baby,:2].clone()+torch.stack((
                environment.sliding.window_origin_x[0],environment.sliding.window_origin_y[0]))
            environment.player.pos[0,0] = environment.window_x//2+4
            environment.step()
            environment.render(force=True)
            count = int(environment._mob_in_window_count[0])
            assert baby in environment._mob_in_window_indices[0,:count].tolist()
            after = environment.mobs.pos[0,baby,:2]+torch.stack((
                environment.sliding.window_origin_x[0],environment.sliding.window_origin_y[0]))
            torch.testing.assert_close(after,before,atol=.5,rtol=0.)
            environment.reset([0])
            assert environment._mob_active_count[0] == baby
            assert environment.mobs.alive[0,baby] == 0
        assert environment._systems_capture_state['graph'] is not None
    finally:
        environment.close()


def test_capped_heat_sources_match_cpu_order_through_simulation_ten_times():
    from warpcraft.engine.constants import BLOCK_ICE,BLOCK_LAVA
    from warpcraft.env.globo import GloboConfig,create_globo
    config = GloboConfig(world_seed=17,world_size=(64,64,32),world_shape=(32,32,32),
                         weather_dynamic=False)
    environments = [create_globo(config,num_worlds=2,auto_reset=False,exec_mode=mode,
                                render_width=12,render_height=8) for mode in (0,1)]
    try:
        for iteration in range(10):
            for environment in environments:
                environment.world.voxels.zero_()
                environment.world.voxels[:,:,:,:8] = BLOCK_STONE
                # More than the 32-source cap, with both positive and negative
                # effects: changing source admission/order changes metabolism.
                environment.world.voxels[:,12:20,12:20,10] = BLOCK_ICE
                environment.world.voxels[:,12:20:2,12:20,10] = BLOCK_LAVA
                environment.player.pos[:] = torch.tensor([16.5,16.5,12.],device=environment.torch_device)
                environment.player.vel.zero_()
                environment.mobs.alive.zero_()
                environment.point_light.level.fill_(15)
                environment.point_light.dirty.zero_()
                environment.episode.action.zero_()
                if environment.exec_mode == 0:
                    for world in range(2):
                        environment._scan_window_heat_sources(world,environment.world.voxels[world].cpu().numpy())
                else:
                    environment._scan_special_blocks_batched(torch.arange(2,dtype=torch.int32,device=environment.torch_device))
                environment.step()
                environment.render(force=True)
            reference,actual = environments
            for field in ('_heat_source_local_x','_heat_source_local_y','_heat_source_local_z',
                          '_heat_source_temp_effect','_heat_source_temp_max','_heat_source_count'):
                assert torch.equal(getattr(actual,field).cpu(),getattr(reference,field)),field
            torch.testing.assert_close(actual.external_temp.cpu(),reference.external_temp,atol=1e-5,rtol=1e-5)
            torch.testing.assert_close(actual.player.energy.cpu(),reference.player.energy,atol=1e-5,rtol=1e-5)
            assert torch.equal(actual.frame.rgba.cpu(),reference.frame.rgba)
            torch.testing.assert_close(actual.frame.depth.cpu(),reference.frame.depth,atol=1e-6,rtol=1e-6)
    finally:
        for environment in environments:
            environment.close()
