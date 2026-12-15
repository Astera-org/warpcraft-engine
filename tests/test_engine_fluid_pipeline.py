from __future__ import annotations

# Exercise shared flood scratch through the actual task interaction and reset
# pipelines. Both environments must resolve the same bounded water pocket.
import math

import pytest
import torch

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE, BLOCK_WATER
from warpcraft.engine.contracts import ActionStep, InteractAction
from warpcraft.engine.runtime_packets import build_standard_step_inputs
from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.diamond import create_diamond_env
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.blocks import BLOCK_GRASSLAND_SOIL


@pytest.mark.parametrize("environment_name", ["diamond", "globo"])
def test_shared_fluid_break_render_and_reset(environment_name, execution_mode):
    runtime = dict(num_worlds=1, auto_reset=False, exec_mode=execution_mode,
                   render_width=24, render_height=24)
    if environment_name == "diamond":
        env = create_diamond_env(world_seed=0, world_gen_mode=WorldGenMode.STABLE_COMMON,
                                 world_size=(64, 64, 64),
                                 world_shape=(64, 64, 64), spawn_xy_jitter_radius=0, **runtime)
    else:
        env = create_globo(GloboConfig(world_seed=0, world_size=(64, 64, 64),
                                      world_shape=(64, 64, 64), weather_dynamic=False), **runtime)
    try:
        for _ in range(10):
            env.episode.reset[0] = 1
            env.reset_pending_worlds()
            env.episode.reset.zero_()
            pristine = env.world.voxels.clone()
            env.world.voxels[0, 25:35, 28:33, 38:43] = BLOCK_STONE
            env.world.voxels[0, 26:33, 30, 39:42] = BLOCK_AIR
            env.world.voxels[0, 30, 30, 40] = BLOCK_GRASSLAND_SOIL
            env.world.voxels[0, 31, 30, 40] = BLOCK_WATER
            env.player.pos[0] = env.player.pos.new_tensor([28.5, 30.5, 39.0])
            env.player.vel.zero_()
            env.player.yaw[0] = math.pi / 2
            env.player.pitch.zero_()
            env.player.on_ground[0] = 1
            ticks = max(1, int(env.material_tables.break_ticks_needed[BLOCK_GRASSLAND_SOIL]))
            for _ in range(ticks):
                env.episode.action.zero_()
                env.step(ActionStep(interact=InteractAction.BREAK_BLOCK))
                env.render(force=True)
            assert torch.all(env.world.voxels[0, 27:31, 30, 40] == BLOCK_WATER)
            assert int(env.world.edit_count[0]) > 0
            env.episode.reset[0] = 1
            env.reset_pending_worlds()
            env.episode.reset.zero_()
            assert torch.equal(env.world.voxels, pristine)
            assert int(env.world.edit_count[0]) == 0
    finally:
        env.close()


def test_capped_flood_matches_cpu_under_captured_cuda():
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    import numpy as np
    from warpcraft.engine.fluid_pipeline import run_fluid_flood
    from warpcraft.engine.player_position import set_player_position
    from warpcraft.engine.source_world import SourceWorld, SpawnPose

    voxels = np.zeros((128,64,64),dtype=np.uint8)
    voxels[:,:,:4] = BLOCK_STONE
    voxels[33,32,48] = BLOCK_WATER
    source = SourceWorld(voxels,spawn=SpawnPose(32.5,32.5,4.))
    environments = [create_diamond_env(source_world=source,world_gen_mode=WorldGenMode.PROVIDED,
        world_shape=(64,64,64),num_worlds=3,exec_mode=mode,auto_reset=False,
        render_width=8,render_height=8,edit_capacity=8192,spawn_xy_jitter_radius=0)
        for mode in (0,1)]
    environments[1].use_graph_capture = True
    try:
        for _ in range(10):
            for env in environments:
                env.reset()
                flood = env.fluid_flood
                origin_x = int(env.sliding.window_origin_x[2])
                origin_y = int(env.sliding.window_origin_y[2])
                flood.request_x[2] = 32-origin_x
                flood.request_y[2] = 32-origin_y
                flood.request_z[2] = 48
                run_fluid_flood(env,flood,build_standard_step_inputs(env))
                assert flood.fill_count.cpu().tolist() == [0,0,flood.capacity]
                env.step()
                env.render(force=True)
                filled = env.world.voxels.clone()
                for position in ([100.5,32.5,4.],[origin_x+32.,origin_y+32.,4.]):
                    set_player_position(env,pos=position)
                    env.step()
                    env.render(force=True)
                assert torch.equal(env.world.voxels,filled)
            cpu,cuda = environments
            assert torch.equal(cpu.world.voxels,cuda.world.voxels.cpu())
            assert torch.equal(cpu.world.edit_count,cuda.world.edit_count.cpu())
            assert torch.equal(cpu.frame.rgba,cuda.frame.rgba.cpu())
            torch.testing.assert_close(cpu.frame.depth,cuda.frame.depth.cpu(),rtol=1e-5,atol=1e-5)
            assert cuda._systems_capture_state['graph'] is not None
    finally:
        for env in environments:
            env.close()


def test_saturated_flood_records_every_live_write_before_recenter(execution_mode):
    import numpy as np
    from warpcraft.engine.fluid_pipeline import run_fluid_flood
    from warpcraft.engine.player_position import set_player_position
    from warpcraft.engine.source_world import SourceWorld, SpawnPose

    voxels = np.zeros((128, 64, 64), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    voxels[33, 32, 48] = BLOCK_WATER
    env = create_diamond_env(source_world=SourceWorld(voxels, spawn=SpawnPose(32.5, 32.5, 4.)),
        world_gen_mode=WorldGenMode.PROVIDED, world_shape=(64,64,64),
        num_worlds=1, exec_mode=execution_mode, auto_reset=False, render_width=8, render_height=8,
        edit_capacity=8192, spawn_xy_jitter_radius=0)
    try:
        expected_filled = None
        for _ in range(10):
            env.reset()
            flood = env.fluid_flood
            # Requests are window-local even after a streamed round trip.
            offset_x = int(env.sliding.window_origin_x[0])
            offset_y = int(env.sliding.window_origin_y[0])
            assert int(env.world.voxels[0, 33-offset_x, 32-offset_y, 48]) == BLOCK_WATER
            flood.request_x.fill_(32-offset_x)
            flood.request_y.fill_(32-offset_y)
            flood.request_z.fill_(48)
            run_fluid_flood(env, flood, build_standard_step_inputs(env))
            assert int(flood.fill_count[0]) == flood.capacity
            filled = env.world.voxels[0] == BLOCK_WATER
            assert int(filled.sum()) == flood.capacity + 2
            if expected_filled is None:
                expected_filled = filled.clone()
            else:
                assert torch.equal(filled,expected_filled), 'Capped flood changed with identical reset inputs'
            env.step()
            env.render(force=True)
            for position in ([100.5,32.5,4.], [offset_x+32.,offset_y+32.,4.]):
                set_player_position(env, pos=position)
                env.step()
                env.render(force=True)
            assert torch.equal(env.world.voxels[0] == BLOCK_WATER, filled), (
                int((env.world.voxels[0] == BLOCK_WATER).sum()), int(filled.sum()),
                offset_x, int(env.sliding.window_origin_x[0]), int(env.world.edit_count[0]), env.edit_capacity)
    finally:
        env.close()


def test_flood_into_a_full_overlay_keeps_the_newest_pocket_and_costs_like_an_empty_one(execution_mode):
    # A capped flood writes at least one overlay's worth of cells (the broken
    # cell plus the capped fill). Flooding a second, disjoint pocket then evicts
    # every earlier entry, one per cell, on a single commit thread. Afterwards
    # the overlay must hold only second-pocket water, and a window round trip
    # must restore exactly those cells, so every hash chain survived the
    # backward-shift deletions. On CUDA the evicting flood must also cost about
    # the same as the first: each eviction ends at its probe cluster instead of
    # walking the whole hash table twice, which once took over a second here.
    import time

    import numpy as np
    from warpcraft.engine.fluid_pipeline import run_fluid_flood
    from warpcraft.engine.fluid_frontier import FLOOD_FILL_LIST_CAP
    from warpcraft.engine.player_position import set_player_position
    from warpcraft.engine.source_world import SourceWorld, SpawnPose

    water_sources = ((33, 32, 48), (12, 12, 48))
    voxels = np.zeros((128, 64, 64), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    for x, y, z in water_sources:
        voxels[x, y, z] = BLOCK_WATER
    env = create_diamond_env(source_world=SourceWorld(voxels, spawn=SpawnPose(32.5, 32.5, 4.)),
        world_gen_mode=WorldGenMode.PROVIDED, world_shape=(64, 64, 64),
        num_worlds=1, exec_mode=execution_mode, auto_reset=False, render_width=8, render_height=8,
        edit_capacity=FLOOD_FILL_LIST_CAP, spawn_xy_jitter_radius=0)

    def flood_next_to(water_source) -> float:
        # Requests are window-local: the broken cell west of the water source.
        flood = env.fluid_flood
        x, y, z = water_source
        flood.request_x.fill_(x - 1 - int(env.sliding.window_origin_x[0]))
        flood.request_y.fill_(y - int(env.sliding.window_origin_y[0]))
        flood.request_z.fill_(z)
        if execution_mode == 1:
            torch.cuda.synchronize()
        start = time.perf_counter()
        run_fluid_flood(env, flood, build_standard_step_inputs(env))
        if execution_mode == 1:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert int(flood.fill_count[0]) == flood.capacity
        return elapsed

    try:
        capacity = env.fluid_flood.capacity
        assert env.edit_capacity == capacity
        # The first round compiles and records the flood; the second is timed.
        for _ in range(2):
            env.reset()
            offset_x = int(env.sliding.window_origin_x[0])
            offset_y = int(env.sliding.window_origin_y[0])
            empty_overlay_seconds = flood_next_to(water_sources[0])
            first_edits = int(env.world.edit_count[0])
            assert first_edits >= capacity
            first_pocket = env.world.voxels[0] == BLOCK_WATER
            full_overlay_seconds = flood_next_to(water_sources[1])
            assert int(env.world.edit_count[0]) >= first_edits + capacity
            second_pocket = (env.world.voxels[0] == BLOCK_WATER) & ~first_pocket
            assert int(second_pocket.sum()) >= capacity

            kept = torch.zeros_like(second_pocket)
            kept[(env.world.edit_source_x[0] - offset_x).long(),
                 (env.world.edit_source_y[0] - offset_y).long(),
                 env.world.edit_source_z[0].long()] = True
            assert int(kept.sum()) == capacity
            assert torch.equal(kept & second_pocket, kept)
            assert torch.all(env.world.edit_value[0] == BLOCK_WATER)

            env.step()
            env.render(force=True)
            for position in ([100.5, 32.5, 4.], [offset_x + 32., offset_y + 32., 4.]):
                set_player_position(env, pos=position)
                env.step()
                env.render(force=True)
            expected_water = kept.clone()
            for x, y, z in water_sources:
                expected_water[x - offset_x, y - offset_y, z] = True
            assert torch.equal(env.world.voxels[0] == BLOCK_WATER, expected_water)

        if execution_mode == 1:
            assert full_overlay_seconds < max(10 * empty_overlay_seconds, 0.1), (
                full_overlay_seconds, empty_overlay_seconds)
    finally:
        env.close()
