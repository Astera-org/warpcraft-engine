from __future__ import annotations

# Drive public entry points and render schedules through the same live scenes.
# State comparisons include device-owned item/lightning state and terminal
# outputs, so a visually plausible frame cannot hide a different episode.
import pytest
import torch
import numpy as np

import warpcraft.engine.runtime_api as engine
from warpcraft.engine.constants import BLOCK_STONE, SIMULATION_DT
from warpcraft.engine.contracts import ActionChannel, ActionStep, InteractAction
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.blocks import BLOCK_GRASSLAND_SOIL


def _make_globo(*, auto_reset=False, weather="light_cloud", weather_dynamic=False, **rules):
    return create_globo(GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(32, 32, 64),
                                    weather=weather, weather_dynamic=weather_dynamic, **rules),
                        num_worlds=2, auto_reset=auto_reset, exec_mode=0,
                        render_width=16, render_height=16)


def _place_scene(env):
    env.reset()
    env.world.voxels.zero_()
    env.world.voxels[:, :, :, :4] = BLOCK_STONE
    env.player.pos[:] = env.player.pos.new_tensor([16.5, 16.5, 4.0])
    env.player.vel.zero_()
    env.player.yaw.zero_()
    env.player.pitch.zero_()
    env._selected_hotbar_slot.zero_()
    env._loot_block_id[:, 0] = BLOCK_GRASSLAND_SOIL
    env._loot_count[:, 0] = 12


def test_globo_without_an_explicit_seed_builds_the_seed_zero_world():
    # GloboConfig used to default world_seed to None, which every terrain,
    # flora and spawn stream converts with int(); the default must be a world.
    size = dict(world_size=(64, 64, 64), world_shape=(32, 32, 64), weather="light_cloud", weather_dynamic=False)
    default = create_globo(GloboConfig(**size), num_worlds=1, auto_reset=False, exec_mode=0,
                           render_width=16, render_height=16)
    seeded = create_globo(GloboConfig(world_seed=0, **size), num_worlds=1, auto_reset=False, exec_mode=0,
                          render_width=16, render_height=16)
    try:
        for _ in range(5):
            for env in (default, seeded):
                env.episode.action.zero_()
                env.episode.action[:, ActionChannel.LOCOMOTION] = 1
                env.step()
                env.render(force=True)
            assert torch.equal(default.world.voxels, seeded.world.voxels)
            assert torch.equal(default.player.pos, seeded.player.pos)
            assert torch.equal(default.frame.rgba, seeded.frame.rgba)
    finally:
        default.close()
        seeded.close()


def test_entry_points_and_action_styles_share_gameplay_and_pixels():
    environments = [_make_globo(weather_dynamic=True) for _ in range(2)]
    try:
        for env in environments:
            _place_scene(env)
        clock_start = environments[0]._weather_clock_seconds
        for tick in range(10):
            for index, env in enumerate(environments):
                env.episode.action.zero_()
                action = ActionStep(interact=InteractAction.DROP_ITEM)
                if tick % 2:
                    env.episode.action[:, int(ActionChannel.INTERACT)] = int(InteractAction.DROP_ITEM)
                    action = None
                if index == 0:
                    env.step(action, world_idx=1)
                    env.render(force=True)
                else:
                    engine.step(env, engine.create_player(env, world_idx=1), action)
                    engine.render(env, force=True)
            reference = environments[0]
            assert int(reference._loot_count[1, 0]) == 11 - tick
            assert int(reference._loot_count[0, 0]) == 12 - (tick + 1) // 2
            assert int(reference._dropped_items._count[1]) == tick + 1
            assert reference._weather_clock_seconds == pytest.approx(clock_start + (tick + 1) * SIMULATION_DT)
            for env in environments[1:]:
                for actual, expected in ((env.player.pos, reference.player.pos),
                                         (env.player.health, reference.player.health),
                                         (env._loot_count, reference._loot_count),
                                         (env._dropped_items._pos_x, reference._dropped_items._pos_x),
                                         (env._dropped_items._pos_z, reference._dropped_items._pos_z),
                                         (env.episode.reward, reference.episode.reward),
                                         (env.frame.rgba, reference.frame.rgba)):
                    assert torch.equal(actual, expected)
                torch.testing.assert_close(env.frame.depth, reference.frame.depth, atol=1e-6, rtol=1e-6)
                assert env._weather_clock_seconds == reference._weather_clock_seconds
    finally:
        for env in environments:
            env.close()


@pytest.mark.parametrize("auto_reset", [False, True])
def test_lightning_terminal_resolution_precedes_reset_and_render_is_read_only(auto_reset):
    from warpcraft.env.globo.weather_kernels import _LIGHTNING_BURST_FLASH_AT_A
    # The strike column is the player's; it falls onto the stone floor under
    # the player's feet, inside the strike radius.
    env = _make_globo(auto_reset=auto_reset, weather="thunderstorm",
                     lightning_range_horizontal=0.0,
                     lightning_strike_radius=100.0, lightning_strike_damage=2_000.0)
    try:
        for _ in range(10):
            _place_scene(env)
            env._lightning_burst_counter.fill_(_LIGHTNING_BURST_FLASH_AT_A + 1)
            env.episode.action.zero_()
            env.step()
            assert torch.all(env.episode.done == 1)
            assert torch.all(env.episode.time_limit == 0)
            assert torch.all(env.episode.reward == env.config.death_reward)
            expected_health = env.config.health_max if auto_reset else 0.0
            assert torch.all(env.player.health == expected_health)
            before = [value.clone() for value in (env.player.health, env._lightning_burst_counter,
                                                   env._dropped_items._pos_z, env.episode.done)]
            for _ in range(3):
                env.render(force=True)
            for value, expected in zip((env.player.health, env._lightning_burst_counter,
                                        env._dropped_items._pos_z, env.episode.done), before):
                assert torch.equal(value, expected)
    finally:
        env.close()


def test_item_physics_and_weather_ignore_render_cadence():
    environments = [_make_globo(weather="thunderstorm") for _ in range(2)]
    try:
        for env in environments:
            _place_scene(env)
            items = env._dropped_items
            items._count.fill_(1)
            items._block_id[:, 0] = BLOCK_GRASSLAND_SOIL
            items._stack_count[:, 0] = 1
            items._pos_x[:, 0] = env.player.pos[:, 0] + env.sliding.window_origin_x
            items._pos_y[:, 0] = env.player.pos[:, 1] + env.sliding.window_origin_y
            items._pos_z[:, 0] = env.player.pos[:, 2] + env.window_origin_z + 8
        for _ in range(10):
            for index, env in enumerate(environments):
                env.episode.action.zero_()
                env.step()
                if index == 0:
                    env.render(force=True)
            for name in ("_pos_z", "_vel_z", "_block_id"):
                assert torch.equal(getattr(environments[0]._dropped_items, name),
                                   getattr(environments[1]._dropped_items, name))
            assert torch.equal(environments[0].player.health, environments[1].player.health)
            assert torch.equal(environments[0]._lightning_burst_counter, environments[1]._lightning_burst_counter)
        for env in environments:
            env.render(force=True)
        assert torch.equal(environments[0].frame.rgba, environments[1].frame.rgba)
        assert torch.all(environments[0]._dropped_items._pos_z[:, 0] < 12 + environments[0].window_origin_z)
    finally:
        for env in environments:
            env.close()


def test_other_world_resets_do_not_change_lightning_damage_stream():
    from warpcraft.env.globo.weather_kernels import _LIGHTNING_BURST_FLASH_AT_A
    environments = [_make_globo(weather="thunderstorm", health_max=1_000_000.0,
                                lightning_range_horizontal=10.0, lightning_range_vertical_half=0.0,
                                lightning_strike_radius=3.0, lightning_strike_damage=100.0)
                    for _ in range(2)]
    try:
        for env in environments:
            _place_scene(env)
        for _ in range(10):
            environments[0].reset([0])
            for env in environments:
                env._lightning_burst_counter[1] = _LIGHTNING_BURST_FLASH_AT_A + 1
                env.episode.action.zero_()
                env.step()
                env.render(force=True)
            assert torch.equal(environments[0].player.health[1], environments[1].player.health[1])
            assert torch.equal(environments[0].player.step_count[1], environments[1].player.step_count[1])
    finally:
        for env in environments:
            env.close()


def test_cached_weather_render_does_not_accumulate_overlays_without_mobs():
    env = _make_globo(weather="thunderstorm")
    try:
        _place_scene(env)
        env._mob_render_count = 0
        env.episode.action.zero_()
        env.step()
        env.render(force=True)
        pixels, depth = env.frame.rgba.clone(), env.frame.depth.clone()
        for _ in range(10):
            engine.render(env)
            assert torch.equal(env.frame.rgba, pixels)
            torch.testing.assert_close(env.frame.depth, depth, atol=1e-6, rtol=1e-6)
    finally:
        env.close()


@pytest.mark.parametrize("auto_reset", [False, True])
def test_diamond_mob_damage_has_terminal_reward_before_reset(auto_reset):
    from warpcraft.engine.constants import MOB_AI_CHARGE
    from warpcraft.engine.source_world import SourceWorld, SpawnPose
    from warpcraft.engine.worldgen_noise import WorldGenMode
    from warpcraft.env.diamond import create_diamond_env
    from warpcraft.env.diamond.kernels import HEALTH_REWARD_SCALE
    voxels = np.zeros((32, 32, 32), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    source = SourceWorld(voxels, spawn=SpawnPose(16.5, 16.5, 4.0), metadata={
        "mob_positions": [{"sx": 17, "sy": 16, "sz": 4, "species_id": 0}]})
    env = create_diamond_env(source_world=source, world_gen_mode=WorldGenMode.PROVIDED,
        world_shape=source.shape, num_worlds=1, auto_reset=auto_reset, exec_mode=0,
        spawn_xy_jitter_radius=0, render_width=8, render_height=8)
    try:
        full_health = float(env.player.health[0])
        for _ in range(10):
            env.reset()
            env.player.health.fill_(0.01)
            mobs = env._mob_runtime.mobs
            mobs.ai_state[0, 0] = MOB_AI_CHARGE
            mobs.ai_timer[0, 0] = 10.0
            env.episode.action.zero_()
            engine.step(env)
            engine.render(env, force=True)
            assert int(env.episode.done[0]) == 1
            assert int(env.episode.time_limit[0]) == 0
            assert float(env.episode.reward[0]) == pytest.approx(-0.01 * HEALTH_REWARD_SCALE)
            assert float(env.player.health[0]) == pytest.approx(full_health if auto_reset else 0.0)
    finally:
        env.close()


def test_a_mob_cannot_hit_a_diamond_player_whose_episode_already_ended():
    # Mobs step after Diamond's own step. World 0 times out in that step and
    # world 1 does not; the same charging mob stands next to each player. A
    # hit used to land on the finished world too, taking its health and the
    # last step's reward.
    from warpcraft.engine.constants import MOB_AI_CHARGE
    from warpcraft.engine.source_world import SourceWorld, SpawnPose
    from warpcraft.engine.worldgen_noise import WorldGenMode
    from warpcraft.env.diamond import create_diamond_env
    voxels = np.zeros((32, 32, 32), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    source = SourceWorld(voxels, spawn=SpawnPose(16.5, 16.5, 4.0), metadata={
        "mob_positions": [{"sx": 17, "sy": 16, "sz": 4, "species_id": 0}]})
    env = create_diamond_env(source_world=source, world_gen_mode=WorldGenMode.PROVIDED,
        world_shape=source.shape, num_worlds=2, auto_reset=False, exec_mode=0,
        spawn_xy_jitter_radius=0, render_width=8, render_height=8, max_episode_steps=100)
    try:
        env.reset()
        mobs = env._mob_runtime.mobs
        mobs.ai_state[:, 0] = MOB_AI_CHARGE
        mobs.ai_timer[:, 0] = 10.0
        env.player.step_count[0] = env.max_episode_steps - 1
        health = env.player.health.clone()
        env.episode.action.zero_()
        engine.step(env)
        assert env.episode.done.tolist() == [1, 0]
        assert int(env.episode.time_limit[0]) == 1
        assert float(env.player.health[1]) < float(health[1]), "the mob did not hit the live world"
        assert float(env.player.health[0]) == pytest.approx(float(health[0]), abs=1e-3)
        assert float(env.episode.reward[0]) > float(env.episode.reward[1])
    finally:
        env.close()


def test_disable_health_reward_flag_removes_the_diamond_health_reward(monkeypatch):
    # `--disable-health-reward` stopped reaching the environment when its
    # reward coefficient was folded into a constant. Through the trainer's own
    # argument parsing, a mob hit that costs health must now give no reward,
    # and without the flag the hit is priced as diamond_env prices it: 0.01
    # times the fraction of full health lost.
    import sys
    from warpcraft.engine.constants import MOB_AI_CHARGE
    from warpcraft.engine.source_world import SourceWorld, SpawnPose
    from warpcraft.engine.worldgen_noise import WorldGenMode
    from warpcraft.env.diamond import create_diamond_env
    from warpcraft.train.ppo.__main__ import _build_env_kwargs, _parse_args

    rewards = {}
    for flags in ([], ["--disable-health-reward"]):
        monkeypatch.setattr(sys, "argv", ["ppo", "diamond", *flags])
        scale = _build_env_kwargs(_parse_args())["health_reward_scale"]
        voxels = np.zeros((32, 32, 32), dtype=np.uint8)
        voxels[:, :, :4] = BLOCK_STONE
        source = SourceWorld(voxels, spawn=SpawnPose(16.5, 16.5, 4.0), metadata={
            "mob_positions": [{"sx": 17, "sy": 16, "sz": 4, "species_id": 0}]})
        env = create_diamond_env(source_world=source, world_gen_mode=WorldGenMode.PROVIDED,
            world_shape=source.shape, num_worlds=1, auto_reset=False, exec_mode=0,
            spawn_xy_jitter_radius=0, render_width=8, render_height=8, health_reward_scale=scale)
        try:
            env.reset()
            env.player.health.fill_(0.01)
            mobs = env._mob_runtime.mobs
            mobs.ai_state[0, 0] = MOB_AI_CHARGE
            mobs.ai_timer[0, 0] = 10.0
            env.episode.action.zero_()
            engine.step(env)
            assert float(env.player.health[0]) == 0.0
            rewards[bool(flags)] = float(env.episode.reward[0])
        finally:
            env.close()
    assert rewards[False] == pytest.approx(-0.01 * 0.01)
    assert rewards[True] == 0.0


@pytest.mark.parametrize("factory", ["escape_room", "memory_maze"])
def test_reset_returns_carried_player_state_to_its_start(factory):
    # A reset used to leave the viewer's continuous move intent, energy, body
    # temperature and (in mazes) air and fall distance as the last episode
    # ended them; a leftover intent kept steering the new episode.
    from warpcraft.engine.constants import PLAYER_START_BODY_TEMP
    if factory == "escape_room":
        from warpcraft.env.escape_room import create_escape_room as create
    else:
        from warpcraft.env.memory_maze import create_memory_maze as create
    env = create(num_worlds=2, exec_mode=0, auto_reset=False, render_width=8, render_height=8)
    try:
        env.episode.action.zero_()
        env.step()
        player = env.player
        for world in (0, 1):
            player.move_intent[world] = player.move_intent.new_tensor([1.0, -0.5])
            player.energy[world] = 0.25
            player.body_temp[world] = 30.0
            player.air[world] = 0.1
            player.fall_distance[world] = 6.0
            player.yaw_vel[world] = 2.0
        env.reset([0])
        assert player.move_intent[0].tolist() == [0.0, 0.0]
        assert float(player.energy[0]) == 1.0
        assert float(player.body_temp[0]) == PLAYER_START_BODY_TEMP
        assert float(player.air[0]) == 1.0
        assert float(player.fall_distance[0]) == 0.0
        assert float(player.yaw_vel[0]) == 0.0
        assert player.move_intent[1].tolist() == [1.0, -0.5]
        assert float(player.energy[1]) == 0.25
        assert float(player.body_temp[1]) == 30.0
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
def test_turning_auto_reset_on_resets_a_finished_world_whole(exec_mode):
    # Boad records its reset kernels, reset policy included, into a CUDA graph
    # on the first reset. Turning automatic resets on afterwards used to
    # replay the old policy: a finished world got a new layout and full meters
    # but kept its body and step count.
    from warpcraft.env.boad import create_boad
    env = create_boad(num_worlds=2, exec_mode=exec_mode, auto_reset=False, render_width=8, render_height=8)
    try:
        env.reset()
        for _ in range(2):
            env.episode.action.zero_()
            env.step()
        env.auto_reset = True
        env.player.step_count[0] = env.max_episode_steps  # times out on this step
        env.episode.action.zero_()
        env.step()
        assert int(env.episode.done[0]) == 1 and int(env.episode.time_limit[0]) == 1
        assert int(env.player.step_count[0]) == 0, "the finished world was not reset"
        assert int(env.player.step_count[1]) == 3
    finally:
        env.close()


def _jitter_world(exec_mode, *, spawn=None, num_worlds=2):
    from warpcraft.engine.source_world import SourceWorld
    voxels = np.zeros((192, 192, 16), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    env = engine.create_world(source_world=SourceWorld(voxels, spawn=spawn), world_shape=(64, 64, 16),
        num_worlds=num_worlds, exec_mode=exec_mode, auto_reset=False, render_width=8, render_height=8)
    env.spawn_jitter_radius = 8 if spawn is None else 40
    return env


def _jitter_environment(kind, execution_mode):
    if kind == "world":
        return _jitter_world(execution_mode)
    runtime = dict(num_worlds=2, exec_mode=execution_mode, render_width=8, render_height=8)
    if kind == "diamond":
        from warpcraft.env.diamond import create_diamond_env
        env = create_diamond_env(world_seed=7, world_size=(256, 256, 64), world_shape=(64, 64, 64), **runtime)
        assert env._streaming_gen_enabled
    else:
        env = create_globo(GloboConfig(world_seed=0, world_size=(256, 256, 64), world_shape=(64, 64, 64),
                                       weather_dynamic=False), auto_reset=False, **runtime)
    env.spawn_jitter_radius = 8
    return env


# The shared reset, Diamond's streaming reset and Globo's reset each read the
# jitter seed. Only Diamond advanced it, and only before its non-streaming
# reset, so every other path reset a world to the same jittered window every
# episode.
@pytest.mark.parametrize("kind", ["world", "diamond", "globo"])
def test_spawn_jitter_draws_a_new_offset_for_each_reset(execution_mode, kind):
    env = _jitter_environment(kind, execution_mode)
    try:
        origins = set()
        for _ in range(8):
            env.reset([0])
            origins.add((int(env.sliding.window_origin_x[0]), int(env.sliding.window_origin_y[0])))
            local = env.player.pos[0].tolist()
            assert 0.0 <= local[0] < 64.0 and 0.0 <= local[1] < 64.0
        assert len(origins) > 1, origins
        initial = (int(env.initial_window_origin_x), int(env.initial_window_origin_y))
        for origin in origins:
            assert all(abs(origin[axis] - initial[axis]) <= 8 for axis in range(2)), (initial, origins)
    finally:
        env.close()


def test_spawn_jitter_keeps_an_authored_spawn_inside_the_window(execution_mode):
    # The window was jittered around an authored spawn by up to the radius,
    # which can leave the spawn outside it.
    from warpcraft.engine.player_position import read_player_pose
    from warpcraft.engine.source_world import SpawnPose
    env = _jitter_world(execution_mode, spawn=SpawnPose(100.5, 100.5, 1.0), num_worlds=8)
    try:
        for _ in range(3):
            env.reset()
            pose = read_player_pose(env)
            expected = torch.tensor([[100.5, 100.5, 1.0]] * 8, device=pose.pos.device)
            torch.testing.assert_close(pose.pos, expected, atol=1e-4, rtol=0)
            local = env.player.pos
            assert bool(((local[:, :2] >= 0.0) & (local[:, :2] < 64.0)).all()), local
    finally:
        env.close()


def test_spawn_jitter_leaves_an_axis_that_does_not_slide_in_place(execution_mode):
    # The source is wider than the window in x and narrower in y, whose
    # window origin is fixed at -8 to centre it. Jitter clamped y into the
    # source range as if it slid, moving every reset's window to -16.
    from warpcraft.engine.source_world import SourceWorld
    voxels = np.zeros((192, 48, 16), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    env = engine.create_world(source_world=SourceWorld(voxels), world_shape=(64, 64, 16), num_worlds=2,
        exec_mode=execution_mode, auto_reset=False, render_width=8, render_height=8)
    try:
        env.spawn_jitter_radius = 4
        origins_x = set()
        for _ in range(8):
            env.reset([0])
            assert int(env.sliding.window_origin_y[0]) == -8
            origins_x.add(int(env.sliding.window_origin_x[0]))
        assert len(origins_x) > 1 and all(abs(x - 64) <= 4 for x in origins_x), origins_x
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
def test_a_changed_starting_inventory_applies_on_the_next_reset(exec_mode):
    # The starting inventory is part of the reset policy that boad records
    # into its reset graph with the first reset. Changing it afterwards was
    # documented to apply on the next reset, but the graph replayed the old
    # one. (CPU never records a graph; the CUDA case is the one at risk.)
    from warpcraft.engine.constants import BLOCK_STONE
    from warpcraft.engine.runtime_policy import StartingInventory
    from warpcraft.env.boad import create_boad
    env = create_boad(num_worlds=2, exec_mode=exec_mode, auto_reset=False, render_width=8, render_height=8)
    try:
        env.reset([0])
        env.step()
        env.starting_inventory = StartingInventory(selected_block=BLOCK_STONE, selected_count=9)
        env.reset([0])
        assert int(env.player.selected_block[0]) == BLOCK_STONE
        assert int(env.player.inventory[0, BLOCK_STONE]) == 9
    finally:
        env.close()


def test_standard_world_options_replace_the_boad_and_globo_defaults():
    # create_boad and create_globo passed their own value for several
    # standard world options and the caller's as well, so a caller's
    # max_episode_steps or movement raised "got multiple values". Options a
    # config owns are refused with the field to set instead.
    from dataclasses import replace

    from warpcraft.engine.runtime_policy import MovementConfig
    from warpcraft.env.boad import create_boad
    env = create_boad(num_worlds=1, exec_mode=0, auto_reset=False, render_width=8, render_height=8,
                      max_episode_steps=4)
    try:
        env.reset()
        for _ in range(4):
            env.episode.action.zero_()
            env.step()
        assert int(env.episode.done[0]) == 1 and int(env.episode.time_limit[0]) == 1
    finally:
        env.close()
    with pytest.raises(TypeError, match="BoadConfig"):
        create_boad(num_worlds=1, exec_mode=0, world_shape=(16, 16, 16))

    globo = _make_globo()
    slow = replace(globo.movement, move_speed=1.0)
    globo.close()
    env = create_globo(GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False),
                       num_worlds=1, exec_mode=0, auto_reset=False, render_width=8, render_height=8, movement=slow)
    try:
        assert env.movement.move_speed == 1.0
    finally:
        env.close()
    with pytest.raises(TypeError, match="GloboConfig.max_episode_steps"):
        create_globo(num_worlds=1, exec_mode=0, max_episode_steps=10)
