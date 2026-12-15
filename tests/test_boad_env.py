#!/usr/bin/env python3
from __future__ import annotations

# BOAD authored-environment integration tests.
#
# Phase 1 coverage focuses on the authored arena contract:
# shape, floor, walls, pickups, and pickup rendering semantics.
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

wp = pytest.importorskip("warp")

import warpcraft.engine.runtime_api as engine
from warpcraft.engine.constants import (
    BLOCK_APPLE,
    BLOCK_AIR,
    BLOCK_GRASS,
    BLOCK_ROSE,
    BLOCK_SNOW,
    BLOCK_STONE,
)
from warpcraft.engine.contracts import InteractAction, LocomotionAction
from warpcraft.engine.material_tables import DRAWTYPE_XCROSS
from warpcraft.env.boad import (
    BoadConfig,
    build_boad,
    create_boad,
)
from warpcraft.utils.action_tensor_contract import ActionStep, clear_actions, clear_resets, write_action
from warpcraft.utils.viewer_constants import DEFAULT_TARGET_FPS, viewer_frame_interval_s


def _world_to_local(origin_xyz: tuple[int, int, int], x: int, y: int, z: int) -> tuple[int, int, int]:
    origin_x, origin_y, origin_z = origin_xyz
    return (int(x - origin_x), int(y - origin_y), int(z - origin_z))


def _set_player_for_forward_pickup(environment, *, x: float, y: float, z: float, pitch: float = -0.35) -> None:
    environment.player.pos[0] = environment.player.pos[0].new_tensor([float(x), float(y), float(z)])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = 0.0
    environment.player.pitch[0] = float(pitch)


def _collect_forward_pickup(environment) -> None:
    clear_actions(environment.episode.action)
    clear_resets(environment.episode.reset)
    write_action(environment.episode.action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
    environment.step()


def _request_reset(environment, world_idx: int = 0) -> None:
    environment.episode.reset[world_idx] = 1
    environment.reset_pending_worlds()
    environment.episode.reset[world_idx] = 0


def _randomizable_region(environment, world_idx: int = 0) -> torch.Tensor:
    config = environment.config
    return environment.world.voxels[
        world_idx,
        2 : config.world_xy - 1,
        2 : config.world_xy - 1,
        config.interior_wall_local_z_min : config.pickup_local_z + 1,
    ].clone()


def test_boad_authoring_surface_matches_simplified_many_rooms_order() -> None:
    source = (ROOT / "warpcraft" / "env" / "boad" / "env.py").read_text()

    assert source.index("from dataclasses import dataclass") < source.index("class BoadConfig:")
    assert source.index("class BoadConfig:") < source.index("def create_boad(")
    assert source.index("def create_boad(") < source.index("def build_boad(")
    assert source.index("def build_boad(") < source.index("class Boad(")
    assert source.index("def create_boad(") < source.index("class Boad(")


def test_boad_source_world_has_expected_shape_origin_floor_and_static_structure() -> None:
    config = BoadConfig()
    built = build_boad(config)
    source_world = built.source_world
    voxels = source_world.voxels

    assert tuple(int(v) for v in source_world.shape) == (62, 62, 32)
    assert tuple(int(v) for v in source_world.origin_block_coords) == (-31, -31, -7)

    center_x, center_y, surface_z = _world_to_local(source_world.origin_block_coords, 0, 0, config.surface_z)
    pickup_z = surface_z + 1
    assert int(voxels[center_x, center_y, surface_z]) == BLOCK_GRASS
    assert int(voxels[center_x, center_y, pickup_z]) == 0

    assert int(np.count_nonzero(voxels == BLOCK_APPLE)) == 0
    assert int(np.count_nonzero(voxels == BLOCK_SNOW)) == 0
    assert int(np.count_nonzero(voxels == BLOCK_ROSE)) == 0


def test_boad_boundary_walls_cover_all_arena_edges() -> None:
    config = BoadConfig()
    built = build_boad(config)
    source_world = built.source_world
    voxels = source_world.voxels
    origin = source_world.origin_block_coords

    for world_z in range(config.boundary_wall_z_min, config.boundary_wall_z_max + 1):
        for world_x in range(-config.arena_half_extent, config.arena_half_extent + 1):
            lx, ly0, lz = _world_to_local(origin, world_x, -config.arena_half_extent, world_z)
            _, ly1, _ = _world_to_local(origin, world_x, config.arena_half_extent, world_z)
            assert int(voxels[lx, ly0, lz]) == BLOCK_STONE
            assert int(voxels[lx, ly1, lz]) == BLOCK_STONE
        for world_y in range(-config.arena_half_extent, config.arena_half_extent + 1):
            lx0, ly, lz = _world_to_local(origin, -config.arena_half_extent, world_y, world_z)
            lx1, _, _ = _world_to_local(origin, config.arena_half_extent, world_y, world_z)
            assert int(voxels[lx0, ly, lz]) == BLOCK_STONE
            assert int(voxels[lx1, ly, lz]) == BLOCK_STONE


def test_boad_environment_step_and_render_are_the_public_surface() -> None:
    environment = create_boad(num_worlds=1, auto_reset=False, exec_mode=0)
    start_step_count = int(environment.player.step_count[0].item())

    environment.step(ActionStep(locomotion=LocomotionAction.FORWARD))
    environment.render(force=True)

    assert int(environment.player.step_count[0].item()) == start_step_count + 1
    assert environment.frame.rgba.shape[0] == 1


def test_boad_materials_render_apples_and_roses_as_pickups() -> None:
    environment = create_boad(num_worlds=1, auto_reset=False, exec_mode=0)

    assert int(environment.materials.drawtype[BLOCK_APPLE]) == DRAWTYPE_XCROSS
    assert int(environment.materials.drawtype[BLOCK_ROSE]) == DRAWTYPE_XCROSS
    assert int(environment.materials.collision_solid[BLOCK_APPLE]) == 0
    assert int(environment.materials.collision_solid[BLOCK_ROSE]) == 0
    # Palette defaults still render noncolliding pickups without external art.
    environment.step()
    environment.render()
    assert int(environment.frame.rgba[..., :3].max()) > 0


def test_boad_config_rejects_impossible_values() -> None:
    with pytest.raises(ValueError, match="apple_count must be non-negative"):
        BoadConfig(apple_count=-1)


def test_boad_reset_sets_hp_food_water_and_score_defaults() -> None:
    environment = create_boad(num_worlds=1, auto_reset=False, exec_mode=0)

    assert float(environment.player.health[0].item()) == pytest.approx(20.0)
    assert float(environment.player.hunger[0].item()) == pytest.approx(1000.0)
    assert float(environment.player.thirst[0].item()) == pytest.approx(1000.0)
    assert float(environment.player.score[0].item()) == pytest.approx(0.0)


def test_boad_live_world_reset_populates_exact_pickup_counts() -> None:
    config = BoadConfig()
    environment = create_boad(config=config, num_worlds=1, auto_reset=False, exec_mode=0)

    voxels = environment.world.voxels[0]
    assert int((voxels == BLOCK_APPLE).sum().item()) == config.apple_count
    assert int((voxels == BLOCK_SNOW).sum().item()) == config.snow_count
    assert int((voxels == BLOCK_ROSE).sum().item()) == config.rose_count


def test_boad_manual_reset_resamples_randomizable_layout_but_keeps_static_structure() -> None:
    config = BoadConfig()
    environment = create_boad(config=config, num_worlds=1, auto_reset=False, exec_mode=0)

    initial_layout = _randomizable_region(environment)
    reset_layout = initial_layout
    for _ in range(3):
        _request_reset(environment)
        reset_layout = _randomizable_region(environment)
        if not torch.equal(initial_layout, reset_layout):
            break

    assert not torch.equal(initial_layout, reset_layout)
    assert int(environment.world.voxels[0, 31, 31, config.surface_local_z].item()) == BLOCK_GRASS
    assert int(environment.world.voxels[0, 1, 31, config.boundary_wall_local_z_min].item()) == BLOCK_STONE
    assert int((environment.world.voxels[0] == BLOCK_APPLE).sum().item()) == config.apple_count
    assert int((environment.world.voxels[0] == BLOCK_SNOW).sum().item()) == config.snow_count
    assert int((environment.world.voxels[0] == BLOCK_ROSE).sum().item()) == config.rose_count


def test_boad_interior_walls_cover_the_arena_in_every_orientation_and_length() -> None:
    # Every wall choice (length, orientation, start x, start y) needs its own
    # random draw. When all four shared one, walls sat on the x ~ y diagonal,
    # horizontal walls were only 2-3 long and vertical walls only 4-5.
    config = BoadConfig()
    environment = create_boad(config=config, num_worlds=64, auto_reset=False, exec_mode=0)
    walls = (
        environment.world.voxels[:, 2 : config.world_xy - 1, 2 : config.world_xy - 1, config.interior_wall_local_z_min]
        == BLOCK_STONE
    ).cpu().numpy()

    _, xs, ys = np.nonzero(walls)
    middle = (config.world_xy - 3) / 2.0
    off_diagonal = np.count_nonzero((xs < middle) != (ys < middle))
    assert off_diagonal >= 0.3 * xs.size, (off_diagonal, xs.size)
    assert abs(float(np.corrcoef(xs, ys)[0, 1])) < 0.3

    # Walls do not touch end to end often, so a straight run of stone is one
    # wall; every configured length should show up in both orientations.
    lengths = {"horizontal": set(), "vertical": set()}
    for world_walls in walls:
        for orientation, cells in (("horizontal", world_walls.T), ("vertical", world_walls)):
            for line in cells:
                runs = np.diff(np.flatnonzero(np.diff(np.concatenate(([0], line.astype(np.int8), [0])))))[::2]
                lengths[orientation].update(int(run) for run in runs if run > 1)
    expected = set(range(config.interior_wall_len_min + 1, config.interior_wall_len_max + 2))
    assert expected <= lengths["horizontal"], lengths
    assert expected <= lengths["vertical"], lengths


def test_boad_respawned_snow_lands_anywhere_in_the_arena() -> None:
    # The despawn roll and the respawn cell must use separate random streams.
    # With one shared stream, a snow that despawned at 25% chance always
    # respawned in the leftmost quarter, because the respawn's x reused the
    # number that had just passed the roll.
    config = BoadConfig(apple_count=0, snow_count=0, rose_count=0, respawn_food=True)
    num_worlds = 256
    environment = create_boad(config=config, num_worlds=num_worlds, auto_reset=False, exec_mode=0)
    pickup_z = int(config.pickup_local_z)
    environment.world.voxels[:, 31, 29, pickup_z] = BLOCK_SNOW
    environment.player.pos[:] = environment.player.pos.new_tensor([31.5, 26.5, float(pickup_z)])
    environment.player.vel.zero_()
    environment.player.yaw.zero_()
    environment.player.pitch.fill_(-0.35)

    clear_actions(environment.episode.action)
    clear_resets(environment.episode.reset)
    for world in range(num_worlds):
        write_action(environment.episode.action, world, ActionStep(interact=InteractAction.BREAK_BLOCK))
    environment.step()

    layer = environment.world.voxels[:, :, :, pickup_z].cpu().numpy()
    respawned = layer[:, 31, 29] == BLOCK_AIR
    respawn_x = [int(np.argwhere(layer[world] == BLOCK_SNOW)[0, 0]) for world in np.flatnonzero(respawned)]
    assert len(respawn_x) >= 32, len(respawn_x)
    right_half = sum(x > config.world_xy // 2 for x in respawn_x)
    assert right_half >= 0.25 * len(respawn_x), sorted(respawn_x)


def test_boad_survival_meters_drain_at_configured_per_second_rates() -> None:
    environment = create_boad(num_worlds=1, auto_reset=False, exec_mode=0)

    for _ in range(60):
        clear_actions(environment.episode.action)
        environment.step()

    assert float(environment.player.health[0].item()) == pytest.approx(20.0)
    assert float(environment.player.hunger[0].item()) == pytest.approx(960.0, abs=2e-3)
    assert float(environment.player.thirst[0].item()) == pytest.approx(980.0, abs=2e-3)


def test_boad_empty_food_only_applies_one_hp_per_second() -> None:
    environment = create_boad(num_worlds=1, auto_reset=False, exec_mode=0)

    environment.player.health[0] = 20.0
    environment.player.hunger[0] = 0.0
    environment.player.thirst[0] = 1000.0

    for _ in range(60):
        clear_actions(environment.episode.action)
        environment.step()

    assert float(environment.player.health[0].item()) == pytest.approx(19.0, abs=2e-3)


def test_boad_empty_food_and_water_apply_two_hp_per_second() -> None:
    environment = create_boad(num_worlds=1, auto_reset=False, exec_mode=0)

    environment.player.health[0] = 20.0
    environment.player.hunger[0] = 0.0
    environment.player.thirst[0] = 0.0

    for _ in range(60):
        clear_actions(environment.episode.action)
        environment.step()

    assert float(environment.player.health[0].item()) == pytest.approx(18.0, abs=2e-3)


def test_boad_survival_clock_can_be_scaled_to_default_viewer_fps() -> None:
    environment = create_boad(num_worlds=1, auto_reset=False, exec_mode=0)
    environment.survival_step_seconds = viewer_frame_interval_s(DEFAULT_TARGET_FPS)

    for _ in range(int(DEFAULT_TARGET_FPS)):
        clear_actions(environment.episode.action)
        environment.step()

    assert float(environment.player.health[0].item()) == pytest.approx(20.0)
    assert float(environment.player.hunger[0].item()) == pytest.approx(960.0, abs=2e-3)
    assert float(environment.player.thirst[0].item()) == pytest.approx(980.0, abs=2e-3)


def test_boad_pickups_update_food_water_and_score_and_remove_only_pickups() -> None:
    config = BoadConfig(
        apple_count=0,
        snow_count=0,
        rose_count=0,
        apple_despawn_chance_percentage=100,
        snow_despawn_chance_percentage=100,
        respawn_food=False,
    )
    environment = create_boad(config=config, num_worlds=1, auto_reset=False, exec_mode=0)
    surface_local_z = int(config.surface_local_z)
    pickup_local_z = surface_local_z + 1
    player_z = float(pickup_local_z)

    environment.player.hunger[0] = 400.0
    environment.player.thirst[0] = 300.0
    environment.player.score[0] = 0.0

    environment.world.voxels[0, 31, 29, pickup_local_z] = BLOCK_APPLE
    _set_player_for_forward_pickup(environment, x=31.5, y=26.5, z=player_z)
    _collect_forward_pickup(environment)
    assert int(environment.world.voxels[0, 31, 29, pickup_local_z].item()) == BLOCK_AIR
    assert float(environment.player.hunger[0].item()) > 499.0
    assert float(environment.player.thirst[0].item()) == pytest.approx(300.0 - (20.0 / 60.0), abs=1e-4)

    environment.world.voxels[0, 31, 29, pickup_local_z] = BLOCK_SNOW
    _set_player_for_forward_pickup(environment, x=31.5, y=26.5, z=player_z)
    _collect_forward_pickup(environment)
    assert int(environment.world.voxels[0, 31, 29, pickup_local_z].item()) == BLOCK_AIR
    assert float(environment.player.thirst[0].item()) > 399.0

    environment.world.voxels[0, 31, 29, pickup_local_z] = BLOCK_ROSE
    _set_player_for_forward_pickup(environment, x=31.5, y=26.5, z=player_z)
    _collect_forward_pickup(environment)
    assert int(environment.world.voxels[0, 31, 29, pickup_local_z].item()) == BLOCK_AIR
    assert float(environment.player.score[0].item()) == pytest.approx(1.0)

    environment.world.voxels[0, 31, 29, pickup_local_z] = BLOCK_STONE
    _set_player_for_forward_pickup(environment, x=31.5, y=26.5, z=player_z)
    _collect_forward_pickup(environment)
    assert int(environment.world.voxels[0, 31, 29, pickup_local_z].item()) == BLOCK_STONE


def test_boad_apple_and_snow_can_reward_without_consuming_when_despawn_disabled() -> None:
    config = BoadConfig(
        apple_count=0,
        snow_count=0,
        rose_count=0,
        apple_despawn_chance_percentage=0,
        snow_despawn_chance_percentage=0,
        respawn_food=False,
    )
    environment = create_boad(config=config, num_worlds=1, auto_reset=False, exec_mode=0)
    pickup_local_z = int(config.pickup_local_z)
    player_z = float(pickup_local_z)

    environment.player.hunger[0] = 400.0
    environment.player.thirst[0] = 300.0

    environment.world.voxels[0, 31, 29, pickup_local_z] = BLOCK_APPLE
    _set_player_for_forward_pickup(environment, x=31.5, y=26.5, z=player_z)
    _collect_forward_pickup(environment)
    assert int(environment.world.voxels[0, 31, 29, pickup_local_z].item()) == BLOCK_APPLE
    assert float(environment.player.hunger[0].item()) > 499.0

    environment.world.voxels[0, 31, 29, pickup_local_z] = BLOCK_SNOW
    _set_player_for_forward_pickup(environment, x=31.5, y=26.5, z=player_z)
    _collect_forward_pickup(environment)
    assert int(environment.world.voxels[0, 31, 29, pickup_local_z].item()) == BLOCK_SNOW
    assert float(environment.player.thirst[0].item()) > 399.0


def test_boad_consumed_pickup_respawns_as_runtime_edit_when_enabled() -> None:
    config = BoadConfig(
        apple_count=0,
        snow_count=0,
        rose_count=0,
        apple_despawn_chance_percentage=100,
        respawn_food=True,
    )
    environment = create_boad(config=config, num_worlds=1, auto_reset=False, exec_mode=0)
    pickup_local_z = int(config.pickup_local_z)
    player_z = float(pickup_local_z)

    environment.world.voxels[0, 31, 29, pickup_local_z] = BLOCK_APPLE
    before_count = int((environment.world.voxels[0] == BLOCK_APPLE).sum().item())

    _set_player_for_forward_pickup(environment, x=31.5, y=26.5, z=player_z)
    _collect_forward_pickup(environment)

    after_count = int((environment.world.voxels[0] == BLOCK_APPLE).sum().item())
    assert int(environment.world.voxels[0, 31, 29, pickup_local_z].item()) == BLOCK_AIR
    assert after_count == before_count


def test_boad_starvation_damage_and_death_penalty_trigger_done() -> None:
    environment = create_boad(num_worlds=1, auto_reset=False, exec_mode=0)

    environment.player.health[0] = 1.0
    environment.player.hunger[0] = 0.0
    environment.player.thirst[0] = 0.0
    environment.player.score[0] = 0.0

    for _ in range(40):
        clear_actions(environment.episode.action)
        environment.step()
        if int(environment.episode.done[0].item()) != 0:
            break

    assert int(environment.episode.done[0].item()) == 1
    assert float(environment.player.health[0].item()) == pytest.approx(0.0)
    assert float(environment.player.score[0].item()) == pytest.approx(-5.0)
    assert float(environment.episode.reward[0].item()) <= -5.0


def test_an_unlimited_boad_episode_does_not_time_out() -> None:
    # max_episode_steps = 0 means no limit, but boad's survival rules ended
    # every episode on its first step.
    environment = create_boad(num_worlds=1, exec_mode=0, auto_reset=False, render_width=16, render_height=16,
                              max_episode_steps=0)
    try:
        for _ in range(5):
            environment.step()
            assert int(environment.episode.done[0].item()) == 0
            assert int(environment.episode.time_limit[0].item()) == 0
    finally:
        environment.close()
