from __future__ import annotations

import pytest
import warp as wp

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_APPLE, BLOCK_SNOW, BLOCK_STONE, BLOCK_WATER
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.blocks import BLOCK_SEA_LETTUCE
from warpcraft.env.globo.food_table import GLOBO_FOOD_TABLE
from warpcraft.utils.action_tensor_contract import ActionStep, InteractAction, clear_actions, write_action

_APPLE = next(e for e in GLOBO_FOOD_TABLE if e.block_id == BLOCK_APPLE)
_SNOW = next(e for e in GLOBO_FOOD_TABLE if e.block_id == BLOCK_SNOW)
_SEA_LETTUCE = next(e for e in GLOBO_FOOD_TABLE if e.block_id == BLOCK_SEA_LETTUCE)


def _food_env():
    return create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(64, 64, 64),
            world_shape=(64, 64, 64),
            weather_dynamic=False,
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )


def _place_player_facing_block(env, block_id: int, foot_z: int = 40) -> None:
    # Clear a patch of air, lay a stone floor, put `block_id` at eye level
    # two blocks ahead of the player (yaw=0 → +Y direction)
    env.world.voxels[0, 18:24, 18:24, foot_z - 1] = BLOCK_STONE
    env.world.voxels[0, 18:24, 18:24, foot_z : foot_z + 6] = BLOCK_AIR

    # eye_height=1.40 → floor(foot_z + 1.4) = foot_z + 1
    eye_z = foot_z + 1
    env.world.voxels[0, 20, 22, eye_z] = block_id

    env.player.pos[0, 0] = 20.5
    env.player.pos[0, 1] = 20.5
    env.player.pos[0, 2] = float(foot_z)
    env.player.vel[0].zero_()
    env.player.on_ground[0] = 1
    env.player.yaw[0] = 0.0   # looking in +Y
    env.player.pitch[0] = 0.0

    # Keep step_count away from survival tick (% 3600) and burst tick (% 240)
    # so neither fires during the test step
    env.player.step_count[0] = 1


def _break_block_step(env) -> None:
    clear_actions(env.episode.action)
    write_action(env.episode.action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
    env.step()


def test_apple_pickup_restores_hunger() -> None:
    env = _food_env()
    try:
        _place_player_facing_block(env, BLOCK_APPLE)
        env.player.hunger[0] = 500.0

        _break_block_step(env)

        hunger_after = float(env.player.hunger[0].item())
        assert hunger_after == 500.0 + _APPLE.hunger_delta
    finally:
        env.close()


def test_sea_lettuce_pickup_restores_hunger() -> None:
    # sea_lettuce is a submerged plant: the main voxel grid stores BLOCK_WATER
    # at its cell and the actual block lives in the submerged-flora overlay.
    # The pickup kernel must check the overlay when the main DDA hits water, and
    # consuming the plant must clear the overlay — not punch a hole in the water.
    env = _food_env()
    try:
        foot_z = 40
        # The main break ray passes THROUGH water (water is not a direct
        # target); the submerged-flora check only runs when that ray does not
        # hit a solid block first.  Clear the whole +Y interaction corridor
        # (MAX_INTERACT_DISTANCE = 10) so incidental generated terrain behind
        # the plant cannot block the ray and skip the overlay check — keeps
        # this test independent of the surrounding world.
        env.world.voxels[0, 18:24, 18:32, foot_z - 1] = BLOCK_STONE
        env.world.voxels[0, 18:24, 18:32, foot_z : foot_z + 6] = BLOCK_AIR

        eye_z = foot_z + 1
        # Main window: water (sea_lettuce cells are replaced with water by world-gen)
        env.world.voxels[0, 20, 22, eye_z] = BLOCK_WATER
        # Flora overlay: the actual sea_lettuce plant
        env._submerged_flora_window[0, 20, 22, eye_z] = BLOCK_SEA_LETTUCE

        # Force despawn so we always exercise the block-removal path.
        sea_lettuce_idx = next(
            i for i, e in enumerate(GLOBO_FOOD_TABLE) if e.block_id == BLOCK_SEA_LETTUCE
        )
        wp.to_torch(env._food_rules_table.despawn_chance)[sea_lettuce_idx] = 1.0

        env.player.pos[0, 0] = 20.5
        env.player.pos[0, 1] = 20.5
        env.player.pos[0, 2] = float(foot_z)
        env.player.vel[0].zero_()
        env.player.on_ground[0] = 1
        env.player.yaw[0] = 0.0
        env.player.pitch[0] = 0.0
        env.player.step_count[0] = 1
        env.player.hunger[0] = 500.0

        _break_block_step(env)

        assert float(env.player.hunger[0].item()) == 500.0 + _SEA_LETTUCE.hunger_delta
        # The flora is removed from the overlay; the main water block must survive.
        assert int(env.world.voxels[0, 20, 22, eye_z].item()) == BLOCK_WATER, (
            "eating sea_lettuce must not punch a hole in the water"
        )
        assert int(env._submerged_flora_window[0, 20, 22, eye_z].item()) == BLOCK_AIR, (
            "flora overlay must be cleared after eating"
        )
    finally:
        env.close()


def test_snow_pickup_restores_thirst_and_costs_energy_and_cools_body() -> None:
    env = _food_env()
    try:
        _place_player_facing_block(env, BLOCK_SNOW)
        env.player.thirst[0] = 500.0
        env.player.energy[0] = 500.0
        env.player.body_temp[0] = 25.0

        _break_block_step(env)

        assert float(env.player.thirst[0].item()) == 500.0 + _SNOW.thirst_delta
        # Per-step climate energy drain (< 0.01/step) may also fire, so use approx
        assert float(env.player.energy[0].item()) == pytest.approx(
            500.0 + _SNOW.energy_delta, abs=0.1
        )
        # Per-step homeostatic drift toward 37 °C (~0.0003/step) also fires
        assert float(env.player.body_temp[0].item()) == pytest.approx(
            25.0 + _SNOW.body_temp_delta, abs=0.01
        )
    finally:
        env.close()
