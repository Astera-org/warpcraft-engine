from __future__ import annotations

import pytest
import warp as wp

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.utils.action_tensor_contract import clear_actions

# Each test instantiates a full Globo env (Warp cold-compile is minutes);
# match the convention used by the other globo-env tests.
pytestmark = pytest.mark.slow


def _storm_globo():
    return create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(64, 64, 64),
            world_shape=(64, 64, 64),
            weather_dynamic=False,
            weather="thunderstorm",
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )


def _put_player_in_air(env, *, x: float, y: float, z: float) -> None:
    env.player.pos[0, 0] = x
    env.player.pos[0, 1] = y
    env.player.pos[0, 2] = z
    env.player.vel[0].zero_()
    env.player.on_ground[0] = 0


def _force_lightning_damage_tick(env) -> None:
    # The damage kernel only fires when burst_counter == BURST_FLASH_AT_A
    # (the first strike of a burst).  Force it directly.
    from warpcraft.env.globo.weather_kernels import (
        tick_globo_lightning_damage_kernel,
        _LIGHTNING_BURST_FLASH_AT_A,
    )
    # Render the prepared scene before explicitly selecting a strike phase.
    # The lightning buffers already belong to the constructed environment.
    env.render()
    env._lightning_burst_counter[0] = int(_LIGHTNING_BURST_FLASH_AT_A)
    wp.launch(
        tick_globo_lightning_damage_kernel,
        dim=(env.num_worlds,),
        inputs=[
            env._cached_world_storage,
            env._cached_sliding,
            env._cached_geometry,
            env._cached_player_state,
            env._cached_mob_storage,
            128,  # MAX_MOBS
            env._lightning_burst_counter_wp,
            float(env.config.lightning_strike_damage),
            float(env.config.lightning_strike_radius),
            float(env.config.lightning_range_horizontal),
            float(env.config.lightning_range_vertical_half),
            float(env._sea_level_z),
            float(env.config.lightning_skip_below_depth_blocks),
            env._cached_step_count_wp,
            float(env.config.corpse_duration_seconds),
            env._lightning_strike,
        ],
        device=env.device,
    )
    wp.synchronize()


def test_lightning_damage_skipped_when_player_underground() -> None:
    env = _storm_globo()
    try:
        # Drop the player well below sea level — Lua skips the strike
        # entirely when `pos.y < -20` (relative to water level).
        deep_z = env._sea_level_z - env.config.lightning_skip_below_depth_blocks - 5
        _put_player_in_air(env, x=32.5, y=32.5, z=float(deep_z))
        env.player.health[0] = env.config.health_max
        hp_before = float(env.player.health[0].item())
        _force_lightning_damage_tick(env)
        hp_after = float(env.player.health[0].item())
        assert hp_after == hp_before, (
            f"expected no damage when underground, lost {hp_before - hp_after} HP"
        )
    finally:
        env.close()


def test_lightning_strikes_the_ground_and_hits_a_player_standing_there() -> None:
    # The strike starts range_v_half (25) blocks above the player and falls to
    # the first solid block. It used to test the player against the starting
    # point in the sky, which is always 25 blocks away, so it never hit.
    # range_h=0 puts the strike column on the player; the vertical range is
    # the default.
    env = _storm_globo()
    try:
        env.config = type(env.config)(**{**env.config.__dict__, "lightning_range_horizontal": 0.0})
        assert env.config.lightning_range_vertical_half == 25.0
        cx, cy, pz = 32, 32, int(env._sea_level_z) + 5
        env.world.voxels[0, cx - 2:cx + 3, cy - 2:cy + 3, pz - 1] = BLOCK_STONE
        env.world.voxels[0, cx - 2:cx + 3, cy - 2:cy + 3, pz:] = BLOCK_AIR
        _put_player_in_air(env, x=cx + 0.5, y=cy + 0.5, z=float(pz))
        env.player.health[0] = env.config.health_max
        # A mob beside the player dies and keeps its corpse for the configured time.
        env.mobs.alive[0, 0], env.mobs.ai_state[0, 0], env.mobs.hp[0, 0], env.mobs.ai_timer[0, 0] = 1, 0, 1.0, 99.0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([cx + 1.5, cy + 0.5, float(pz)])
        hp_before = float(env.player.health[0].item())
        _force_lightning_damage_tick(env)
        assert hp_before - float(env.player.health[0].item()) == env.config.lightning_strike_damage
        assert float(env.mobs.hp[0, 0]) == 0.0
        assert float(env.mobs.ai_timer[0, 0]) == env.config.corpse_duration_seconds

        # A roof catches the strike above the player, out of its radius.
        env.world.voxels[0, cx, cy, pz + 10] = BLOCK_STONE
        env.player.health[0] = env.config.health_max
        _force_lightning_damage_tick(env)
        assert float(env.player.health[0].item()) == env.config.health_max
    finally:
        env.close()
