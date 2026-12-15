from __future__ import annotations

# Globo survival-rule integration tests.
#
# These step a real Globo world and read the survival meters, so the rates the
# config authors are the rates the player experiences.
from dataclasses import replace

import pytest

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.engine.contracts import LocomotionAction
from warpcraft.utils.action_tensor_contract import ActionStep, clear_actions, write_action


def _globo(config: GloboConfig):
    return create_globo(config=config, num_worlds=1, auto_reset=False, exec_mode=0,
                        render_width=32, render_height=32)


def _stand_on_platform(env, cx: int = 32, cy: int = 32, pz: int = 30) -> None:
    env.world.voxels[0, cx - 3:cx + 4, cy - 3:cy + 4, pz - 1] = BLOCK_STONE
    env.world.voxels[0, cx - 3:cx + 4, cy - 3:cy + 4, pz:pz + 4] = BLOCK_AIR
    env.player.pos[0] = env.player.pos.new_tensor([cx + 0.5, cy + 0.5, float(pz)])
    env.player.vel[0].zero_()


@pytest.mark.parametrize(("hunger_rate", "thirst_rate"), [(None, None), (5.0, 2.0)], ids=["default", "custom"])
def test_globo_hunger_and_thirst_drain_at_the_configured_rates(hunger_rate, thirst_rate) -> None:
    # The defaults are the original Globo's 3 hunger and 10 thirst per minute.
    # Custom rates must replace them rather than being ignored by constants in
    # the kernel. Meters drain once per survival tick (60 s by default).
    config = GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(64, 64, 64), weather_dynamic=False)
    if hunger_rate is not None:
        config = replace(config, hunger_drain_per_second=hunger_rate, thirst_drain_per_second=thirst_rate)
    env = _globo(config)
    try:
        _stand_on_platform(env)
        survival = env._cached_globo_component.survival
        env.player.step_count[0] = int(survival.survival_tick_interval) - 1
        hunger, thirst = float(env.player.hunger[0]), float(env.player.thirst[0])
        clear_actions(env.episode.action)
        env.step()

        tick_seconds = float(survival.survival_step_seconds)
        assert hunger - float(env.player.hunger[0]) == pytest.approx(config.hunger_drain_per_second * tick_seconds, rel=1e-4)
        assert thirst - float(env.player.thirst[0]) == pytest.approx(config.thirst_drain_per_second * tick_seconds, rel=1e-4)
    finally:
        env.close()


@pytest.mark.parametrize("locomotion", [LocomotionAction.SPRINT_FORWARD, LocomotionAction.SPRINT_JUMP_FORWARD])
def test_globo_sprinting_costs_walking_energy_like_lua(locomotion) -> None:
    # Directional movement is checked before jump, so forward sprinting and
    # sprint-jumping cost walking energy (3/4s) rather than pure-jump energy (8/4s).
    def energy_spent(action: ActionStep) -> float:
        env = _globo(GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(64, 64, 64), weather_dynamic=False))
        try:
            _stand_on_platform(env)
            env.player.step_count[0] = 239
            before = float(env.player.energy[0])
            clear_actions(env.episode.action)
            write_action(env.episode.action, 0, action)
            env.step()
            return before - float(env.player.energy[0])
        finally:
            env.close()

    idle = energy_spent(ActionStep())
    walk = energy_spent(ActionStep(locomotion=LocomotionAction.FORWARD))
    jump = energy_spent(ActionStep(locomotion=LocomotionAction.JUMP))
    sprint = energy_spent(ActionStep(locomotion=locomotion))
    assert jump > walk > idle
    assert sprint == pytest.approx(walk, abs=1e-4)


def test_globo_freshwater_drowns_like_sea_water() -> None:
    # Breath drains wherever the head is in a drownable liquid. Freshwater
    # lakes were missing from the drownable and drag tables, so a player could
    # stay under them forever.
    from warpcraft.engine.constants import BLOCK_WATER
    from warpcraft.env.globo.blocks import BLOCK_FRESHWATER

    def breath_lost(liquid: int) -> float:
        env = _globo(GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(64, 64, 64), weather_dynamic=False))
        try:
            _stand_on_platform(env)
            env.world.voxels[0, 29:36, 29:36, 30:36] = liquid
            env.player.air[0] = 100.0
            clear_actions(env.episode.action)
            env.step()
            return 100.0 - float(env.player.air[0])
        finally:
            env.close()

    sea = breath_lost(BLOCK_WATER)
    assert sea > 0.0
    assert breath_lost(BLOCK_FRESHWATER) == pytest.approx(sea)
