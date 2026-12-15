from __future__ import annotations

from warpcraft.engine.light_state import update_point_light
from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE, BLOCK_WATER
from warpcraft.engine.constants import SIMULATION_DT
from warpcraft.engine.contracts import ActionChannel
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.kernels import SLEEP_AWAKE, SLEEP_BLOCKED, SLEEP_SLEEPING
from warpcraft.utils.action_tensor_contract import clear_actions


def _small_globo(*, weather: str = "light_cloud"):
    return create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(64, 64, 64),
            world_shape=(64, 64, 64),
            weather_dynamic=False,
            weather=weather,
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )


def _place_flat_platform(env, cx: int, cy: int, pz: int, radius: int = 3) -> None:
    """Solid floor at pz-1, air from pz upward — player can stand at (cx, cy, pz)."""
    lo, hi = cx - radius, cx + radius + 1
    env.world.voxels[0, lo:hi, lo:hi, pz - 1] = BLOCK_STONE
    env.world.voxels[0, lo:hi, lo:hi, pz : pz + 4] = BLOCK_AIR


def _put_player_at(env, x: float, y: float, z: float) -> None:
    env.player.pos[0, 0] = x
    env.player.pos[0, 1] = y
    env.player.pos[0, 2] = z
    env.player.vel[0].zero_()
    env.player.on_ground[0] = 1


def _send_sleep(env) -> None:
    clear_actions(env.episode.action)
    env.episode.action[0, int(ActionChannel.INTERACT)] = 3  # InteractAction.SLEEP


# ---------------------------------------------------------------------------
# Auto-wake when energy is full
# ---------------------------------------------------------------------------

def test_sleep_auto_wakes_when_energy_full() -> None:
    env = _small_globo()
    try:
        _place_flat_platform(env, 32, 32, 30)
        _put_player_at(env, 32.5, 32.5, 30.0)

        # Put player to sleep with energy just below max.
        env.is_sleeping[0] = SLEEP_SLEEPING
        env.player.energy[0] = env.config.energy_max - 0.01

        clear_actions(env.episode.action)
        env.step()

        assert int(env.is_sleeping[0].item()) == SLEEP_AWAKE
    finally:
        env.close()


def test_sleep_does_not_wake_before_energy_full() -> None:
    env = _small_globo()
    try:
        _place_flat_platform(env, 32, 32, 30)
        _put_player_at(env, 32.5, 32.5, 30.0)

        env.is_sleeping[0] = SLEEP_SLEEPING
        env.player.energy[0] = env.config.energy_max * 0.5

        clear_actions(env.episode.action)
        env.step()

        assert int(env.is_sleeping[0].item()) == SLEEP_SLEEPING
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Wake on damage
# ---------------------------------------------------------------------------

def test_sleep_interrupted_by_damage() -> None:
    env = _small_globo()
    try:
        _place_flat_platform(env, 32, 32, 30)
        _put_player_at(env, 32.5, 32.5, 30.0)

        env.is_sleeping[0] = SLEEP_SLEEPING
        env.player.energy[0] = env.config.energy_max * 0.5
        env.player.health[0] = 500.0
        env.player.hunger[0] = 0.0
        env.player.thirst[0] = 0.0
        # Align step_count to the survival tick so starvation damage fires this step.
        tick = int(env._cached_globo_component.survival.survival_tick_interval)
        env.player.step_count[0] = tick - 1

        clear_actions(env.episode.action)
        env.step()

        assert int(env.is_sleeping[0].item()) == SLEEP_AWAKE
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Space check: requires the player's own cell (feet + 0.5) to be air
# ---------------------------------------------------------------------------

def test_sleep_allowed_on_1x1_pillar_when_cell_is_air() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        env.world.voxels[0, cx - 3:cx + 4, cy - 3:cy + 4, pz - 2:pz + 4] = BLOCK_AIR
        env.world.voxels[0, cx, cy, pz - 1] = BLOCK_STONE
        _put_player_at(env, cx + 0.5, cy + 0.5, float(pz))
        env.player.energy[0] = env.config.energy_max * 0.5

        _send_sleep(env)
        env.step()

        assert int(env.is_sleeping[0].item()) == SLEEP_SLEEPING
    finally:
        env.close()


def test_sleep_blocked_when_player_cell_is_not_air() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        _place_flat_platform(env, cx, cy, pz)
        env.world.voxels[0, cx, cy, pz] = BLOCK_WATER
        _put_player_at(env, cx + 0.5, cy + 0.5, float(pz))
        env.player.energy[0] = env.config.energy_max * 0.5

        _send_sleep(env)
        env.step()

        assert int(env.is_sleeping[0].item()) == SLEEP_BLOCKED
    finally:
        env.close()


def test_sleep_allowed_on_flat_ground() -> None:
    env = _small_globo()
    try:
        _place_flat_platform(env, 32, 32, 30)
        _put_player_at(env, 32.5, 32.5, 30.0)
        env.player.energy[0] = env.config.energy_max * 0.5

        _send_sleep(env)
        env.step()

        assert int(env.is_sleeping[0].item()) == SLEEP_SLEEPING
    finally:
        env.close()


def _setup_sleeping_player(env, *, ambient_c: float, covered: bool) -> None:
    """Place the player on a 7×7 platform at (32, 32, 30), sleeping,
    with health/hunger/thirst topped up and body_temp at 37 so the
    only per-step energy delta is sleep gain.

    `covered=True` paints the per-world `light_level` slab to zero so
    the sky-light probe (head + 1) reads 0 and qualifies as shelter;
    `covered=False` paints it to 15 (full daylight everywhere) to
    simulate an open column.  We don't run the full light-propagation
    kernel here — directly writing the cache is sufficient because the
    sleep-tier picker only consults the probe value, not the geometry.
    """
    cx, cy, pz = 32, 32, 30
    _place_flat_platform(env, cx, cy, pz)
    # Bring the light cache up to date first: a dirty cache is recomputed
    # before the next step kernel runs and would replace the painted value.
    update_point_light(env)
    env.point_light.level[0].fill_(0 if covered else 15)
    _put_player_at(env, cx + 0.5, cy + 0.5, float(pz))
    env.player.health[0] = env.config.health_max
    env.player.hunger[0] = env.config.hunger_max
    env.player.thirst[0] = env.config.thirst_max
    if hasattr(env.player, "body_temp"):
        env.player.body_temp[0] = 37.0
    env.player.energy[0] = 500.0
    env.is_sleeping[0] = SLEEP_SLEEPING
    env.climate.temperature.fill_(float(ambient_c))
    # Pin the shelter dampening "indoor" reference temp to the ambient so
    # the indoors-vs-open-sky toggle here is only about sky_light, not
    # about whether shelter math drags the player out of comfort.
    env._cached_globo_component.shelter.body_shelter_av_temp = float(ambient_c)
    clear_actions(env.episode.action)


def test_sleep_gain_best_tier_under_shelter_in_comfort() -> None:
    env = _small_globo()  # "light_cloud" — no precipitation, no damage
    try:
        # 25 °C is inside the default comfort band [18, 32]; with a stone
        # ceiling 2 blocks above the head the sky-light probe reads 0,
        # well below `body_shelter_high_light_threshold = 14`.
        _setup_sleeping_player(env, ambient_c=25.0, covered=True)
        before = float(env.player.energy[0].item())
        env.step()
        after = float(env.player.energy[0].item())
        expected = env.config.sleep_energy_gain_per_second * SIMULATION_DT
        assert abs((after - before) - expected) < 1e-3
    finally:
        env.close()


def test_sleep_gain_medium_tier_under_open_sky() -> None:
    env = _small_globo()
    try:
        # 25 °C ambient is still in comfort, but the open-sky probe
        # hits the day sky and bumps the player to the medium tier.
        _setup_sleeping_player(env, ambient_c=25.0, covered=False)
        before = float(env.player.energy[0].item())
        env.step()
        after = float(env.player.energy[0].item())
        expected = env.config.sleep_energy_gain_per_second_medium * SIMULATION_DT
        assert abs((after - before) - expected) < 1e-3
    finally:
        env.close()


def test_sleep_gain_worst_tier_in_exposed_precipitation() -> None:
    # Requires gameplay rain/snow (e.g. overcast_rain) AND open-sky
    # exposure to drop sleep recovery to the worst tier; sheltered sleep stays
    # at the best tier.
    env = _small_globo(weather="overcast_rain")
    try:
        _setup_sleeping_player(env, ambient_c=25.0, covered=False)
        before = float(env.player.energy[0].item())
        env.step()
        after = float(env.player.energy[0].item())
        expected = env.config.sleep_energy_gain_per_second_worst * SIMULATION_DT
        assert abs((after - before) - expected) < 1e-3

        _setup_sleeping_player(env, ambient_c=25.0, covered=True)
        before_sh = float(env.player.energy[0].item())
        env.step()
        after_sh = float(env.player.energy[0].item())
        expected_best = env.config.sleep_energy_gain_per_second * SIMULATION_DT
        assert abs((after_sh - before_sh) - expected_best) < 1e-3
    finally:
        env.close()


def test_sleep_gain_worst_tier_outside_stress_temp() -> None:
    # Ambient deep below the stress-low threshold (default 8 °C) — even
    # sheltered + clear weather lands in the worst tier.  Zero out the
    # body-temp energy-cost knobs so the per-step energy delta isolates
    # the sleep-gain tier from the cold-zone drain.
    env = _small_globo()
    try:
        _setup_sleeping_player(env, ambient_c=-20.0, covered=True)
        env._cached_globo_component.body_temperature.body_energy_cost_stress_per_step = 0.0
        env._cached_globo_component.body_temperature.body_energy_cost_danger_per_step = 0.0
        env._cached_globo_component.body_temperature.body_energy_cost_extreme_per_step = 0.0
        before = float(env.player.energy[0].item())
        env.step()
        after = float(env.player.energy[0].item())
        expected = env.config.sleep_energy_gain_per_second_worst * SIMULATION_DT
        assert abs((after - before) - expected) < 1e-3
    finally:
        env.close()
