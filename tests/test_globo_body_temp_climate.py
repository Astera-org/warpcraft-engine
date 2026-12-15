from __future__ import annotations

import pytest

# Each test instantiates a full Globo env, which on a cold-kernel-cache
# CI runner triggers minutes of Warp module compile. Across both backends
# this blows the default 15-minute Actions job timeout, so the file
# runs only under `-m "slow"` (nightly / manual selection).
pytestmark = pytest.mark.slow

from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_ICE,
    BLOCK_LAVA,
    BLOCK_SNOW,
    BLOCK_STONE,
    BLOCK_WATER,
)
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.utils.action_tensor_contract import clear_actions


def _small_globo(execution_mode: int, *, weather_temp: float = 13.0) -> object:
    env = create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(64, 64, 64),
            world_shape=(64, 64, 64),
            weather_dynamic=False,
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=execution_mode,
        render_width=32,
        render_height=32,
    )
    # Pin the climate so the only thing moving `external_temp` is the
    # piece under test.  `weather_dynamic=False` already freezes the
    # walk; this overrides the seasonal/daily wave snapshot too.
    env._active_temperature = float(weather_temp)
    env.climate.temperature.fill_(float(weather_temp))
    return env


def _stand_player(env, *, x: float = 32.5, y: float = 32.5, z: float = 30.0) -> None:
    """Place a flat 7x7 floor and stand the player on it.  The floor is
    solid `stone`; the four cells above are air so the head has clear
    sky (default light = 15).
    """
    cx, cy, pz = int(x), int(y), int(z)
    lo, hi = cx - 3, cx + 4
    env.world.voxels[0, lo:hi, lo:hi, pz - 1] = BLOCK_STONE
    env.world.voxels[0, lo:hi, lo:hi, pz : pz + 4] = BLOCK_AIR
    env.player.pos[0, 0] = x
    env.player.pos[0, 1] = y
    env.player.pos[0, 2] = z
    env.player.vel[0].zero_()
    env.player.on_ground[0] = 1
    # Mark all light as sky-15 so shelter dampening is OFF unless a
    # test explicitly lowers it.  Three of our tests only care about
    # non-shelter terms (lava / snow / water / mob) and we want them
    # isolated.
    env.point_light.level[0].fill_(15)
    env.point_light.dirty[0] = 0


def _step_once(env) -> None:
    clear_actions(env.episode.action)
    env.step()


# ---------------------------------------------------------------------------
# Shelter / light-level dampening
# ---------------------------------------------------------------------------

def test_open_sky_no_shelter_dampening(execution_mode) -> None:
    env = _small_globo(execution_mode, weather_temp=-5.0)
    try:
        _stand_player(env)
        # Light at head_z+1 == 15 → no shelter.  Expect external_temp
        # to track weather_active_temperature exactly (player z below
        # altitude threshold so altitude offset is 0).
        _step_once(env)
        ext = float(env.external_temp[0].item())
        assert abs(ext - (-5.0)) < 1e-3, ext
    finally:
        env.close()


def test_shelter_comes_from_a_roof_not_from_missing_emitters(execution_mode) -> None:
    # With no light emitters around, an open sky still gives full sunlight
    # (no shelter) and only a roof gives shelter. The shelter check used to
    # read the emitter-only point light, which is 0 outdoors, so every open
    # field counted as deep shelter.
    env = _small_globo(execution_mode, weather_temp=-5.0)
    try:
        _stand_player(env)
        env.world.voxels[0, 29:36, 29:36, 30:] = BLOCK_AIR
        env.point_light.level[0].fill_(0)
        env.point_light.dirty[0] = 0
        _step_once(env)
        assert abs(float(env.external_temp[0].item()) - (-5.0)) < 1e-3

        env.world.voxels[0, 29:36, 29:36, 36] = BLOCK_STONE
        _step_once(env)
        expected = -5.0 * 0.25 + 15.0 * 0.75
        assert abs(float(env.external_temp[0].item()) - expected) < 0.05
    finally:
        env.close()


def test_shelter_dampens_cold_toward_av_temp(execution_mode) -> None:
    # Light <= 10 → 0.75 weight on av_temp.  Mix:
    #   ambient = -5 * 0.25 + 15 * 0.75 = -1.25 + 11.25 = 10.0
    env = _small_globo(execution_mode, weather_temp=-5.0)
    try:
        _stand_player(env)
        # Force head+1 sky-light to 5 (deep shelter).  We don't have a
        # convenient API to set just one cell — the dirty mask is off
        # so the value persists into the kernel read.
        env.point_light.level[0, 32, 32, 32] = 5  # head_z = floor(30 + eye_height=1.5) = 31; head_z+1 = 32
        env.point_light.dirty[0] = 0
        _step_once(env)
        ext = float(env.external_temp[0].item())
        expected = -5.0 * 0.25 + 15.0 * 0.75
        assert abs(ext - expected) < 0.05, f"got {ext}, expected ~{expected}"
    finally:
        env.close()


def test_shelter_mid_tier_dampens_50pct(execution_mode) -> None:
    # Light in [11, 12] → 50/50 mix.
    env = _small_globo(execution_mode, weather_temp=-10.0)
    try:
        _stand_player(env)
        env.point_light.level[0, 32, 32, 32] = 11
        env.point_light.dirty[0] = 0
        _step_once(env)
        ext = float(env.external_temp[0].item())
        expected = -10.0 * 0.5 + 15.0 * 0.5
        assert abs(ext - expected) < 0.05, f"got {ext}, expected ~{expected}"
    finally:
        env.close()


def test_shelter_high_tier_dampens_25pct(execution_mode) -> None:
    # Light in [13, 14] → 75/25 mix toward av_temp.
    env = _small_globo(execution_mode, weather_temp=-10.0)
    try:
        _stand_player(env)
        env.point_light.level[0, 32, 32, 32] = 13
        env.point_light.dirty[0] = 0
        _step_once(env)
        ext = float(env.external_temp[0].item())
        expected = -10.0 * 0.75 + 15.0 * 0.25
        assert abs(ext - expected) < 0.05, f"got {ext}, expected ~{expected}"
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Heat-source node scan (lava heats, snow / ice cool)
# ---------------------------------------------------------------------------

def test_lava_block_heats_nearby_player(execution_mode) -> None:
    env = _small_globo(execution_mode, weather_temp=10.0)
    try:
        _stand_player(env)
        # Drop a lava cell two blocks east of the head.  head_x=32,
        # head_y=32, head_z=31.  Place at (34, 32, 31).  After the
        # sparse-list refactor the kernel no longer scans voxels for
        # heat sources, so tests inject into the per-world sparse
        # list directly via the `_inject_globo_heat_source` helper.
        env.world.voxels[0, 34, 32, 31] = BLOCK_LAVA
        env._inject_globo_heat_source(
            world=0, local_x=34, local_y=32, local_z=31,
            temp_effect=env.config.body_lava_temp_effect,
            temp_max=env.config.body_lava_temp_effect_max,
        )
        _step_once(env)
        ext = float(env.external_temp[0].item())
        # Lava: temp_effect=60 with falloff /dist.  dist≈sqrt(1.5^2 +
        # 0.5^2 + 0.5^2 + ...) ≈ 1.5..2 → contribution ≈ 30..60 °C.
        # Cap is 1100 so it should land well above ambient.  Just
        # assert a meaningful warming, not a precise value.
        assert ext > 30.0, f"lava should warm player above 30°C, got {ext}"
    finally:
        env.close()


def test_lava_block_warms_proportionally_with_distance(execution_mode) -> None:
    # Same lava cell, two different player positions.  The closer
    # player should read a higher external_temp.
    env_close = _small_globo(execution_mode, weather_temp=0.0)
    env_far = _small_globo(execution_mode, weather_temp=0.0)
    try:
        _stand_player(env_close, x=32.5, y=32.5, z=30.0)
        env_close.world.voxels[0, 33, 32, 31] = BLOCK_LAVA  # 1 block away
        env_close._inject_globo_heat_source(
            world=0, local_x=33, local_y=32, local_z=31,
            temp_effect=env_close.config.body_lava_temp_effect,
            temp_max=env_close.config.body_lava_temp_effect_max,
        )
        _step_once(env_close)
        close_temp = float(env_close.external_temp[0].item())

        _stand_player(env_far, x=32.5, y=32.5, z=30.0)
        env_far.world.voxels[0, 35, 32, 31] = BLOCK_LAVA  # 3 blocks away
        env_far._inject_globo_heat_source(
            world=0, local_x=35, local_y=32, local_z=31,
            temp_effect=env_far.config.body_lava_temp_effect,
            temp_max=env_far.config.body_lava_temp_effect_max,
        )
        _step_once(env_far)
        far_temp = float(env_far.external_temp[0].item())

        assert close_temp > far_temp, (
            f"closer lava should be hotter: close={close_temp} far={far_temp}"
        )
    finally:
        env_close.close()
        env_far.close()


def test_snow_block_cools_nearby_player(execution_mode) -> None:
    # Hot ambient + snow block directly underfoot -> x6 contact
    # cooling (snow block temp_effect=-4 / max=0 -> -24, clamped at 0 C).
    env = _small_globo(execution_mode, weather_temp=20.0)
    try:
        _stand_player(env)
        env.world.voxels[0, 32, 32, 29] = BLOCK_SNOW
        env._inject_globo_heat_source(
            world=0, local_x=32, local_y=32, local_z=29,
            temp_effect=env.config.body_snow_block_temp_effect,
            temp_max=env.config.body_snow_block_temp_effect_max,
        )
        _step_once(env)
        ext = float(env.external_temp[0].item())
        assert ext <= 5.0, f"underfoot snow block should cool 20°C ambient near 0°C, got {ext}"
        assert ext >= 0.0, f"snow cap = 0°C, ambient should not drop below: {ext}"
    finally:
        env.close()


def test_ice_block_cools_like_snow_block(execution_mode) -> None:
    env = _small_globo(execution_mode, weather_temp=15.0)
    try:
        _stand_player(env)
        env.world.voxels[0, 33, 32, 31] = BLOCK_ICE
        env._inject_globo_heat_source(
            world=0, local_x=33, local_y=32, local_z=31,
            temp_effect=env.config.body_ice_temp_effect,
            temp_max=env.config.body_ice_temp_effect_max,
        )
        _step_once(env)
        ext = float(env.external_temp[0].item())
        assert ext < 15.0, f"ice should cool 15°C ambient, got {ext}"
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Mob heat aura
# ---------------------------------------------------------------------------

def _place_mob(env, *, species_id: int, x: float, y: float, z: float) -> int:
    """Pop a single mob into slot 0 with the given species and position."""
    env.mobs.alive[0, 0] = 1
    env.mobs.species_id[0, 0] = int(species_id)
    env.mobs.pos[0, 0, 0] = float(x)
    env.mobs.pos[0, 0, 1] = float(y)
    env.mobs.pos[0, 0, 2] = float(z)
    env.mobs.hp[0, 0] = 1000.0
    return 0


def test_lavaox_female_emits_heat_aura(execution_mode) -> None:
    env = _small_globo(execution_mode, weather_temp=5.0)
    try:
        _stand_player(env)
        sid = env._species_id_for_name("lavaox_female")
        assert sid >= 0
        _place_mob(env, species_id=sid, x=33.5, y=32.5, z=30.0)  # 1 block east
        _step_once(env)
        ext = float(env.external_temp[0].item())
        # Lavaox female thermalGain=4, max=90.  At dist≈1.5 (head 1.5
        # above ground) contribution ≈ 4 / 1.5 ≈ 2.7.  Should warm
        # ambient above 5°C.
        assert ext > 5.5, f"lavaox should warm 5°C ambient, got {ext}"
    finally:
        env.close()


def test_lavaox_male_emits_stronger_aura_than_female(execution_mode) -> None:
    # Male thermalGain=6, female=4 — at identical positions, male's
    # contribution should be 1.5x.
    env_f = _small_globo(execution_mode, weather_temp=5.0)
    env_m = _small_globo(execution_mode, weather_temp=5.0)
    try:
        _stand_player(env_f)
        _stand_player(env_m)
        sid_f = env_f._species_id_for_name("lavaox_female")
        sid_m = env_m._species_id_for_name("lavaox_male")
        _place_mob(env_f, species_id=sid_f, x=33.5, y=32.5, z=30.0)
        _place_mob(env_m, species_id=sid_m, x=33.5, y=32.5, z=30.0)
        _step_once(env_f)
        _step_once(env_m)
        f = float(env_f.external_temp[0].item())
        m = float(env_m.external_temp[0].item())
        assert m > f, f"male lavaox aura should exceed female: m={m} f={f}"
    finally:
        env_f.close()
        env_m.close()


def test_firepuffin_emits_large_heat_aura(execution_mode) -> None:
    env = _small_globo(execution_mode, weather_temp=5.0)
    try:
        _stand_player(env)
        sid = env._species_id_for_name("firepuffin")
        assert sid >= 0
        _place_mob(env, species_id=sid, x=33.5, y=32.5, z=30.0)
        _step_once(env)
        ext = float(env.external_temp[0].item())
        # Firepuffin thermalGain=20, max=90.  Even at dist≈1.5 this
        # contributes ~13 → ambient should jump past 15°C from 5°C.
        assert ext > 15.0, f"firepuffin should add >10°C warming, got {ext}"
    finally:
        env.close()


def test_mob_aura_zero_outside_radius(execution_mode) -> None:
    env = _small_globo(execution_mode, weather_temp=5.0)
    try:
        _stand_player(env, x=32.5, y=32.5, z=30.0)
        sid = env._species_id_for_name("firepuffin")
        # Place mob 10 blocks away (radius=4) — should not heat.
        _place_mob(env, species_id=sid, x=42.5, y=32.5, z=30.0)
        _step_once(env)
        ext = float(env.external_temp[0].item())
        assert abs(ext - 5.0) < 0.5, f"mob beyond radius should not heat: {ext}"
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Sea / water override
# ---------------------------------------------------------------------------

def test_head_submerged_in_water_uses_sea_temp(execution_mode) -> None:
    # Hot ambient should be overridden by the live seasonal sea temperature
    # when the player's head is inside a water cell.
    env = _small_globo(execution_mode, weather_temp=35.0)
    try:
        _stand_player(env)
        # Player z=30, eye_height ~1.5 → head_z = 31.  Fill that cell
        # with water.
        env.world.voxels[0, 32, 32, 31] = BLOCK_WATER
        _step_once(env)
        ext = float(env.external_temp[0].item())
        sea_temp = float(env.climate.sea_temperature[0].item())
        assert abs(ext - sea_temp) < 0.5, (
            f"submerged head should read live sea_temp={sea_temp}, got {ext}"
        )
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Underground geothermal + surface transition + deep-ocean
# ---------------------------------------------------------------------------

def _put_player_at_z(env, *, z: float) -> None:
    """Park the player at a chosen Z (vel=0, on_ground) so the kernel
    samples ambient at exactly that height regardless of physics.  Used
    by the geothermal / transition tests below — we want a clean read
    of `_compute_globo_ambient_temp` at a controlled depth.
    """
    env.player.pos[0, 0] = 32.5
    env.player.pos[0, 1] = 32.5
    env.player.pos[0, 2] = float(z)
    env.player.vel[0].zero_()
    env.player.on_ground[0] = 1
    # Make sure the cell the player occupies + head is non-water (we
    # don't want the sea-temp branch to fire in geothermal tests).
    head_z = int(z + 1.5)
    env.world.voxels[0, 32, 32, int(z)] = BLOCK_AIR
    env.world.voxels[0, 32, 32, head_z] = BLOCK_AIR
    env.point_light.level[0].fill_(0)  # geothermal/transition branches don't use light
    env.point_light.dirty[0] = 0


def test_underground_geothermal_reads_av_temp_near_depth_threshold(execution_mode) -> None:
    # At Luanti-y just below av_temp_depth (= -12), the geothermal
    # linear interp starts at av_temp ≈ 15 °C.  Set the player at
    # local-z = av_temp_depth_z - 1 and expect ambient near 15 °C
    # regardless of surface weather.
    env = _small_globo(execution_mode, weather_temp=-30.0)  # cold surface — should NOT bleed underground
    try:
        # For a 64-z world, water_level = 16 → av_temp_depth_z = 4.
        # Stand the player at z=3 (just below the geothermal threshold).
        _put_player_at_z(env, z=3.0)
        _step_once(env)
        ext = float(env.external_temp[0].item())
        # Linear factor = (40 - 15) / (-984 - 4) = -0.02530 °C/block
        # temp = -0.0253 * (3 - 4) + 15 = 15.0253
        assert abs(ext - env.config.body_av_temp_celsius) < 0.1, (
            f"just-underground should be near av_temp={env.config.body_av_temp_celsius}, "
            f"got {ext}"
        )
    finally:
        env.close()


def test_surface_transition_blends_air_toward_av_temp(execution_mode) -> None:
    env = _small_globo(execution_mode, weather_temp=-10.0)
    try:
        _put_player_at_z(env, z=10.0)
        _step_once(env)
        ext = float(env.external_temp[0].item())
        x = (10.0 - 4.0) / (16.0 - 4.0)
        transition = -10.0 * x + env.config.body_av_temp_celsius * (1.0 - x)
        # Cascade shelter (light=0 → 75% toward av_temp).
        expected = (
            transition * (1.0 - env.config.body_shelter_low_fraction)
            + env.config.body_shelter_av_temp * env.config.body_shelter_low_fraction
        )
        assert abs(ext - expected) < 0.5, (
            f"transition + shelter: expected {expected}, got {ext}"
        )
    finally:
        env.close()


def test_surface_transition_without_shelter_matches_pure_blend(execution_mode) -> None:
    # Same as above but with light pinned to 15 (open-sky underground —
    # not physical, but useful as a unit-test isolation of the
    # transition branch alone).  Verifies the raw x-blend formula.
    env = _small_globo(execution_mode, weather_temp=-10.0)
    try:
        _put_player_at_z(env, z=10.0)
        # Override the light grid so the shelter branch sees full sun.
        env.point_light.level[0].fill_(15)
        env.point_light.dirty[0] = 0
        _step_once(env)
        ext = float(env.external_temp[0].item())
        x = (10.0 - 4.0) / (16.0 - 4.0)
        expected = -10.0 * x + env.config.body_av_temp_celsius * (1.0 - x)
        assert abs(ext - expected) < 0.5, (
            f"transition-only blend: expected {expected}, got {ext}"
        )
    finally:
        env.close()


def test_geothermal_disable_flag_falls_back_to_air_ambient(execution_mode) -> None:
    # Setting body_geothermal_enabled=0 should restore the pre-pinning
    # behaviour: underground player just reads the unmodified air
    # ambient (no geothermal / transition).  Used as a kill switch
    # for tests that want a deterministic ambient.
    env = _small_globo(execution_mode, weather_temp=-10.0)
    try:
        env._cached_globo_component.climate.body_geothermal_enabled = 0
        _put_player_at_z(env, z=3.0)
        _step_once(env)
        ext = float(env.external_temp[0].item())
        # Light is 0 (we zeroed the light grid in _put_player_at_z),
        # so shelter dampening engages and pulls ambient toward av_temp.
        # The exact result is the low-shelter mix:
        #   ambient = -10 * (1 - 0.75) + 15 * 0.75 = -10*0.25 + 15*0.75 = 8.75
        expected = -10.0 * 0.25 + env.config.body_shelter_av_temp * 0.75
        assert abs(ext - expected) < 0.5, (
            f"with geothermal off, ambient = shelter(air)={expected}, got {ext}"
        )
    finally:
        env.close()


def test_deep_ocean_water_clamps_to_4c(execution_mode) -> None:
    # Player head in water + below body_deep_ocean_z (= sea_level - 40)
    # should clamp to body_deep_ocean_temp = 4 °C, ignoring the air
    # ambient.  The 64-z default world can't reach Luanti-y=-40, so we
    # spin up a 256-z world where water_level=64 → deep_ocean_z=24.
    env = create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(64, 64, 256),
            world_shape=(64, 64, 256),
            weather_dynamic=False,
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=execution_mode,
        render_width=32,
        render_height=32,
    )
    try:
        env._active_temperature = 35.0
        env.climate.temperature.fill_(35.0)
        # water_level should be 64.  Park the player at z=20 (below
        # deep_ocean_z=24) with water filling the head cell.
        assert env._sea_level_z == 64, env._sea_level_z
        env.player.pos[0, 0] = 32.5
        env.player.pos[0, 1] = 32.5
        env.player.pos[0, 2] = 20.0
        env.player.vel[0].zero_()
        env.world.voxels[0, 32, 32, 20] = BLOCK_WATER
        env.world.voxels[0, 32, 32, 21] = BLOCK_WATER
        clear_actions(env.episode.action)
        env.step()
        ext = float(env.external_temp[0].item())
        assert abs(ext - env.config.body_deep_ocean_temp) < 0.5, (
            f"deep-ocean clamp should pin to {env.config.body_deep_ocean_temp}, got {ext}"
        )
    finally:
        env.close()
