from __future__ import annotations

import pytest
import torch

from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_STONE,
    MOB_AI_ATTACK,
    MOB_AI_FLEE,
)
from warpcraft.engine.contracts import ActionChannel
from warpcraft.env.globo import GloboConfig, GloboInventoryAction, create_globo
from warpcraft.env.globo.blocks import BLOCK_EGG, BLOCK_EMBER
from warpcraft.env.globo.flora import BLOCK_GUMBOLINE, BLOCK_PULSE_BLOSSOM
from warpcraft.env.globo.hud_kernels import HOTBAR_SLOT_EGG
from warpcraft.utils.action_tensor_contract import (
    ActionStep,
    InteractAction,
    clear_actions,
    write_action,
)


def _small_globo(*, weather: str = "light_cloud", day_start_time: float = 0.35):
    return create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(64, 64, 64),
            world_shape=(64, 64, 64),
            weather_dynamic=False,
            weather=weather,
            day_start_time=day_start_time,
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )


def _setup_platform(env, cx: int = 32, cy: int = 32, pz: int = 30) -> None:
    env.world.voxels[0, cx - 4 : cx + 5, cy - 4 : cy + 5, pz - 1] = BLOCK_STONE
    env.world.voxels[0, cx - 4 : cx + 5, cy - 4 : cy + 5, pz:] = BLOCK_AIR
    env.player.pos[0] = env.player.pos.new_tensor([cx + 0.5, cy + 0.5, float(pz)])
    env.player.vel[0].zero_()
    env.player.on_ground[0] = 1
    env.player.health[0] = env.config.health_max
    env.player.hunger[0] = env.config.hunger_max
    env.player.thirst[0] = env.config.thirst_max
    env.player.energy[0] = env.config.energy_max
    env.player.body_temp[0] = 37.0
    env._active_temperature = 25.0


def test_inventory_hazard_stops_damage_after_dropping_block() -> None:
    # Inventory hazard damages only while pulse_blossom or ember is in
    # inventory; dropping it stops further inventory damage.
    env = _small_globo()
    try:
        _setup_platform(env)
        env._loot_block_id[0, 0] = int(BLOCK_EMBER)
        env._loot_count[0, 0] = 1
        hp_before = float(env.player.health[0])
        for _ in range(60):
            clear_actions(env.episode.action)
            env.step()
        hp_after_held = float(env.player.health[0])
        assert hp_before - hp_after_held == pytest.approx(50.0, abs=1.0)

        # Drop the ember from slot 0 and move away so pickup does not reclaim it.
        clear_actions(env.episode.action)
        env.episode.action[0, int(ActionChannel.CRAFT)] = int(GloboInventoryAction.DROP_LOOT_SLOT_0)
        env.step()
        env._dropped_items._block_id.zero_()
        assert int(env._loot_count[0, 0]) == 0

        hp_after_drop = float(env.player.health[0])
        for _ in range(60):
            clear_actions(env.episode.action)
            env.step()
        assert float(env.player.health[0]) >= hp_after_drop - 1e-3
    finally:
        env.close()


def test_extreme_body_temp_boundaries_are_strict() -> None:
    # Hypothermia applies h_rate (-8 + 6 = -2 per 60s tick) at body_temp == 27,
    # while extreme-temp damage (-100) fires only strictly below 27.
    env = _small_globo()
    try:
        _setup_platform(env)
        tick = int(env._cached_globo_component.survival.survival_tick_interval)
        env.player.body_temp[0] = 27.0
        env.player.step_count[0] = tick - 1
        clear_actions(env.episode.action)
        env.step()
        assert float(env.player.health[0]) == pytest.approx(env.config.health_max - 2.0, abs=0.5)

        env.player.health[0] = env.config.health_max
        env.player.body_temp[0] = 26.5
        env.player.step_count[0] = tick - 1
        clear_actions(env.episode.action)
        env.step()
        assert float(env.player.health[0]) < env.config.health_max - 50.0
    finally:
        env.close()


def test_damaging_weather_hurts_only_when_exposed_to_sky() -> None:
    # Snowstorm deals -25 HP and -7 energy per 4s only when exposed to open
    # sky (not under a solid roof).
    env = _small_globo(weather="snowstorm")
    try:
        _setup_platform(env)
        env.player.step_count[0] = 239
        hp_open_before = float(env.player.health[0])
        clear_actions(env.episode.action)
        env.step()
        assert hp_open_before - float(env.player.health[0]) >= 24.0

        # Build a solid stone roof overhead and repeat the 4s tick.
        _setup_platform(env)
        env.world.voxels[0, 29:36, 29:36, 34] = BLOCK_STONE
        env.player.step_count[0] = 239
        hp_roof_before = float(env.player.health[0])
        clear_actions(env.episode.action)
        env.step()
        assert float(env.player.health[0]) == pytest.approx(hp_roof_before, abs=0.5)
    finally:
        env.close()


def test_gumboline_launches_player_upward() -> None:
    env = _small_globo()
    try:
        _setup_platform(env)
        env.world.voxels[0, 32, 32, 30] = int(BLOCK_GUMBOLINE)
        clear_actions(env.episode.action)
        env.step()
        assert float(env.player.vel[0, 2]) > 4.0
    finally:
        env.close()


def test_egg_placed_in_player_cell_and_eaten_by_hungry_puma() -> None:
    env = _small_globo()
    try:
        _setup_platform(env)
        env._selected_hotbar_slot[0] = HOTBAR_SLOT_EGG
        clear_actions(env.episode.action)
        write_action(env.episode.action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
        env.step()
        assert int(env.world.voxels[0, 32, 32, 30]) == int(BLOCK_EGG)
        assert int(env._egg_timer[0, 0]) > 0

        # Spawn a hungry puma right beside the egg; it should eat the egg and gain +300 energy.
        puma_id = env._species_id_for_name("puma")
        env.mobs.alive[0].zero_()
        env.mobs.alive[0, 0] = 1
        env.mobs.species_id[0, 0] = puma_id
        env._mob_home_species[0, 0] = puma_id
        env.mobs.hp[0, 0] = 600.0
        env.mobs.energy[0, 0] = 1000.0
        env.mobs.ai_state[0, 0] = 0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([33.5, 32.5, 30.0])
        env.player.pos[0] = env.player.pos.new_tensor([10.5, 10.5, 30.0])

        clear_actions(env.episode.action)
        env.step()
        assert int(env.world.voxels[0, 32, 32, 30]) == int(BLOCK_AIR)
        assert int(env._egg_timer[0, 0]) == 0
        assert float(env.mobs.energy[0, 0]) > 1250.0
    finally:
        env.close()


def test_punch_triggers_mob_reaction_and_firepuffin_is_invulnerable() -> None:
    env = _small_globo()
    try:
        _setup_platform(env)
        env.player.yaw[0] = 0.0
        env.player.pitch[0] = -0.35
        cow_id = env._species_id_for_name("cow_female")
        env.mobs.alive[0].zero_()
        env.mobs.alive[0, 0] = 1
        env.mobs.species_id[0, 0] = cow_id
        env._mob_home_species[0, 0] = cow_id
        env.mobs.hp[0, 0] = 1600.0
        env.mobs.energy[0, 0] = 4000.0
        env.mobs.ai_state[0, 0] = 0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([32.5, 34.0, 30.0])
        env._mob_active_count[0] = 1

        clear_actions(env.episode.action)
        write_action(env.episode.action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
        env.step()
        assert float(env.mobs.hp[0, 0]) < 1600.0
        assert int(env.mobs.ai_state[0, 0]) in (MOB_AI_FLEE, MOB_AI_ATTACK)

        # Firepuffin is non_physical and ignores punch damage.
        fp_id = env._species_id_for_name("firepuffin")
        env.mobs.species_id[0, 0] = fp_id
        env._mob_home_species[0, 0] = fp_id
        env.mobs.hp[0, 0] = 10.0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([32.5, 34.0, 30.0])
        env._punch_timer[0] = 0.0
        clear_actions(env.episode.action)
        write_action(env.episode.action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
        env.step()
        assert float(env.mobs.hp[0, 0]) == pytest.approx(10.0)
    finally:
        env.close()


def test_skipfungus_triggers_on_nearby_live_mob() -> None:
    env = _small_globo()
    try:
        _setup_platform(env)
        env.player.pos[0] = env.player.pos.new_tensor([10.5, 10.5, 30.0])
        sf_id = env._species_id_for_name("skipfungus")
        cow_id = env._species_id_for_name("cow_female")
        env.mobs.alive[0].zero_()
        env.mobs.alive[0, 0] = 1
        env.mobs.species_id[0, 0] = sf_id
        env._mob_home_species[0, 0] = sf_id
        env.mobs.hp[0, 0] = 200.0
        env.mobs.energy[0, 0] = 4000.0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([32.5, 32.5, 30.0])

        env.mobs.alive[0, 1] = 1
        env.mobs.species_id[0, 1] = cow_id
        env._mob_home_species[0, 1] = cow_id
        env.mobs.hp[0, 1] = 1600.0
        env.mobs.energy[0, 1] = 4000.0
        env.mobs.pos[0, 1] = env.mobs.pos.new_tensor([33.5, 32.5, 30.0])
        env._mob_active_count[0] = 2

        clear_actions(env.episode.action)
        env.step()
        # Skipfungus detonated on cow proximity, killing itself and the cow.
        assert int(env.mobs.alive[0, 0]) == 0
        assert float(env.mobs.hp[0, 1]) <= 0.0
    finally:
        env.close()


def test_mob_temperature_tolerance_survives_mild_overheat_and_dies_above_100c() -> None:
    env = _small_globo()
    try:
        _setup_platform(env)
        env.player.pos[0] = env.player.pos.new_tensor([10.5, 10.5, 30.0])
        cow_id = env._species_id_for_name("cow_female")
        env.mobs.alive[0].zero_()
        env.mobs.alive[0, 0] = 1
        env.mobs.species_id[0, 0] = cow_id
        env._mob_home_species[0, 0] = cow_id
        env.mobs.hp[0, 0] = 1600.0
        env.mobs.energy[0, 0] = 4000.0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([32.5, 32.5, 30.0])
        env._mob_active_count[0] = 1

        # 50 C is above cow max_temp (45 C) but far below 4 * max_temp and 100 C -> survives.
        env._active_temperature = 50.0
        env.player.step_count[0] = 59
        clear_actions(env.episode.action)
        env.step()
        assert float(env.mobs.hp[0, 0]) == pytest.approx(1600.0)

        # > 100 C kills on the 1s tick.
        env._active_temperature = 110.0
        env.player.step_count[0] = 59
        clear_actions(env.episode.action)
        env.step()
        assert float(env.mobs.hp[0, 0]) == 0.0
    finally:
        env.close()


def test_forced_night_darkness_window() -> None:
    from warpcraft.engine.render_pipeline import get_day_night_lighting

    env = _small_globo(day_start_time=0.05)
    try:
        env.render(force=True)
        lighting = get_day_night_lighting(env)
        assert float(lighting.brightness.numpy()[0]) == 0.0
        assert float(lighting.ambient.numpy()[0]) == 0.0
    finally:
        env.close()


def test_heat_source_occlusion_blocks_lava_heat_behind_solid_wall() -> None:
    from warpcraft.engine.constants import BLOCK_LAVA

    env = _small_globo()
    try:
        _setup_platform(env)
        env._active_temperature = 15.0
        # Place lava 3 blocks east of the player at foot height.
        env.world.voxels[0, 35, 32, 30] = BLOCK_LAVA
        env._heat_source_count.zero_()
        env._inject_globo_heat_source(
            world=0, local_x=35, local_y=32, local_z=30,
            temp_effect=env.config.body_lava_temp_effect,
            temp_max=env.config.body_lava_temp_effect_max,
        )
        # With open air between player (32) and lava (35), ambient warms sharply.
        env.player.step_count[0] = 0
        clear_actions(env.episode.action)
        env.step()
        open_ext = float(env.external_temp[0])
        # Ambient 15 C + lava (60 / 3) = 35 C with clear line of temperature.
        assert open_ext == pytest.approx(35.0, abs=0.5), f"unoccluded lava should warm player to ~35 C, got {open_ext}"

        # Put a solid stone wall at (33, 32, 30) and (33, 32, 31) between player and lava.
        env.world.voxels[0, 33, 32, 30] = BLOCK_STONE
        env.world.voxels[0, 33, 32, 31] = BLOCK_STONE
        env.player.pos[0] = env.player.pos.new_tensor([32.5, 32.5, 30.0])
        env.player.vel[0].zero_()
        clear_actions(env.episode.action)
        env.step()
        blocked_ext = float(env.external_temp[0])
        assert blocked_ext == pytest.approx(15.0, abs=0.5), f"solid wall should block lava heat to ~15 C, got {blocked_ext}"
    finally:
        env.close()


def test_gumboline_launches_mob_upward_and_boosts_horizontal_step() -> None:
    env = _small_globo()
    try:
        _setup_platform(env)
        env.player.pos[0] = env.player.pos.new_tensor([10.5, 10.5, 30.0])
        env.world.voxels[0, 32, 32, 30] = int(BLOCK_GUMBOLINE)
        cow_id = env._species_id_for_name("cow_female")
        env.mobs.alive[0].zero_()
        env.mobs.alive[0, 0] = 1
        env.mobs.species_id[0, 0] = cow_id
        env._mob_home_species[0, 0] = cow_id
        env.mobs.hp[0, 0] = 1600.0
        env.mobs.energy[0, 0] = 4000.0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([32.5, 32.5, 30.0])
        env.mobs.vel[0, 0].zero_()
        env._mob_active_count[0] = 1

        clear_actions(env.episode.action)
        env.step()
        assert float(env.mobs.vel[0, 0, 2]) == pytest.approx(8.0)
        # On the following steps the mob rises clearly off the floor.
        for _ in range(10):
            clear_actions(env.episode.action)
            env.step()
        assert float(env.mobs.pos[0, 0, 2]) > 31.0
    finally:
        env.close()


def test_grazer_eats_flora_for_100_energy_and_destroys_it() -> None:
    import warp as wp
    from warpcraft.env.globo.flora import BLOCK_SARI

    env = _small_globo()
    try:
        _setup_platform(env)
        env.player.pos[0] = env.player.pos.new_tensor([10.5, 10.5, 30.0])
        cow_id = env._species_id_for_name("cow_female")
        # Guarantee grazing fires every step for deterministic testing.
        wp.to_torch(env._species_table.flora_eat_chance_per_second)[cow_id] = 1.0e6
        env.mobs.alive[0].zero_()
        env.mobs.alive[0, 0] = 1
        env.mobs.species_id[0, 0] = cow_id
        env._mob_home_species[0, 0] = cow_id
        env.mobs.hp[0, 0] = 1600.0
        env.mobs.energy[0, 0] = 500.0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([32.5, 32.5, 30.0])
        env.mobs.vel[0, 0].zero_()
        env._mob_active_count[0] = 1

        # Keep placing sari at the cow's feet until flora is eaten and destroyed.
        destroyed = False
        gained_large = False
        for _ in range(25):
            fx = int(env.mobs.pos[0, 0, 0].item())
            fy = int(env.mobs.pos[0, 0, 1].item())
            fz = int(env.mobs.pos[0, 0, 2].item())
            env.world.voxels[0, fx, fy, fz] = int(BLOCK_SARI)
            e_before = float(env.mobs.energy[0, 0])
            clear_actions(env.episode.action)
            env.step()
            e_after = float(env.mobs.energy[0, 0])
            if e_after - e_before > 50.0:
                gained_large = True
            if int(env.world.voxels[0, fx, fy, fz]) == int(BLOCK_AIR):
                destroyed = True
            if gained_large and destroyed:
                break
        assert gained_large, "grazer should gain +100 energy from passable flora"
        assert destroyed, "grazer should destroy passable flora ~50% of the time"
    finally:
        env.close()


def test_local_breeding_cap_blocks_birth_at_30_nearby_same_species() -> None:
    import warp as wp

    env = _small_globo()
    try:
        _setup_platform(env)
        env.player.pos[0] = env.player.pos.new_tensor([10.5, 10.5, 30.0])
        cow_id = env._species_id_for_name("cow_female")
        species = env._species_table
        wp.to_torch(species.birth_chance_per_second)[cow_id] = 1.0e6
        max_hp = float(wp.to_torch(species.max_hp)[cow_id])
        max_e = float(wp.to_torch(species.energy_max)[cow_id])

        # Place 30 full-health, full-energy cows within radius 40 -> cap reached, no births.
        env.mobs.alive[0].zero_()
        for i in range(30):
            env.mobs.alive[0, i] = 1
            env.mobs.species_id[0, i] = cow_id
            env._mob_home_species[0, i] = cow_id
            env.mobs.hp[0, i] = max_hp
            env.mobs.energy[0, i] = max_e
            env.mobs.pos[0, i] = env.mobs.pos.new_tensor([30.5 + (i % 6) * 0.5, 30.5 + (i // 6) * 0.5, 30.0])
        env._mob_active_count[0] = 30
        clear_actions(env.episode.action)
        env.step()
        assert int(env._mob_active_count[0]) == 30

        # Reduce to 29 cows -> under cap, exactly one birth succeeds (29 -> 30, not 58).
        env.mobs.alive[0, 29] = 0
        env._mob_active_count[0] = 29
        clear_actions(env.episode.action)
        env.step()
        assert int(env._mob_active_count[0]) == 30
    finally:
        env.close()


def test_soil_spread_and_buried_reversion_work_for_all_soils() -> None:
    from warpcraft.engine.constants import BLOCK_SAND
    from warpcraft.env.globo.blocks import BLOCK_DUNELAND_SOIL, BLOCK_LOAM, BLOCK_WOODLAND_SOIL

    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30  # altitude = 30 - 16 = 14 >= 5
        env.world.voxels[0, cx - 2 : cx + 3, cy - 2 : cy + 3, pz + 1 :] = BLOCK_AIR
        # Woodland soil spreads onto bare loam; duneland soil spreads onto bare sand.
        env.world.voxels[0, cx, cy, pz] = int(BLOCK_LOAM)
        env.world.voxels[0, cx + 1, cy, pz] = int(BLOCK_WOODLAND_SOIL)
        env.world.voxels[0, cx - 2, cy, pz] = int(BLOCK_SAND)
        env.world.voxels[0, cx - 1, cy, pz] = int(BLOCK_DUNELAND_SOIL)
        env._barren_local_x[0, 0], env._barren_local_y[0, 0], env._barren_local_z[0, 0] = cx, cy, pz
        env._barren_local_x[0, 1], env._barren_local_y[0, 1], env._barren_local_z[0, 1] = cx - 2, cy, pz
        env._barren_count[0] = 2
        env._SURFACE_SPREAD_CHANCE_PER_SECOND = 1.0e6
        env._tick_surface_spread()
        assert int(env.world.voxels[0, cx, cy, pz]) == int(BLOCK_WOODLAND_SOIL)
        assert int(env.world.voxels[0, cx - 2, cy, pz]) == int(BLOCK_DUNELAND_SOIL)

        # Bury both soils under stone -> each reverts to its own sediment (loam / sand).
        env.world.voxels[0, cx, cy, pz + 1] = BLOCK_STONE
        env.world.voxels[0, cx - 2, cy, pz + 1] = BLOCK_STONE
        env.point_light.level[0].fill_(0)
        env._grass_local_x[0, 0], env._grass_local_y[0, 0], env._grass_local_z[0, 0] = cx, cy, pz
        env._grass_local_x[0, 1], env._grass_local_y[0, 1], env._grass_local_z[0, 1] = cx - 2, cy, pz
        env._grass_count[0] = 2
        env._BURIED_GRASS_CHANCE_PER_SECOND = 1.0e6
        env._tick_buried_grass()
        assert int(env.world.voxels[0, cx, cy, pz]) == int(BLOCK_LOAM)
        assert int(env.world.voxels[0, cx - 2, cy, pz]) == int(BLOCK_SAND)
    finally:
        env.close()


def test_dynamic_weather_initializes_random_walk_and_first_change_at_1s() -> None:
    weathers = set()
    walks = set()
    for seed in range(1, 9):
        env = create_globo(
            config=GloboConfig(
                world_seed=0,
                world_size=(64, 64, 64),
                world_shape=(32, 32, 64),
                weather_dynamic=True,
            ),
            num_worlds=1,
            rand_seed=seed,
            auto_reset=False,
            exec_mode=0,
            render_width=16,
            render_height=16,
        )
        try:
            assert float(env.climate.next_change[0]) == pytest.approx(1.0)
            w = float(env.climate.walk[0])
            assert -10.0 <= w <= 10.0 and w == int(w)
            weathers.add(env.active_weather.name)
            walks.add(w)
        finally:
            env.close()
    assert len(weathers) > 1, f"expected dynamic weather to sample initial weather, got {weathers}"
    assert len(walks) > 1, f"expected dynamic climate to sample initial walk offset, got {walks}"


def test_puma_eats_player_egg_in_sliding_window_with_nonzero_origin() -> None:
    env = create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(256, 256, 64),
            world_shape=(64, 64, 64),
            weather_dynamic=False,
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=16,
        render_height=16,
    )
    try:
        assert int(env.sliding.window_origin_x[0]) > 0 or int(env.sliding.window_origin_y[0]) > 0
        ox = int(env.sliding.window_origin_x[0])
        oy = int(env.sliding.window_origin_y[0])
        cx, cy, pz = 32, 32, 30
        _setup_platform(env, cx=cx, cy=cy, pz=pz)
        # Place player egg directly in player cell -> stored in world coordinates (ox + cx, oy + cy, pz).
        env._selected_hotbar_slot[0] = HOTBAR_SLOT_EGG
        env.episode.action.zero_()
        write_action(env.episode.action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
        env.step()
        assert int(env._egg_x[0, 0]) == ox + cx
        assert int(env._egg_y[0, 0]) == oy + cy
        assert int(env.world.voxels[0, cx, cy, pz]) == int(BLOCK_EGG)

        # Spawn hungry puma next to the egg in window-local coords.
        env.player.pos[0] = env.player.pos.new_tensor([10.5, 10.5, float(pz)])
        puma_id = env._species_id_for_name("puma")
        env.mobs.alive[0].zero_()
        env.mobs.alive[0, 0] = 1
        env.mobs.species_id[0, 0] = puma_id
        env._mob_home_species[0, 0] = puma_id
        env.mobs.hp[0, 0] = 1000.0
        env.mobs.energy[0, 0] = 500.0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([cx + 1.5, cy + 0.5, float(pz)])
        env._mob_active_count[0] = 1

        clear_actions(env.episode.action)
        env.step()
        assert int(env._egg_timer[0, 0]) == 0
        assert int(env.world.voxels[0, cx, cy, pz]) == int(BLOCK_AIR)
        assert float(env.mobs.energy[0, 0]) > 750.0
    finally:
        env.close()


def test_peaceful_mob_fight_or_flight_attack_chance_works() -> None:
    import warp as wp

    env = _small_globo()
    try:
        _setup_platform(env)
        cow_id = env._species_id_for_name("cow_female")
        wp.to_torch(env._species_table.attack_chance)[cow_id] = 1.0
        env.mobs.alive[0].zero_()
        env.mobs.alive[0, 0] = 1
        env.mobs.species_id[0, 0] = cow_id
        env._mob_home_species[0, 0] = cow_id
        env.mobs.hp[0, 0] = 1600.0
        env.mobs.energy[0, 0] = 4000.0
        env.mobs.ai_state[0, 0] = 0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([35.5, 32.5, 30.0])
        env._mob_active_count[0] = 1

        clear_actions(env.episode.action)
        env.step()
        assert int(env.mobs.ai_state[0, 0]) == int(MOB_AI_ATTACK)
    finally:
        env.close()


def test_punched_well_fed_wolf_keeps_retaliation_state() -> None:
    import warp as wp

    env = _small_globo()
    try:
        _setup_platform(env)
        wolf_id = env._species_id_for_name("wolf_female")
        max_e = float(wp.to_torch(env._species_table.energy_max)[wolf_id])
        wp.to_torch(env._species_table.attack_chance)[wolf_id] = 1.0
        env.mobs.alive[0].zero_()
        env.mobs.alive[0, 0] = 1
        env.mobs.species_id[0, 0] = wolf_id
        env._mob_home_species[0, 0] = wolf_id
        env.mobs.hp[0, 0] = 1000.0
        env.mobs.energy[0, 0] = max_e  # well-fed -> not naturally aggressive
        env.mobs.ai_state[0, 0] = 0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([32.5, 34.5, 30.0])
        env._mob_active_count[0] = 1
        # Aim down slightly toward the wolf body (eye_z=31.62, wolf body z=30..31) and punch it.
        env.player.yaw[0] = 0.0
        env.player.pitch[0] = -0.35
        env.episode.action.zero_()
        write_action(env.episode.action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
        env.step()
        assert float(env.mobs.hp[0, 0]) < 1000.0
        assert int(env.mobs.ai_state[0, 0]) in (int(MOB_AI_ATTACK), 4, 5)
        # On subsequent ticks, well-fed wolf stays in retaliation state (doesn't drop to IDLE).
        for _ in range(3):
            clear_actions(env.episode.action)
            env.step()
        assert int(env.mobs.ai_state[0, 0]) in (int(MOB_AI_ATTACK), 4, 5)  # ATTACK / WINDUP / CHARGE

        # Also verify flee retaliation persists across ticks for a well-fed wolf.
        wp.to_torch(env._species_table.attack_chance)[wolf_id] = 0.0
        env.mobs.ai_state[0, 0] = 0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([32.5, 34.0, 30.0])
        env._punch_timer[0] = 0.0
        env.episode.action.zero_()
        write_action(env.episode.action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
        env.step()
        assert int(env.mobs.ai_state[0, 0]) == int(MOB_AI_FLEE)
        for _ in range(3):
            clear_actions(env.episode.action)
            env.step()
        assert int(env.mobs.ai_state[0, 0]) == int(MOB_AI_FLEE)
    finally:
        env.close()


def test_holding_break_on_sumac_stings_once_not_every_tick() -> None:
    from warpcraft.env.globo.flora import BLOCK_SUMAC

    env = _small_globo()
    try:
        _setup_platform(env)
        env.world.voxels[0, 32, 34, 30] = int(BLOCK_SUMAC)
        env.player.yaw[0] = 0.0
        env.player.pitch[0] = -0.35
        hp_before = float(env.player.health[0])
        for _ in range(10):
            env.episode.action.zero_()
            write_action(env.episode.action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
            env.step()
        hp_after = float(env.player.health[0])
        # One -100 HP sting on initial punch, not 10 x -100 = -1000 HP insta-kill.
        assert hp_before - hp_after == pytest.approx(100.0, abs=1.0)
        assert hp_after > 0.0
    finally:
        env.close()


def test_player_gumboline_boosts_horizontal_displacement_2x() -> None:
    from warpcraft.engine.contracts import LocomotionAction

    env = _small_globo()
    try:
        _setup_platform(env)
        env.player.yaw[0] = 0.0
        y0 = float(env.player.pos[0, 1])
        env.episode.action.zero_()
        write_action(env.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
        env.step()
        normal_dy = float(env.player.pos[0, 1]) - y0

        _setup_platform(env)
        env.world.voxels[0, 32, 32, 30] = int(BLOCK_GUMBOLINE)
        env.player.yaw[0] = 0.0
        y1 = float(env.player.pos[0, 1])
        env.episode.action.zero_()
        write_action(env.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
        env.step()
        gumboline_dy = float(env.player.pos[0, 1]) - y1
        assert gumboline_dy == pytest.approx(2.0 * normal_dy, rel=0.05)
    finally:
        env.close()


def test_standing_inside_snow_layer_cools_ambient_temp() -> None:
    from warpcraft.engine.constants import BLOCK_SNOW_LAYER

    env = _small_globo()
    try:
        _setup_platform(env)
        env._active_temperature = 15.0
        env.world.voxels[0, 32, 32, 30] = int(BLOCK_SNOW_LAYER)
        env._heat_source_count.zero_()
        env._inject_globo_heat_source(
            world=0, local_x=32, local_y=32, local_z=30,
            temp_effect=env.config.body_snow_temp_effect,
            temp_max=env.config.body_snow_temp_effect_max,
        )
        clear_actions(env.episode.action)
        env.step()
        assert float(env.external_temp[0]) == pytest.approx(15.0 + env.config.body_snow_temp_effect, abs=0.5)
    finally:
        env.close()


def test_grazer_destroying_sun_berry_updates_point_light() -> None:
    import warp as wp
    from warpcraft.engine.light_state import update_point_light
    from warpcraft.env.globo.blocks import BLOCK_SUN_BERRY

    env = _small_globo()
    try:
        _setup_platform(env)
        env.player.pos[0] = env.player.pos.new_tensor([10.5, 10.5, 30.0])
        cow_id = env._species_id_for_name("cow_female")
        wp.to_torch(env._species_table.flora_eat_chance_per_second)[cow_id] = 1.0e6
        env.mobs.alive[0].zero_()
        env.mobs.alive[0, 0] = 1
        env.mobs.species_id[0, 0] = cow_id
        env._mob_home_species[0, 0] = cow_id
        env.mobs.hp[0, 0] = 1600.0
        env.mobs.energy[0, 0] = 500.0
        env.mobs.pos[0, 0] = env.mobs.pos.new_tensor([32.5, 32.5, 30.0])
        env._mob_active_count[0] = 1

        # Put a glowing sun berry under the cow and wait until grazing destroys it.
        destroyed = False
        for _ in range(25):
            fx = int(env.mobs.pos[0, 0, 0].item())
            fy = int(env.mobs.pos[0, 0, 1].item())
            fz = int(env.mobs.pos[0, 0, 2].item())
            env.world.voxels[0, fx, fy, fz] = int(BLOCK_SUN_BERRY)
            env.point_light.dirty.fill_(1)
            update_point_light(env)
            clear_actions(env.episode.action)
            env.step()
            if int(env.world.voxels[0, fx, fy, fz]) == int(BLOCK_AIR):
                destroyed = True
                break
        assert destroyed, "grazer should destroy glowing sun berry"
        # Light edit box must already be drained by after_step_systems (even
        # before render()) and point_light.level must match a fresh recompute.
        assert int(env.point_light.edit_high[0, 0]) < 0
        produced = env.point_light.level[0].clone()
        env.point_light.dirty.fill_(1)
        update_point_light(env)
        assert torch.equal(produced, env.point_light.level[0])
    finally:
        env.close()


def test_gumboline_repeated_bounces_do_not_accumulate_phantom_fall_damage() -> None:
    from warpcraft.engine.contracts import ActionStep, LocomotionAction
    from warpcraft.env.globo.blocks import BLOCK_GUMBOLINE
    from warpcraft.utils.action_tensor_contract import write_action

    env = _small_globo()
    try:
        _setup_platform(env)
        env.world.voxels[0, 32, 32, 30] = int(BLOCK_GUMBOLINE)
        env.player.yaw[0] = 0.0
        env.player.health[0] = 1000.0
        hp0 = float(env.player.health[0])
        # Bounce in place on gumboline for 300 ticks (~5 seconds, ~5 full bounces).
        for _ in range(300):
            clear_actions(env.episode.action)
            env.step()
        # Step forward off the pad onto flat stone; must take zero fall damage.
        for _ in range(30):
            env.episode.action.zero_()
            write_action(env.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
            env.step()
        assert float(env.player.health[0]) >= hp0 - 1.0
    finally:
        env.close()


def test_breaking_block_in_front_of_sumac_stings_once_not_twice() -> None:
    from warpcraft.engine.contracts import ActionStep, InteractAction
    from warpcraft.env.globo.blocks import BLOCK_SARI, BLOCK_SUMAC
    from warpcraft.utils.action_tensor_contract import write_action

    env = _small_globo()
    try:
        _setup_platform(env)
        # Put breakable sari at y=33, z=31 (eye level, dist 0.5) and sumac behind it at y=34, z=31 (dist 1.5).
        env.world.voxels[0, 32, 33, 31] = int(BLOCK_SARI)
        env.world.voxels[0, 32, 34, 31] = int(BLOCK_SUMAC)
        env.player.pos[0] = env.player.pos.new_tensor([32.5, 32.5, 30.0])
        env.player.yaw[0] = 0.0
        env.player.pitch[0] = 0.0
        env.player.health[0] = 1000.0
        sari_ticks = int(env.material_tables.break_ticks_needed[int(BLOCK_SARI)])
        # Hold BREAK_BLOCK continuously through breaking sari + 5 ticks onto sumac.
        for _ in range(sari_ticks + 5):
            env.episode.action.zero_()
            write_action(env.episode.action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
            env.step()
        assert int(env.world.voxels[0, 32, 33, 31]) == int(BLOCK_AIR)
        # Sumac behind sari should have stung exactly once (-100 HP), not twice (-200 HP).
        assert float(env.player.health[0]) == pytest.approx(900.0, abs=5.0)
    finally:
        env.close()
