from __future__ import annotations

from typing import TYPE_CHECKING
import torch

if TYPE_CHECKING:
    from .env import Globo

# Bind Globo's authored rules and live storage into typed kernel inputs.
# Rules are built once; step packets refresh movement tuning while retaining
# the same device arrays, climate view and temperature/fire packets.
from warpcraft.engine.constants import (
    BLOCK_ICE,
    BLOCK_LAVA,
    BLOCK_PACKED_ICE,
    BLOCK_SNOW,
    BLOCK_SNOW_LAYER,
    BLOCK_WATER,
    SIMULATION_DT,
)
from .blocks import BLOCK_FRESHWATER


def build_globo_step_inputs(environment: Globo) -> list[object]:
    from warpcraft.engine.kernel_components import make_movement_params

    context = environment._cached_step_inputs
    # Rebuild movement_params every call so viewer tuning (look_delta_deg
    # override) takes effect even though the rest of the context is cached.
    movement_params = make_movement_params(environment.movement)
    from .kernels import (
        GloboClockInputs,
        GloboEggState,
        GloboSurvivalOutputs,
        GloboInventoryState,
        GloboMobInputs,
    )

    # The rules component is built once, but the web viewer changes the day
    # length and the survival tick after construction; the step reads them
    # from here.
    component = environment._cached_globo_component
    component.clock.day_length_steps = int(environment.day_length_steps)
    component.survival.survival_step_seconds = float(environment.survival_step_seconds)
    component.survival.survival_tick_interval = int(environment.survival_tick_interval)

    clock = GloboClockInputs()
    clock.max_episode_steps = environment.max_episode_steps
    clock.time_of_day = environment._time_of_day_wp
    clock.step_count = environment._cached_step_count_wp

    eggs = GloboEggState()
    eggs.egg_x = environment._egg_x_wp
    eggs.egg_y = environment._egg_y_wp
    eggs.egg_z = environment._egg_z_wp
    eggs.egg_timer = environment._egg_timer_wp

    survival = GloboSurvivalOutputs()
    survival.is_sleeping = environment._is_sleeping_wp
    survival.damage_flash = environment._damage_flash_wp
    survival.punch_timer = environment._punch_timer_wp
    survival.heal_rate = environment._heal_rate_wp
    survival.hunger_rate = environment._hunger_rate_wp
    survival.thirst_rate = environment._thirst_rate_wp
    survival.energy_rate = environment._energy_rate_wp
    survival.external_temp = environment._external_temp_wp

    inventory = GloboInventoryState()
    inventory.selected_hotbar_slot = environment._selected_hotbar_slot_wp
    inventory.inv_damage_block_ids = environment._inv_damage_block_ids_wp
    inventory.inv_autoconsume_block_ids = environment._inv_autoconsume_block_ids_wp
    inventory.loot_block_id = environment._loot_block_id_wp
    inventory.loot_count = environment._loot_count_wp

    mob_contact = GloboMobInputs()
    mob_contact.mobs = environment._cached_mob_storage
    mob_contact.species = environment._species_table
    mob_contact.active_count = environment._mob_active_count_wp

    temperature = environment._temperature_inputs
    fire = environment._fire_state

    breaking = environment.block_breaking.wp

    flood = environment.fluid_flood.requests

    return [
        context.world_storage,
        context.block_rules,
        context.episode_state,
        context.player_state,
        context.sliding_window,
        context.world_layout,
        movement_params,
        environment._cached_globo_component,
        clock,
        eggs,
        survival,
        inventory,
        mob_contact,
        environment._food_rules_table,
        environment._submerged_flora_pickup_view_wp,
        temperature,
        fire,
        environment._dropped_items.wp,
        breaking,
        flood,
        environment._cached_light_edits,
    ]


def make_globo_component(environment: Globo):
    from .runtime_rules import GloboComponent

    component = GloboComponent()
    # Survival rules.
    component.survival.health_max = float(environment.config.health_max)
    component.survival.hunger_max = float(environment.config.hunger_max)
    component.survival.thirst_max = float(environment.config.thirst_max)
    component.survival.survival_step_seconds = float(environment.survival_step_seconds)
    component.survival.survival_tick_interval = int(environment.survival_tick_interval)
    component.survival.hunger_drain_per_second = float(environment.config.hunger_drain_per_second)
    component.survival.thirst_drain_per_second = float(environment.config.thirst_drain_per_second)
    component.survival.health_recovery_per_second = float(environment.config.health_recovery_per_second)
    component.survival.energy_recovery_per_second = float(environment.config.energy_recovery_per_second)
    component.survival.survival_damage_per_second = float(environment.config.survival_damage_per_second)
    component.survival.death_reward = float(environment.config.death_reward)
    component.survival.respawn_hunger = int(0)
    component.survival.random_seed = int(int(environment.rand_seed))
    component.survival.pickup_local_z = int(0)
    component.survival.energy_max = float(environment.config.energy_max)

    # Clock rules.
    component.clock.day_length_steps = int(environment.day_length_steps)
    component.clock.day_start_time = float(environment.config.day_start_time)
    component.clock.day_night_render_interval = int(environment.config.day_night_render_interval)

    # Motion energy rules.
    component.motion_energy.energy_walk_cost_per_step = float(environment.config.energy_walk_cost_per_4s)
    component.motion_energy.energy_action_cost_per_step = float(environment.config.energy_action_cost_per_4s)
    component.motion_energy.action_burst_chance = float(environment.config.action_burst_chance)
    component.motion_energy.hunger_walk_burst = float(environment.config.hunger_walk_burst)
    component.motion_energy.thirst_walk_burst = float(environment.config.thirst_walk_burst)
    component.motion_energy.hunger_action_burst = float(environment.config.hunger_action_burst)
    component.motion_energy.thirst_action_burst = float(environment.config.thirst_action_burst)

    # Eggs rules.
    component.eggs.egg_reward = float(environment.config.egg_reward)
    component.eggs.egg_hunger_cost = float(environment.config.egg_hunger_cost)
    component.eggs.egg_hunger_min = float(environment.config.egg_hunger_min)
    component.eggs.egg_energy_cost = float(environment.config.egg_energy_cost)
    component.eggs.egg_energy_min = float(environment.config.egg_energy_min)
    component.eggs.egg_despawn_steps = int(environment._egg_despawn_steps)
    component.eggs.max_eggs_per_world = int(environment._max_eggs)

    # Sleep rules.
    component.sleep.sleep_energy_gain_per_step = float(environment.config.sleep_energy_gain_per_second * SIMULATION_DT)
    component.sleep.sleep_energy_gain_per_step_medium = float(environment.config.sleep_energy_gain_per_second_medium * SIMULATION_DT)
    component.sleep.sleep_energy_gain_per_step_worst = float(environment.config.sleep_energy_gain_per_second_worst * SIMULATION_DT)
    component.sleep.sleep_health_gain_per_step = float(environment.config.sleep_health_recovery_per_second * SIMULATION_DT)

    # Inventory rules.
    component.inventory.inventory_damage_hp_per_second = float(environment.config.inventory_damage_hp_per_second)
    component.inventory.inventory_autoconsume_chance_per_second = float(environment.config.inventory_autoconsume_chance_per_second)

    # Breathing rules.
    component.breathing.air_max = float(environment.config.air_max)
    component.breathing.air_drain_per_step = float(environment.config.air_drain_per_second * SIMULATION_DT)
    component.breathing.air_recover_per_step = float(environment.config.air_recover_per_second * SIMULATION_DT)
    component.breathing.drowning_damage_per_step = float(environment.config.drowning_damage_per_second * SIMULATION_DT)
    component.breathing.water_energy_drain_per_step = float(environment.config.water_energy_drain_per_second * SIMULATION_DT)

    # Mob hazards rules.
    component.mob_hazards.corpse_duration_seconds = float(environment.config.corpse_duration_seconds)
    component.mob_hazards.skipfungus_species_id = int(environment._species_id_for_name("skipfungus"))
    component.mob_hazards.skipfungus_blast_radius_sq = float(environment.config.skipfungus_blast_radius_blocks
            * environment.config.skipfungus_blast_radius_blocks)
    component.mob_hazards.skipfungus_blast_damage = float(environment.config.skipfungus_blast_damage)
    component.mob_hazards.skipfungus_proximity_trigger_radius_sq = float(environment.config.skipfungus_proximity_trigger_blocks
            * environment.config.skipfungus_proximity_trigger_blocks)
    component.mob_hazards.skipfungus_corpse_spawn_chance_per_second = float(0.001)
    component.mob_hazards.skipfungus_egg_energy = float(4000.0)

    # Live weather is read from device state, not cached Python scalars.
    component.weather = environment.climate.tick.weather

    # Body temperature rules.
    component.body_temperature.body_comfort_temp_low = float(environment.config.body_comfort_temp_low)
    component.body_temperature.body_comfort_temp_high = float(environment.config.body_comfort_temp_high)
    component.body_temperature.body_stress_temp_low = float(environment.config.body_comfort_temp_low - environment.config.body_stress_band)
    component.body_temperature.body_stress_temp_high = float(environment.config.body_comfort_temp_high + environment.config.body_stress_band)
    component.body_temperature.body_danger_temp_low = float(environment.config.body_comfort_temp_low
            - environment.config.body_stress_band
            - environment.config.body_danger_band)
    component.body_temperature.body_danger_temp_high = float(environment.config.body_comfort_temp_high
            + environment.config.body_stress_band
            + environment.config.body_danger_band)
    component.body_temperature.body_energy_cost_stress_per_step = float(environment.config.body_energy_cost_stress_per_second * SIMULATION_DT)
    component.body_temperature.body_energy_cost_danger_per_step = float(environment.config.body_energy_cost_danger_per_second * SIMULATION_DT)
    component.body_temperature.body_energy_cost_extreme_per_step = float(environment.config.body_energy_cost_extreme_per_second * SIMULATION_DT)
    component.body_temperature.body_temp_recovery_per_step = float(environment.config.body_temp_recovery_per_second * SIMULATION_DT)
    component.body_temperature.body_temp_drift_per_step = float(environment.config.body_temp_drift_per_second * SIMULATION_DT)
    component.body_temperature.body_temp_extreme_low = float(environment.config.body_temp_extreme_low)
    component.body_temperature.body_temp_extreme_high = float(environment.config.body_temp_extreme_high)
    component.body_temperature.body_extreme_damage_per_second = float(environment.config.body_extreme_damage_per_second)

    # Climate rules.
    component.climate.body_altitude_temp_drop_per_block = float(environment.config.body_altitude_temp_drop_per_block)
    component.climate.body_altitude_threshold_z = float(float(environment._sea_level_z) + float(environment.config.body_altitude_threshold_luanti_y))
    component.climate.body_av_temp_celsius = float(environment.config.body_av_temp_celsius)
    component.climate.body_av_temp_depth_z = float(float(environment._sea_level_z) + float(environment.config.body_av_temp_depth_luanti_y))
    component.climate.body_geothermal_floor_z = float(float(environment._sea_level_z) + float(environment.config.body_geothermal_floor_luanti_y))
    component.climate.body_geothermal_floor_temp = float(environment.config.body_geothermal_floor_temp)
    component.climate.body_sea_level_z = float(float(environment._sea_level_z))
    component.climate.body_geothermal_enabled = int(int(environment.config.body_geothermal_enabled))
    component.climate.body_deep_ocean_z = float(float(environment._sea_level_z) + float(environment.config.body_deep_ocean_luanti_y))
    component.climate.body_deep_ocean_temp = float(environment.config.body_deep_ocean_temp)
    component.climate.body_water_sea_temp = float(environment.config.body_water_sea_temp)

    # Shelter rules.
    component.shelter.body_shelter_av_temp = float(environment.config.body_shelter_av_temp)
    component.shelter.body_shelter_high_light_threshold = int(environment.config.body_shelter_high_light_threshold)
    component.shelter.body_shelter_mid_light_threshold = int(environment.config.body_shelter_mid_light_threshold)
    component.shelter.body_shelter_low_light_threshold = int(environment.config.body_shelter_low_light_threshold)
    component.shelter.body_shelter_high_fraction = float(environment.config.body_shelter_high_fraction)
    component.shelter.body_shelter_mid_fraction = float(environment.config.body_shelter_mid_fraction)
    component.shelter.body_shelter_low_fraction = float(environment.config.body_shelter_low_fraction)

    # Thermal blocks rules.
    component.thermal_blocks.body_heat_source_radius = int(environment.config.body_heat_source_radius)
    component.thermal_blocks.body_lava_temp_effect = float(environment.config.body_lava_temp_effect)
    component.thermal_blocks.body_lava_temp_effect_max = float(environment.config.body_lava_temp_effect_max)
    component.thermal_blocks.body_snow_temp_effect = float(environment.config.body_snow_temp_effect)
    component.thermal_blocks.body_snow_temp_effect_max = float(environment.config.body_snow_temp_effect_max)
    component.thermal_blocks.body_snow_block_temp_effect = float(environment.config.body_snow_block_temp_effect)
    component.thermal_blocks.body_snow_block_temp_effect_max = float(environment.config.body_snow_block_temp_effect_max)
    component.thermal_blocks.body_ice_temp_effect = float(environment.config.body_ice_temp_effect)
    component.thermal_blocks.body_ice_temp_effect_max = float(environment.config.body_ice_temp_effect_max)
    component.thermal_blocks.body_flame_temp_effect = float(environment.config.body_flame_temp_effect)
    component.thermal_blocks.body_flame_temp_effect_max = float(environment.config.body_flame_temp_effect_max)
    component.thermal_blocks.body_ember_temp_effect = float(environment.config.body_ember_temp_effect)
    component.thermal_blocks.body_ember_temp_effect_max = float(environment.config.body_ember_temp_effect_max)
    component.thermal_blocks.body_water_block_id = int(int(BLOCK_WATER))
    component.thermal_blocks.body_freshwater_block_id = int(int(BLOCK_FRESHWATER))
    component.thermal_blocks.body_lava_block_id = int(int(BLOCK_LAVA))
    component.thermal_blocks.body_snow_block_id = int(int(BLOCK_SNOW))
    component.thermal_blocks.body_snow_layer_block_id = int(int(BLOCK_SNOW_LAYER))
    component.thermal_blocks.body_ice_block_id = int(int(BLOCK_ICE))
    component.thermal_blocks.body_packed_ice_block_id = int(int(BLOCK_PACKED_ICE))

    # Thermal mobs rules.
    component.thermal_mobs.body_mob_heat_radius = float(environment.config.body_mob_heat_radius)
    component.thermal_mobs.body_lavaox_female_thermal_gain = float(environment.config.body_lavaox_female_thermal_gain)
    component.thermal_mobs.body_lavaox_male_thermal_gain = float(environment.config.body_lavaox_male_thermal_gain)
    component.thermal_mobs.body_lavaox_max_temp = float(environment.config.body_lavaox_max_temp)
    component.thermal_mobs.body_firepuffin_thermal_gain = float(environment.config.body_firepuffin_thermal_gain)
    component.thermal_mobs.body_firepuffin_max_temp = float(environment.config.body_firepuffin_max_temp)
    component.thermal_mobs.body_lavaox_female_species_id = int(environment._species_id_for_name("lavaox_female"))
    component.thermal_mobs.body_lavaox_male_species_id = int(environment._species_id_for_name("lavaox_male"))
    component.thermal_mobs.body_firepuffin_species_id = int(environment._species_id_for_name("firepuffin"))

    return component



def _hazard_table_tensor(block_ids: tuple[int, ...], device) -> torch.Tensor:
    import torch
    payload = list(block_ids) if block_ids else [0]
    return torch.tensor(payload, dtype=torch.int32, device=device)




def initialize_player_state(self) -> None:
    import torch
    import warp as wp
    config = self.config
    from .kernels import MAX_EGGS_PER_WORLD
    self._max_eggs = MAX_EGGS_PER_WORLD
    self._egg_x = torch.zeros((self.num_worlds, self._max_eggs), dtype=torch.int32, device=self.torch_device)
    self._egg_y = torch.zeros((self.num_worlds, self._max_eggs), dtype=torch.int32, device=self.torch_device)
    self._egg_z = torch.zeros((self.num_worlds, self._max_eggs), dtype=torch.int32, device=self.torch_device)
    self._egg_timer = torch.zeros((self.num_worlds, self._max_eggs), dtype=torch.int32, device=self.torch_device)
    self._egg_x_wp = wp.from_torch(self._egg_x, dtype=wp.int32)
    self._egg_y_wp = wp.from_torch(self._egg_y, dtype=wp.int32)
    self._egg_z_wp = wp.from_torch(self._egg_z, dtype=wp.int32)
    self._egg_timer_wp = wp.from_torch(self._egg_timer, dtype=wp.int32)
    self._egg_despawn_steps = int(config.egg_despawn_seconds / SIMULATION_DT)

    # Sleep state.
    self.is_sleeping = torch.zeros(self.num_worlds, dtype=torch.int32, device=self.torch_device)
    self._is_sleeping_wp = wp.from_torch(self.is_sleeping, dtype=wp.int32)

    self.heal_rate = torch.zeros(self.num_worlds, dtype=torch.float32, device=self.torch_device)
    self.hunger_rate = torch.zeros(self.num_worlds, dtype=torch.float32, device=self.torch_device)
    self.thirst_rate = torch.zeros(self.num_worlds, dtype=torch.float32, device=self.torch_device)
    self.energy_rate = torch.zeros(self.num_worlds, dtype=torch.float32, device=self.torch_device)
    self.external_temp = torch.zeros(self.num_worlds, dtype=torch.float32, device=self.torch_device)
    self._heal_rate_wp = wp.from_torch(self.heal_rate, dtype=wp.float32)
    self._hunger_rate_wp = wp.from_torch(self.hunger_rate, dtype=wp.float32)
    self._thirst_rate_wp = wp.from_torch(self.thirst_rate, dtype=wp.float32)
    self._energy_rate_wp = wp.from_torch(self.energy_rate, dtype=wp.float32)
    self._external_temp_wp = wp.from_torch(self.external_temp, dtype=wp.float32)

    self._inv_damage_block_ids = _hazard_table_tensor(
        config.inventory_damage_blocks, self.torch_device,
    )
    self._inv_autoconsume_block_ids = _hazard_table_tensor(
        config.inventory_autoconsume_blocks, self.torch_device,
    )
    self._inv_damage_block_ids_wp = wp.from_torch(self._inv_damage_block_ids, dtype=wp.int32)
    self._inv_autoconsume_block_ids_wp = wp.from_torch(
        self._inv_autoconsume_block_ids, dtype=wp.int32,
    )

    # Damage flash.
    self._damage_flash = torch.zeros(self.num_worlds, dtype=torch.float32, device=self.torch_device)
    self._damage_flash_wp = wp.from_torch(self._damage_flash, dtype=wp.float32)

    self._punch_timer = torch.zeros(self.num_worlds, dtype=torch.float32, device=self.torch_device)
    self._punch_timer_wp = wp.from_torch(self._punch_timer, dtype=wp.float32)


def initialize_kernel_inputs(self) -> None:
    import warp as wp
    from warpcraft.engine import runtime_api as engine
    from warpcraft.engine.constants import MAX_MOBS
    from .temperature_state import make_globo_temperature_inputs, make_globo_fire_state
    # Cache component structs and warp views to avoid per-step overhead.
    from warpcraft.engine.kernel_components import (
        make_camera_basis,
        make_frame_targets,
        make_mob_storage,
    )
    from warpcraft.engine.mobs.step_kernels import make_mob_config
    from warpcraft.engine.runtime_packets import build_standard_step_inputs

    self._cached_mob_storage = make_mob_storage(
        type("_ns", (), self._mob_warp_views)(),
        max_mobs=MAX_MOBS,
    )
    from warpcraft.engine.mobs.tick_state import allocate_mob_tick_snapshot, choose_mob_step_max_blocks
    self._mob_tick_snapshot = allocate_mob_tick_snapshot(self._cached_mob_storage)
    self._mob_step_max_blocks = choose_mob_step_max_blocks(self.device)
    # Capacity is static; population and in-window traversal bounds stay
    # on device as births append slots during an episode.
    mob_loop_bound = MAX_MOBS
    self._cached_mob_config = make_mob_config(
        max_mobs=mob_loop_bound,
        random_seed=int(self.rand_seed),
    )
    from warpcraft.engine.kernel_components import make_block_rules
    self._cached_world_storage = engine.build_runtime_world_storage_component(self)
    self._cached_materials = make_block_rules(self.bindings.materials)
    from warpcraft.engine.light_state import pending_light_edits
    self._cached_light_edits = pending_light_edits(self)
    self._cached_sliding = engine.build_runtime_sliding_component(self)
    self._cached_geometry = engine.build_runtime_world_geometry_component(self)
    self._cached_camera = make_camera_basis(self.bindings.camera)
    self._cached_frame = make_frame_targets(self.bindings.frame)
    from warpcraft.engine.grid_types import make_window_voxel_view as _make_view
    # A view over the submerged-flora window lets the step kernel check it
    # during pickup interactions (e.g. eating sea_lettuce).
    self._submerged_flora_pickup_view_wp = _make_view(
        voxels=self._submerged_flora_window_wp,
        sliding_enabled=self.bindings.sliding.sliding_enabled,
        ring_base_px=self.bindings.sliding.ring_base_px,
        ring_base_py=self.bindings.sliding.ring_base_py,
    )
    self._cached_step_count_wp = wp.from_torch(self.player.step_count, dtype=wp.int32)
    self._cached_player_pos_wp = wp.from_torch(self.player.pos, dtype=wp.float32)
    self._cached_frame_rgba_wp = wp.from_torch(self.frame.rgba, dtype=wp.uint8)
    from warpcraft.engine.kernel_components import make_episode_state, make_player_state
    self._cached_player_state = make_player_state(self.bindings.player)
    self._cached_episode_state = make_episode_state(self.bindings.episode)
    # Immutable weather parameters and device-owned shared climate state
    # are bound once before the task's cached input packet is assembled.
    from .climate_state import allocate_climate
    self.climate = allocate_climate(self)
    self._cached_globo_component = make_globo_component(self)
    self._temperature_inputs = make_globo_temperature_inputs(self)
    self._fire_state = make_globo_fire_state(self)
    self._cached_step_inputs = build_standard_step_inputs(self)
    from warpcraft.engine.runtime_packets import build_standard_reset_inputs
    self._cached_reset_inputs = build_standard_reset_inputs(self)
    from .mob_window_kernels import GloboMobWindowState
    from .mob_hatch_kernels import GloboMobHomes
    homes = GloboMobHomes()
    for name,tensor in (('initial_x',self._mob_initial_sx),('initial_y',self._mob_initial_sy),
            ('initial_z',self._mob_initial_sz),('home_x',self._mob_home_sx),('home_y',self._mob_home_sy),
            ('home_z',self._mob_home_sz),('species',self._mob_home_species)):
        setattr(homes,name,wp.from_torch(tensor))
    self._mob_window_state = GloboMobWindowState()
    self._mob_window_state.homes = homes
    self._mob_window_state.active_count = self._mob_active_count_wp
    self._mob_window_state.indices = self._mob_in_window_indices_wp
    self._mob_window_state.in_window_count = self._mob_in_window_count_wp
    self._mob_render_count = MAX_MOBS
