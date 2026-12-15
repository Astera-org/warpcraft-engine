from __future__ import annotations

# Globo's rules grouped by the task systems that consume them.
#
# Scalars are authored by GloboConfig and converted once at construction.
# Weather is the current live weather packet; temperature, survival, eggs and
# inventory hazards retain their own explicit rule sets. These are env rules,
# not engine policies or a registry of interchangeable systems.
import warp as wp
from .climate_state import WeatherView as GloboWeatherRules


@wp.struct
class GloboSurvivalRules:
    health_max: float
    hunger_max: float
    thirst_max: float
    survival_step_seconds: float
    survival_tick_interval: int
    hunger_drain_per_second: float
    thirst_drain_per_second: float
    health_recovery_per_second: float
    energy_recovery_per_second: float
    survival_damage_per_second: float
    death_reward: float
    respawn_hunger: int
    random_seed: int
    pickup_local_z: int
    energy_max: float


@wp.struct
class GloboClockRules:
    day_length_steps: int
    day_start_time: float
    day_night_render_interval: int


@wp.struct
class GloboMotionEnergyRules:
    energy_walk_cost_per_step: float
    energy_action_cost_per_step: float
    action_burst_chance: float
    hunger_walk_burst: float
    thirst_walk_burst: float
    hunger_action_burst: float
    thirst_action_burst: float


@wp.struct
class GloboEggsRules:
    egg_reward: float
    egg_hunger_cost: float
    egg_hunger_min: float
    egg_energy_cost: float
    egg_energy_min: float
    egg_despawn_steps: int
    max_eggs_per_world: int


@wp.struct
class GloboSleepRules:
    sleep_energy_gain_per_step: float
    sleep_energy_gain_per_step_medium: float
    sleep_energy_gain_per_step_worst: float
    sleep_health_gain_per_step: float


@wp.struct
class GloboInventoryRules:
    inventory_damage_hp_per_second: float
    inventory_autoconsume_chance_per_second: float


@wp.struct
class GloboBreathingRules:
    air_max: float
    air_drain_per_step: float
    air_recover_per_step: float
    drowning_damage_per_step: float
    water_energy_drain_per_step: float


@wp.struct
class GloboMobHazardsRules:
    corpse_duration_seconds: float
    skipfungus_species_id: int
    skipfungus_blast_radius_sq: float
    skipfungus_blast_damage: float
    skipfungus_proximity_trigger_radius_sq: float
    skipfungus_corpse_spawn_chance_per_second: float
    skipfungus_egg_energy: float


@wp.struct
class GloboBodyTemperatureRules:
    body_comfort_temp_low: float
    body_comfort_temp_high: float
    body_stress_temp_low: float
    body_stress_temp_high: float
    body_danger_temp_low: float
    body_danger_temp_high: float
    body_energy_cost_stress_per_step: float
    body_energy_cost_danger_per_step: float
    body_energy_cost_extreme_per_step: float
    body_temp_recovery_per_step: float
    body_temp_drift_per_step: float
    body_temp_extreme_low: float
    body_temp_extreme_high: float
    body_extreme_damage_per_second: float


@wp.struct
class GloboClimateRules:
    body_altitude_temp_drop_per_block: float
    body_altitude_threshold_z: float
    body_av_temp_celsius: float
    body_av_temp_depth_z: float
    body_geothermal_floor_z: float
    body_geothermal_floor_temp: float
    body_sea_level_z: float
    body_geothermal_enabled: int
    body_deep_ocean_z: float
    body_deep_ocean_temp: float
    body_water_sea_temp: float


@wp.struct
class GloboShelterRules:
    body_shelter_av_temp: float
    body_shelter_high_light_threshold: int
    body_shelter_mid_light_threshold: int
    body_shelter_low_light_threshold: int
    body_shelter_high_fraction: float
    body_shelter_mid_fraction: float
    body_shelter_low_fraction: float


@wp.struct
class GloboThermalBlocksRules:
    body_heat_source_radius: int
    body_lava_temp_effect: float
    body_lava_temp_effect_max: float
    body_snow_temp_effect: float
    body_snow_temp_effect_max: float
    body_snow_block_temp_effect: float
    body_snow_block_temp_effect_max: float
    body_ice_temp_effect: float
    body_ice_temp_effect_max: float
    body_flame_temp_effect: float
    body_flame_temp_effect_max: float
    body_ember_temp_effect: float
    body_ember_temp_effect_max: float
    body_water_block_id: int
    body_freshwater_block_id: int
    body_lava_block_id: int
    body_snow_block_id: int
    body_snow_layer_block_id: int
    body_ice_block_id: int
    body_packed_ice_block_id: int


@wp.struct
class GloboThermalMobsRules:
    body_mob_heat_radius: float
    body_lavaox_female_thermal_gain: float
    body_lavaox_male_thermal_gain: float
    body_lavaox_max_temp: float
    body_firepuffin_thermal_gain: float
    body_firepuffin_max_temp: float
    body_lavaox_female_species_id: int
    body_lavaox_male_species_id: int
    body_firepuffin_species_id: int


@wp.struct
class GloboComponent:
    survival: GloboSurvivalRules
    clock: GloboClockRules
    motion_energy: GloboMotionEnergyRules
    eggs: GloboEggsRules
    sleep: GloboSleepRules
    inventory: GloboInventoryRules
    breathing: GloboBreathingRules
    mob_hazards: GloboMobHazardsRules
    weather: GloboWeatherRules
    body_temperature: GloboBodyTemperatureRules
    climate: GloboClimateRules
    shelter: GloboShelterRules
    thermal_blocks: GloboThermalBlocksRules
    thermal_mobs: GloboThermalMobsRules
