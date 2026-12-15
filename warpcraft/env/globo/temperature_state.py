from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .env import Globo

# Shared thermal views over the environment's existing storage.
# Temperature inputs read propagated light and indexed block heat sources;
# fire state reads the flame/ember slots owned by flora_runtime. These packets
# allocate no device arrays and are shared by player, mob and reset systems.
import warp as wp

@wp.struct
class GloboTemperatureInputs:
    light_level: wp.array4d(dtype=wp.uint8)
    collision_solid: wp.array(dtype=wp.uint8)
    heat_source_local_x: wp.array2d(dtype=wp.int32)
    heat_source_local_y: wp.array2d(dtype=wp.int32)
    heat_source_local_z: wp.array2d(dtype=wp.int32)
    heat_source_temp_effect: wp.array2d(dtype=wp.float32)
    heat_source_temp_max: wp.array2d(dtype=wp.float32)
    heat_source_count: wp.array(dtype=wp.int32)


@wp.struct
class GloboFireState:
    flame_local_x: wp.array2d(dtype=wp.int32)
    flame_local_y: wp.array2d(dtype=wp.int32)
    flame_local_z: wp.array2d(dtype=wp.int32)
    flame_source_x: wp.array2d(dtype=wp.int32)
    flame_source_y: wp.array2d(dtype=wp.int32)
    flame_source_z: wp.array2d(dtype=wp.int32)
    flame_ttl: wp.array2d(dtype=wp.float32)
    flame_count: wp.array(dtype=wp.int32)
    ember_local_x: wp.array2d(dtype=wp.int32)
    ember_local_y: wp.array2d(dtype=wp.int32)
    ember_local_z: wp.array2d(dtype=wp.int32)
    ember_ttl: wp.array2d(dtype=wp.float32)
    ember_count: wp.array(dtype=wp.int32)


def make_globo_temperature_inputs(environment: Globo) -> GloboTemperatureInputs:
    temperature = GloboTemperatureInputs()
    temperature.light_level = environment.point_light.level_wp
    temperature.collision_solid = environment._cached_materials.collision_solid
    temperature.heat_source_local_x = environment._heat_source_local_x_wp
    temperature.heat_source_local_y = environment._heat_source_local_y_wp
    temperature.heat_source_local_z = environment._heat_source_local_z_wp
    temperature.heat_source_temp_effect = environment._heat_source_temp_effect_wp
    temperature.heat_source_temp_max = environment._heat_source_temp_max_wp
    temperature.heat_source_count = environment._heat_source_count_wp
    return temperature


def make_globo_fire_state(environment: Globo) -> GloboFireState:
    fire = GloboFireState()
    fire.flame_local_x = environment._flame_local_x_wp
    fire.flame_local_y = environment._flame_local_y_wp
    fire.flame_local_z = environment._flame_local_z_wp
    fire.flame_source_x = environment._flame_source_x_wp
    fire.flame_source_y = environment._flame_source_y_wp
    fire.flame_source_z = environment._flame_source_z_wp
    fire.flame_ttl = environment._flame_ttl_wp
    fire.flame_count = environment._flame_count_wp
    fire.ember_local_x = environment._ember_local_x_wp
    fire.ember_local_y = environment._ember_local_y_wp
    fire.ember_local_z = environment._ember_local_z_wp
    fire.ember_ttl = environment._ember_ttl_wp
    fire.ember_count = environment._ember_count_wp
    return fire

