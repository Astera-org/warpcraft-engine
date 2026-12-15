from __future__ import annotations

# One shared climate per batch, as in the existing task. Immutable catalogs are
# uploaded at construction; only device kernels advance weather/RNG/time. Python
# properties expose snapshots for diagnostics and explicit authoring controls.
from dataclasses import dataclass
import random

import numpy as np
import torch
import warp as wp

from warpcraft.engine.device_random import Mt19937State, mt_uniform_double


@wp.struct
class WeatherParameters:
    custom_palette: int
    day: wp.vec3
    dawn: wp.vec3
    night: wp.vec3
    sunset_strength: float
    cloud_density: float
    cloud_shadow: wp.vec3
    cloud_height: float
    cloud_cell_size: float
    fog_color: wp.vec3
    fog_distance: float
    snow_density: float
    rain_density: float
    dust_density: float
    lightning_intensity: float
    damage_per_second: float
    is_rain: int
    is_snow: int
    is_damage_weather: int


@wp.struct
class WeatherView:
    weather_id: wp.array(dtype=wp.int32)
    parameters: wp.array(dtype=WeatherParameters)
    temperature: wp.array(dtype=wp.float32)
    sea_temperature: wp.array(dtype=wp.float32)


@wp.func
def current_weather(weather: WeatherView) -> WeatherParameters:
    return weather.parameters[weather.weather_id[0]]


@wp.struct
class ClimateTickState:
    weather: WeatherView
    random: Mt19937State
    clock: wp.array(dtype=wp.float64)
    next_change: wp.array(dtype=wp.float64)
    walk: wp.array(dtype=wp.float64)
    targets: wp.array2d(dtype=wp.int32)
    probabilities: wp.array3d(dtype=wp.float64)
    chain_length: wp.array(dtype=wp.int32)
    rain_active: wp.array(dtype=wp.int32)


@wp.struct
class ClimateConfig:
    dynamic: int
    interval: wp.float64
    jitter: wp.float64
    day_length: wp.float64
    year_days: wp.float64
    seasonal_mean: wp.float64
    seasonal_amplitude: wp.float64
    daily_amplitude: wp.float64
    walk_amplitude: wp.float64
    freeze_threshold: wp.float64
    cold_threshold: wp.float64
    mid_threshold: wp.float64


@wp.func
def climate_temperature(state: ClimateTickState, config: ClimateConfig, time_of_day: float) -> wp.float64:
    # Seasonal wave with a -10 day phase shift.
    days = state.clock[0]/config.day_length
    phase = (days-wp.float64(10.0))/config.year_days*wp.float64(6.283185307179586)
    seasonal = config.seasonal_amplitude*wp.sin(phase)+config.seasonal_mean
    daily = -config.daily_amplitude*wp.cos(wp.float64(6.283185307179586)*wp.float64(time_of_day))
    return seasonal+daily+state.walk[0]


@wp.func
def climate_sea_temperature(state: ClimateTickState, config: ClimateConfig, time_of_day: float) -> wp.float64:
    # Live sea temperature:
    # 12 * sin(2*pi*(day - 12)/80) + 13 + 0.3*(daily + walk), clamped 0..100.
    days = state.clock[0]/config.day_length
    phase = (days-wp.float64(12.0))/config.year_days*wp.float64(6.283185307179586)
    seasonal = wp.float64(12.0)*wp.sin(phase)+wp.float64(13.0)
    daily = -config.daily_amplitude*wp.cos(wp.float64(6.283185307179586)*wp.float64(time_of_day))
    sea = seasonal+wp.float64(0.3)*(daily+state.walk[0])
    return wp.min(wp.float64(100.0), wp.max(wp.float64(0.0), sea))


@wp.kernel
def initialize_climate_kernel(state: ClimateTickState, config: ClimateConfig,
                              time_of_day: wp.array(dtype=wp.float32),
                              num_weathers: int):
    if config.dynamic != 0:
        # Random initial weather among all 21, initial walk integer in [-10, 10],
        # and first weather transition after 1.0 s.
        init_weather = int(wp.floor(wp.float64(num_weathers) * mt_uniform_double(state.random, 0)))
        if init_weather >= num_weathers:
            init_weather = num_weathers - 1
        state.weather.weather_id[0] = init_weather
        init_walk = wp.floor(wp.float64(21.0) * mt_uniform_double(state.random, 0)) - wp.float64(10.0)
        if init_walk > wp.float64(10.0):
            init_walk = wp.float64(10.0)
        state.walk[0] = init_walk
        state.next_change[0] = wp.float64(1.0)
    else:
        state.next_change[0] = (config.interval - config.jitter
                                + wp.float64(2.0) * config.jitter * mt_uniform_double(state.random, 0))
    state.weather.temperature[0] = float(climate_temperature(state, config, time_of_day[0]))
    state.weather.sea_temperature[0] = float(climate_sea_temperature(state, config, time_of_day[0]))
    weather = current_weather(state.weather)
    state.rain_active[0] = int(weather.is_rain != 0 or weather.is_snow != 0)


@wp.kernel
def advance_climate_kernel(state: ClimateTickState, config: ClimateConfig,
                           time_of_day: wp.array(dtype=wp.float32), dt: wp.float64):
    if config.dynamic == 0:
        return
    state.clock[0] += dt
    if state.clock[0] >= state.next_change[0]:
        # Integer random walk step in [-2, 2], damped beyond walk_amplitude,
        # with air/sea temperature recomputed on weather change.
        step_int = wp.floor(wp.float64(5.0)*mt_uniform_double(state.random,0))-wp.float64(2.0)
        if step_int > wp.float64(2.0):
            step_int = wp.float64(2.0)
        offset = state.walk[0]+step_int
        if offset > config.walk_amplitude or offset < -config.walk_amplitude:
            offset /= wp.float64(1.04)
        state.walk[0] = offset
        temperature = climate_temperature(state,config,time_of_day[0])
        state.weather.temperature[0] = float(temperature)
        state.weather.sea_temperature[0] = float(climate_sea_temperature(state,config,time_of_day[0]))
        zone = int(3)
        if temperature < config.freeze_threshold:
            zone = 0
        elif temperature < config.cold_threshold:
            zone = 1
        elif temperature < config.mid_threshold:
            zone = 2
        weather_index = state.weather.weather_id[0]
        target = weather_index
        for entry in range(state.chain_length[weather_index]):
            if state.probabilities[weather_index,entry,zone] > mt_uniform_double(state.random,0):
                target = state.targets[weather_index,entry]
        state.weather.weather_id[0] = target
        delta = config.interval
        if config.jitter > wp.float64(0.0):
            delta += -config.jitter+wp.float64(2.0)*config.jitter*mt_uniform_double(state.random,0)
        state.next_change[0] = state.clock[0]+wp.max(wp.float64(.5),delta)
        weather = current_weather(state.weather)
        state.rain_active[0] = int(weather.is_rain != 0 or weather.is_snow != 0)


@dataclass
class ClimateState:
    tick: ClimateTickState
    config: ClimateConfig
    weather_id: torch.Tensor
    temperature: torch.Tensor
    sea_temperature: torch.Tensor
    clock: torch.Tensor
    next_change: torch.Tensor
    walk: torch.Tensor


def allocate_climate(environment) -> ClimateState:
    from .weather import (
        GAMEPLAY_DAMAGE_WEATHERS,
        GAMEPLAY_RAIN_WEATHERS,
        GAMEPLAY_SNOW_WEATHERS,
        GLOBO_WEATHERS,
    )
    cfg,device = environment.config,environment.torch_device
    names = {weather.name:index for index,weather in enumerate(GLOBO_WEATHERS)}
    records = []
    for weather in GLOBO_WEATHERS:
        params = WeatherParameters()
        params.custom_palette = int(weather.sky_mode == 'custom_palette')
        def linear(colors):
            return wp.vec3(*(value/12.92 if value <= .04045 else ((value+.055)/1.055)**2.4 for value in colors))
        params.day,params.dawn,params.night = (linear(colors) for colors in
            (weather.day_sky_srgb,weather.dawn_sky_srgb,weather.night_sky_srgb))
        params.sunset_strength = weather.sky_sunset_strength
        params.cloud_density = weather.cloud_density
        # cloud_color and cloud_thickness stay catalog-only: the flat overlay
        # paints cloud_shadow at cloud_height and has no use for them.
        params.cloud_shadow = wp.vec3(*weather.cloud_shadow_srgb)
        params.cloud_height,params.cloud_cell_size = weather.cloud_height,weather.cloud_cell_size
        params.fog_color,params.fog_distance = wp.vec3(*weather.fog_color_srgb),weather.fog_distance
        params.snow_density,params.rain_density,params.dust_density = weather.snow_particle_density,weather.rain_particle_density,weather.dust_particle_density
        params.lightning_intensity,params.damage_per_second = weather.lightning_intensity,weather.damage_per_second
        params.is_rain = int(weather.name in GAMEPLAY_RAIN_WEATHERS)
        params.is_snow = int(weather.name in GAMEPLAY_SNOW_WEATHERS)
        params.is_damage_weather = int(weather.name in GAMEPLAY_DAMAGE_WEATHERS)
        records.append(params)
    width = max(len(weather.chain) for weather in GLOBO_WEATHERS)
    targets = np.zeros((len(records),width),dtype=np.int32)
    probabilities = np.zeros((len(records),width,4),dtype=np.float64)
    for index,weather in enumerate(GLOBO_WEATHERS):
        for offset,entry in enumerate(weather.chain):
            targets[index,offset] = names[entry[0]]
            probabilities[index,offset] = entry[1:]
    def array(value,dtype):
        return wp.array(value,dtype=dtype,device=environment.device)
    tick,view,config = ClimateTickState(),WeatherView(),ClimateConfig()
    weather_id = torch.tensor([names[cfg.weather]],dtype=torch.int32,device=device)
    temperature = torch.zeros(1,dtype=torch.float32,device=device)
    sea_temperature = torch.zeros(1,dtype=torch.float32,device=device)
    clock,next_change,walk = (torch.zeros(1,dtype=torch.float64,device=device) for _ in range(3))
    view.weather_id,view.temperature = wp.from_torch(weather_id),wp.from_torch(temperature)
    view.sea_temperature = wp.from_torch(sea_temperature)
    view.parameters = array(records,WeatherParameters)
    tick.weather,tick.clock,tick.next_change,tick.walk = view,wp.from_torch(clock),wp.from_torch(next_change),wp.from_torch(walk)
    # Seed material is construction-time authoring, never a live CPU randomizer.
    mt_state = random.Random(int(environment.rand_seed)^0xc1a11).getstate()[1]
    tick.random = Mt19937State()
    tick.random.mt = array(np.asarray(mt_state[:-1],dtype=np.uint32).reshape(1,624),wp.uint32)
    tick.random.cursor = array(np.asarray([mt_state[-1]],dtype=np.int32),wp.int32)
    tick.targets,tick.probabilities = array(targets,wp.int32),array(probabilities,wp.float64)
    tick.chain_length = array(np.asarray([len(weather.chain) for weather in GLOBO_WEATHERS],dtype=np.int32),wp.int32)
    environment._rain_active = torch.zeros(1,dtype=torch.int32,device=device)
    environment._rain_active_wp = wp.from_torch(environment._rain_active)
    tick.rain_active = environment._rain_active_wp
    config.dynamic = int(cfg.weather_dynamic)
    for name,value in dict(interval=cfg.weather_change_interval_seconds,jitter=cfg.weather_change_jitter_seconds,
        day_length=max(1e-3,cfg.day_length_seconds),year_days=max(1e-3,cfg.season_year_days),
        seasonal_mean=cfg.season_mean_celsius,seasonal_amplitude=cfg.season_amplitude_celsius,
        daily_amplitude=cfg.daily_amplitude_celsius,walk_amplitude=cfg.random_walk_amplitude_celsius,
        freeze_threshold=cfg.temperature_freeze_threshold,cold_threshold=cfg.temperature_cold_threshold,
        mid_threshold=cfg.temperature_mid_threshold).items():
        setattr(config,name,float(value))
    result = ClimateState(tick,config,weather_id,temperature,sea_temperature,clock,next_change,walk)
    wp.launch(initialize_climate_kernel,dim=1,inputs=[tick,config,environment._time_of_day_wp,len(records)],device=environment.device)
    return result
