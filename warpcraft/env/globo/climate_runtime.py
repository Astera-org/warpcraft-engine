from __future__ import annotations

from warpcraft.engine.execution_stream import on_execution_stream

# Globo climate transitions, temperature, lightning gameplay and palette binding.
# These functions operate on the environment's existing climate state and
# rules; the climate algorithm remains a task concern.
import warp as wp
from warpcraft.engine.constants import MAX_MOBS

@on_execution_stream
def _advance_weather_clock(self, dt: float) -> None:
    from .climate_state import advance_climate_kernel
    wp.launch(advance_climate_kernel,dim=1,
        inputs=[self.climate.tick,self.climate.config,self._time_of_day_wp,float(dt)],device=self.device)


def _swap_active_weather(self, new_state) -> None:
    from .weather import GAMEPLAY_RAIN_WEATHERS, GAMEPLAY_SNOW_WEATHERS, GLOBO_WEATHERS
    self.climate.weather_id.fill_(GLOBO_WEATHERS.index(new_state))
    self._rain_active.fill_(int(new_state.name in GAMEPLAY_RAIN_WEATHERS or new_state.name in GAMEPLAY_SNOW_WEATHERS))


def _weather_sky_override(self, lighting, dirty_worlds, dirty_worlds_wp) -> None:
    from .weather_kernels import apply_weather_sky_for_worlds_kernel
    wp.launch(apply_weather_sky_for_worlds_kernel,dim=dirty_worlds.numel(),
        inputs=[dirty_worlds_wp,self._time_of_day_wp,lighting,self.climate.tick.weather],device=self.device)


def _tick_weather_lightning(self) -> None:
    # Lightning RNG, damage and ignition advance once per simulation tick.
    from .weather_kernels import update_lightning_state_kernel, tick_globo_lightning_damage_kernel
    wp.launch(
        update_lightning_state_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._time_of_day_wp,
            self._lightning_burst_counter_wp,
            self._lightning_flash_active_wp,
            self.climate.tick.weather,
        ],
        device=self.device,
    )
    wp.launch(
        tick_globo_lightning_damage_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage,
            self._cached_sliding,
            self._cached_geometry,
            self._cached_player_state,
            self._cached_mob_storage,
            MAX_MOBS,
            self._lightning_burst_counter_wp,
            float(self.config.lightning_strike_damage),
            float(self.config.lightning_strike_radius),
            float(self.config.lightning_range_horizontal),
            float(self.config.lightning_range_vertical_half),
            float(self._sea_level_z),
            float(self.config.lightning_skip_below_depth_blocks),
            self._cached_step_count_wp,
            float(self.config.corpse_duration_seconds),
            self._lightning_strike,
        ],
        device=self.device,
    )
    from .fire_kernels import tick_globo_lightning_ignite_kernel
    from warpcraft.engine.persistent_edit_kernels import (
        drain_window_edits_kernel,
        reset_pending_edits_kernel,
    )
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet_l = build_runtime_sliding_component(self)
    world_layout_packet_l = make_world_layout(self)
    q = self._fire_edit_queue
    wp.launch(
        reset_pending_edits_kernel,
        dim=(self.num_worlds,),
        inputs=[q],
        device=self.device,
    )
    wp.launch(
        tick_globo_lightning_ignite_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage,
            sliding_packet_l,
            world_layout_packet_l,
            q,
            self._cached_materials,
            self._lightning_burst_counter_wp,
            self._lightning_strike,
            self._fire_state,
            float(self.config.lightning_ignite_chance_per_strike),
            self.point_light.dirty_wp,
            self._cached_step_count_wp,
        ],
        device=self.device,
    )
    wp.launch(
        drain_window_edits_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage,
            sliding_packet_l, world_layout_packet_l, q,
        ],
        device=self.device,
    )


def initialize_climate_clock(self) -> None:
    import torch
    from warpcraft.engine.constants import SIMULATION_DT
    config = self.config
    self.survival_step_seconds = 60.0
    self.survival_tick_interval = int(60.0 / SIMULATION_DT)  # 3600
    self.day_length_steps = int(config.day_length_seconds / SIMULATION_DT)

    self.time_of_day = torch.full(
        (self.num_worlds,), config.day_start_time, dtype=torch.float32, device=self.torch_device
    )
    self._time_of_day_wp = wp.from_torch(self.time_of_day, dtype=wp.float32)
    self._lightning_burst_counter = torch.zeros(self.num_worlds, dtype=torch.int32, device=self.torch_device)
    self._lightning_flash_active = torch.zeros_like(self._lightning_burst_counter)
    self._lightning_burst_counter_wp = wp.from_torch(self._lightning_burst_counter, dtype=wp.int32)
    from .weather_kernels import LightningStrike
    self._lightning_strike = LightningStrike()
    for field in ("column_x", "column_y", "ground_z"):
        setattr(self._lightning_strike, field, wp.full(self.num_worlds, -1, dtype=wp.int32, device=self.device))
    self._lightning_flash_active_wp = wp.from_torch(self._lightning_flash_active, dtype=wp.int32)
