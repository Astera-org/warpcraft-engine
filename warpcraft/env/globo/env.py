from __future__ import annotations

from warpcraft.engine.execution_stream import create_on_execution_stream, on_execution_stream

# Globo survival environment with procedural terrain.
#
# Valleys terrain, trees, flora and survival rules are owned by Globo.
# The engine keeps a bounded active window; the terrain provider generates
# selected regions as resets and movement expose new cells.

from dataclasses import dataclass

import warpcraft.engine.runtime_api as engine
import numpy as np
import torch
import warp as wp
from .materials import build_globo_material_tables
from .runtime_components import build_globo_step_inputs
from .terrain_runtime import _attach_on_the_fly_window_gen

from warpcraft.engine.constants import MAX_MOBS, SIMULATION_DT
from .blocks import BLOCK_EGG
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
from warpcraft.engine.runtime_policy import MovementConfig, StartingInventory
from warpcraft.engine.worldgen_noise import WorldGenMode

from .flora import (
    BLOCK_EMBER,
    BLOCK_MOON_BERRY,
    BLOCK_PULSE_BLOSSOM,
    BLOCK_PULSE_BLOSSOM_ON,
    BLOCK_SUN_BERRY,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GloboConfig:
    """CPU-only frozen scalars controlling terrain generation and survival tuning."""

    world_seed: int = 0
    world_size: tuple[int, int, int] = (1024, 1024, 256)
    world_shape: tuple[int, int, int] = (64, 64, 256)
    seed_mode: WorldGenMode = WorldGenMode.STABLE_PER_AGENT

    health_max: float = 1000.0
    hunger_max: float = 1000.0
    thirst_max: float = 1000.0
    energy_max: float = 1000.0
    energy_walk_cost_per_4s: float = 3.0
    energy_action_cost_per_4s: float = 8.0
    hunger_drain_per_second: float = 3.0 / 60.0
    thirst_drain_per_second: float = 10.0 / 60.0
    action_burst_chance: float = 0.07
    hunger_walk_burst: float = 20.0
    thirst_walk_burst: float = 10.0
    hunger_action_burst: float = 4.0
    thirst_action_burst: float = 20.0
    health_recovery_per_second: float = 2.0 / 60.0
    energy_recovery_per_second: float = 6.0 / 60.0
    survival_damage_per_second: float = 0.0
    death_reward: float = -6.0
    day_length_seconds: float = 120.0
    day_start_time: float = 0.35
    day_night_render_interval: int = 8
    weather: str = "light_cloud"
    weather_dynamic: bool = True
    weather_change_interval_seconds: float = 90.0
    weather_change_jitter_seconds: float = 30.0
    season_year_days: float = 80.0
    season_amplitude_celsius: float = 17.0
    season_mean_celsius: float = 13.0
    daily_amplitude_celsius: float = 8.0
    random_walk_amplitude_celsius: float = 10.0
    temperature_freeze_threshold: float = -1.0
    temperature_cold_threshold: float = 15.0
    temperature_mid_threshold: float = 25.0
    body_comfort_temp_low: float = 18.0
    body_comfort_temp_high: float = 33.0
    body_stress_band: float = 10.0
    body_danger_band: float = 40.0
    body_energy_cost_stress_per_second: float = 0.25
    body_energy_cost_danger_per_second: float = 1.0
    body_energy_cost_extreme_per_second: float = 2.0
    body_temp_recovery_per_second: float = 0.0167
    body_temp_drift_per_second: float = 0.0167
    body_temp_extreme_low: float = 27.0
    body_temp_extreme_high: float = 47.0
    body_extreme_damage_per_second: float = 0.833
    body_altitude_temp_drop_per_block: float = 0.0067
    body_altitude_threshold_luanti_y: float = 50.0
    body_av_temp_celsius: float = 15.0
    body_av_temp_depth_luanti_y: int = -12
    body_geothermal_floor_luanti_y: int = -1000
    body_geothermal_floor_temp: float = 40.0
    body_geothermal_enabled: int = 1
    body_deep_ocean_luanti_y: int = -40
    body_deep_ocean_temp: float = 4.0
    body_shelter_av_temp: float = 15.0
    body_shelter_high_light_threshold: int = 14   # light <= this engages tier 1
    body_shelter_mid_light_threshold: int = 12    # light <= this engages tier 2
    body_shelter_low_light_threshold: int = 10    # light <= this engages tier 3
    body_shelter_high_fraction: float = 0.25      # av_temp weight at light 13–14
    body_shelter_mid_fraction: float = 0.5        # av_temp weight at light 11–12
    body_shelter_low_fraction: float = 0.75       # av_temp weight at light 1–10
    body_heat_source_radius: int = 4
    body_lava_temp_effect: float = 60.0
    body_lava_temp_effect_max: float = 1100.0
    body_snow_temp_effect: float = -2.0
    body_snow_temp_effect_max: float = 0.0
    body_snow_block_temp_effect: float = -4.0
    body_snow_block_temp_effect_max: float = 0.0
    body_ice_temp_effect: float = -4.0
    body_ice_temp_effect_max: float = 0.0
    body_flame_temp_effect: float = 50.0
    body_flame_temp_effect_max: float = 500.0
    body_ember_temp_effect: float = 5.0
    body_ember_temp_effect_max: float = 50.0
    body_mob_heat_radius: float = 4.0
    body_lavaox_female_thermal_gain: float = 4.0
    body_lavaox_male_thermal_gain: float = 6.0
    body_lavaox_max_temp: float = 90.0
    body_firepuffin_thermal_gain: float = 20.0
    body_firepuffin_max_temp: float = 90.0
    body_water_sea_temp: float = 10.0

    egg_reward: float = 1.0
    egg_hunger_cost: float = 120.0
    egg_hunger_min: float = 500.0
    egg_energy_cost: float = 100.0
    egg_energy_min: float = 500.0
    egg_despawn_seconds: float = 600.0

    sleep_energy_gain_per_second: float = 24.0
    sleep_energy_gain_per_second_medium: float = 6.0
    sleep_energy_gain_per_second_worst: float = 3.0
    sleep_health_recovery_per_second: float = 0.0

    inventory_damage_blocks: tuple[int, ...] = (
        BLOCK_PULSE_BLOSSOM,
        BLOCK_EMBER,
    )
    inventory_damage_hp_per_second: float = 50.0

    pulse_blossom_radius_blocks: int = 4
    pulse_blossom_pulse_damage: float = 200.0
    pulse_blossom_pulse_count: int = 19
    pulse_blossom_active_warmup_seconds: float = 30.0
    pulse_blossom_pulse_interval_seconds: float = 1.0
    pulse_blossom_dormant_min_seconds: float = 60.0
    pulse_blossom_dormant_max_seconds: float = 270.0

    skipfungus_blast_radius_blocks: float = 4.0
    skipfungus_blast_damage: float = 5000.0
    skipfungus_proximity_trigger_blocks: float = 2.0

    lightning_strike_damage: float = 400.0
    lightning_strike_radius: float = 5.0
    lightning_range_horizontal: float = 100.0
    lightning_range_vertical_half: float = 25.0
    lightning_skip_below_depth_blocks: float = 20.0
    lightning_ignite_chance_per_strike: float = 0.00125
    inventory_autoconsume_blocks: tuple[int, ...] = (
        BLOCK_SUN_BERRY,
        BLOCK_MOON_BERRY,
    )
    inventory_autoconsume_chance_per_second: float = 0.001
    air_max: float = 11.0
    air_drain_per_second: float = 0.5
    air_recover_per_second: float = 2.0
    drowning_damage_per_second: float = 25.0
    water_energy_drain_per_second: float = 5.0
    corpse_duration_seconds: float = 5.0
    max_episode_steps: int = 216_000

    def __post_init__(self) -> None:
        if self.health_max <= 0.0:
            raise ValueError("health_max must be positive")
        if self.hunger_max <= 0.0:
            raise ValueError("hunger_max must be positive")
        if self.thirst_max <= 0.0:
            raise ValueError("thirst_max must be positive")
        if self.energy_max <= 0.0:
            raise ValueError("energy_max must be positive")
        if self.day_length_seconds <= 0.0:
            raise ValueError("day_length_seconds must be positive")
        if not 0.0 <= self.day_start_time < 1.0:
            raise ValueError("day_start_time must be in [0, 1)")
        if self.day_night_render_interval < 1:
            raise ValueError("day_night_render_interval must be >= 1")
        sx, sy, sz = self.world_size
        wx, wy, wz = self.world_shape
        if sx < wx or sy < wy or sz < wz:
            raise ValueError(
                f"world_size {self.world_size} must be >= world_shape {self.world_shape} "
                f"in every dimension"
            )
        # Generated tree roots are recorded as one byte per column, so a taller
        # world would silently wrap root heights above 255.
        if sz > 256:
            raise ValueError(f"world height {sz} exceeds 256, the tallest Globo world generation records")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


@create_on_execution_stream
def create_globo(
    config: GloboConfig = GloboConfig(),
    *,
    look_delta_deg: float | None = None,
    **environment_kwargs,
) -> Globo:
    """Build a Globo environment with procedural terrain and sliding window.

    Args:
        config: Terrain and survival tuning.
        look_delta_deg: Optional override for the per-tick look increment
                        (default: engine `LOOK_DELTA_DEG = 5°`).  Globo's
                        DreamerV3/PPO lanes typically pass 15° for parity
                        with the diamond motor curriculum.
        **environment_kwargs: Standard world options (`WorldOptions`:
                              num_worlds, exec_mode, render_width, …); each
                              one given replaces Globo's default. The window
                              shape and episode length belong to GloboConfig,
                              so those two are refused here.
    """
    from .kernels import step_globo_kernel
    from warpcraft.engine.source_world import SourceWorld
    for key in ("world_shape", "max_episode_steps"):
        if key in environment_kwargs:
            raise TypeError(f"create_globo: set {key} through GloboConfig.{key}")
    if look_delta_deg is not None and "movement" in environment_kwargs:
        raise TypeError("create_globo: look_delta_deg adjusts Globo's own movement; set it in the movement you pass")
    sx, sy, sz = config.world_size
    source_world = SourceWorld(
        voxels=np.zeros((int(sx), int(sy), int(sz)), dtype=np.uint8),
        origin_x=0, origin_y=0, origin_z=0,
        metadata={"water_level": max(8, int(sz) // 4)},
    )

    globo_movement = MovementConfig(
        player_half_width=0.30,
        player_height=1.70,
        eye_height=1.55,
        move_speed=4.0,
        swim_speed=4.0,
        lava_speed=4.0 * 0.12,
        jump_speed=5.5,
        water_swim_up_speed=1.0,
        climb_speed=4.0,
        climbable_grab_margin=0.35,
        fall_damage_hp_scale=50.0,
        auto_step_height=0.5,
        max_interact_distance=2.3,
        look_delta_deg=(
            float(look_delta_deg)
            if look_delta_deg is not None
            else MovementConfig.look_delta_deg
        ),
    )

    options = dict(
        name="globo",
        movement=globo_movement,
        starting_inventory=StartingInventory(selected_block=BLOCK_EGG, selected_count=0),
        material_tables=build_globo_material_tables(),
        allows_interaction=True,
        edit_capacity=4096,
    )
    options.update(environment_kwargs)
    env = Globo(
        config=config,
        max_episode_steps=config.max_episode_steps,
        step_kernel=step_globo_kernel,
        source_world=source_world,
        world_shape=config.world_shape,
        **options,
    )

    _attach_on_the_fly_window_gen(env, config)

    return env


# ---------------------------------------------------------------------------
# Environment class
# ---------------------------------------------------------------------------


def _launch_globo_mob_shift(world) -> None:
    world._shift_mobs_for_window_slide()


def _launch_globo_window_list_shift(world) -> None:
    from .window_list_kernels import (LIST_SHIFT_BLOCK_DIM, LIST_SHIFT_GRID_BLOCKS, select_sliding_worlds_kernel,
                                      shift_window_lists_for_slide_kernel)
    cells = world._window_list_shift_cells
    cells.count.zero_()
    wp.launch(select_sliding_worlds_kernel, dim=world.num_worlds,
              inputs=[world._cached_sliding, cells.worlds, cells.count], device=world.device)
    wp.launch_tiled(shift_window_lists_for_slide_kernel, dim=[LIST_SHIFT_GRID_BLOCKS],
                    inputs=[cells.worlds, cells.count, world._cached_sliding, world._window_cell_lists],
                    block_dim=LIST_SHIFT_BLOCK_DIM, device=world.device)


def _launch_globo_pulse_blossoms(world) -> None:
    world._tick_pulse_blossoms()


def _launch_globo_thorns_fruit(world) -> None:
    world._tick_thorns_fruit()


def _launch_globo_flora_spread(world) -> None:
    world._tick_flora_spread()


def _launch_globo_mushroom_spread(world) -> None:
    world._tick_mushroom_spread()


def _launch_globo_cane_growth(world) -> None:
    world._tick_cane_growth()


def _launch_globo_surface_spread(world) -> None:
    world._tick_surface_spread()


def _launch_globo_buried_grass(world) -> None:
    world._tick_buried_grass()


def _launch_globo_undersea_spread(world) -> None:
    world._tick_undersea_spread()


def _launch_globo_fire(world) -> None:
    world._tick_fire()


class Globo(engine.Environment):
    """Globo survival environment with terrain, sliding window, and clustered mobs.

    After __init__, the instance holds:
      self.config         CPU  GloboConfig (frozen scalars)
      self.mobs           device  MobState (per-world mob pool)
    Inherited runtime state uses the selected execution device.
    """

    # Imported functions bind as ordinary methods. Listing them here keeps
    # lifecycle assembly explicit without a registry or another state owner.
    # Task systems implemented in climate_runtime.py.
    from .climate_runtime import (
        _tick_weather_lightning,
        _advance_weather_clock,
        _swap_active_weather,
        _weather_sky_override,
    )

    # Task systems implemented in terrain_runtime.py.
    from .terrain_runtime import (
        after_window_refill,
    )

    # Task systems implemented in render_runtime.py.
    from .render_runtime import (
        render_overlay,
        render_view_overlay,
        render,
        _update_camera_submerged_mask,
        _apply_weather_cloud_overlay,
        _apply_submerged_flora_overlay,
        _apply_weather_fog,
        _apply_weather_lightning,
        _apply_weather_snow,
        _apply_weather_rain,
        _apply_weather_dust,
        _launch_weather_particles,
        _apply_mob_overlay,
    )

    # Task systems implemented in flora_runtime.py.
    from .flora_runtime import (
        _build_globo_heat_source_index,
        _inject_globo_heat_source,
        _build_block_list_scan,
        _launch_block_list_scan,
        _scan_special_blocks_batched,
        _update_block_lists_after_slide,
        _scan_pulse_blossoms_batched,
        _scan_window_heat_sources,
        _build_globo_pulse_blossom_index,
        _reset_globo_pulse_blossom_state,
        _inject_globo_pulse_blossom,
        _tick_pulse_blossoms,
        _build_globo_thorns_index,
        _tick_thorns_fruit,
        _flora_spread_block_ids,
        _mushroom_spread_block_ids,
        _cane_spread_block_ids,
        _build_globo_flora_spread_index,
        _tick_flora_spread,
        _build_globo_mushroom_index,
        _tick_mushroom_spread,
        _build_globo_cane_index,
        _tick_cane_growth,
        _build_globo_barren_index,
        _tick_surface_spread,
        _build_globo_grass_index,
        _tick_buried_grass,
        _undersea_substrate_for_block,
        _build_globo_undersea_index,
        _tick_undersea_spread,
        _build_globo_fire_index,
        _reset_globo_fire_state,
        _tick_fire,
        _inject_globo_flame,
        _inject_globo_thorns,
    )
    after_slid_pages_refilled = _update_block_lists_after_slide

    def __init__(self, *, config: GloboConfig, source_world, **world_kwargs) -> None:
        self.config = config
        from .source_inputs import prepare_source_inputs
        prepare_source_inputs(self, source_world)

        # Streaming prepared-halo width: the ring storage is window + 2*halo so a
        # page shift slides into already-generated terrain. It must cover the
        # widest tree canopy's half-extent plus one, in whole 4-cell pages so the
        # page-ring rotation stays aligned. 12 came from the original Luanti
        # schematics (21 cells wide -> 11 -> 12). The generated trees shipped now
        # are at most 15 wide and need only 8; shrinking the halo changes storage
        # and refill cost, so it needs a same-world and performance check first.
        self.window_halo = 12
        self.include_front_transparent = True
        assert self.window_halo % WINDOW_PAGE_SIZE_XY == 0, (
            f"window_halo ({self.window_halo}) must be a multiple of the page size "
            f"({WINDOW_PAGE_SIZE_XY}) — the page-ring rotation works in whole pages."
        )

        super().__init__(source_world=source_world, **world_kwargs)

        from .warp_prewarm import prewarm_globo_warp_modules
        prewarm_globo_warp_modules(self.device)

        from .terrain_runtime import initialize_submerged_flora_window
        initialize_submerged_flora_window(self)

        from .actor_state import initialize_actor_state
        initialize_actor_state(self)

        self._build_globo_heat_source_index()
        self._build_globo_pulse_blossom_index()
        self._build_globo_thorns_index()
        self._build_globo_flora_spread_index()
        self._build_globo_mushroom_index()
        self._build_globo_cane_index()
        self._build_globo_barren_index()
        self._build_globo_grass_index()
        self._build_globo_undersea_index()
        self._build_globo_fire_index()
        from .window_list_kernels import make_globo_window_cell_lists
        self._window_cell_lists = make_globo_window_cell_lists(self)
        from warpcraft.engine.selected_cells import SelectedWorldCells
        self._window_list_shift_cells = SelectedWorldCells.allocate(self.num_worlds, self.device)
        self._build_block_list_scan()

        from .climate_runtime import initialize_climate_clock
        initialize_climate_clock(self)

        # Point light propagates as many cells as the brightest emitter shines
        # (lava, 15), so its glow fades to zero instead of stopping early.
        self.max_light_emission = int(np.asarray(self.material_tables.light_emission).max())
        from warpcraft.engine.light_state import PointLightState
        self.point_light = PointLightState.allocate(
            storage_shape=tuple(self.world.voxels.shape), device=self.torch_device,
        )


        _store_shape = (self.num_worlds, self.window_x + 2 * self.window_halo,
                        self.window_y + 2 * self.window_halo)
        self._hm_store = torch.zeros(_store_shape, dtype=torch.int32, device=self.torch_device)
        self._biome_store = torch.zeros(_store_shape, dtype=torch.uint8, device=self.torch_device)
        self._hm_store_wp = wp.from_torch(self._hm_store, dtype=wp.int32)
        self._biome_store_wp = wp.from_torch(self._biome_store, dtype=wp.uint8)

        # Every presentation pass starts from the cached voxel frame,
        # including weather-only scenes with no mobs.
        from .render_runtime import GloboPresentationState
        self.presentation = GloboPresentationState.allocate(self.frame)

        # Survival, inventory hazards and egg state share the player episode.
        from .runtime_components import initialize_player_state
        initialize_player_state(self)

        from .actor_state import initialize_actor_homes
        initialize_actor_homes(self)

        from warpcraft.engine.item_storage import init_dropped_item_storage
        init_dropped_item_storage(self)
        # Globo-owned loot inventory: 2 explicit slots, each holding (block_id, count).
        # Globo keeps no per-block totals; observations and the viewer read the slots.
        self._loot_block_id = torch.zeros((self.num_worlds, 2), dtype=torch.int32, device=self.torch_device)
        self._loot_count    = torch.zeros((self.num_worlds, 2), dtype=torch.int32, device=self.torch_device)
        self._loot_block_id_wp = wp.from_torch(self._loot_block_id, dtype=wp.int32)
        self._loot_count_wp    = wp.from_torch(self._loot_count,    dtype=wp.int32)
        from .render_runtime import initialize_presentation_art
        initialize_presentation_art(self)

        # Block-breaking progress state. x/y/z == -1 means no active break.
        from warpcraft.engine.block_breaking import BlockBreakState
        self.block_breaking = BlockBreakState.allocate(num_worlds=self.num_worlds, device=self.torch_device)


        from warpcraft.engine.fluid_pipeline import FluidFloodState
        self.fluid_flood = FluidFloodState.allocate(num_worlds=self.num_worlds,window_z=self.window_z,device=self.torch_device)


        from warpcraft.engine.crack_texture import CrackTexture
        self.crack_texture = CrackTexture.load(self.device)


        from warpcraft.engine.system_list import System
        self.systems = [
            System(
                name="step",
                launch=engine.launch_step_kernel,
                reads=("world_storage", "block_rules", "player_state", "mob_state"),
                writes=("world_storage", "player_state", "episode_state", "mob_state"),
            ),
            System(
                name="mob_shift",
                launch=_launch_globo_mob_shift,
                reads=("sliding_window",),
                writes=("mob_state",),
            ),
            System(
                name="window_lists",
                launch=_launch_globo_window_list_shift,
                reads=("sliding_window",),
                writes=("window_lists",),
            ),
            System(
                name="pulse_blossoms",
                launch=_launch_globo_pulse_blossoms,
                reads=("world_storage", "sliding_window", "player_state", "mob_state"),
                writes=("world_storage", "player_state", "mob_state"),
            ),
            System(
                name="thorns_fruit",
                launch=_launch_globo_thorns_fruit,
                reads=("world_storage", "sliding_window"),
                writes=("world_storage",),
            ),
            System(
                name="flora_spread",
                launch=_launch_globo_flora_spread,
                reads=("world_storage", "block_rules", "sliding_window"),
                writes=("world_storage",),
            ),
            System(
                name="mushroom_spread",
                launch=_launch_globo_mushroom_spread,
                reads=("world_storage", "block_rules", "sliding_window"),
                writes=("world_storage",),
            ),
            System(
                name="cane_growth",
                launch=_launch_globo_cane_growth,
                reads=("world_storage", "sliding_window"),
                writes=("world_storage",),
            ),
            System(
                name="surface_spread",
                launch=_launch_globo_surface_spread,
                reads=("world_storage", "sliding_window"),
                writes=("world_storage",),
            ),
            System(
                name="buried_grass",
                launch=_launch_globo_buried_grass,
                reads=("world_storage", "sliding_window"),
                writes=("world_storage",),
            ),
            System(
                name="undersea_spread",
                launch=_launch_globo_undersea_spread,
                reads=("world_storage", "sliding_window"),
                writes=("world_storage",),
            ),
            System(
                name="fire",
                launch=_launch_globo_fire,
                reads=("world_storage", "block_rules", "sliding_window"),
                writes=("world_storage",),
            ),
        ]
        self.use_graph_capture = False

        from .runtime_components import initialize_kernel_inputs
        initialize_kernel_inputs(self)
        self.reset()

        # Every render resolves its palette from the uploaded weather table.
        self.apply_weather_to_lighting = self._weather_sky_override

        print(
            f"[globo] active weather: {self.active_weather.name} "
            f"(day sky {self.active_weather.day_sky_hex})"
        )


        # Compilation warmup must not consume the live climate's clock/RNG.
        initial_weather = self.active_weather
        self.climate.config.dynamic = 0
        try:
            # 1. Render once to compile every render-side kernel variant
            #    and get the GPU's binary cache populated.
            self.render(force=True)
            wp.synchronize_device(self.device)

            # 2. Run one synthetic step with all-zero actions to compile
            #    + GPU-cache the step / mob / interaction / weather
            #    paths.  `wp.load_module` only readies modules; the first
            #    actual launch still readies GPU binary caches. Warm those
            #    before exposing live interaction, then request a reset and
            #    step again so the world re-spawns
            #    fresh — the player sees the same first frame they would
            #    have without the prewarm.
            self.episode.action.zero_()
            engine.step(self)
            self.episode.reset.fill_(1)
            engine.step(self)
            self.episode.reset.zero_()
            self.episode.action.zero_()
            self.render(force=True)
            wp.synchronize_device(self.device)

            self._prewarm_extra_event_paths()
        except Exception as exc:
            print(f"[globo] render prewarm skipped: {exc}")
        finally:
            self.climate.config.dynamic = int(config.weather_dynamic)
            self._swap_active_weather(initial_weather)

    _PREWARM_WEATHERS: tuple[str, ...] = (
        "fog",
        "snowstorm",
        "thunderstorm",
        "overcast_heavy_rain",
    )

    def _prewarm_extra_event_paths(self) -> None:
        import warp as wp
        original_weather = self.active_weather

        from .weather import get_weather
        for name in self._PREWARM_WEATHERS:
            try:
                self._swap_active_weather(get_weather(name))
                self.episode.action.zero_()
                engine.step(self)
                self.render(force=True)
            except Exception as exc:
                print(f"[globo] prewarm weather {name} skipped: {exc}")
        try:
            self._swap_active_weather(original_weather)
        except Exception as exc:
            print(f"[globo] prewarm weather restore skipped: {exc}")

        try:
            from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
            self.player.pos[:, 0] = self.player.pos[:, 0] + float(WINDOW_PAGE_SIZE_XY + 1)
            self.player.pos[:, 1] = self.player.pos[:, 1] + float(WINDOW_PAGE_SIZE_XY + 1)
            self.episode.action.zero_()
            engine.step(self)
            self.render(force=True)
        except Exception as exc:
            print(f"[globo] prewarm window-shift skipped: {exc}")

        try:
            alive = self.mobs.alive
            if alive.numel() > 0:
                first_alive_idx = (alive != 0).int().argmax(dim=1)
                world_idx = torch.arange(alive.shape[0], device=alive.device)
                row_has_live = alive[world_idx, first_alive_idx] != 0
                if bool(row_has_live.any().item()):
                    self.mobs.hp[world_idx[row_has_live], first_alive_idx[row_has_live]] = 0.0
                    self.episode.action.zero_()
                    engine.step(self)
        except Exception as exc:
            print(f"[globo] prewarm mob-death skipped: {exc}")

        try:
            self.episode.reset.fill_(1)
            engine.step(self)
            self.episode.reset.zero_()
            self.episode.action.zero_()
            self.render(force=True)
            wp.synchronize_device(self.device)
        except Exception as exc:
            print(f"[globo] prewarm post-reset skipped: {exc}")


    # ── Climate / Markov-chain runtime ──────────────────────────────
    #
    # The runtime is device-owned and shared across the batch. These properties
    # materialize explicit diagnostic snapshots; step/render never call them.

    @property
    def active_weather(self):
        from .weather import GLOBO_WEATHERS
        return GLOBO_WEATHERS[int(self.climate.weather_id[0])]

    @property
    def _active_temperature(self):
        return float(self.climate.temperature[0])

    @_active_temperature.setter
    def _active_temperature(self, value):
        self.climate.temperature.fill_(float(value))

    @property
    def _weather_clock_seconds(self):
        return float(self.climate.clock[0])


    @property
    def _random_walk_offset(self):
        return float(self.climate.walk[0])

    def initialize_env_state(self) -> dict[str, str]:
        return {"env": self.env_name}


    _MAX_HEAT_SOURCES_PER_WORLD: int = 32


    _MAX_PULSE_BLOSSOMS_PER_WORLD: int = 64


    _MAX_THORNS_PER_WORLD: int = 256


    _MAX_FLORA_SPREAD_PER_WORLD: int = 1024
    _FLORA_SPREAD_CHANCE_PER_SECOND: float = 1.0 / (260.0 * 60.0)
    _FLORA_SPREAD_DENSITY_CAP: int = 3


    _MAX_MUSHROOMS_PER_WORLD: int = 256
    _MUSHROOM_SPREAD_CHANCE_PER_SECOND: float = 1.0 / (280.0 * 80.0)
    _MUSHROOM_LIGHT_MAX: int = 14


    _MAX_CANES_PER_WORLD: int = 256
    _CANE_GROWTH_CHANCE_PER_SECOND: float = 1.0 / (220.0 * 3.0)
    _CANE_MAX_HEIGHT: int = 5
    _CANE_LIGHT_MIN: int = 13


    _MAX_BARREN_PER_WORLD: int = 2048
    _SURFACE_SPREAD_CHANCE_PER_SECOND: float = 1.0 / (161.0 * 15.0)
    _SURFACE_LIGHT_MIN: int = 13


    _MAX_GRASS_PER_WORLD: int = 2048
    _BURIED_GRASS_CHANCE_PER_SECOND: float = 1.0 / (211.0 * 1.0)
    _BURIED_GRASS_LIGHT_MAX: int = 10


    _MAX_UNDERSEA_PER_WORLD: int = 512
    _UNDERSEA_CHANCE_PER_SECOND: float = 1.0 / (260.0 * 60.0)
    _UNDERSEA_DENSITY_CAP: int = 3


    _MAX_FLAMES_PER_WORLD: int = 256
    _MAX_EMBERS_PER_WORLD: int = 256
    _MAX_LAVA_PER_WORLD: int = 512
    _LAVA_SPARK_PER_SECOND: float = (1.0 / 15.0) * (1.0 / 12.0) * 0.1


    _LAVA_EXTRA_DAMAGE_PER_SECOND: float = 200.0


    def _species_id_for_name(self, name: str) -> int:
        for spec in self._species_catalog:
            if spec.name == name:
                return int(spec.species_id)
        return -1


    # ------------------------------------------------------------------
    # Source render policy
    # ------------------------------------------------------------------

    def source_render_policy(self):
        # Disable source-world far rendering for Globo. Rays outside the active
        # window hit sky; streamed terrain is reconstructed by the provider.
        return None

    # ------------------------------------------------------------------
    # Mesh-load fallback
    # ------------------------------------------------------------------

    def _suppress_unrendered_mesh_species(self, species_row_cpu) -> None:
        """Remove initial pool entries lacking a required mesh-bank row.

        Rows below species 2 retain the cow fallback. Higher catalog rows need
        a bank entry, whether generated or imported; a negative row suppresses
        those actors and recomputes the CPU spawn records and counters."""
        # Cow is the only non-mesh-rendered species right now; every
        # catalog id at or above this threshold is expected to resolve
        # through the mesh bank.
        non_mesh_species_count = 2  # cow_female (0), cow_male (1)

        bad_species: set[int] = set()
        for sid, row in enumerate(species_row_cpu):
            if sid < non_mesh_species_count:
                continue
            if int(row) < 0:
                bad_species.add(int(sid))

        if not bad_species:
            return

        # Rebuild the CPU pool arrays, dropping entries whose species
        # wasn't rendered.  We also re-derive the per-species home
        # counters from scratch because the original counts included
        # the dropped mobs.
        kept_sx: list[int] = []
        kept_sy: list[int] = []
        kept_sz: list[int] = []
        kept_species: list[int] = []
        dropped_by_type: dict[str, int] = {}
        species_to_type = {
            0: "cow",     1: "cow",
            2: "pegasun", 3: "pegasun",
            4: "wolf",    5: "wolf",
            6: "gazelle", 7: "gazelle",
            8: "sneachan",
            9: "impethu",
            10: "lavaox", 11: "lavaox",
            12: "puma",
            13: "darkasthaan",
            14: "kubwakubwa",
            15: "mongoose",
            16: "firepuffin",
            17: "skipfungus",
        }
        for sx, sy, sz, sid in zip(
            self._mob_initial_sx_cpu,
            self._mob_initial_sy_cpu,
            self._mob_initial_sz_cpu,
            self._mob_initial_species_cpu,
        ):
            if int(sid) in bad_species:
                mt = species_to_type.get(int(sid), f"species_{int(sid)}")
                dropped_by_type[mt] = dropped_by_type.get(mt, 0) + 1
                continue
            kept_sx.append(int(sx))
            kept_sy.append(int(sy))
            kept_sz.append(int(sz))
            kept_species.append(int(sid))

        self._mob_initial_sx_cpu = kept_sx
        self._mob_initial_sy_cpu = kept_sy
        self._mob_initial_sz_cpu = kept_sz
        self._mob_initial_species_cpu = kept_species
        self._mob_home_count = len(kept_sx)
        for mob_type, dropped in dropped_by_type.items():
            print(
                f"[globo] suppressed {dropped} {mob_type}s "
                f"(mesh load failed; HUD node markers kept)"
            )

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def before_step_systems(self) -> None:
        super().before_step_systems()
        from .item_pickup_kernels import drop_selected_items_kernel, LootInventoryView
        inventory = LootInventoryView()
        inventory.selected_slot = self._selected_hotbar_slot_wp
        inventory.block_id = self._loot_block_id_wp
        inventory.count = self._loot_count_wp
        context = self._cached_step_inputs
        wp.launch(drop_selected_items_kernel, dim=self.num_worlds, inputs=[
            context.world_storage, context.block_rules, context.episode_state,
            context.player_state, context.sliding_window, context.world_layout,
            inventory, self._dropped_items.wp,
        ], device=self.device)


    def _shift_mobs_for_window_slide(self):
        if self._mob_home_count == 0:
            return
        from warpcraft.engine.mobs.step_kernels import shift_mobs_for_window_slide_kernel
        wp.launch(
            shift_mobs_for_window_slide_kernel,
            dim=(self.num_worlds,),
            inputs=[
                self._cached_mob_storage,
                self._cached_sliding,
                self._prev_window_origin_x_wp,
                self._prev_window_origin_y_wp,
                self._mob_active_count_wp,
                int(MAX_MOBS),
            ],
            device=self.device,
        )

    def after_window_recenter(self, world_indices) -> None:
        from .window_list_kernels import shift_fire_lists_for_recenter_kernel
        indices = world_indices.to(torch.int32)
        wp.launch(shift_fire_lists_for_recenter_kernel, dim=int(indices.numel()),
                  inputs=[wp.from_torch(indices), self._cached_sliding, self._prev_window_origin_x_wp,
                          self._prev_window_origin_y_wp, self._window_cell_lists], device=self.device)
        # Full generation already placed mobs in the new local frame. Do not
        # shift those freshly placed actors by the old-to-new origin again.
        self._prev_window_origin_x[world_indices] = self.sliding.window_origin_x[world_indices]
        self._prev_window_origin_y[world_indices] = self.sliding.window_origin_y[world_indices]
        # The engine already marked these worlds' point light dirty, so the next
        # light update recomputes it from the new window.
        self._scan_special_blocks_batched(indices)

    def _maintain_mobs(self):
        from .mob_window_kernels import maintain_mob_window_kernel,compact_window_population_kernel
        state = self._mob_window_state
        wp.launch(maintain_mob_window_kernel,dim=(self.num_worlds,MAX_MOBS),
            inputs=[self._cached_mob_storage,self._cached_sliding,self._cached_geometry,
                    self._species_table,state],device=self.device)
        wp.launch(compact_window_population_kernel,dim=self.num_worlds,
            inputs=[self._cached_mob_storage,state],device=self.device)

    def _step_mobs(self):
        if self._mob_render_count == 0:
            return
        from warpcraft.engine.constants import MAX_MOBS, SIMULATION_DT
        from warpcraft.engine.mobs.step_kernels import capture_mob_tick_kernel, step_mobs_kernel
        wp.launch(
            capture_mob_tick_kernel,
            dim=self.num_worlds,
            inputs=[self._cached_mob_storage, self._mob_tick_snapshot, self._species_table,
                    self._cached_mob_config, self._cached_step_count_wp,
                    self._mob_in_window_indices_wp, self._mob_in_window_count_wp,
                    self._mob_active_count_wp],
            device=self.device,
        )
        wp.launch(
            step_mobs_kernel,
            dim=(self.num_worlds, int(MAX_MOBS)),
            max_blocks=self._mob_step_max_blocks,
            inputs=[
                self._cached_mob_storage,
                self._mob_tick_snapshot,
                self._cached_world_storage,
                self._cached_materials,
                self._cached_sliding,
                self._cached_geometry,
                self._cached_mob_config,
                self._species_table,
                self._cached_step_count_wp,
                self._cached_player_pos_wp,
                self._mob_in_window_indices_wp,
                self._mob_in_window_count_wp,
                self._time_of_day_wp,
                self._mob_home_species_wp,
                self._mob_home_sx_wp,
                self._mob_home_sy_wp,
                self._mob_home_sz_wp,
            ],
            device=self.device,
        )

        from .mob_kernels import apply_globo_mob_gumboline_kernel
        wp.launch(
            apply_globo_mob_gumboline_kernel,
            dim=self.num_worlds,
            inputs=[
                self._cached_mob_storage,
                self._mob_tick_snapshot,
                self._species_table,
                self._cached_world_storage,
                self._cached_materials,
                self._cached_sliding,
                self._cached_geometry,
                self._cached_mob_config,
                self._mob_in_window_indices_wp,
                self._mob_in_window_count_wp,
            ],
            device=self.device,
        )

        from .mob_kernels import tick_globo_mob_grazing_kernel
        wp.launch(
            tick_globo_mob_grazing_kernel,
            dim=self.num_worlds,
            inputs=[
                self._cached_mob_storage,
                self._species_table,
                self._cached_world_storage,
                self._cached_materials,
                self._cached_sliding,
                self._cached_geometry,
                self._cached_episode_state,
                self._cached_mob_config,
                self._cached_step_count_wp,
                self._mob_in_window_indices_wp,
                self._mob_in_window_count_wp,
                self._cached_light_edits,
            ],
            device=self.device,
        )

        from .mob_kernels import apply_firepuffin_emissions_kernel
        wp.launch(
            apply_firepuffin_emissions_kernel,
            dim=self.num_worlds,
            inputs=[
                self._cached_mob_storage,
                self._cached_world_storage,
                self._cached_materials,
                self._cached_sliding,
                self._cached_geometry,
                self._species_table,
                self._cached_player_state,
                self._cached_episode_state,
                self._cached_step_count_wp,
                self._mob_in_window_indices_wp,
                self._mob_in_window_count_wp,
                self._ember_local_x_wp, self._ember_local_y_wp, self._ember_local_z_wp,
                self._ember_ttl_wp, self._ember_count_wp,
                int(self._MAX_EMBERS_PER_WORLD),
                self.point_light.dirty_wp,
                float(self.config.corpse_duration_seconds),
                int(self.rand_seed),
                float(SIMULATION_DT),
            ],
            device=self.device,
        )

        from .mob_kernels import tick_globo_skipfungus_blast_kernel
        wp.launch(
            tick_globo_skipfungus_blast_kernel,
            dim=self.num_worlds,
            inputs=[
                self._cached_mob_storage,
                self._cached_world_storage,
                self._cached_sliding,
                self._cached_geometry,
                self._cached_player_state,
                self._cached_episode_state,
                self._cached_globo_component,
                self._mob_in_window_indices_wp,
                self._mob_in_window_count_wp,
                self.point_light.dirty_wp,
            ],
            device=self.device,
        )

        from .mob_kernels import apply_globo_mob_temperature_tolerance_kernel
        wp.launch(
            apply_globo_mob_temperature_tolerance_kernel,
            dim=(self.num_worlds,),
            inputs=[
                self._cached_mob_storage,
                self._species_table,
                self._cached_world_storage,
                self._cached_sliding,
                self._cached_geometry,
                self._cached_globo_component,
                self._temperature_inputs,
                self._fire_state,
                self._mob_active_count_wp,
                self._mob_in_window_indices_wp,
                self._mob_in_window_count_wp,
                self._cached_step_count_wp,
                float(self.config.corpse_duration_seconds),
            ],
            device=self.device,
        )

        from .mob_kernels import tick_globo_carcass_eat_kernel
        wp.launch(
            tick_globo_carcass_eat_kernel,
            dim=(self.num_worlds,),
            inputs=[
                self._cached_mob_storage,
                self._species_table,
                self._cached_world_storage,
                self._cached_sliding,
                self._cached_geometry,
                self._cached_episode_state,
                self._egg_x_wp,
                self._egg_y_wp,
                self._egg_z_wp,
                self._egg_timer_wp,
                int(self._max_eggs),
                int(MAX_MOBS),
                self._mob_in_window_indices_wp,
                self._mob_in_window_count_wp,
                self._cached_light_edits,
            ],
            device=self.device,
        )

        from .mob_kernels import tick_globo_skipfungus_corpse_spawn_kernel
        wp.launch(
            tick_globo_skipfungus_corpse_spawn_kernel,
            dim=(self.num_worlds,),
            inputs=[
                self._cached_mob_storage,
                self._mob_window_state.homes,
                self._species_table,
                self._cached_globo_component,
                self._mob_active_count_wp,
                int(MAX_MOBS),
                int(self.rand_seed),
                float(SIMULATION_DT),
                self._cached_step_count_wp,
            ],
            device=self.device,
        )

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------


    # Per-particle-kind salt seeds the kernel's `(world, slot)` hash
    # so snow and rain on the same frame don't draw their particles
    # at identical positions; the values themselves are arbitrary
    # large primes, only their distinctness matters.  See the
    # `hash_salt` parameter on `apply_weather_particles_kernel`.
    _SNOW_HASH_SALT = 83492791
    _RAIN_HASH_SALT = 17027399
    _DUST_HASH_SALT = 49979687
    # Fall speed in blocks per second.  Snow drifts at ~3 b/s
    # (matches the reading-time-of-flight of a 24-block volume in
    # ~8 sec); rain falls at ~15 b/s, mirroring Luanti's authored
    # `vel = -10 + acc = -10` (≈ 12–15 b/s terminal velocity in their
    # gravity model).  Dust hangs nearly stationary at 1.5 b/s, an
    # order of magnitude slower than rain — Luanti's authored dust
    # `velxz = -5..2 / vely = -3..2` is bidirectional tumbling, but
    # our flat fall model can't express that, so we just slow it
    # down to "barely drifting" instead, which reads as suspended
    # dust in the right ballpark.
    _SNOW_FALL_SPEED = 3.0
    _RAIN_FALL_SPEED = 15.0
    _DUST_FALL_SPEED = 1.5


    # ------------------------------------------------------------------
    # Step kernel interface
    # ------------------------------------------------------------------

    def after_step_systems(self) -> None:
        from warpcraft.engine.fluid_pipeline import run_fluid_flood
        from warpcraft.engine.light_propagation import record_flood_light_edits_kernel
        from warpcraft.engine.grid_types import make_grid_shape
        run_fluid_flood(self, self.fluid_flood, self._cached_step_inputs)
        flood = self.fluid_flood
        wp.launch(record_flood_light_edits_kernel, dim=self.num_worlds, inputs=[
            flood.requests, flood.fluid_wp, flood.fill_list_wp, flood.fill_count_wp,
            make_grid_shape(self.window_x, self.window_y, self.window_z), self._cached_light_edits,
        ], device=self.device)
        from warpcraft.engine.item_render_kernels import step_dropped_items
        from warpcraft.engine.light_state import update_point_light, update_point_light_after_edits
        from .item_pickup_kernels import apply_item_pickups
        was_terminal = (self.episode.done != 0) & (self.episode.time_limit == 0)
        step_dropped_items(self, self._cached_step_count_wp, self._cached_materials)
        apply_item_pickups(self)
        self._maintain_mobs()
        self._step_mobs()
        # Breaks, placements, falling blocks, lava, growing plants, and mob
        # grazing/carcass edits changed cells during this step; drain their
        # edit boxes first, then run full recomputes for worlds flagged dirty
        # (fire, pulse blossoms, firepuffin/skipfungus, resets).
        update_point_light_after_edits(self)
        update_point_light(self)
        self._advance_weather_clock(float(SIMULATION_DT))
        self._tick_weather_lightning()
        dead = self.player.health <= 0.0
        new_death = dead & ~was_terminal
        death_credit = new_death.to(self.episode.reward.dtype) * float(self.config.death_reward)
        self.episode.reward.add_(death_credit)
        self.player.score.add_(death_credit)
        self.episode.done.masked_fill_(dead, 1)
        self.episode.time_limit.masked_fill_(dead, 0)


    def step_kernel_inputs(self) -> list[object]:
        return build_globo_step_inputs(self)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    @on_execution_stream
    def reset_pending_worlds(self) -> None:
        from .reset_runtime import reset_pending_worlds
        reset_pending_worlds(self)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        super().close()


__all__ = [
    "Globo",
    "GloboConfig",
    "create_globo",
]
