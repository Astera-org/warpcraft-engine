from __future__ import annotations

from warpcraft.engine.execution_stream import create_on_execution_stream, on_execution_stream

from dataclasses import dataclass

import warpcraft.engine.runtime_api as engine
import numpy as np
import torch
import warp as wp

from warpcraft.engine.constants import (
    BLOCK_DIRT,
    BLOCK_GRASS,
    BLOCK_STONE,
    MAX_EPISODE_STEPS,
    SIMULATION_DT,
)
from warpcraft.engine.material_tables import build_default_material_tables
from warpcraft.engine.runtime_policy import MovementConfig, StartingInventory
from warpcraft.engine.source_world import SourceWorld


@dataclass(frozen=True)
class BoadConfig:
    # CPU only. Frozen scalars controlling arena geometry and item counts.
    arena_size: int = 60
    world_height: int = 32
    surface_z: int = 8
    subsurface_depth: int = 15
    boundary_wall_z_min: int = 8
    boundary_wall_z_max: int = 15
    interior_wall_z_min: int = 9
    interior_wall_z_max: int = 12
    interior_wall_segments: int = 21
    interior_wall_len_min: int = 1
    interior_wall_len_max: int = 4
    apple_count: int = 11
    snow_count: int = 11
    rose_count: int = 11
    layout_seed: int = 42
    health_max: float = 20.0
    food_max: float = 1000.0
    water_max: float = 1000.0
    food_drain_per_second: float = 40.0
    water_drain_per_second: float = 20.0
    survival_damage_per_second: float = 1.0
    apple_food_gain: float = 100.0
    snow_water_gain: float = 100.0
    apple_reward: float = 0.0
    snow_reward: float = 0.0
    rose_reward: float = 1.0
    death_reward: float = -5.0
    apple_despawn_chance_percentage: int = 25
    snow_despawn_chance_percentage: int = 25
    respawn_food: bool = True

    def __post_init__(self) -> None:
        if self.arena_size <= 0 or self.arena_size % 2 != 0:
            raise ValueError("arena_size must be a positive even number")
        if self.world_height <= 0:
            raise ValueError("world_height must be positive")
        if self.subsurface_depth < 0:
            raise ValueError("subsurface_depth must be non-negative")
        if self.boundary_wall_z_min > self.boundary_wall_z_max:
            raise ValueError("boundary_wall_z_min must be <= boundary_wall_z_max")
        if self.interior_wall_z_min > self.interior_wall_z_max:
            raise ValueError("interior_wall_z_min must be <= interior_wall_z_max")
        if self.interior_wall_segments < 0:
            raise ValueError("interior_wall_segments must be non-negative")
        if self.interior_wall_len_min <= 0:
            raise ValueError("interior_wall_len_min must be positive")
        if self.interior_wall_len_max < self.interior_wall_len_min:
            raise ValueError("interior_wall_len_max must be >= interior_wall_len_min")
        if self.apple_count < 0:
            raise ValueError("apple_count must be non-negative")
        if self.snow_count < 0:
            raise ValueError("snow_count must be non-negative")
        if self.rose_count < 0:
            raise ValueError("rose_count must be non-negative")
        if self.health_max <= 0.0:
            raise ValueError("health_max must be positive")
        if self.food_max <= 0.0:
            raise ValueError("food_max must be positive")
        if self.water_max <= 0.0:
            raise ValueError("water_max must be positive")
        if self.food_drain_per_second < 0.0:
            raise ValueError("food_drain_per_second must be non-negative")
        if self.water_drain_per_second < 0.0:
            raise ValueError("water_drain_per_second must be non-negative")
        if self.survival_damage_per_second < 0.0:
            raise ValueError("survival_damage_per_second must be non-negative")
        if self.apple_food_gain < 0.0:
            raise ValueError("apple_food_gain must be non-negative")
        if self.snow_water_gain < 0.0:
            raise ValueError("snow_water_gain must be non-negative")
        if not 0 <= self.apple_despawn_chance_percentage <= 100:
            raise ValueError("apple_despawn_chance_percentage must be in [0, 100]")
        if not 0 <= self.snow_despawn_chance_percentage <= 100:
            raise ValueError("snow_despawn_chance_percentage must be in [0, 100]")
        if self.surface_local_z >= self.world_height:
            raise ValueError("surface_z must fit inside world_height")
        if self.boundary_wall_local_z_max >= self.world_height:
            raise ValueError("boundary wall height must fit inside world_height")
        if self.interior_wall_local_z_max >= self.world_height:
            raise ValueError("interior wall height must fit inside world_height")

    @property
    def arena_half_extent(self) -> int:
        return self.arena_size // 2

    @property
    def world_xy(self) -> int:
        return self.arena_size + 2

    @property
    def origin_block_coords(self) -> tuple[int, int, int]:
        return (-(self.world_xy // 2), -(self.world_xy // 2), self.surface_z - self.subsurface_depth)

    @property
    def surface_local_z(self) -> int:
        return self.surface_z - self.origin_block_coords[2]

    @property
    def pickup_local_z(self) -> int:
        return self.surface_local_z + 1

    @property
    def boundary_wall_local_z_min(self) -> int:
        return self.boundary_wall_z_min - self.origin_block_coords[2]

    @property
    def boundary_wall_local_z_max(self) -> int:
        return self.boundary_wall_z_max - self.origin_block_coords[2]

    @property
    def interior_wall_local_z_min(self) -> int:
        return self.interior_wall_z_min - self.origin_block_coords[2]

    @property
    def interior_wall_local_z_max(self) -> int:
        return self.interior_wall_z_max - self.origin_block_coords[2]


@dataclass(frozen=True)
class BoadBuild:
    # CPU only. Build-time result consumed once by create_boad().
    config: BoadConfig          # CPU
    source_world: SourceWorld   # CPU numpy voxels (uploaded to GPU by engine)


# Build the live BOAD runtime from an authored source world generated in Python.
#
# This follows the same pattern as many_rooms: build one deterministic source
# world, then wrap it in a live environment object.
#
# `environment_kwargs` are the standard world options (`WorldOptions`); each one
# given replaces BOAD's default. The window is the arena, which BoadConfig
# sizes, so `world_shape` is refused rather than silently fighting it.
@create_on_execution_stream
def create_boad(config: BoadConfig = BoadConfig(), **environment_kwargs):
    from .kernels import step_boad_kernel

    if "world_shape" in environment_kwargs:
        raise TypeError("create_boad: the window is the arena; size it with BoadConfig.arena_size and world_height")
    built = build_boad(config)
    options = dict(
        name="boad",
        movement=MovementConfig(),
        starting_inventory=StartingInventory(),
        material_tables=build_default_material_tables(),
        max_episode_steps=MAX_EPISODE_STEPS,
        allows_interaction=True,
    )
    options.update(environment_kwargs)
    return Boad(
        config=config,
        step_kernel=step_boad_kernel,
        source_world=built.source_world,
        world_shape=tuple(int(v) for v in built.source_world.shape),
        **options,
    )


def build_boad(config: BoadConfig = BoadConfig()) -> BoadBuild:
    return BoadBuild(
        config=config,
        source_world=_generate_source_world(config),
    )


class Boad(engine.Environment):
    def __init__(self, *, config: BoadConfig, source_world, **world_kwargs) -> None:
        self.config = config    # CPU
        self.survival_step_seconds = SIMULATION_DT
        self.survival_tick_interval = 1
        super().__init__(source_world=source_world, **world_kwargs)
        self.layout_reset_counter = torch.zeros(self.num_worlds, dtype=torch.int32, device=self.torch_device)
        from warpcraft.engine.system_list import System
        self.systems = [
            System(
                name="step",
                launch=engine.launch_step_kernel,
                reads=("world_storage", "block_rules", "player_state"),
                writes=("world_storage", "player_state", "episode_state"),
            ),
        ]
        self.use_graph_capture = True
        self.reset()

    def initialize_env_state(self) -> dict[str, str]:
        return {"env": self.env_name}

    def _boad_component(self):
        from .kernels import make_boad_component

        return make_boad_component(
            health_max=self.config.health_max,
            food_max=self.config.food_max,
            water_max=self.config.water_max,
            survival_step_seconds=self.survival_step_seconds,
            survival_tick_interval=self.survival_tick_interval,
            food_drain_per_second=self.config.food_drain_per_second,
            water_drain_per_second=self.config.water_drain_per_second,
            survival_damage_per_second=self.config.survival_damage_per_second,
            apple_food_gain=self.config.apple_food_gain,
            snow_water_gain=self.config.snow_water_gain,
            apple_reward=self.config.apple_reward,
            snow_reward=self.config.snow_reward,
            rose_reward=self.config.rose_reward,
            death_reward=self.config.death_reward,
            apple_despawn_chance_percentage=self.config.apple_despawn_chance_percentage,
            snow_despawn_chance_percentage=self.config.snow_despawn_chance_percentage,
            respawn_food=int(self.config.respawn_food),
            random_seed=int(self.rand_seed),
            pickup_local_z=self.config.pickup_local_z,
        )

    def _boad_reset_layout_component(self):
        from .kernels import make_boad_reset_layout_component

        return make_boad_reset_layout_component(
            random_seed=int(self.rand_seed),
            layout_seed=int(self.config.layout_seed),
            pickup_local_z=self.config.pickup_local_z,
            interior_wall_segments=self.config.interior_wall_segments,
            interior_wall_len_min=self.config.interior_wall_len_min,
            interior_wall_len_max=self.config.interior_wall_len_max,
            interior_wall_local_z_min=self.config.interior_wall_local_z_min,
            interior_wall_local_z_max=self.config.interior_wall_local_z_max,
            apple_count=self.config.apple_count,
            snow_count=self.config.snow_count,
            rose_count=self.config.rose_count,
        )

    # boad's step inputs also pass its survival tick by value, which the web
    # viewer changes after construction.
    def step_graph_settings(self) -> tuple:
        return (*super().step_graph_settings(), float(self.survival_step_seconds), int(self.survival_tick_interval))

    def step_kernel_inputs(self) -> list[object]:
        from warpcraft.engine.runtime_packets import build_standard_step_inputs

        return [
            *build_standard_step_inputs(self).kernel_prefix(),
            self._boad_component(),
            self.max_episode_steps,
        ]

    @on_execution_stream
    def reset_pending_worlds(self) -> None:
        self.collect_pending_reset_world_indices()
        self.reset_selection.launch(self._reset_selected_worlds)

    def _reset_selected_worlds(self):
        from warpcraft.engine.runtime_packets import build_standard_reset_inputs
        from warpcraft.engine.selected_reset_kernels import PlayerSurvivalResetRules, write_selected_survival_reset_kernel
        from .kernels import randomize_boad_reset_layout_kernel
        engine.reset_basic_worlds(self)
        world_indices = self.reset_selection.indices
        reset_context = build_standard_reset_inputs(self)
        wp.launch(
            randomize_boad_reset_layout_kernel,
            dim=int(world_indices.numel()),
            inputs=[
                reset_context.world_storage,
                reset_context.sliding_window,
                reset_context.world_layout,
                self._boad_reset_layout_component(),
                wp.from_torch(world_indices.to(dtype=torch.int32), dtype=wp.int32),
                wp.from_torch(self.layout_reset_counter, dtype=wp.int32),
            ],
            device=self.device,
            block_dim=64,
        )
        rules = PlayerSurvivalResetRules()
        rules.health,rules.hunger,rules.thirst = self.config.health_max,self.config.food_max,self.config.water_max
        wp.launch(write_selected_survival_reset_kernel,dim=self.num_worlds,
            inputs=[self.reset_selection.indices_wp,reset_context.player_state,
                    reset_context.sliding_window,rules],device=self.device)

    def close(self) -> None:
        super().close()


def _generate_source_world(config: BoadConfig) -> SourceWorld:
    voxels = np.zeros((config.world_xy, config.world_xy, config.world_height), dtype=np.uint8)
    surface_z = config.surface_local_z
    if surface_z > 0:
        voxels[:, :, :surface_z] = BLOCK_DIRT
    voxels[:, :, surface_z] = BLOCK_GRASS

    _write_boundary_walls(voxels, config)

    return SourceWorld(
        voxels=voxels,
        origin_x=config.origin_block_coords[0],
        origin_y=config.origin_block_coords[1],
        origin_z=config.origin_block_coords[2],
        metadata={
            "scene": "boad",
            "coordinate_system": "z_up",
            "arena_size": int(config.arena_size),
            "world_shape": [int(config.world_xy), int(config.world_xy), int(config.world_height)],
            "layout_seed": int(config.layout_seed),
            "pickup_counts": {
                "apple": int(config.apple_count),
                "snow": int(config.snow_count),
                "rose": int(config.rose_count),
            },
        },
    )


def _world_to_local(config: BoadConfig, x: int, y: int, z: int) -> tuple[int, int, int]:
    origin_x, origin_y, origin_z = config.origin_block_coords
    return (int(x - origin_x), int(y - origin_y), int(z - origin_z))


def _write_boundary_walls(voxels: np.ndarray, config: BoadConfig) -> None:
    half = config.arena_half_extent
    z_min = config.boundary_wall_local_z_min
    z_max = config.boundary_wall_local_z_max
    for world_x in range(-half, half + 1):
        lx, ly0, _ = _world_to_local(config, world_x, -half, config.boundary_wall_z_min)
        _, ly1, _ = _world_to_local(config, world_x, half, config.boundary_wall_z_min)
        voxels[lx, ly0, z_min : z_max + 1] = BLOCK_STONE
        voxels[lx, ly1, z_min : z_max + 1] = BLOCK_STONE
    for world_y in range(-half, half + 1):
        lx0, ly, _ = _world_to_local(config, -half, world_y, config.boundary_wall_z_min)
        lx1, _, _ = _world_to_local(config, half, world_y, config.boundary_wall_z_min)
        voxels[lx0, ly, z_min : z_max + 1] = BLOCK_STONE
        voxels[lx1, ly, z_min : z_max + 1] = BLOCK_STONE


__all__ = [
    "Boad",
    "BoadBuild",
    "BoadConfig",
    "build_boad",
    "create_boad",
]
