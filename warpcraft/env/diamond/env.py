
from warpcraft.engine.execution_stream import create_on_execution_stream, on_execution_stream
from warpcraft.engine.world_selection import (
    DeviceWorldSelection, advance_reset_epoch_kernel,
    fill_world_rows, world_mask,
)
# Diamond environment: a survival-crafting benchmark for RL.
#
# Replicates the 12-milestone diamond progression from diamond_env (DreamerV3)
# inside the GPU-accelerated WarpCraft engine. The agent must gather resources,
# craft tools of increasing tier, and ultimately mine a diamond.
#
# Milestone chain:
#   log -> planks -> stick -> crafting_table -> wooden_pickaxe -> cobblestone
#   -> stone_pickaxe -> iron_ore -> furnace -> iron_ingot -> iron_pickaxe
#   -> diamond
#
# Public API:
#   create_diamond_env()  — factory that builds a ready-to-step environment;
#                           advance it with its own step() and render()


import dataclasses
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import torch
import warp as wp

import warpcraft.engine.runtime_api as engine
from warpcraft.engine.constants import (
    BLOCK_ACACIA_LEAVES,
    BLOCK_BIRCH_LEAVES,
    BLOCK_DARK_OAK_LEAVES,
    BLOCK_JUNGLE_LEAVES,
    BLOCK_LAVA,
    BLOCK_LEAVES,
    BLOCK_SPRUCE_LEAVES,
    BLOCK_WATER,
    SIMULATION_DT,
)
from warpcraft.engine.constants import BLOCK_SNOW_LAYER
from warpcraft.engine.material_tables import (
    MaterialTables,
    build_default_block_alpha_table,
    build_default_collision_solid_table,
    build_default_drawtype_table,
    build_default_face_color_table,
    build_default_gravity_affected_table,
    build_default_light_emission_table,
    build_default_liquid_drag_table,
    build_default_pushable_table,
    set_block_nodebox,
)
from warpcraft.engine.runtime_policy import MovementConfig, StartingInventory
from warpcraft.engine.runtime_packets import build_standard_step_inputs
from warpcraft.engine.source_world import SourceWorld

from warpcraft.env.diamond.kernels import (
    HEALTH_REWARD_SCALE,
    MAX_WORKSTATIONS,
    NUM_MILESTONES,
    build_recipe_table,
    step_diamond_cave_kernel,
)


from warpcraft.engine.worldgen_noise import WorldGenMode

DIAMOND_MAX_EPISODE_STEPS = 0
DIAMOND_ENV_NAME = "diamond"
DIAMOND_DAY_LENGTH_SECONDS = 400.0
DIAMOND_DAY_START_TIME = 0.25
DIAMOND_DAY_NIGHT_RENDER_INTERVAL = 8


def _diamond_collision_solid() -> np.ndarray:
    return build_default_collision_solid_table()


def _diamond_material_tables(use_minecraft_textures: bool = False) -> MaterialTables:
    from warpcraft.engine.default_textures import merge_env_texture_tables_rgba

    if use_minecraft_textures:
        from warpcraft.env.diamond.mc_textures import build_minecraft_texture_tables, build_minecraft_xcross_tables
        from warpcraft.resources.asset_directory import resolve_asset_directory

        asset_directory = resolve_asset_directory()
        diamond_atlas, diamond_face_tex = build_minecraft_texture_tables(asset_directory)
        diamond_xcross_atlas, diamond_xcross_index = build_minecraft_xcross_tables(asset_directory)
    else:
        from warpcraft.env.diamond.textures import build_diamond_texture_tables, build_diamond_xcross_tables

        diamond_atlas, diamond_face_tex = build_diamond_texture_tables()
        diamond_xcross_atlas, diamond_xcross_index = build_diamond_xcross_tables()

    atlas_rgba, face_tex, xcross_atlas, xcross_index = merge_env_texture_tables_rgba(
        diamond_atlas, diamond_face_tex, diamond_xcross_atlas, diamond_xcross_index,
    )

    liquid_drag = build_default_liquid_drag_table()
    liquid_drag[BLOCK_WATER] = 20.0
    liquid_drag[BLOCK_LAVA] = 20.0

    tables = MaterialTables(
        face_colors=build_default_face_color_table(),
        collision_solid=_diamond_collision_solid(),
        pushable=build_default_pushable_table(),
        gravity_affected=build_default_gravity_affected_table(),
        texture_atlas_rgba=np.ascontiguousarray(atlas_rgba),
        face_texture_index=face_tex,
        drawtype=build_default_drawtype_table(),
        xcross_texture_atlas_rgba=np.ascontiguousarray(xcross_atlas),
        xcross_texture_index=xcross_index,
        light_emission=build_default_light_emission_table(),
        block_alpha=build_default_block_alpha_table(),
        liquid_drag=liquid_drag,
    )

    set_block_nodebox(
        tables,
        BLOCK_SNOW_LAYER,
        aabb_min=(0.0, 0.0, 0.0),
        aabb_max=(1.0, 1.0, 0.25),
    )

    return tables


def _launch_diamond_mob_shift(world) -> None:
    world._mob_runtime.shift_for_window_slide()


class DiamondEnvironment(engine.Environment):
    def __init__(
        self,
        *,
        source_world: SourceWorld,
        day_length_seconds: float = DIAMOND_DAY_LENGTH_SECONDS,
        day_start_time: float = DIAMOND_DAY_START_TIME,
        day_night_render_interval: int = DIAMOND_DAY_NIGHT_RENDER_INTERVAL,
        cave_light_radius: int = 15,
        cave_light_ambient_floor: float = 0.08,
        sky_light_recompute_interval: int = 1,
        spawn_xy_jitter_radius: int = 384,
        enable_cave_lighting: bool = True,
        passive_mob_source: str = "gpu",
        enable_sky_render: bool = True,
        health_reward_scale: float = HEALTH_REWARD_SCALE,
        **world_kwargs,
    ) -> None:
        if spawn_xy_jitter_radius < 0:
            raise ValueError("spawn_xy_jitter_radius must be >= 0")
        self._passive_mob_source = str(passive_mob_source)
        # Reward per unit of health gained or lost in a step; trainers set 0
        # to reward milestones only.
        self.health_reward_scale = float(health_reward_scale)
        self.spawn_jitter_radius = int(spawn_xy_jitter_radius)
        self.enable_cave_lighting = bool(enable_cave_lighting)
        self.enable_sky_render = bool(enable_sky_render)
        if sky_light_recompute_interval < 1:
            raise ValueError("sky_light_recompute_interval must be >= 1")
        self.sky_light_recompute_interval = int(sky_light_recompute_interval)
        self.spawn_z_offset = int(source_world.voxels.shape[2])
        self.spawn_search_from_top = 1
        # Device terrain streaming and device passive-mob seeding. The factory
        # turns them on once the generator parameters are attached; hooks that
        # run while the runtime is constructed see them off.
        self._streaming_gen_enabled = False
        self._gpu_mob_seeding_enabled = False
        super().__init__(source_world=source_world, **world_kwargs)
        N = self.num_worlds
        dev = self.torch_device
        self.sky_reset_selection = DeviceWorldSelection.allocate(self.num_worlds, self.torch_device)
        self.sky_full_selection = DeviceWorldSelection.allocate(self.num_worlds, self.torch_device)
        self.sky_small_selection = DeviceWorldSelection.allocate(self.num_worlds, self.torch_device)
        self.milestones = torch.zeros((N, NUM_MILESTONES), dtype=torch.uint8, device=dev)
        self.recipes = torch.tensor(build_recipe_table(), dtype=torch.int32, device=dev)
        self.workstations = torch.zeros((N, MAX_WORKSTATIONS, 4), dtype=torch.int32, device=dev)
        self.workstations_count = torch.zeros((N,), dtype=torch.int32, device=dev)
        self._cached_milestones_wp = wp.from_torch(self.milestones)
        self._cached_recipes_wp = wp.from_torch(self.recipes)
        self._cached_workstations_wp = wp.from_torch(self.workstations)
        self._cached_workstations_count_wp = wp.from_torch(self.workstations_count)
        self._cached_step_inputs = build_standard_step_inputs(self)

        if cave_light_radius < 0 or cave_light_radius > 15:
            raise ValueError("cave_light_radius must be in [0, 15]")
        self.step_kernel = step_diamond_cave_kernel
        self.cave_light_radius = int(cave_light_radius)
        self.cave_light_ambient_floor = float(cave_light_ambient_floor)
        self.cave_light_gamma = 1.0
        self.sky_top_z = None
        self._sky_top_z_wp = None
        self.sky_light_level = None
        self._sky_light_level_wp = None
        self._sky_light_dirty_mask = None
        self._sky_light_dirty_mask_wp = None
        self._sky_edit_radius = None
        self._sky_edit_radius_wp = None
        self._any_sky_light_dirty = True

        # Sky light is read and written through the window's page ring, which
        # maps window cells onto the voxel storage, halo included; the sky
        # arrays take the storage's shape so every mapped cell exists.
        storage_shape = tuple(self.world.voxels.shape)
        self.sky_top_z = torch.full(storage_shape[:3], -1, dtype=torch.int32, device=dev)
        self._sky_top_z_wp = wp.from_torch(self.sky_top_z, dtype=wp.int32)
        self._sky_lit_min_z = torch.zeros(storage_shape[:3], dtype=torch.int32, device=dev)
        self._sky_lit_min_z_wp = wp.from_torch(self._sky_lit_min_z, dtype=wp.int32)
        self.sky_light_level = torch.zeros(storage_shape, dtype=torch.uint8, device=dev)
        self._sky_light_level_wp = wp.from_torch(self.sky_light_level, dtype=wp.uint8)
        from warpcraft.engine.light_propagation import SkySlideSweepRange
        self._sky_slide_sweep = SkySlideSweepRange()
        self._sky_slide_sweep.z_low = wp.zeros(N, dtype=wp.int32, device=self.device)
        self._sky_slide_sweep.z_high = wp.zeros(N, dtype=wp.int32, device=self.device)
        self._sky_slide_selected_worlds = wp.zeros(N, dtype=wp.int32, device=self.device)
        self._sky_light_dirty_mask = torch.ones(N, dtype=torch.uint8, device=dev)
        self._sky_light_dirty_mask_wp = wp.from_torch(self._sky_light_dirty_mask, dtype=wp.uint8)
        # A pending sky edit is recorded at its world cell and placed in the
        # window only when its sweep runs: creeper blasts are swept on the next
        # step, and sky_light_recompute_interval can defer edits further, so a
        # slide or recenter may come in between.
        self._sky_edit_world_xyz = torch.zeros((N, 3), dtype=torch.int32, device=dev)
        self._sky_edit_world_xyz_wp = wp.from_torch(self._sky_edit_world_xyz, dtype=wp.int32)
        self._sky_edit_local_xyz_wp = wp.zeros((N, 3), dtype=wp.int32, device=self.device)
        self._sky_edit_radius = torch.full((N,), self.cave_light_radius, dtype=torch.int32, device=dev)
        self._sky_edit_radius_wp = wp.from_torch(self._sky_edit_radius, dtype=wp.int32)
        self._sky_z_base = self._compute_sky_propagation_floor()

        from warpcraft.engine.fluid_pipeline import FluidFloodState
        self.fluid_flood = FluidFloodState.allocate(num_worlds=self.num_worlds,window_z=self.window_z,device=self.torch_device)


        self.max_light_emission = 10
        from warpcraft.engine.light_state import PointLightState
        self.point_light = PointLightState.allocate(
            storage_shape=tuple(self.world.voxels.shape), device=self.torch_device,
        )


        if day_length_seconds <= 0.0:
            raise ValueError("day_length_seconds must be > 0")
        if day_night_render_interval < 1:
            raise ValueError("day_night_render_interval must be >= 1")
        self.day_length_steps = int(day_length_seconds / SIMULATION_DT)
        self.day_start_time = float(day_start_time)
        self.day_night_render_interval = int(day_night_render_interval)
        self.time_of_day = torch.full((N,), self.day_start_time, dtype=torch.float32, device=dev)
        self._time_of_day_wp = wp.from_torch(self.time_of_day, dtype=wp.float32)

        from warpcraft.env.diamond.mob_catalog import DIAMOND_MOB_CATALOG
        from warpcraft.env.diamond.mob_runtime import DiamondMobRuntime
        self._mob_runtime = DiamondMobRuntime(
            self, catalog=DIAMOND_MOB_CATALOG, passive_source=self._passive_mob_source)

        from warpcraft.engine.system_list import System
        self.systems = [
            System(
                name="step",
                launch=engine.launch_step_kernel,
                reads=("world_storage", "block_rules", "player_state", "milestones", "workstations"),
                writes=("world_storage", "player_state", "episode_state", "milestones", "workstations"),
            ),
            System(
                name="mob_shift",
                launch=_launch_diamond_mob_shift,
                reads=("sliding_window",),
                writes=("mob_state",),
            ),
        ]
        self.use_graph_capture = True

        self.reset()

    def initialize_env_state(self) -> dict[str, str]:
        return {"env": self.env_name}

    # Diamond's step inputs also pass its clock, cave light radius and health
    # reward scale by value; the web viewer shortens the day live.
    def step_graph_settings(self) -> tuple:
        return (*super().step_graph_settings(), int(self.day_length_steps), int(self.day_night_render_interval),
                int(self.cave_light_radius), float(self.health_reward_scale))

    def step_kernel_inputs(self) -> list[object]:
        from warpcraft.engine.kernel_components import make_movement_params

        context = self._cached_step_inputs
        from .kernels import (
            DiamondCraftingInputs,
            DiamondClockInputs,
            DiamondLightingInputs,
        )

        crafting = DiamondCraftingInputs()
        crafting.milestones = self._cached_milestones_wp
        crafting.workstations = self._cached_workstations_wp
        crafting.workstations_count = self._cached_workstations_count_wp
        crafting.recipes = self._cached_recipes_wp

        clock = DiamondClockInputs()
        clock.time_of_day = self._time_of_day_wp
        clock.day_length_steps = self.day_length_steps
        clock.day_night_render_interval = self.day_night_render_interval

        lighting = DiamondLightingInputs()
        lighting.sky_top_z = self._sky_top_z_wp
        lighting.sky_light_level = self._sky_light_level_wp
        lighting.light_dirty_mask = self.point_light.dirty_wp
        lighting.sky_light_dirty_mask = self._sky_light_dirty_mask_wp
        lighting.sky_edit_world_xyz = self._sky_edit_world_xyz_wp
        lighting.sky_edit_radius = self._sky_edit_radius_wp
        lighting.cave_light_radius = self.cave_light_radius

        flood = self.fluid_flood.requests

        inputs = [
            context.world_storage,
            context.block_rules,
            context.episode_state,
            context.player_state,
            context.sliding_window,
            context.world_layout,
            make_movement_params(self.movement),
            crafting,
            self.max_episode_steps,
            clock,
            lighting,
            flood,
            self.health_reward_scale,
        ]
        return inputs

    def after_step_systems(self) -> None:
        from warpcraft.engine.fluid_pipeline import run_fluid_flood
        run_fluid_flood(self, self.fluid_flood, self._cached_step_inputs)
        self._update_simulation_sky_light()
        self._mob_runtime.maintain_mobs()
        health_before_mobs = self.player.health.clone()
        self._mob_runtime.step()
        self._mob_runtime.spawn_despawn_hostiles()
        self.episode.reward.add_((self.player.health - health_before_mobs) * self.health_reward_scale)


    @on_execution_stream
    def reset_pending_worlds(self):
        reset_idx = self.collect_pending_reset_world_indices()
        selection = self.reset_selection
        for target in (self.milestones, self.workstations, self.workstations_count):
            fill_world_rows(target, selection.mask, 0)
        self.point_light.dirty.masked_fill_(selection.mask, 1)
        self.point_light.needs_update = True
        if self._sky_light_dirty_mask is not None:
            self._sky_light_dirty_mask.masked_fill_(selection.mask, 1)
            self._any_sky_light_dirty = True
        self.time_of_day.masked_fill_(selection.mask, self.day_start_time)
        def rebuild():
            if self._streaming_gen_enabled:
                self._reset_basic_worlds_streaming(reset_idx)
            else:
                engine.reset_basic_worlds(self)
            if self._gpu_mob_seeding_enabled:
                self._mob_runtime.seed_passive_homes_streaming(reset_idx)
            self._mob_runtime.seed_pending(reset_idx)

        selection.launch(rebuild)
        self._recompute_cave_sky_for_worlds(reset_idx)

    def render_overlay(self, dirty_worlds) -> None:
        self._mob_runtime.render_overlay(dirty_worlds)

    def before_step_systems(self) -> None:
        super().before_step_systems()
        self.point_light.needs_update = True
        self._any_sky_light_dirty = True

    def source_render_policy(self):
        return None

    def after_window_recenter(self, world_indices) -> None:
        self._mob_runtime.shift_for_window_slide()
        indices = world_indices.to(torch.int32)
        self._recompute_cave_sky_for_worlds(indices)
        if self._gpu_mob_seeding_enabled:
            self._mob_runtime.slide_seed_passive_homes_streaming(indices, wp.from_torch(indices, dtype=wp.int32))
        self._mob_runtime.maintain_mobs()

    def _compute_sky_propagation_floor(self) -> int:
        from warpcraft.engine.light_propagation import MAX_SKY_LIGHT

        collision_solid = wp.to_torch(self.bindings.materials.collision_solid).to(torch.bool)
        z0 = int(self.source_window_z_start)
        band = self.world.source_world[:, :, z0 : z0 + self.window_z].to(torch.long)
        solid = collision_solid[band]
        flipped = torch.flip(solid, dims=[2])
        has_solid = flipped.any(dim=2)
        topmost_from_bottom = flipped.to(torch.uint8).argmax(dim=2)
        topmost = torch.where(
            has_solid,
            (self.window_z - 1) - topmost_from_bottom.to(torch.int64),
            torch.full_like(topmost_from_bottom, -1, dtype=torch.int64),
        )
        min_topmost = int(topmost.min().item())
        return max(0, min_topmost - MAX_SKY_LIGHT)

    def _recompute_cave_sky_for_worlds(self, world_indices: torch.Tensor) -> None:
        from warpcraft.engine.grid_types import make_grid_shape, make_window_voxel_view
        from warpcraft.engine.light_propagation import recompute_sky_top_dirty_worlds_kernel

        selection = self.sky_reset_selection
        selection.select(world_mask(world_indices, self.num_worlds))
        context = self._cached_step_inputs
        window = make_window_voxel_view(voxels=self.bindings.world.voxels,
            sliding_enabled=self.bindings.sliding.sliding_enabled,
            ring_base_px=self.bindings.sliding.ring_base_px,
            ring_base_py=self.bindings.sliding.ring_base_py)
        shape = make_grid_shape(self.window_x, self.window_y, self.window_z)

        def rebuild():
            cells = self.light_cells
            cells.select(selection.indices_wp)
            cells.launch(
                recompute_sky_top_dirty_worlds_kernel,
                (self.window_x, self.window_y, 1),
                [context.world_storage, context.block_rules,
                 context.sliding_window, context.world_layout, self._sky_top_z_wp],
            )
            self._full_recompute_sky_light(selection.indices_wp, self.num_worlds, window, shape, already_selected=True)

        selection.launch(rebuild)
        if self._sky_light_dirty_mask is not None:
            self._sky_light_dirty_mask.masked_fill_(selection.mask, 0)

    def _prepare_and_fill_streaming_reset(self, world_indices_wp, storage, sliding, geometry) -> None:
        from .world_gen_batched import (
            _DIAMOND_FILL_Z_TILE,
            _RAW_HALO_PY,
            _TREE_HALO_PY,
            _tree_record_cell_dim,
            blend_diamond_heightmap_reset_kernel,
            compute_diamond_raw_columns_reset_kernel,
            diamond_reset_fill_kernel,
            diamond_tree_record_reset_kernel,
        )

        scratch = self._gen_scratch
        cells = self._tree_record_cells
        cells.select(world_indices_wp)
        rwx = self.window_x + 2 * _RAW_HALO_PY
        rwy = self.window_y + 2 * _RAW_HALO_PY
        hwx = self.window_x + 2 * _TREE_HALO_PY
        hwy = self.window_y + 2 * _TREE_HALO_PY
        water_level = int(self._gen_base_height - self._gen_amplitude * 0.5)
        cells.launch(compute_diamond_raw_columns_reset_kernel, (rwx, rwy, 1), [
            sliding, self._gen_seed_mix_wp, self._gen_base_height, self._gen_amplitude,
            self._gen_biome_tables, scratch,
        ])
        cells.launch(blend_diamond_heightmap_reset_kernel, (hwx, hwy, 1), [
            int(self._gen_max_surface_z), scratch,
        ])
        ncx, ncy = _tree_record_cell_dim(hwx, hwy)
        cells.launch(diamond_tree_record_reset_kernel, (ncx, ncy, 1), [
            sliding, self._gen_seed_mix_wp, water_level, self._gen_biome_tables, scratch,
        ])
        cells.launch(diamond_reset_fill_kernel, (self.window_x, self.window_y, _DIAMOND_FILL_Z_TILE), [
            storage, sliding, geometry, self._gen_seed_mix_wp, water_level,
            self._gen_biome_tables, scratch,
        ])

    def _prepare_and_fill_streaming_slide(self, world_indices_wp, axis: int, storage, sliding, geometry) -> None:
        from warpcraft.engine.raycast_dda import AXIS_X
        from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
        from .world_gen_batched import (
            _DIAMOND_FILL_Z_TILE,
            _RAW_HALO_PY,
            _TREE_HALO_PY,
            _tree_record_cell_dim,
            blend_diamond_heightmap_slide_kernel,
            compute_diamond_raw_columns_slide_kernel,
            diamond_slide_refill_kernel,
            diamond_tree_record_slide_kernel,
        )

        scratch = self._gen_scratch
        cells = self._tree_record_cells
        cells.select(world_indices_wp)
        if axis == AXIS_X:
            slab_x, slab_y = WINDOW_PAGE_SIZE_XY, self.window_y
        else:
            slab_x, slab_y = self.window_x, WINDOW_PAGE_SIZE_XY
        raw_x, raw_y = slab_x + 2 * _RAW_HALO_PY, slab_y + 2 * _RAW_HALO_PY
        span_x, span_y = slab_x + 2 * _TREE_HALO_PY, slab_y + 2 * _TREE_HALO_PY
        water_level = int(self._gen_base_height - self._gen_amplitude * 0.5)
        cells.launch(compute_diamond_raw_columns_slide_kernel, (raw_x, raw_y, 1), [
            sliding, geometry, int(axis), self._gen_seed_mix_wp,
            self._gen_base_height, self._gen_amplitude, self._gen_biome_tables, scratch,
        ])
        cells.launch(blend_diamond_heightmap_slide_kernel, (span_x, span_y, 1), [
            sliding, geometry, int(axis), int(self._gen_max_surface_z), scratch,
        ])
        ncx, ncy = _tree_record_cell_dim(span_x, span_y)
        cells.launch(diamond_tree_record_slide_kernel, (ncx, ncy, 1), [
            sliding, geometry, int(axis), int(span_x), int(span_y),
            self._gen_seed_mix_wp, water_level, self._gen_biome_tables, scratch,
        ])
        cells.launch(diamond_slide_refill_kernel, (slab_x, slab_y, _DIAMOND_FILL_Z_TILE), [
            storage, sliding, geometry, int(axis), self._gen_seed_mix_wp,
            water_level, self._gen_biome_tables, scratch,
        ])

    def _reset_basic_worlds_streaming(self, reset_world_indices: torch.Tensor) -> None:
        from warpcraft.engine.reset_kernels import parallel_reset_hash_clear_kernel
        from warpcraft.engine.runtime_kernels import (
            maybe_reset_finalize_kernel,
            maybe_reset_prep_kernel,
        )
        from warpcraft.engine.runtime_packets import build_standard_reset_inputs
        from warpcraft.env.diamond.world_gen_batched import diamond_reseed_kernel

        context = build_standard_reset_inputs(self)
        num_worlds = int(self.num_worlds)
        hash_capacity = int(self.edit_hash_capacity)

        engine.advance_spawn_jitter_seed(self)
        wp.launch(
            maybe_reset_prep_kernel, dim=num_worlds,
            inputs=[context.world_storage, context.episode_state,
                    context.sliding_window, context.world_layout, context.reset_policy],
            device=self.device,
        )
        if hash_capacity > 0:
            wp.launch(
                parallel_reset_hash_clear_kernel, dim=(num_worlds, hash_capacity),
                inputs=[context.world_storage.edits, context.episode_state, context.reset_policy],
                device=self.device,
            )

        k = reset_world_indices.numel()
        if k > 0:
            widx = wp.from_torch(
                torch.as_tensor(reset_world_indices, dtype=torch.int32, device=self.torch_device),
                dtype=wp.int32)
            if self._seed_mode == WorldGenMode.RANDOM:
                wp.launch(advance_reset_epoch_kernel, dim=1,
                          inputs=[self.reset_selection.any_selected, wp.from_torch(self._gen_reset_count)],
                          device=self.device)
                wp.launch(
                    diamond_reseed_kernel, dim=k,
                    inputs=[widx, int(self._gen_world_seed), wp.from_torch(self._gen_reset_count),
                            self._gen_seed_mix_wp],
                    device=self.device,
                )
            self._prepare_and_fill_streaming_reset(
                widx, context.world_storage, context.sliding_window, context.world_layout)

        wp.launch(
            maybe_reset_finalize_kernel, dim=num_worlds,
            inputs=[context.world_storage, context.block_rules, context.episode_state,
                    context.player_state, context.sliding_window, context.world_layout,
                    context.reset_policy],
            device=self.device,
        )


    def _stream_fill_windows_at_current_origin(self, world_indices) -> None:
        from warpcraft.engine.runtime_packets import build_standard_reset_inputs

        idx = torch.as_tensor(world_indices, dtype=torch.int32, device=self.torch_device)
        if idx.numel() == 0:
            return

        context = build_standard_reset_inputs(self)
        widx = wp.from_torch(idx, dtype=wp.int32)
        self._prepare_and_fill_streaming_reset(
            widx, context.world_storage, context.sliding_window, context.world_layout)
        self._recompute_cave_sky_for_worlds(idx)

    def after_window_refill(self, request) -> None:
        axis = request.axis
        shifted_indices, shifted_wp = request.world_indices, request.world_indices_wp
        storage, sliding, geometry = request.storage, request.sliding, request.geometry
        if shifted_indices.numel() == 0:
            return
        from warpcraft.engine.raycast_dda import AXIS_X
        from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY

        if self._streaming_gen_enabled:
            self._prepare_and_fill_streaming_slide(shifted_wp, axis, storage, sliding, geometry)

        if self._gpu_mob_seeding_enabled:
            self._mob_runtime.slide_seed_passive_homes_streaming(shifted_indices, shifted_wp, axis=int(axis))
        # The point light is composited with cave lighting on or off. Without
        # this update, lava that scrolled in stayed dark and the light of lava
        # that scrolled out stayed on the cells that replaced it.
        from warpcraft.engine.light_state import update_point_light_after_slide
        update_point_light_after_slide(self, request)
        if not self.enable_cave_lighting:
            return
        from warpcraft.engine.light_propagation import (
            recompute_sky_top_for_refill_kernel,
            select_worlds_by_cross_slide_kernel,
        )

        cells = self.light_cells
        if axis == AXIS_X:
            sky_shape = (WINDOW_PAGE_SIZE_XY, self.window_y, 1)
        else:
            sky_shape = (self.window_x, WINDOW_PAGE_SIZE_XY, 1)
        cells.select(shifted_wp)
        cells.launch(
            recompute_sky_top_for_refill_kernel,
            sky_shape,
            [
                storage,
                self._cached_step_inputs.block_rules,
                sliding,
                geometry,
                int(axis),
                self._sky_top_z_wp,
            ],
        )

        selected = self._sky_slide_selected_worlds
        if axis == AXIS_X:
            # Worlds also sliding along y sweep this box in the y pass.
            wp.launch(select_worlds_by_cross_slide_kernel, dim=int(shifted_wp.shape[0]),
                      inputs=[shifted_wp, sliding, int(axis), 0, selected], device=self.device)
            cells.select(selected[:int(shifted_wp.shape[0])])
            self._seed_sky_slide_page(cells, AXIS_X, sliding, geometry)
            self._sweep_sky_slide_box(cells, AXIS_X, sliding, geometry)
        else:
            wp.launch(select_worlds_by_cross_slide_kernel, dim=int(shifted_wp.shape[0]),
                      inputs=[shifted_wp, sliding, int(axis), 1, selected], device=self.device)
            cells.select(selected[:int(shifted_wp.shape[0])])
            self._seed_sky_slide_page(cells, axis, sliding, geometry)
            self._seed_sky_slide_page(cells, AXIS_X, sliding, geometry)
            self._sweep_sky_slide_box(cells, AXIS_X, sliding, geometry)
            cells.select(shifted_wp)
            self._seed_sky_slide_page(cells, axis, sliding, geometry)
            self._sweep_sky_slide_box(cells, axis, sliding, geometry)
        # The sky dirty flag stays set: a block broken or placed on this step
        # still needs its edit sweep, which runs after the refills, in the
        # window's new frame. Clearing it here dropped that update.

    def _sky_window_and_shape(self):
        from warpcraft.engine.grid_types import make_grid_shape, make_window_voxel_view
        window = make_window_voxel_view(
            voxels=self.bindings.world.voxels,
            sliding_enabled=self.bindings.sliding.sliding_enabled,
            ring_base_px=self.bindings.sliding.ring_base_px,
            ring_base_py=self.bindings.sliding.ring_base_py,
        )
        return window, make_grid_shape(self.window_x, self.window_y, self.window_z)

    # Reset the new page's sky light to its seeds: full light above each
    # column's top solid cell, none below.
    def _seed_sky_slide_page(self, cells, axis: int, sliding, geometry) -> None:
        from warpcraft.engine.light_propagation import (
            LIGHT_UPDATE_HEIGHT_TILE,
            seed_sky_light_slab_dirty_worlds_kernel,
        )
        from warpcraft.engine.raycast_dda import AXIS_X
        from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
        window, shape = self._sky_window_and_shape()
        height_tile = min(self.window_z, LIGHT_UPDATE_HEIGHT_TILE)
        if axis == AXIS_X:
            seed_dim = (WINDOW_PAGE_SIZE_XY, self.window_y, height_tile)
        else:
            seed_dim = (self.window_x, WINDOW_PAGE_SIZE_XY, height_tile)
        cells.launch(
            seed_sky_light_slab_dirty_worlds_kernel,
            seed_dim,
            [
                sliding, geometry, int(axis),
                int(WINDOW_PAGE_SIZE_XY),
                window, shape, self._sky_top_z_wp, self.bindings.materials.collision_solid,
                self._sky_light_level_wp,
            ],
        )

    # Sweep sky light over the new page and the MAX_SKY_LIGHT interior cells
    # beside it, within the levels the slide can change, using an in-place
    # column-tiled wavefront.
    def _sweep_sky_slide_box(self, cells, axis: int, sliding, geometry) -> None:
        from warpcraft.engine.light_propagation import (
            LIGHT_UPDATE_HEIGHT_TILE,
            MAX_SKY_LIGHT,
            SKY_UPDATE_FLOOD,
            SKY_UPDATE_SHADE,
            SKY_UPDATE_SLIDE_PREP,
            reset_sky_slide_sweep_range_kernel,
            update_sky_slide_band_kernel,
            widen_sky_slide_sweep_range_kernel,
        )
        from warpcraft.engine.raycast_dda import AXIS_X
        from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
        window, shape = self._sky_window_and_shape()
        collision_solid_wp = self.bindings.materials.collision_solid
        height_tile = min(self.window_z, LIGHT_UPDATE_HEIGHT_TILE)
        if axis == AXIS_X:
            box_w = min(self.window_x, WINDOW_PAGE_SIZE_XY + MAX_SKY_LIGHT)
            border_w = min(self.window_x, WINDOW_PAGE_SIZE_XY + MAX_SKY_LIGHT + 1)
            col_dim = (box_w, self.window_y, 1)
            band_dim = (box_w, self.window_y, height_tile)
            border_dim = (border_w, self.window_y, height_tile)
        else:
            box_h = min(self.window_y, WINDOW_PAGE_SIZE_XY + MAX_SKY_LIGHT)
            border_h = min(self.window_y, WINDOW_PAGE_SIZE_XY + MAX_SKY_LIGHT + 1)
            col_dim = (self.window_x, box_h, 1)
            band_dim = (self.window_x, box_h, height_tile)
            border_dim = (self.window_x, border_h, height_tile)
        sweep = self._sky_slide_sweep
        cells.launch(reset_sky_slide_sweep_range_kernel, (1, 1, 1), [shape, sweep])
        cells.launch(
            widen_sky_slide_sweep_range_kernel,
            col_dim,
            [
                sliding, geometry, int(axis), int(WINDOW_PAGE_SIZE_XY), int(MAX_SKY_LIGHT),
                window, shape, self._sky_top_z_wp, self._sky_light_level_wp, sweep,
                self._sky_lit_min_z_wp,
            ],
        )

        def launch(stage: int, level: int = 0, launch_dim=band_dim) -> None:
            cells.launch(
                update_sky_slide_band_kernel,
                launch_dim,
                [
                    sliding, geometry, int(axis), int(WINDOW_PAGE_SIZE_XY), int(MAX_SKY_LIGHT),
                    stage, level, sweep, window, shape,
                    self._sky_top_z_wp, collision_solid_wp, self._sky_light_level_wp,
                    self._sky_lit_min_z_wp,
                ],
            )

        launch(SKY_UPDATE_SLIDE_PREP)
        for level in range(MAX_SKY_LIGHT, 1, -1):
            launch(SKY_UPDATE_FLOOD, level)
        launch(SKY_UPDATE_SHADE, 0, border_dim)

    def _full_recompute_sky_light(
        self, world_indices_wp, num_worlds: int, window, shape, *, already_selected: bool = False,
    ) -> None:
        from warpcraft.engine.light_propagation import (
            LIGHT_UPDATE_HEIGHT_TILE,
            MAX_SKY_LIGHT,
            SKY_UPDATE_FLOOD,
            SKY_UPDATE_SEED,
            SKY_UPDATE_SHADE,
            update_full_sky_light_kernel,
        )
        if num_worlds == 0:
            return
        collision_solid_wp = self.bindings.materials.collision_solid
        cells = self.light_cells
        if not already_selected:
            cells.select(world_indices_wp)
        tile_shape = (self.window_x, self.window_y, min(self.window_z, LIGHT_UPDATE_HEIGHT_TILE))

        def launch(stage: int, level: int = 0) -> None:
            cells.launch(
                update_full_sky_light_kernel,
                tile_shape,
                [stage, level, window, shape, self._sky_top_z_wp, collision_solid_wp, self._sky_light_level_wp, self._sky_lit_min_z_wp],
            )

        launch(SKY_UPDATE_SEED)
        for level in range(MAX_SKY_LIGHT, 1, -1):
            launch(SKY_UPDATE_FLOOD, level)
        launch(SKY_UPDATE_SHADE)

    def _propagate_sky_light_for_radius(
        self,
        window,
        shape,
        light_indices: torch.Tensor,
        radius: int,
    ) -> None:
        if light_indices.numel() == 0:
            return
        from warpcraft.engine.light_propagation import (
            LIGHT_UPDATE_HEIGHT_TILE,
            MAX_SKY_LIGHT,
            SKY_UPDATE_FLOOD,
            SKY_UPDATE_SEED,
            SKY_UPDATE_SHADE,
            sky_edit_world_to_window_kernel,
            update_sky_local_box_kernel,
        )

        light_indices_wp = wp.from_torch(light_indices, dtype=wp.int32)
        collision_solid_wp = self.bindings.materials.collision_solid
        wp.launch(sky_edit_world_to_window_kernel, dim=int(light_indices.numel()),
                  inputs=[light_indices_wp, self._cached_step_inputs.sliding_window,
                          self._cached_step_inputs.world_layout, self._sky_edit_world_xyz_wp,
                          self._sky_edit_local_xyz_wp], device=self.device)
        box = 2 * int(radius) + 1
        border_box = box + 2
        height_tile = min(self.window_z, LIGHT_UPDATE_HEIGHT_TILE)
        cells = self.light_cells
        cells.select(light_indices_wp)

        def launch(stage: int, level: int = 0, span: int = box) -> None:
            cells.launch(
                update_sky_local_box_kernel,
                (span, span, min(span, height_tile)),
                [
                    self._sky_edit_local_xyz_wp, int(radius), stage, level,
                    window, shape, self._sky_top_z_wp, collision_solid_wp, self._sky_light_level_wp,
                ],
            )

        launch(SKY_UPDATE_SEED)
        for level in range(MAX_SKY_LIGHT, 1, -1):
            launch(SKY_UPDATE_FLOOD, level)
        launch(SKY_UPDATE_SHADE, 0, border_box)

    def _propagate_sky_light(self, window, shape, dirty_worlds: torch.Tensor, dirty_worlds_wp, *, all_worlds: bool = False) -> None:
        from warpcraft.engine.light_propagation import MAX_SKY_LIGHT, CAVE_LIGHT_SMALL_EDIT_RADIUS
        if all_worlds:
            mask = self._sky_light_dirty_mask != 0
        else:
            mask = (self._sky_light_dirty_mask != 0) & world_mask(dirty_worlds, self.num_worlds)
        small = self._sky_edit_radius <= CAVE_LIGHT_SMALL_EDIT_RADIUS
        for selection, selected, radius in (
            (self.sky_full_selection, mask & ~small, MAX_SKY_LIGHT),
            (self.sky_small_selection, mask & small, CAVE_LIGHT_SMALL_EDIT_RADIUS),
        ):
            selection.select(selected)
            selection.launch(lambda selection=selection, radius=radius:
                self._propagate_sky_light_for_radius(window, shape, selection.indices, radius))
        self._sky_light_dirty_mask.masked_fill_(mask, 0)

    def _update_simulation_sky_light(self) -> None:
        if not self.enable_cave_lighting:
            return
        from warpcraft.engine.grid_types import make_grid_shape, make_window_voxel_view
        all_worlds = self.sky_light_recompute_interval == 1
        if all_worlds:
            indices = self.all_world_indices
        else:
            indices = torch.where(
                self.player.step_count.remainder(self.sky_light_recompute_interval) == 0,
                self.all_world_indices, -1)
        window = make_window_voxel_view(voxels=self.bindings.world.voxels,
            sliding_enabled=self.bindings.sliding.sliding_enabled,
            ring_base_px=self.bindings.sliding.ring_base_px, ring_base_py=self.bindings.sliding.ring_base_py)
        self._propagate_sky_light(window, make_grid_shape(self.window_x, self.window_y, self.window_z),
                                  indices, wp.from_torch(indices, dtype=wp.int32), all_worlds=all_worlds)

    # Content edited from outside the simulation (edit_voxels, permanent edits
    # replayed after a reset) can change any cells and records no edit
    # position, so those worlds' sky light is recomputed whole, column tops
    # included. Flagging them for the edit sweep re-lit a box around the last
    # gameplay edit with stale tops and left the edited cells unlit.
    def invalidate_env_light(self, world_mask: torch.Tensor) -> None:
        if self._sky_light_dirty_mask is None:
            return
        indices = torch.arange(self.num_worlds, dtype=torch.int32, device=world_mask.device)
        self._recompute_cave_sky_for_worlds(torch.where(world_mask, indices, -1))

    def apply_cave_lighting(self, window, shape, frame, dirty_worlds: torch.Tensor, dirty_worlds_wp, update_light: bool) -> None:
        from warpcraft.engine.light_propagation import apply_cave_light_kernel

        inputs = [
            frame,
            window,
            shape,
            self.bindings.materials.collision_solid,
            self._sky_top_z_wp,
            self._sky_light_level_wp,
            self.cave_light_ambient_floor,
            self._time_of_day_wp,
            float(self.cave_light_gamma),
        ]
        wp.launch(
            apply_cave_light_kernel,
            dim=(int(dirty_worlds.numel()), self.render_height, self.render_width),
            inputs=[dirty_worlds_wp, *inputs],
            device=self.device,
            block_dim=256,
        )

    def apply_sky_render(self, camera, frame, time_of_day_wp, dirty_worlds: torch.Tensor, dirty_worlds_wp) -> None:
        if not self.enable_sky_render:
            return
        from warpcraft.env.diamond.sky_kernels import apply_diamond_sky_kernel

        wp.launch(
            apply_diamond_sky_kernel,
            dim=(int(dirty_worlds.numel()), self.render_height, self.render_width),
            inputs=[
                dirty_worlds_wp,
                camera,
                frame,
                time_of_day_wp,
                self.render_width,
                self.render_height,
                self.camera_plane_w,
                self.camera_plane_h,
            ],
            device=self.device,
            block_dim=256,
        )

    def close(self) -> None:
        super().close()


_DIAMOND_DEDICATED_MOVEMENT_ARGS = frozenset({"move_speed", "look_delta_deg", "pitch_max_deg", "auto_step_height"})


@create_on_execution_stream
def create_diamond_env(
    *,
    world_seed: int | None = None,
    world_size: tuple[int, int, int] = (1024, 1024, 256),
    world_shape: tuple[int, int, int] = (64, 64, 256),
    max_episode_steps: int = DIAMOND_MAX_EPISODE_STEPS,
    pitch_max_deg: float | None = None,
    move_speed: float | None = None,
    look_delta_deg: float | None = None,
    auto_step_height: float = 1.0,
    day_length_seconds: float = DIAMOND_DAY_LENGTH_SECONDS,
    day_start_time: float = DIAMOND_DAY_START_TIME,
    day_night_render_interval: int = DIAMOND_DAY_NIGHT_RENDER_INTERVAL,
    cave_light_radius: int = 15,
    cave_light_ambient_floor: float = 0.08,
    spawn_xy_jitter_radius: int = 384,
    use_minecraft_textures: bool = False,
    world_gen_mode: WorldGenMode = WorldGenMode.RANDOM,
    source_world: SourceWorld | None = None,
    movement_overrides: Mapping[str, object] = MappingProxyType({}),
    **environment_kwargs,
) -> DiamondEnvironment:
    # Two research entry points beyond the built-in generators:
    #
    #   world_gen_mode=PROVIDED, source_world=...   run the stock Diamond rules on a
    #       world the caller built (edited terrain, a fixed seed exported once,
    #       a hand-authored map). As with PREGEN_CPU, the window height and the
    #       animals (metadata["mob_positions"]) come from that world; world_seed,
    #       world_size and world_shape[2] are not used. world_shape[:2] still
    #       sets the window.
    #   movement_overrides={...}   replace fields of Diamond's movement config before
    #       the env is built, e.g. control noise. Setting `env.movement` afterwards is
    #       not equivalent: camera planes (fov) and mob walk speed are derived from it
    #       at construction, and on CUDA the step graph captured on the second step
    #       keeps the movement packet it saw. Fields that have their own argument here
    #       (move_speed also rescales swim/lava speeds) must be passed that way.
    if (world_gen_mode == WorldGenMode.PROVIDED) != (source_world is not None):
        raise ValueError("source_world is required for world_gen_mode=PROVIDED and only valid with it")
    dedicated = sorted(_DIAMOND_DEDICATED_MOVEMENT_ARGS & set(movement_overrides))
    if dedicated:
        raise ValueError(f"pass {dedicated} as create_diamond_env arguments, not movement_overrides")
    from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
    from warpcraft.env.diamond.world_gen_batched import diamond_terrain_params

    _base_h, _amp = diamond_terrain_params(int(world_size[2]))
    gen_window_z = int(_base_h + 3.0 * _amp + 32)
    win_x, win_y = int(world_shape[0]), int(world_shape[1])
    seed = 0 if world_seed is None else int(world_seed)

    _STREAMING = (WorldGenMode.STABLE_COMMON, WorldGenMode.STABLE_PER_AGENT, WorldGenMode.RANDOM)
    if world_gen_mode in _STREAMING:
        source_world = SourceWorld(
            np.zeros(
                (win_x + 2 * WINDOW_PAGE_SIZE_XY, win_y + 2 * WINDOW_PAGE_SIZE_XY, gen_window_z),
                dtype=np.uint8,
            )
        )
        world_shape = (win_x, win_y, gen_window_z)
        passive_mob_source = "gpu"
    elif world_gen_mode == WorldGenMode.PREGEN_CPU:
        from warpcraft.env.diamond.world_gen import generate_diamond_world
        source_world = generate_diamond_world(seed=seed, size=(int(world_size[0]), int(world_size[1]), int(world_size[2])))
        world_shape = (win_x, win_y, int(world_size[2]))
        passive_mob_source = "metadata"       # animals from the CPU world's mob_positions
    elif world_gen_mode == WorldGenMode.PROVIDED:
        world_shape = (win_x, win_y, int(source_world.voxels.shape[2]))
        passive_mob_source = "metadata"
    elif world_gen_mode == WorldGenMode.PREGEN_GPU:
        source_world = _build_pregen_gpu_world(seed=seed, size=(int(world_size[0]), int(world_size[1]), int(world_size[2])))
        world_shape = (win_x, win_y, int(world_size[2]))
        passive_mob_source = "gpu"            # on-the-fly GPU mobs, seed aligned to the pregen world
    else:
        raise ValueError(f"unknown world_gen_mode: {world_gen_mode}")

    resolved_move_speed = float(move_speed) if move_speed is not None else 12.951
    movement = MovementConfig(
        player_half_width=0.30,
        player_height=1.80,
        eye_height=1.62,
        move_speed=resolved_move_speed,
        swim_speed=resolved_move_speed * 0.51,
        lava_speed=resolved_move_speed * 0.124,
        water_swim_up_speed=resolved_move_speed * 0.25,
        look_delta_deg=float(look_delta_deg) if look_delta_deg is not None else MovementConfig.look_delta_deg,
        pitch_max_deg=float(pitch_max_deg) if pitch_max_deg is not None else MovementConfig.pitch_max_deg,
        gravity=-250.0,
        jump_speed=25.0,
        fall_damage_hp_scale=1.0 / 20.0,
        max_interact_distance=4.5,
        auto_step_height=float(auto_step_height),
    )
    movement = dataclasses.replace(movement, **movement_overrides)
    starting_inventory = StartingInventory(selected_block=0, selected_count=0)

    env = DiamondEnvironment(
        source_world=source_world,
        name=DIAMOND_ENV_NAME,
        movement=movement,
        starting_inventory=starting_inventory,
        material_tables=_diamond_material_tables(use_minecraft_textures),
        max_episode_steps=max_episode_steps,
        allows_interaction=True,
        world_shape=world_shape,
        edit_capacity=environment_kwargs.pop("edit_capacity", 4096),
        day_length_seconds=day_length_seconds,
        day_start_time=day_start_time,
        day_night_render_interval=day_night_render_interval,
        cave_light_radius=cave_light_radius,
        cave_light_ambient_floor=cave_light_ambient_floor,
        spawn_xy_jitter_radius=spawn_xy_jitter_radius,
        passive_mob_source=passive_mob_source,
        **environment_kwargs,
    )
    if world_gen_mode in _STREAMING:
        _attach_diamond_streaming_gen(
            env, logical_size_z=int(world_size[2]), world_seed=seed, seed_mode=world_gen_mode)
    elif world_gen_mode == WorldGenMode.PREGEN_GPU:
        _attach_diamond_pregen_gpu_mobs(env, logical_size_z=int(world_size[2]), world_seed=seed)
    return env


def _setup_diamond_gen_params(
    env: DiamondEnvironment, *, logical_size_z: int, world_seed: int, seed_mode: WorldGenMode,
) -> None:
    from warpcraft.env.diamond.world_gen_batched import build_diamond_biome_tables, diamond_terrain_params

    n = int(env.num_worlds)
    base_height, amplitude = diamond_terrain_params(int(logical_size_z))
    with wp.ScopedDevice(env.device):
        env._gen_biome_tables = build_diamond_biome_tables()
    env._seed_mode = seed_mode
    env._gen_world_seed = int(world_seed) & 0x7FFFFFFF
    env._gen_reset_count = torch.zeros(1, dtype=torch.int32, device=env.torch_device)
    worlds = np.arange(n, dtype=np.int64)
    if seed_mode in (WorldGenMode.STABLE_PER_AGENT, WorldGenMode.RANDOM):
        seed_mix = env._gen_world_seed ^ (worlds * 2654435761)   # per-agent distinct
    else:  # STABLE_COMMON (and PREGEN_GPU's one shared world): same seed everywhere
        seed_mix = np.full(n, env._gen_world_seed, dtype=np.int64)
    seed_mix = (seed_mix & 0x7FFFFFFF).astype(np.int32)
    env._gen_seed_mix = torch.from_numpy(seed_mix).to(env.torch_device)
    env._gen_seed_mix_wp = wp.from_torch(env._gen_seed_mix, dtype=wp.int32)
    env._gen_base_height = float(base_height)
    env._gen_amplitude = float(amplitude)
    env._gen_max_surface_z = min(int(logical_size_z) - 10, int(env.window_z) - 14)


def _attach_diamond_streaming_gen(
    env: DiamondEnvironment, *, logical_size_z: int, world_seed: int,
    seed_mode: WorldGenMode,
) -> None:
    from warpcraft.engine.runtime_packets import build_standard_step_inputs

    _setup_diamond_gen_params(env, logical_size_z=logical_size_z, world_seed=world_seed, seed_mode=seed_mode)

    big = 1 << 18
    env.source_x = big
    env.source_y = big
    env.source_origin_x = -(big // 2)
    env.source_origin_y = -(big // 2)
    center_off_x = int(env.window_x) // 2
    center_off_y = int(env.window_y) // 2
    env.initial_window_origin_x = -center_off_x
    env.initial_window_origin_y = -center_off_y
    env.sliding.window_origin_x[:] = -center_off_x
    env.sliding.window_origin_y[:] = -center_off_y
    env._cached_step_inputs = build_standard_step_inputs(env)

    from .world_gen_batched import _RAW_HALO_PY, _TREE_HALO_PY, DiamondGenScratch
    raw_dimensions = (env.num_worlds, env.window_x + 2 * _RAW_HALO_PY, env.window_y + 2 * _RAW_HALO_PY)
    tree_dimensions = (env.num_worlds, env.window_x + 2 * _TREE_HALO_PY, env.window_y + 2 * _TREE_HALO_PY)
    env._gen_raw_height = wp.empty(raw_dimensions, dtype=wp.float32, device=env.device)
    env._gen_raw_biome = wp.empty(raw_dimensions, dtype=wp.uint8, device=env.device)
    env._gen_blended_height = wp.empty(tree_dimensions, dtype=wp.int32, device=env.device)
    env._tree_decision_top = wp.empty(tree_dimensions, dtype=wp.int32, device=env.device)
    env._tree_decision_base = wp.empty(tree_dimensions, dtype=wp.int32, device=env.device)
    env._tree_decision_type = wp.zeros(tree_dimensions, dtype=wp.uint8, device=env.device)
    scratch = DiamondGenScratch()
    scratch.raw_height = env._gen_raw_height
    scratch.raw_biome = env._gen_raw_biome
    scratch.blended_height = env._gen_blended_height
    scratch.tree_top = env._tree_decision_top
    scratch.tree_base = env._tree_decision_base
    scratch.tree_type = env._tree_decision_type
    env._gen_scratch = scratch
    from warpcraft.engine.selected_cells import SelectedWorldCells
    env._tree_record_cells = SelectedWorldCells.allocate(env.num_worlds, env.device)
    env._streaming_gen_enabled = True
    env._gpu_mob_seeding_enabled = True
    env.reset_selection.graph = None
    for selection in env.refill_selections:
        selection.graph = None

    from warpcraft.engine.terrain_source import GeneratedTerrain
    env.terrain = GeneratedTerrain(env._stream_fill_windows_at_current_origin)

    env.reset()


def _attach_diamond_pregen_gpu_mobs(
    env: DiamondEnvironment, *, logical_size_z: int, world_seed: int,
) -> None:
    _setup_diamond_gen_params(
        env, logical_size_z=logical_size_z, world_seed=world_seed, seed_mode=WorldGenMode.STABLE_COMMON)
    env._gpu_mob_seeding_enabled = True
    env.reset_selection.graph = None
    env.reset()


def _build_pregen_gpu_world(*, seed: int, size: tuple) -> SourceWorld:
    from warpcraft.env.diamond.world_gen import _place_boundary_wall
    from warpcraft.env.diamond.world_gen_batched import build_diamond_biome_tables, generate_terrain_skeleton_batched

    sx, sy, sz = int(size[0]), int(size[1]), int(size[2])
    smix = int(seed) & 0x7FFFFFFF
    with wp.ScopedDevice(wp.get_preferred_device()):
        bt = build_diamond_biome_tables()
        region = wp.zeros((1, sx, sy, sz), dtype=wp.uint8)
        generate_terrain_skeleton_batched(
            region,
            origins_x_wp=wp.array(np.zeros(1, dtype=np.int32), dtype=int),
            origins_y_wp=wp.array(np.zeros(1, dtype=np.int32), dtype=int),
            seed_mix_wp=wp.array(np.array([smix], dtype=np.int32), dtype=int),
            size_z=sz, biome_tables=bt)
        voxels = region.numpy()[0]
    _place_boundary_wall(voxels)
    return SourceWorld(voxels)


__all__ = [
    "DiamondEnvironment",
    "create_diamond_env",
]
