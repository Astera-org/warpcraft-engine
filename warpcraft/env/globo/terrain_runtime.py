from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .env import Globo, GloboConfig

# Globo terrain generation and window reconstruction.
# The engine selects full-window or slab work through the terrain provider;
# biome, tree, schematic and submerged-flora rules stay in this module.
from warpcraft.engine.constants import MAX_MOBS
from warpcraft.engine.worldgen_noise import WorldGenMode
import os
import torch
import warp as wp


def _attach_on_the_fly_window_gen(env: "Globo", config: GloboConfig) -> None:
    import numpy as np

    from .blocks import BLOCK_LIMESTONE
    from .world_gen_kernels import (
        build_tree_tables,
    )
    from .noise_params import (
        _DEFAULT_RIVER_DEPTH,
        _DEFAULT_RIVER_SIZE_PCT,
        _make_params,
    )

    world_seed = int(config.world_seed) & 0x7FFFFFFF
    params = _make_params(world_seed)
    water_level = max(8, int(config.world_size[2]) // 4)
    river_size_factor = float(_DEFAULT_RIVER_SIZE_PCT) / 100.0
    river_depth_bed = float(_DEFAULT_RIVER_DEPTH) + 1.0
    wx, wy, wz = (int(v) for v in env.window_shape)
    seed_mode = config.seed_mode

    from .decorations import make_tree_decoration_specs
    _tree_specs = make_tree_decoration_specs(world_seed)
    tree_halo = max(
        (max(sp.schematic.blocks.shape[0], sp.schematic.blocks.shape[1]) // 2 for sp in _tree_specs),
        default=0,
    ) + 1

    tree_halo = max(tree_halo, int(env.window_halo))
    # Explicit diagnostic ablation: omit tree stamping and its generation
    # halo to isolate their refill cost. This changes the generated world;
    # supported defaults and regression headlines leave the switch unset.
    _disable_trees = bool(int(os.environ.get("GLOBO_DISABLE_TREES", "0")))
    if _disable_trees:
        tree_halo = 0
        print("[globo] GLOBO_DISABLE_TREES=1 — trees + halo OFF (perf probe, not production)")

    from .flora import GLOBO_FLORA
    submerged_flora_ids = np.array(
        sorted({int(s.block_id) for s in GLOBO_FLORA if s.submerged}), dtype=np.uint8,
    )

    from .world_gen_batched import (build_batched_gen_tables, build_fused_flora_table,
                                     generate_region_batched)
    with wp.ScopedDevice(env.device):
        _gen_tree_tables = build_tree_tables(world_seed=world_seed, water_level=water_level)
        if _disable_trees:
            # num_specs == 0 makes both the per-world and batched tree-stamp
            # passes early-out (perf probe).
            _gen_tree_tables.num_specs = 0
        _submerged_lut_np = np.zeros(256, dtype=np.uint8)
        _submerged_lut_np[submerged_flora_ids] = 1
        _gen_submerged_lut = wp.array(_submerged_lut_np, dtype=wp.uint8)
        _batched_gen_tables = build_batched_gen_tables(
            params=params, world_seed=world_seed, water_level=water_level,
            river_size_factor=river_size_factor, river_depth_bed=river_depth_bed,
            limestone_block=int(BLOCK_LIMESTONE))
        _gen_fused_flora = build_fused_flora_table(world_seed=world_seed, water_level=water_level)
    env._gen_tree_tables = _gen_tree_tables
    env._gen_submerged_lut = _gen_submerged_lut
    env._batched_gen_tables = _batched_gen_tables
    env._gen_fused_flora = _gen_fused_flora
    env._generate_region_batched = generate_region_batched

    _gen_num_specs = int(_gen_tree_tables.num_specs)
    env._tree_basez = (
        torch.zeros((env.num_worlds, _gen_num_specs, wx + 2 * tree_halo, wy + 2 * tree_halo),
                    dtype=torch.uint8, device=env.torch_device)
        if _gen_num_specs > 0 else None)

    env._tree_cache_ox = (torch.zeros(env.num_worlds, dtype=torch.int64, device=env.torch_device)
                          if _gen_num_specs > 0 else None)
    env._tree_cache_oy = (torch.zeros(env.num_worlds, dtype=torch.int64, device=env.torch_device)
                          if _gen_num_specs > 0 else None)

    mob_cap = min(MAX_MOBS,max(64,(wx*wy)//16))

    env._terrain_episode_counter = torch.zeros(env.num_worlds, dtype=torch.int64, device=env.torch_device)
    env._terrain_seed_mix = (torch.arange(env.num_worlds, dtype=torch.int64, device=env.torch_device)
                             * 2654435761) & 0x7FFFFFFF
    if seed_mode == WorldGenMode.STABLE_COMMON:
        env._terrain_seed_mix.zero_()
    env._seed_mode = seed_mode
    env._gen_tree_halo = tree_halo
    env._submerged_flora_overlay_count = max(int(env._submerged_flora_overlay_count), 1)

    env._mob_home_count = mob_cap
    env._mob_render_count = MAX_MOBS
    env._cached_mob_config.max_mobs = MAX_MOBS
    env._mob_active_count.fill_(mob_cap)

    _cap_pb = int(env._MAX_PULSE_BLOSSOMS_PER_WORLD)

    _dev = env.torch_device

    from .flora_kernels import PulseBlossomPhaseState, PulseBlossomWindowIndex
    env._pb_source_coordinates = torch.full((env.num_worlds, _cap_pb, 3), -2147483647,
                                            dtype=torch.int32, device=_dev)
    env._pb_phases = PulseBlossomPhaseState()
    env._pb_phases.source_position = wp.from_torch(env._pb_source_coordinates, dtype=wp.vec3i)
    env._pb_phases.phase = env._pb_state_wp
    env._pb_phases.timer = env._pb_timer_wp
    env._pb_pending_phases = PulseBlossomPhaseState()
    env._pb_pending_phases.source_position = wp.empty((env.num_worlds, _cap_pb), dtype=wp.vec3i, device=env.device)
    env._pb_pending_phases.phase = wp.empty((env.num_worlds, _cap_pb), dtype=wp.int32, device=env.device)
    env._pb_pending_phases.timer = wp.empty((env.num_worlds, _cap_pb), dtype=wp.float32, device=env.device)
    env._pb_window_index = PulseBlossomWindowIndex()
    env._pb_window_index.local_x = env._pb_local_x_wp
    env._pb_window_index.local_y = env._pb_local_y_wp
    env._pb_window_index.local_z = env._pb_local_z_wp
    env._pb_window_index.count = env._pb_count_wp
    env._pb_window_index.phase_slot = env._pb_src_idx_wp
    env._pb_scan_worlds = wp.empty(env.num_worlds, dtype=wp.int32, device=env.device)
    env._pb_scan_world_count = wp.zeros(1, dtype=wp.int32, device=env.device)


    from .streaming_terrain import GloboStreamingTerrain
    from warpcraft.engine.terrain_source import GeneratedTerrain
    env.streaming_terrain = GloboStreamingTerrain(env,world_seed)
    env.terrain = GeneratedTerrain(env.streaming_terrain.fill_windows)
    for selection in env.refill_selections:
        selection.graph = None
    env.reset_selection.graph = None
    env.reset()


# A slide refills one page of the window from generated terrain, then
# updates the point light the refilled page and the departed page can reach.
# The cell lists already moved with the window, in the system right after
# the step. While the environment is still being built, its warm-up steps run
# on the empty source world, which has no submerged flora to refill; the
# generated reset that follows rewrites the whole flora window.
def after_window_refill(self, request) -> None:
    from warpcraft.engine.light_state import update_point_light_after_slide
    if self.terrain.is_generated:
        self.streaming_terrain.refill_slabs(request)
    update_point_light_after_slide(self, request)


# Submerged flora (kelp, seagrass) shares a cell with water, so it lives in
# its own window-shaped layer beside the voxels, with the same halo and page
# ring. Generation fills it; the overlay pass starts once the generator is
# attached (see `_attach_on_the_fly_window_gen`).
def initialize_submerged_flora_window(self) -> None:
    self._submerged_flora_overlay_count = 0
    self._submerged_flora_window = torch.zeros(
        (self.num_worlds, self.window_x + 2 * self.window_halo,
         self.window_y + 2 * self.window_halo, self.window_z),
        dtype=torch.uint8,
        device=self.torch_device,
    )
    self._submerged_flora_window_wp = wp.from_torch(self._submerged_flora_window, dtype=wp.uint8)
    self._camera_submerged_mask = torch.zeros(
        (self.num_worlds,),
        dtype=torch.int32,
        device=self.torch_device,
    )
    self._camera_submerged_mask_wp = wp.from_torch(self._camera_submerged_mask, dtype=wp.int32)
