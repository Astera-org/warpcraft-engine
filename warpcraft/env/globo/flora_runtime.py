from __future__ import annotations

# Globo flora and fire event storage, indexing and ticks.
# Environment-owned catalogs define species, spread and hazard rules.
# The engine continues to own voxel storage, edits and light buffers.
from .flora import BLOCK_FLAME
from warpcraft.engine.constants import BLOCK_ICE
from warpcraft.engine.constants import BLOCK_LAVA
from warpcraft.engine.constants import BLOCK_PACKED_ICE
from warpcraft.engine.constants import BLOCK_SNOW
from warpcraft.engine.constants import BLOCK_SNOW_LAYER
from warpcraft.engine.constants import BLOCK_WATER
from warpcraft.engine.constants import MAX_MOBS
from warpcraft.engine.constants import SIMULATION_DT
import numpy as np
import torch
import warp as wp


def _build_globo_heat_source_index(self) -> None:
    # (block_id → (temp_effect, temp_effect_max)) mapping.  Mirrors
    # the rules read by temperature_kernels._compute_globo_ambient_at_pos.
    heat_block_map = {
        int(BLOCK_LAVA):       (self.config.body_lava_temp_effect, self.config.body_lava_temp_effect_max),
        int(BLOCK_SNOW):       (self.config.body_snow_block_temp_effect, self.config.body_snow_block_temp_effect_max),
        int(BLOCK_SNOW_LAYER): (self.config.body_snow_temp_effect, self.config.body_snow_temp_effect_max),
        int(BLOCK_ICE):        (self.config.body_ice_temp_effect, self.config.body_ice_temp_effect_max),
        int(BLOCK_PACKED_ICE): (self.config.body_ice_temp_effect, self.config.body_ice_temp_effect_max),
    }

    self._heat_block_mask_lut = np.zeros(256, dtype=bool)
    self._heat_eff_lut = np.zeros(256, dtype=np.float32)
    self._heat_max_lut = np.zeros(256, dtype=np.float32)
    for _bid, (_eff, _max) in heat_block_map.items():
        self._heat_block_mask_lut[int(_bid)] = True
        self._heat_eff_lut[int(_bid)] = float(_eff)
        self._heat_max_lut[int(_bid)] = float(_max)
    # Per-world filtered list: positions in local-window coords +
    # effect / cap snapshots.  Filter-kernel writes; ambient-kernel
    # reads.
    N = self.num_worlds
    cap = int(self._MAX_HEAT_SOURCES_PER_WORLD)
    self._heat_source_local_x = torch.zeros((N, cap), dtype=torch.int32, device=self.torch_device)
    self._heat_source_local_y = torch.zeros_like(self._heat_source_local_x)
    self._heat_source_local_z = torch.zeros_like(self._heat_source_local_x)
    self._heat_source_temp_effect = torch.zeros((N, cap), dtype=torch.float32, device=self.torch_device)
    self._heat_source_temp_max = torch.zeros((N, cap), dtype=torch.float32, device=self.torch_device)
    self._heat_source_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._heat_source_local_x_wp = wp.from_torch(self._heat_source_local_x, dtype=wp.int32)
    self._heat_source_local_y_wp = wp.from_torch(self._heat_source_local_y, dtype=wp.int32)
    self._heat_source_local_z_wp = wp.from_torch(self._heat_source_local_z, dtype=wp.int32)
    self._heat_source_temp_effect_wp = wp.from_torch(self._heat_source_temp_effect, dtype=wp.float32)
    self._heat_source_temp_max_wp = wp.from_torch(self._heat_source_temp_max, dtype=wp.float32)
    self._heat_source_count_wp = wp.from_torch(self._heat_source_count, dtype=wp.int32)



def _inject_globo_heat_source(
    self, *, world: int, local_x: int, local_y: int, local_z: int,
    temp_effect: float, temp_max: float,
) -> None:
    cap = int(self._MAX_HEAT_SOURCES_PER_WORLD)
    idx = int(self._heat_source_count[world].item())
    if idx >= cap:
        return
    self._heat_source_local_x[world, idx] = int(local_x)
    self._heat_source_local_y[world, idx] = int(local_y)
    self._heat_source_local_z[world, idx] = int(local_z)
    self._heat_source_temp_effect[world, idx] = float(temp_effect)
    self._heat_source_temp_max[world, idx] = float(temp_max)
    self._heat_source_count[world] = idx + 1


# The block lists' scan state (see special_scan_kernels): which lists each
# block belongs to, per-slot match counts, and which lists overflowed. Built
# with the lists, before the environment's first step, since every step's
# list system reads it.
def _build_block_list_scan(self) -> None:
    from warpcraft.engine.constants import BLOCK_CLAY, BLOCK_GRAVEL, BLOCK_SAND
    from warpcraft.engine.selected_cells import SelectedWorldCells
    from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
    from .blocks import (
        BLOCK_DUNELAND_SOIL,
        BLOCK_GRASSLAND_BARREN_SOIL,
        BLOCK_GRASSLAND_SOIL,
        BLOCK_HIGHLAND_SOIL,
        BLOCK_LOAM,
        BLOCK_MARSHLAND_SOIL,
        BLOCK_SILT,
        BLOCK_WOODLAND_SOIL,
    )
    from .flora import BLOCK_THORNS
    from .special_scan_kernels import BlockListMatchTables, BlockListScanState
    from .window_list_kernels import (
        BLOCK_LIST_BARREN, BLOCK_LIST_CANES, BLOCK_LIST_COUNT, BLOCK_LIST_FLORA_SPREAD, BLOCK_LIST_GRASS,
        BLOCK_LIST_HEAT_SOURCES, BLOCK_LIST_LAVA, BLOCK_LIST_MUSHROOMS, BLOCK_LIST_THORNS, BLOCK_LIST_UNDERSEA,
    )
    # Living soils -> bare sediment lookup used by both surface grass spread
    # and buried-grass reversion.
    soil_to_sediment = {
        int(BLOCK_GRASSLAND_SOIL): int(BLOCK_CLAY),
        int(BLOCK_WOODLAND_SOIL): int(BLOCK_LOAM),
        int(BLOCK_MARSHLAND_SOIL): int(BLOCK_SILT),
        int(BLOCK_DUNELAND_SOIL): int(BLOCK_SAND),
        int(BLOCK_HIGHLAND_SOIL): int(BLOCK_GRAVEL),
    }
    soil_sediment_lut = np.zeros(256, dtype=np.int32)
    for soil_id, sediment_id in soil_to_sediment.items():
        soil_sediment_lut[soil_id] = sediment_id
    self._soil_sediment_lut_wp = wp.array(soil_sediment_lut, dtype=wp.int32, device=self.device)

    voxel_lists = np.zeros(256, dtype=np.int32)
    held = {
        BLOCK_LIST_HEAT_SOURCES: np.flatnonzero(self._heat_block_mask_lut),
        BLOCK_LIST_THORNS: [BLOCK_THORNS],
        BLOCK_LIST_BARREN: [
            BLOCK_GRASSLAND_BARREN_SOIL,
            BLOCK_CLAY,
            BLOCK_LOAM,
            BLOCK_SILT,
            BLOCK_SAND,
            BLOCK_GRAVEL,
        ],
        BLOCK_LIST_GRASS: list(soil_to_sediment.keys()),
        BLOCK_LIST_FLORA_SPREAD: self._flora_spread_block_ids(),
        BLOCK_LIST_MUSHROOMS: self._mushroom_spread_block_ids(),
        BLOCK_LIST_CANES: self._cane_spread_block_ids(),
        BLOCK_LIST_LAVA: [BLOCK_LAVA],
    }
    for index, block_ids in held.items():
        for block in block_ids:
            voxel_lists[int(block)] |= 1 << int(index)
    # Undersea flora is every plant in the submerged-flora overlay.
    overlay_lists = np.zeros(256, dtype=np.int32)
    overlay_lists[1:] = 1 << int(BLOCK_LIST_UNDERSEA)
    substrate = np.array([self._undersea_substrate_for_block(b) for b in range(256)], dtype=np.int32)

    tables = BlockListMatchTables()
    tables.voxel_lists = wp.array(voxel_lists, dtype=wp.int32, device=self.device)
    tables.overlay_lists = wp.array(overlay_lists, dtype=wp.int32, device=self.device)
    tables.overlay_mask = 1 << int(BLOCK_LIST_UNDERSEA)
    tables.air_above_mask = 1 << int(BLOCK_LIST_BARREN)
    tables.substrate = wp.array(substrate, dtype=wp.int32, device=self.device)
    tables.heat_effect = wp.array(self._heat_eff_lut, dtype=wp.float32, device=self.device)
    tables.heat_maximum = wp.array(self._heat_max_lut, dtype=wp.float32, device=self.device)
    self._block_list_tables = tables

    self._block_list_overflowed = torch.zeros((self.num_worlds, BLOCK_LIST_COUNT), dtype=torch.int32,
                                              device=self.torch_device)
    scan = BlockListScanState()
    scan.mode = wp.zeros(self.num_worlds, dtype=wp.int32, device=self.device)
    scan.column_entries = wp.zeros((self.num_worlds, BLOCK_LIST_COUNT, self.window_x * self.window_y),
                                   dtype=wp.int16, device=self.device)
    scan.overflowed = wp.from_torch(self._block_list_overflowed, dtype=wp.int32)
    scan.page_slots = WINDOW_PAGE_SIZE_XY * (self.window_x + self.window_y)
    self._block_list_scan = scan
    self._block_list_scan_cells = SelectedWorldCells.allocate(self.num_worlds, self.device)


# Count, prefix and write the block lists of the worlds already selected in
# `_block_list_scan_cells`, each by its scan mode.
def _launch_block_list_scan(self) -> None:
    from warpcraft.engine.grid_types import make_grid_shape, make_window_voxel_view
    from .special_scan_kernels import (CELLS_PER_WORD, SCAN_BLOCK_DIM, SCAN_GRID_BLOCKS, WindowColumnWords,
                                       count_block_list_matches_kernel, prefix_block_list_slots_kernel,
                                       write_block_list_matches_kernel)
    shape = make_grid_shape(self.window_x, self.window_y, self.window_z)
    sliding = self.bindings.sliding
    window = make_window_voxel_view(voxels=self.bindings.world.voxels, sliding_enabled=sliding.sliding_enabled,
                                    ring_base_px=sliding.ring_base_px, ring_base_py=sliding.ring_base_py)
    voxels, overlay = self.world.voxels, self._submerged_flora_window
    if voxels.shape != overlay.shape or voxels.shape[3] % CELLS_PER_WORD != 0:
        raise ValueError(f"block-list scans read window columns {CELLS_PER_WORD} cells at a time: voxels "
                         f"{tuple(voxels.shape)} and submerged flora {tuple(overlay.shape)} must match, z a multiple")
    words = WindowColumnWords()
    words.voxels = wp.from_torch(voxels.view(torch.int32).view(*voxels.shape[:3], -1, 4), dtype=wp.vec4i)
    words.overlay = wp.from_torch(overlay.view(torch.int32).view(*overlay.shape[:3], -1, 4), dtype=wp.vec4i)
    cells, scan, tables, lists = (self._block_list_scan_cells, self._block_list_scan, self._block_list_tables,
                                  self._window_cell_lists)
    columns = (self.window_x * self.window_y, 1, 1)
    cells.launch(count_block_list_matches_kernel, columns, [self._cached_sliding, window, words, shape, tables, scan])
    wp.launch_tiled(prefix_block_list_slots_kernel, dim=[SCAN_GRID_BLOCKS],
                    inputs=[cells.worlds, cells.count, self._cached_sliding, shape, lists, scan],
                    block_dim=SCAN_BLOCK_DIM, device=self.device)
    cells.launch(write_block_list_matches_kernel, columns,
                 [self._cached_sliding, window, words, shape, tables, scan, lists])


# List the selected worlds' whole windows after a reset or recenter, then
# their pulse blossoms. `world_idx_tensor` may hold -1 padding (a device
# selection); its worlds must be distinct (masks and selections guarantee it).
def _scan_special_blocks_batched(self, world_idx_tensor) -> None:
    from .special_scan_kernels import select_whole_window_worlds_kernel
    widx_t = world_idx_tensor.to(device=self.torch_device, dtype=torch.int32)
    if int(widx_t.numel()) == 0:
        return
    cells = self._block_list_scan_cells
    cells.count.zero_()
    wp.launch(select_whole_window_worlds_kernel, dim=int(widx_t.numel()),
              inputs=[wp.from_torch(widx_t, dtype=wp.int32), cells.worlds, cells.count, self._block_list_scan],
              device=self.device)
    self._launch_block_list_scan()
    self._scan_pulse_blossoms_batched(world_idx_tensor)


# Once a step's slid pages are refilled (the refill writes the page a slide
# exposes, stairs and all), the worlds that slid drop the entries the step's
# list shift left outside the window and list the page that came in (or
# their whole window, for an overflowed list that ran low). Fixed launch
# shapes and a device-side selection: nothing waits on the host.
def _update_block_lists_after_slide(self) -> None:
    from warpcraft.engine.grid_types import make_grid_shape
    from .special_scan_kernels import (SCAN_BLOCK_DIM, SCAN_GRID_BLOCKS, drop_departed_block_list_entries_kernel,
                                       select_slid_worlds_kernel)
    cells, scan = self._block_list_scan_cells, self._block_list_scan
    cells.count.zero_()
    wp.launch(select_slid_worlds_kernel, dim=self.num_worlds,
              inputs=[self._cached_sliding, cells.worlds, cells.count, scan], device=self.device)
    wp.launch_tiled(drop_departed_block_list_entries_kernel, dim=[SCAN_GRID_BLOCKS],
                    inputs=[cells.worlds, cells.count, make_grid_shape(self.window_x, self.window_y, self.window_z),
                            self._window_cell_lists, scan], block_dim=SCAN_BLOCK_DIM, device=self.device)
    self._launch_block_list_scan()


def _scan_pulse_blossoms_batched(self, world_indices) -> None:
    from warpcraft.engine.grid_types import make_window_voxel_view
    from warpcraft.engine.selected_cells import compact_selected_worlds_kernel
    from warpcraft.engine.world_selection import clear_selected_counts_kernel
    from .flora_kernels import (scan_pulse_blossom_window_kernel,
        reconcile_pulse_blossom_phases_kernel, commit_pulse_blossom_phases_kernel)
    indices = world_indices.to(device=self.torch_device, dtype=torch.int32)
    K = int(indices.numel())
    widx_wp = wp.from_torch(indices, dtype=wp.int32)
    window = make_window_voxel_view(voxels=self.bindings.world.voxels,
        sliding_enabled=self.bindings.sliding.sliding_enabled,
        ring_base_px=self.bindings.sliding.ring_base_px,
        ring_base_py=self.bindings.sliding.ring_base_py)
    wp.launch(clear_selected_counts_kernel, dim=K,
              inputs=[widx_wp, self._pb_count_wp], device=self.device)
    self._pb_scan_world_count.zero_()
    # Refills supply a padded device selection. Compact it before visiting
    # voxels so sparse movement does not multiply a full-window scan by
    # inactive slots.
    wp.launch(compact_selected_worlds_kernel, dim=K,
              inputs=[widx_wp, self._pb_scan_worlds, self._pb_scan_world_count],
              device=self.device)
    wp.launch(scan_pulse_blossom_window_kernel,
              dim=(self.window_x,self.window_y,self.window_z),
              inputs=[self._pb_scan_worlds,self._pb_scan_world_count,
                      window,self._cached_geometry,self._pb_window_index,
                      self._MAX_PULSE_BLOSSOMS_PER_WORLD],device=self.device)
    wp.launch(reconcile_pulse_blossom_phases_kernel,
              dim=(K, self._MAX_PULSE_BLOSSOMS_PER_WORLD),
              inputs=[widx_wp, window, self._cached_sliding, self._cached_geometry,
                      self._pb_window_index, self._pb_phases, self._pb_pending_phases,
                      wp.from_torch(self._terrain_seed_mix, dtype=wp.int64),
                      self.config.pulse_blossom_dormant_min_seconds,
                      self.config.pulse_blossom_dormant_max_seconds], device=self.device)
    wp.launch(commit_pulse_blossom_phases_kernel,
              dim=(K, self._MAX_PULSE_BLOSSOMS_PER_WORLD),
              inputs=[widx_wp, self._pb_pending_phases, self._pb_phases], device=self.device)


def _scan_window_heat_sources(self, widx, window) -> None:
    cap = int(self._MAX_HEAT_SOURCES_PER_WORLD)
    pos = np.argwhere(self._heat_block_mask_lut[window])
    k = min(int(pos.shape[0]), cap)
    self._heat_source_count[widx] = k
    if k == 0:
        return
    pos = pos[:k]
    bids = window[pos[:, 0], pos[:, 1], pos[:, 2]]
    dev = self._heat_source_local_x.device
    self._heat_source_local_x[widx, :k] = torch.from_numpy(pos[:, 0].astype(np.int32)).to(dev)
    self._heat_source_local_y[widx, :k] = torch.from_numpy(pos[:, 1].astype(np.int32)).to(dev)
    self._heat_source_local_z[widx, :k] = torch.from_numpy(pos[:, 2].astype(np.int32)).to(dev)
    self._heat_source_temp_effect[widx, :k] = torch.from_numpy(self._heat_eff_lut[bids]).to(dev)
    self._heat_source_temp_max[widx, :k] = torch.from_numpy(self._heat_max_lut[bids]).to(dev)


def _build_globo_pulse_blossom_index(self) -> None:
    N = self.num_worlds
    cap = int(self._MAX_PULSE_BLOSSOMS_PER_WORLD)

    self._pb_local_x = torch.zeros((N, cap), dtype=torch.int32, device=self.torch_device)
    self._pb_local_y = torch.zeros_like(self._pb_local_x)
    self._pb_local_z = torch.zeros_like(self._pb_local_x)
    self._pb_src_idx = torch.zeros_like(self._pb_local_x)
    self._pb_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._pb_local_x_wp = wp.from_torch(self._pb_local_x, dtype=wp.int32)
    self._pb_local_y_wp = wp.from_torch(self._pb_local_y, dtype=wp.int32)
    self._pb_local_z_wp = wp.from_torch(self._pb_local_z, dtype=wp.int32)
    self._pb_src_idx_wp = wp.from_torch(self._pb_src_idx, dtype=wp.int32)
    self._pb_count_wp = wp.from_torch(self._pb_count, dtype=wp.int32)

    self._pb_state = torch.zeros((N, cap), dtype=torch.int32, device=self.torch_device)
    self._pb_timer = torch.zeros((N, cap), dtype=torch.float32, device=self.torch_device)
    self._pb_state_wp = wp.from_torch(self._pb_state, dtype=wp.int32)
    self._pb_timer_wp = wp.from_torch(self._pb_timer, dtype=wp.float32)

    self._pb_reset_seed = torch.tensor([(int(self.config.world_seed)*2654435761)&0xffffffff],
                                       dtype=torch.int64,device=self.torch_device)


def _reset_globo_pulse_blossom_state(self, world_indices=None) -> None:
    if world_indices is None:
        world_idx_tensor = torch.arange(
            self.num_worlds, dtype=torch.int32, device=self.torch_device,
        )
    else:
        world_idx_tensor = (
            world_indices.to(torch.int32) if hasattr(world_indices, "to")
            else torch.as_tensor(
                world_indices, dtype=torch.int32, device=self.torch_device,
            )
        )
    from .flora_kernels import reset_globo_pulse_blossom_state_kernel, advance_pulse_reset_seed_kernel
    world_idx_wp = wp.from_torch(world_idx_tensor, dtype=wp.int32)
    # Bump the seed each call so successive resets within one
    # session don't reproduce identical phases.
    wp.launch(advance_pulse_reset_seed_kernel,dim=1,
              inputs=[world_idx_wp,wp.from_torch(self._pb_reset_seed)],device=self.device)
    wp.launch(
        reset_globo_pulse_blossom_state_kernel,
        dim=(int(world_idx_tensor.numel()), int(self._MAX_PULSE_BLOSSOMS_PER_WORLD)),
        inputs=[
            world_idx_wp,
            self._pb_state_wp,
            self._pb_timer_wp,
            wp.from_torch(self._pb_reset_seed),
            float(self.config.pulse_blossom_dormant_min_seconds),
            float(self.config.pulse_blossom_dormant_max_seconds),
        ],
        device=self.device,
    )


def _inject_globo_pulse_blossom(
    self, *, world: int, local_x: int, local_y: int, local_z: int,
    state: int = 0, timer: float = 0.0,
) -> None:
    cap = int(self._MAX_PULSE_BLOSSOMS_PER_WORLD)
    idx = int(self._pb_count[world].item())
    if idx >= cap:
        return
    from .flora import BLOCK_PULSE_BLOSSOM as _PB_BLOCK
    self.world.voxels[world, local_x, local_y, local_z] = int(_PB_BLOCK)
    self._pb_local_x[world, idx] = int(local_x)
    self._pb_local_y[world, idx] = int(local_y)
    self._pb_local_z[world, idx] = int(local_z)
    self._pb_src_idx[world, idx] = int(idx)
    self._pb_count[world] = idx + 1
    self._pb_state[world, idx] = int(state)
    self._pb_timer[world, idx] = float(timer)


def _tick_pulse_blossoms(self) -> None:
    from .flora_kernels import tick_globo_pulse_blossoms_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(self)
    world_layout_packet = make_world_layout(self)
    wp.launch(
        tick_globo_pulse_blossoms_kernel,
        dim=(self.num_worlds, int(self._MAX_PULSE_BLOSSOMS_PER_WORLD)),
        inputs=[
            self._cached_world_storage,
            sliding_packet,
            world_layout_packet,
            self._cached_player_state,
            self._cached_mob_storage,
            MAX_MOBS,
            self._pb_local_x_wp,
            self._pb_local_y_wp,
            self._pb_local_z_wp,
            self._pb_src_idx_wp,
            self._pb_count_wp,
            self._pb_state_wp,
            self._pb_timer_wp,
            float(self.config.pulse_blossom_radius_blocks),
            float(self.config.pulse_blossom_pulse_damage),
            int(self.config.pulse_blossom_pulse_count),
            float(self.config.pulse_blossom_active_warmup_seconds),
            float(self.config.pulse_blossom_pulse_interval_seconds),
            float(self.config.pulse_blossom_dormant_min_seconds),
            float(self.config.pulse_blossom_dormant_max_seconds),
            self._cached_step_count_wp,
            self.point_light.dirty_wp,
            self._cached_episode_state,
            float(self.config.corpse_duration_seconds),
        ],
        device=self.device,
    )


def _build_globo_thorns_index(self) -> None:
    N = self.num_worlds
    cap = int(self._MAX_THORNS_PER_WORLD)
    self._thorns_local_x = torch.zeros((N, cap), dtype=torch.int32, device=self.torch_device)
    self._thorns_local_y = torch.zeros_like(self._thorns_local_x)
    self._thorns_local_z = torch.zeros_like(self._thorns_local_x)
    self._thorns_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._thorns_local_x_wp = wp.from_torch(self._thorns_local_x, dtype=wp.int32)
    self._thorns_local_y_wp = wp.from_torch(self._thorns_local_y, dtype=wp.int32)
    self._thorns_local_z_wp = wp.from_torch(self._thorns_local_z, dtype=wp.int32)
    self._thorns_count_wp = wp.from_torch(self._thorns_count, dtype=wp.int32)


def _tick_thorns_fruit(self) -> None:
    from .flora_kernels import tick_globo_thorns_fruit_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(self)
    world_layout_packet = make_world_layout(self)
    chance_per_step = (60.0 / 1000.0) * (SIMULATION_DT / 60.0)
    wp.launch(
        tick_globo_thorns_fruit_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage,
            sliding_packet,
            world_layout_packet,
            self._thorns_local_x_wp,
            self._thorns_local_y_wp,
            self._thorns_local_z_wp,
            self._thorns_count_wp,
            float(chance_per_step),
            self._cached_step_count_wp,
            self._cached_light_edits,
        ],
        device=self.device,
    )


def _flora_spread_block_ids(self) -> tuple[int, ...]:
    from .flora import (
        BLOCK_ALAF, BLOCK_ANPERLA, BLOCK_BARLEY, BLOCK_BRONACH,
        BLOCK_COFFEE, BLOCK_DAMO, BLOCK_DAWN_CACTUS, BLOCK_DESCOR,
        BLOCK_GALANTA, BLOCK_GITIRI,
        BLOCK_MOMO, BLOCK_MOON_BERRY, BLOCK_PAPAYA,
        BLOCK_POTATOES, BLOCK_PULSE_BLOSSOM, BLOCK_SARI, BLOCK_SUMAC,
        BLOCK_SUN_BERRY, BLOCK_TANAI, BLOCK_TASHVISH, BLOCK_THOKA,
        BLOCK_TIKUSATI, BLOCK_VANSANO, BLOCK_WIHA,
    )
    return (
        BLOCK_ALAF, BLOCK_ANPERLA, BLOCK_BARLEY, BLOCK_BRONACH,
        BLOCK_COFFEE, BLOCK_DAMO, BLOCK_DAWN_CACTUS, BLOCK_DESCOR,
        BLOCK_GALANTA, BLOCK_GITIRI,
        BLOCK_MOMO, BLOCK_MOON_BERRY, BLOCK_PAPAYA,
        BLOCK_POTATOES, BLOCK_PULSE_BLOSSOM, BLOCK_SARI, BLOCK_SUMAC,
        BLOCK_SUN_BERRY, BLOCK_TANAI, BLOCK_TASHVISH, BLOCK_THOKA,
        BLOCK_TIKUSATI, BLOCK_VANSANO, BLOCK_WIHA,
    )


def _mushroom_spread_block_ids(self) -> tuple[int, ...]:
    from .flora import (
        BLOCK_GOLDCAP, BLOCK_MARBHAN, BLOCK_MERKI, BLOCK_NEBIYI, BLOCK_ZUFANI,
    )
    return (BLOCK_GOLDCAP, BLOCK_MARBHAN, BLOCK_MERKI, BLOCK_NEBIYI, BLOCK_ZUFANI)


def _cane_spread_block_ids(self) -> tuple[int, ...]:
    from .flora import BLOCK_CANA, BLOCK_CHALIN, BLOCK_GEMEDI, BLOCK_TIKEN
    return (BLOCK_CANA, BLOCK_CHALIN, BLOCK_GEMEDI, BLOCK_TIKEN)


def _build_globo_flora_spread_index(self) -> None:
    N = self.num_worlds
    cap = int(self._MAX_FLORA_SPREAD_PER_WORLD)
    self._flora_spread_local_x = torch.zeros((N, cap), dtype=torch.int32, device=self.torch_device)
    self._flora_spread_local_y = torch.zeros_like(self._flora_spread_local_x)
    self._flora_spread_local_z = torch.zeros_like(self._flora_spread_local_x)
    self._flora_spread_block = torch.zeros_like(self._flora_spread_local_x)
    self._flora_spread_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._flora_spread_local_x_wp = wp.from_torch(self._flora_spread_local_x, dtype=wp.int32)
    self._flora_spread_local_y_wp = wp.from_torch(self._flora_spread_local_y, dtype=wp.int32)
    self._flora_spread_local_z_wp = wp.from_torch(self._flora_spread_local_z, dtype=wp.int32)
    self._flora_spread_block_wp = wp.from_torch(self._flora_spread_block, dtype=wp.int32)
    self._flora_spread_count_wp = wp.from_torch(self._flora_spread_count, dtype=wp.int32)


def _tick_flora_spread(self) -> None:
    from .flora_kernels import tick_globo_flora_spread_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(self)
    world_layout_packet = make_world_layout(self)
    chance_per_step = self._FLORA_SPREAD_CHANCE_PER_SECOND * SIMULATION_DT
    wp.launch(
        tick_globo_flora_spread_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage,
            self._cached_materials,
            sliding_packet,
            world_layout_packet,
            self.point_light.level_wp,
            self.climate.tick.weather.temperature,
            self._flora_spread_local_x_wp,
            self._flora_spread_local_y_wp,
            self._flora_spread_local_z_wp,
            self._flora_spread_block_wp,
            self._flora_spread_count_wp,
            float(chance_per_step),
            int(self._FLORA_SPREAD_DENSITY_CAP),
            self._cached_step_count_wp,
            self._cached_light_edits,
        ],
        device=self.device,
    )


def _build_globo_mushroom_index(self) -> None:
    N = self.num_worlds
    cap = int(self._MAX_MUSHROOMS_PER_WORLD)
    self._mushroom_local_x = torch.zeros((N, cap), dtype=torch.int32, device=self.torch_device)
    self._mushroom_local_y = torch.zeros_like(self._mushroom_local_x)
    self._mushroom_local_z = torch.zeros_like(self._mushroom_local_x)
    self._mushroom_block = torch.zeros_like(self._mushroom_local_x)
    self._mushroom_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._mushroom_local_x_wp = wp.from_torch(self._mushroom_local_x, dtype=wp.int32)
    self._mushroom_local_y_wp = wp.from_torch(self._mushroom_local_y, dtype=wp.int32)
    self._mushroom_local_z_wp = wp.from_torch(self._mushroom_local_z, dtype=wp.int32)
    self._mushroom_block_wp = wp.from_torch(self._mushroom_block, dtype=wp.int32)
    self._mushroom_count_wp = wp.from_torch(self._mushroom_count, dtype=wp.int32)


def _tick_mushroom_spread(self) -> None:
    from .flora_kernels import tick_globo_mushroom_spread_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(self)
    world_layout_packet = make_world_layout(self)
    chance_per_step = self._MUSHROOM_SPREAD_CHANCE_PER_SECOND * SIMULATION_DT
    wp.launch(
        tick_globo_mushroom_spread_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage, self._cached_materials,
            sliding_packet, world_layout_packet, self.point_light.level_wp,
            self._mushroom_local_x_wp, self._mushroom_local_y_wp, self._mushroom_local_z_wp,
            self._mushroom_block_wp, self._mushroom_count_wp,
            float(chance_per_step), int(self._MUSHROOM_LIGHT_MAX), self._cached_step_count_wp,
            self._cached_light_edits,
        ],
        device=self.device,
    )


def _build_globo_cane_index(self) -> None:
    N = self.num_worlds
    cap = int(self._MAX_CANES_PER_WORLD)
    self._cane_local_x = torch.zeros((N, cap), dtype=torch.int32, device=self.torch_device)
    self._cane_local_y = torch.zeros_like(self._cane_local_x)
    self._cane_local_z = torch.zeros_like(self._cane_local_x)
    self._cane_block = torch.zeros_like(self._cane_local_x)
    self._cane_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._cane_local_x_wp = wp.from_torch(self._cane_local_x, dtype=wp.int32)
    self._cane_local_y_wp = wp.from_torch(self._cane_local_y, dtype=wp.int32)
    self._cane_local_z_wp = wp.from_torch(self._cane_local_z, dtype=wp.int32)
    self._cane_block_wp = wp.from_torch(self._cane_block, dtype=wp.int32)
    self._cane_count_wp = wp.from_torch(self._cane_count, dtype=wp.int32)


def _tick_cane_growth(self) -> None:
    from .flora_kernels import tick_globo_cane_growth_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(self)
    world_layout_packet = make_world_layout(self)
    chance_per_step = self._CANE_GROWTH_CHANCE_PER_SECOND * SIMULATION_DT
    wp.launch(
        tick_globo_cane_growth_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage, sliding_packet, world_layout_packet,
            self.point_light.level_wp, self._cached_materials.collision_solid,
            self.climate.tick.weather.temperature,
            self._cane_local_x_wp, self._cane_local_y_wp, self._cane_local_z_wp,
            self._cane_block_wp, self._cane_count_wp,
            float(chance_per_step), int(self._CANE_LIGHT_MIN),
            int(self._CANE_MAX_HEIGHT), self._cached_step_count_wp,
            self._cached_light_edits,
        ],
        device=self.device,
    )


def _build_globo_barren_index(self) -> None:
    N = self.num_worlds
    cap = int(self._MAX_BARREN_PER_WORLD)
    self._barren_local_x = torch.zeros((N, cap), dtype=torch.int32, device=self.torch_device)
    self._barren_local_y = torch.zeros_like(self._barren_local_x)
    self._barren_local_z = torch.zeros_like(self._barren_local_x)
    self._barren_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._barren_local_x_wp = wp.from_torch(self._barren_local_x, dtype=wp.int32)
    self._barren_local_y_wp = wp.from_torch(self._barren_local_y, dtype=wp.int32)
    self._barren_local_z_wp = wp.from_torch(self._barren_local_z, dtype=wp.int32)
    self._barren_count_wp = wp.from_torch(self._barren_count, dtype=wp.int32)


def _tick_surface_spread(self) -> None:
    from .flora_kernels import tick_globo_surface_spread_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(self)
    world_layout_packet = make_world_layout(self)
    chance_per_step = self._SURFACE_SPREAD_CHANCE_PER_SECOND * SIMULATION_DT
    wp.launch(
        tick_globo_surface_spread_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage, sliding_packet, world_layout_packet,
            self.point_light.level_wp, self._cached_materials.collision_solid,
            self._barren_local_x_wp, self._barren_local_y_wp, self._barren_local_z_wp,
            self._barren_count_wp,
            self._soil_sediment_lut_wp,
            int(self._sea_level_z),
            float(chance_per_step), int(self._SURFACE_LIGHT_MIN), self._cached_step_count_wp,
            self._time_of_day_wp, self._cached_light_edits,
        ],
        device=self.device,
    )


def _build_globo_grass_index(self) -> None:
    N = self.num_worlds
    cap = int(self._MAX_GRASS_PER_WORLD)
    self._grass_local_x = torch.zeros((N, cap), dtype=torch.int32, device=self.torch_device)
    self._grass_local_y = torch.zeros_like(self._grass_local_x)
    self._grass_local_z = torch.zeros_like(self._grass_local_x)
    self._grass_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._grass_local_x_wp = wp.from_torch(self._grass_local_x, dtype=wp.int32)
    self._grass_local_y_wp = wp.from_torch(self._grass_local_y, dtype=wp.int32)
    self._grass_local_z_wp = wp.from_torch(self._grass_local_z, dtype=wp.int32)
    self._grass_count_wp = wp.from_torch(self._grass_count, dtype=wp.int32)


def _tick_buried_grass(self) -> None:
    from .flora_kernels import tick_globo_buried_grass_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(self)
    world_layout_packet = make_world_layout(self)
    chance_per_step = self._BURIED_GRASS_CHANCE_PER_SECOND * SIMULATION_DT
    wp.launch(
        tick_globo_buried_grass_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage, sliding_packet, world_layout_packet,
            self.point_light.level_wp, self._cached_materials.collision_solid,
            self._grass_local_x_wp, self._grass_local_y_wp, self._grass_local_z_wp,
            self._grass_count_wp,
            self._soil_sediment_lut_wp,
            float(chance_per_step), int(self._BURIED_GRASS_LIGHT_MAX), self._cached_step_count_wp,
            self._cached_light_edits,
        ],
        device=self.device,
    )


def _undersea_substrate_for_block(self, block_id: int) -> int:
    from .blocks import (
        BLOCK_GRAVEL, BLOCK_SAND, BLOCK_SILT,
    )
    from .flora import (
        BLOCK_KELP, BLOCK_SEAGRASS, BLOCK_SEA_LETTUCE, BLOCK_SEA_BEANS,
    )
    if block_id == int(BLOCK_KELP):
        return int(BLOCK_GRAVEL)
    if block_id == int(BLOCK_SEAGRASS):
        return int(BLOCK_SAND)
    if block_id == int(BLOCK_SEA_LETTUCE):
        return int(BLOCK_SILT)
    if block_id == int(BLOCK_SEA_BEANS):
        return int(BLOCK_SAND)
    return int(BLOCK_GRAVEL)


def _build_globo_undersea_index(self) -> None:
    N = self.num_worlds
    cap = int(self._MAX_UNDERSEA_PER_WORLD)
    self._undersea_local_x = torch.zeros((N, cap), dtype=torch.int32, device=self.torch_device)
    self._undersea_local_y = torch.zeros_like(self._undersea_local_x)
    self._undersea_local_z = torch.zeros_like(self._undersea_local_x)
    self._undersea_block = torch.zeros_like(self._undersea_local_x)
    self._undersea_substrate = torch.zeros_like(self._undersea_local_x)
    self._undersea_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._undersea_local_x_wp = wp.from_torch(self._undersea_local_x, dtype=wp.int32)
    self._undersea_local_y_wp = wp.from_torch(self._undersea_local_y, dtype=wp.int32)
    self._undersea_local_z_wp = wp.from_torch(self._undersea_local_z, dtype=wp.int32)
    self._undersea_block_wp = wp.from_torch(self._undersea_block, dtype=wp.int32)
    self._undersea_substrate_wp = wp.from_torch(self._undersea_substrate, dtype=wp.int32)
    self._undersea_count_wp = wp.from_torch(self._undersea_count, dtype=wp.int32)


def _tick_undersea_spread(self) -> None:
    from .flora_kernels import tick_globo_undersea_spread_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(self)
    world_layout_packet = make_world_layout(self)
    chance_per_step = self._UNDERSEA_CHANCE_PER_SECOND * SIMULATION_DT
    wp.launch(
        tick_globo_undersea_spread_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage,
            sliding_packet,
            world_layout_packet,
            self._submerged_flora_pickup_view_wp,
            self._undersea_local_x_wp, self._undersea_local_y_wp, self._undersea_local_z_wp,
            self._undersea_block_wp, self._undersea_substrate_wp,
            self._undersea_count_wp,
            int(BLOCK_WATER),
            float(chance_per_step),
            int(self._UNDERSEA_DENSITY_CAP),
            self._cached_step_count_wp,
        ],
        device=self.device,
    )


def _build_globo_fire_index(self) -> None:
    N = self.num_worlds
    lava_cap = int(self._MAX_LAVA_PER_WORLD)
    self._lava_local_x = torch.zeros((N, lava_cap), dtype=torch.int32, device=self.torch_device)
    self._lava_local_y = torch.zeros_like(self._lava_local_x)
    self._lava_local_z = torch.zeros_like(self._lava_local_x)
    self._lava_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._lava_local_x_wp = wp.from_torch(self._lava_local_x, dtype=wp.int32)
    self._lava_local_y_wp = wp.from_torch(self._lava_local_y, dtype=wp.int32)
    self._lava_local_z_wp = wp.from_torch(self._lava_local_z, dtype=wp.int32)
    self._lava_count_wp = wp.from_torch(self._lava_count, dtype=wp.int32)

    flame_cap = int(self._MAX_FLAMES_PER_WORLD)
    self._flame_local_x = torch.zeros((N, flame_cap), dtype=torch.int32, device=self.torch_device)
    self._flame_local_y = torch.zeros_like(self._flame_local_x)
    self._flame_local_z = torch.zeros_like(self._flame_local_x)
    self._flame_source_x = torch.zeros_like(self._flame_local_x)
    self._flame_source_y = torch.zeros_like(self._flame_local_x)
    self._flame_source_z = torch.zeros_like(self._flame_local_x)
    self._flame_ttl = torch.zeros((N, flame_cap), dtype=torch.float32, device=self.torch_device)
    self._flame_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._flame_local_x_wp = wp.from_torch(self._flame_local_x, dtype=wp.int32)
    self._flame_local_y_wp = wp.from_torch(self._flame_local_y, dtype=wp.int32)
    self._flame_local_z_wp = wp.from_torch(self._flame_local_z, dtype=wp.int32)
    self._flame_source_x_wp = wp.from_torch(self._flame_source_x, dtype=wp.int32)
    self._flame_source_y_wp = wp.from_torch(self._flame_source_y, dtype=wp.int32)
    self._flame_source_z_wp = wp.from_torch(self._flame_source_z, dtype=wp.int32)
    self._flame_ttl_wp = wp.from_torch(self._flame_ttl, dtype=wp.float32)
    self._flame_count_wp = wp.from_torch(self._flame_count, dtype=wp.int32)

    ember_cap = int(self._MAX_EMBERS_PER_WORLD)
    self._ember_local_x = torch.zeros((N, ember_cap), dtype=torch.int32, device=self.torch_device)
    self._ember_local_y = torch.zeros_like(self._ember_local_x)
    self._ember_local_z = torch.zeros_like(self._ember_local_x)
    self._ember_ttl = torch.zeros((N, ember_cap), dtype=torch.float32, device=self.torch_device)
    self._ember_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._ember_local_x_wp = wp.from_torch(self._ember_local_x, dtype=wp.int32)
    self._ember_local_y_wp = wp.from_torch(self._ember_local_y, dtype=wp.int32)
    self._ember_local_z_wp = wp.from_torch(self._ember_local_z, dtype=wp.int32)
    self._ember_ttl_wp = wp.from_torch(self._ember_ttl, dtype=wp.float32)
    self._ember_count_wp = wp.from_torch(self._ember_count, dtype=wp.int32)

    from warpcraft.engine.kernel_components import PendingEditQueue
    edit_q_cap = 2048
    self._fire_edit_q_local_x = torch.zeros((N, edit_q_cap), dtype=torch.int32, device=self.torch_device)
    self._fire_edit_q_local_y = torch.zeros_like(self._fire_edit_q_local_x)
    self._fire_edit_q_local_z = torch.zeros_like(self._fire_edit_q_local_x)
    self._fire_edit_q_block = torch.zeros((N, edit_q_cap), dtype=torch.uint8, device=self.torch_device)
    self._fire_edit_q_placed = torch.zeros_like(self._fire_edit_q_block)
    self._fire_edit_q_count = torch.zeros((N,), dtype=torch.int32, device=self.torch_device)
    self._fire_edit_queue = PendingEditQueue()
    self._fire_edit_queue.count = wp.from_torch(self._fire_edit_q_count, dtype=wp.int32)
    self._fire_edit_queue.local_x = wp.from_torch(self._fire_edit_q_local_x, dtype=wp.int32)
    self._fire_edit_queue.local_y = wp.from_torch(self._fire_edit_q_local_y, dtype=wp.int32)
    self._fire_edit_queue.local_z = wp.from_torch(self._fire_edit_q_local_z, dtype=wp.int32)
    self._fire_edit_queue.block = wp.from_torch(self._fire_edit_q_block, dtype=wp.uint8)
    self._fire_edit_queue.placed = wp.from_torch(self._fire_edit_q_placed, dtype=wp.uint8)
    self._fire_edit_queue.capacity = int(edit_q_cap)



def _reset_globo_fire_state(self, world_indices=None) -> None:
    if world_indices is None:
        self._flame_count.zero_()
        self._ember_count.zero_()
        self._flame_ttl.zero_()
        self._ember_ttl.zero_()
        return
    from warpcraft.engine.world_selection import world_mask, fill_world_rows
    mask = world_mask(world_indices.to(torch.int32), self.num_worlds)
    for target in (self._flame_count,self._ember_count,self._flame_ttl,self._ember_ttl):
        fill_world_rows(target,mask,0)


def _tick_fire(self) -> None:
    from .fire_kernels import (
        tick_globo_flames_kernel,
        tick_globo_embers_kernel,
        tick_globo_lava_sparks_kernel,
        tick_globo_lava_player_damage_kernel,
    )
    from warpcraft.engine.persistent_edit_kernels import (
        drain_window_edits_kernel,
        reset_pending_edits_kernel,
    )
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(self)
    world_layout_packet = make_world_layout(self)
    self.point_light.needs_update = True
    q = self._fire_edit_queue
    drain_dim = (self.num_worlds,)

    def _drain() -> None:
        wp.launch(
            drain_window_edits_kernel,
            dim=drain_dim,
            inputs=[
                self._cached_world_storage,
                sliding_packet, world_layout_packet, q,
            ],
            device=self.device,
        )
        wp.launch(
            reset_pending_edits_kernel,
            dim=(self.num_worlds,),
            inputs=[q],
            device=self.device,
        )

    wp.launch(
        reset_pending_edits_kernel,
        dim=(self.num_worlds,),
        inputs=[q],
        device=self.device,
    )
    wp.launch(
        tick_globo_flames_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage,
            self._cached_materials,
            sliding_packet,
            world_layout_packet,
            q,
            self._fire_state,
            self._rain_active_wp,
            self.point_light.level_wp,
            int(self._sea_level_z),
            self.point_light.dirty_wp,
            self._cached_step_count_wp,
        ],
        device=self.device,
    )
    _drain()
    wp.launch(
        tick_globo_embers_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage,
            self._cached_materials,
            sliding_packet,
            world_layout_packet,
            q,
            self._fire_state,
            self._rain_active_wp,
            self.point_light.level_wp,
            int(self._sea_level_z),
            self.point_light.dirty_wp,
            self._cached_step_count_wp,
        ],
        device=self.device,
    )
    _drain()
    wp.launch(
        tick_globo_lava_sparks_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage,
            self._cached_materials,
            sliding_packet,
            world_layout_packet,
            q,
            self._lava_local_x_wp,
            self._lava_local_y_wp,
            self._lava_local_z_wp,
            self._lava_count_wp,
            self._fire_state,
            float(self._LAVA_SPARK_PER_SECOND * SIMULATION_DT),
            self._cached_light_edits,
            self._cached_step_count_wp,
        ],
        device=self.device,
    )
    _drain()
    wp.launch(
        tick_globo_lava_player_damage_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage,
            sliding_packet, world_layout_packet,
            self._cached_player_state,
            float(self._LAVA_EXTRA_DAMAGE_PER_SECOND * SIMULATION_DT),
        ],
        device=self.device,
    )


def _inject_globo_flame(
    self, *, world: int, local_x: int, local_y: int, local_z: int,
    source_x: int, source_y: int, source_z: int,
    ttl: float = 35.0,
) -> None:
    """Test hook — splice a flame into the per-world tick list."""
    cap = int(self._MAX_FLAMES_PER_WORLD)
    idx = int(self._flame_count[world].item())
    if idx >= cap:
        return
    self.world.voxels[world, local_x, local_y, local_z] = int(BLOCK_FLAME)
    self._flame_local_x[world, idx] = int(local_x)
    self._flame_local_y[world, idx] = int(local_y)
    self._flame_local_z[world, idx] = int(local_z)
    self._flame_source_x[world, idx] = int(source_x)
    self._flame_source_y[world, idx] = int(source_y)
    self._flame_source_z[world, idx] = int(source_z)
    self._flame_ttl[world, idx] = float(ttl)
    self._flame_count[world] = idx + 1


def _inject_globo_thorns(
    self, *, world: int, local_x: int, local_y: int, local_z: int,
) -> None:
    from .flora import BLOCK_THORNS as _T_BLOCK
    cap = int(self._MAX_THORNS_PER_WORLD)
    idx = int(self._thorns_count[world].item())
    if idx >= cap:
        return
    self.world.voxels[world, local_x, local_y, local_z] = int(_T_BLOCK)
    self._thorns_local_x[world, idx] = int(local_x)
    self._thorns_local_y[world, idx] = int(local_y)
    self._thorns_local_z[world, idx] = int(local_z)
    self._thorns_count[world] = idx + 1
