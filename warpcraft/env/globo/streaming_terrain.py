from __future__ import annotations

# Globo's generator consumes device-selected worlds in bounded batches. The
# same persistent workspaces serve resets and exposed slabs; generated terrain,
# cached tree decisions, flora and stored height/biome fields keep their existing
# reconstruction order. Neither origins nor episode seeds visit the host.
import os
import time

import torch
import warp as wp

from warpcraft.engine.grid_types import make_grid_shape, make_window_voxel_view
from warpcraft.engine.world_selection import DeviceWorldSelection
from warpcraft.engine.selected_cells import compact_selected_worlds_kernel
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
from .generation_workspace import TerrainGenerationWorkspace
from .terrain_dispatch import (
    RESET_REGION, REFILL_REGION, TERRAIN_FRONTIER, TREE_CACHE_FRONTIER,
    allocate_region_state, prepare_region_state_kernel, scatter_reset_region_kernel,
    commit_tree_cache_kernel,
)
from . import world_gen_batched as generation

# Small device batches bound the empty cell grid when only a few windows slide.
# Full resets reuse the same workspace in consecutive batches.
GENERATION_BATCH_CAPACITY = 128


class GloboStreamingTerrain:
    def __init__(self, environment, world_seed: int):
        self.environment = environment
        self.world_seed = world_seed
        self.capacity = min(environment.num_worlds,GENERATION_BATCH_CAPACITY)
        self.packed_worlds = torch.full((environment.num_worlds,),-1,dtype=torch.int32,device=environment.torch_device)
        self.packed_worlds_wp = wp.from_torch(self.packed_worlds)
        self.packed_count = wp.zeros(1,dtype=wp.int32,device=environment.device)
        self.halo = environment._gen_tree_halo
        self.tree_specs = int(environment._gen_tree_tables.num_specs)
        self.wx,self.wy,self.wz = environment.window_shape
        self.rx,self.ry = self.wx+2*self.halo,self.wy+2*self.halo
        self.validate_cache = os.environ.get('GLOBO_VALIDATE_TREE_CACHE') == '1'
        self.profile_flip = os.environ.get('GLOBO_FLIP_PROFILE') == '1'
        if self.validate_cache or self.profile_flip or generation._PROFILE_GEN:
            environment.profile_host_dispatch = True
        self.reset_selection = self._selection()
        self.reset_region = allocate_region_state(self.reset_selection)
        self.reset_workspace = self._workspace(self.rx,self.ry,self.wx,self.wy)
        self.refill_selections = [self._selection(),self._selection()]
        self.refill_regions = [allocate_region_state(s) for s in self.refill_selections]
        page = WINDOW_PAGE_SIZE_XY
        self.refill_workspaces = [self._workspace(page+2*self.halo,self.ry,page,self.wy),
                                  self._workspace(self.rx,page+2*self.halo,self.wx,page)]
        self.front_selections = [self._selection(),self._selection()]
        self.front_regions = [allocate_region_state(s) for s in self.front_selections]
        self.band_selections = [self._selection(),self._selection()]
        self.band_regions = [allocate_region_state(s) for s in self.band_selections]
        self.front_workspaces = [self._workspace(page,self.ry,0,0),self._workspace(self.rx,page,0,0)]
        self.tree_scratch = wp.zeros((self.capacity,self.tree_specs,self.rx,self.ry),
                                      dtype=wp.uint8,device=environment.device)
        self.validation_workspaces = []
        if self.validate_cache:
            for workspace in self.refill_workspaces:
                self.validation_workspaces.append(self._workspace(*workspace.region.shape[1:3],0,0))
        self.validation_errors = wp.zeros(1,dtype=wp.int32,device=environment.device)
        self._initialize_mob_state()
        if self.profile_flip:
            environment._flip_prof = {"front":0.0,"gather":0.0,"feat":0.0,"n":0}

    def _selection(self):
        return DeviceWorldSelection.allocate(self.capacity,self.environment.torch_device)

    def _workspace(self, x, y, feature_x, feature_y):
        return TerrainGenerationWorkspace.allocate((self.capacity,x,y,self.wz),
                    (feature_x,feature_y),self.tree_specs,self.environment.device)

    def _prepare(self, source, state, kind, axis):
        env = self.environment
        state.any_selected.zero_()
        wp.launch(prepare_region_state_kernel,dim=self.capacity,
                  inputs=[source,env._cached_sliding,env._cached_geometry,
                          wp.from_torch(env._terrain_seed_mix),
                          wp.from_torch(env._tree_cache_ox) if self.tree_specs else None,
                          wp.from_torch(env._tree_cache_oy) if self.tree_specs else None,
                          int(self.tree_specs>0),self.halo,kind,axis,state],device=env.device)

    def _launch(self, selection, work):
        # Explicit diagnostics may read a selection to time individual passes.
        # Production uses the conditional graph and performs no readback.
        if self.environment.profile_host_dispatch or generation._PROFILE_GEN:
            if selection.any_selected.numpy()[0] != 0:
                work()
        else:
            selection.launch(work)

    def fill_windows(self, indices):
        env = self.environment
        indices = torch.as_tensor(indices,dtype=torch.int32,device=env.torch_device)
        self._pack_worlds(wp.from_torch(indices))
        for start in range(0,indices.numel(),self.capacity):
            self.reset_selection.select_batch(self.packed_worlds,start)
            self._launch(self.reset_selection,self._fill_batch)

    def _pack_worlds(self, indices):
        # Sparse IDs spread across the original slots must share generator
        # batches. Keep the unused tail at -1 for the fixed-capacity loop;
        # neither the compact count nor the selected IDs leave the device.
        self.packed_worlds.fill_(-1)
        self.packed_count.zero_()
        wp.launch(compact_selected_worlds_kernel,dim=indices.shape[0],
            inputs=[indices,self.packed_worlds_wp,self.packed_count],device=self.environment.device)

    def _fill_batch(self):
        env,workspace,state = self.environment,self.reset_workspace,self.reset_region
        self._prepare(self.reset_selection.indices_wp,state,RESET_REGION,0)
        generation.generate_region_batched(workspace.region,workspace.overlay,workspace=workspace,world_indices_wp=state.worlds,
            origins_x_wp=state.origin_x,origins_y_wp=state.origin_y,seed_mix_wp=state.seed_mix,
            tables=env._batched_gen_tables,tree_tables=env._gen_tree_tables,
            fused_flora=env._gen_fused_flora,submerged_lut_wp=env._gen_submerged_lut,
            center=(self.halo,self.halo,self.wx,self.wy),tree_record_out=workspace.tree_record)
        wp.launch(scatter_reset_region_kernel,dim=workspace.region.shape,
                  inputs=[state,self.halo,workspace.region,workspace.overlay,workspace.prefeature_height,
                          workspace.biome,env.bindings.world.voxels,env._submerged_flora_window_wp,
                          env._hm_store_wp,env._biome_store_wp],device=env.device)
        if self.tree_specs:
            self._commit_cache(state,workspace.tree_record)
        self._hatch_mobs(state,workspace)
        from .flora_kernels import restore_pulse_blossom_blocks_kernel
        window = make_window_voxel_view(voxels=env.bindings.world.voxels,
            sliding_enabled=env.bindings.sliding.sliding_enabled,
            ring_base_px=env.bindings.sliding.ring_base_px,
            ring_base_py=env.bindings.sliding.ring_base_py)
        wp.launch(restore_pulse_blossom_blocks_kernel,
                  dim=(self.capacity,env._MAX_PULSE_BLOSSOMS_PER_WORLD),
                  inputs=[state.worlds,window,env._cached_sliding,
                          env._cached_geometry,env._pb_phases],device=env.device)
        env._scan_special_blocks_batched(self.reset_selection.indices)

    def _commit_cache(self, state, source):
        env = self.environment
        wp.launch(commit_tree_cache_kernel,dim=source.shape,
                  inputs=[state,source,wp.from_torch(env._tree_basez),env._cached_sliding,
                          wp.from_torch(env._tree_cache_ox),wp.from_torch(env._tree_cache_oy)],device=env.device)

    def refill_slabs(self, request):
        selection = self.refill_selections[request.axis]
        self._pack_worlds(request.world_indices_wp)
        for start in range(0,request.world_indices.numel(),self.capacity):
            selection.select_batch(self.packed_worlds,start)
            self._launch(selection,lambda: self._refill_batch(request.axis))
        if self.validate_cache and self.validation_errors.numpy()[0] != 0:
            raise AssertionError('tree-cache slice differs from fresh generation')

    def _write_tree_band(self, axis):
        env,workspace,state = self.environment,self.front_workspaces[axis],self.band_regions[axis]
        generation.stage_terrain_batched(workspace.region,workspace=workspace,world_indices_wp=state.worlds,
            origins_x_wp=state.origin_x,origins_y_wp=state.origin_y,seed_mix_wp=state.seed_mix,
            tables=env._batched_gen_tables,write_center=(0,0,0,0))
        workspace.tree_record.zero_()
        wp.launch(generation.record_trees_kernel,dim=workspace.tree_record.shape,
                  inputs=[state.worlds,workspace.region,workspace.biome,workspace.height,env._gen_tree_tables.is_soil,
                          self.wz,env._gen_tree_tables.spec,env._gen_tree_tables.schem,
                          state.origin_x,state.origin_y,state.seed_mix,workspace.tree_record],device=env.device)
        # This graph is shared by X and Y refills. Read the band's own
        # persistent metadata so an eager first call cannot retain the other
        # refill axis's slot layout in a cached child graph.
        delta = state.cache_dx if axis == 0 else state.cache_dy
        wp.launch(generation.write_tree_band_kernel,dim=workspace.tree_record.shape,
                  inputs=[workspace.tree_record,delta,axis,WINDOW_PAGE_SIZE_XY,self.rx,self.ry,
                          self.tree_scratch],device=env.device)

    def _write_frontier(self, axis):
        from .world_gen_kernels import scatter_frontier_fused_kernel
        env,workspace,state = self.environment,self.front_workspaces[axis],self.front_regions[axis]
        generation.stage_terrain_batched(workspace.region,workspace=workspace,world_indices_wp=state.worlds,
            origins_x_wp=state.origin_x,origins_y_wp=state.origin_y,seed_mix_wp=state.seed_mix,
            tables=env._batched_gen_tables)
        wp.launch(scatter_frontier_fused_kernel,dim=workspace.region.shape,
                  inputs=[workspace.region,workspace.height,workspace.biome,state.worlds,state.local_x,state.local_y,
                          env.bindings.sliding.ring_base_px,env.bindings.sliding.ring_base_py,
                          env.bindings.world.voxels,env._hm_store_wp,env._biome_store_wp],device=env.device)

    def _profile_mark(self, name):
        if not self.profile_flip:
            return
        wp.synchronize_device(self.environment.device)
        now = time.perf_counter()
        totals = self.environment._flip_prof
        totals[name] = totals.get(name,0.0) + now-self._flip_mark_time
        self._flip_mark_time = now

    def _feature_mark(self, name):
        if not self.profile_flip:
            return
        wp.synchronize_device(self.environment.device)
        now = time.perf_counter()
        totals = self.environment._flip_prof
        totals[name] = totals.get(name,0.0) + now-self._feature_mark_time
        self._feature_mark_time = now

    def _refill_batch(self, axis):
        from .world_gen_kernels import gather_strip_fused_kernel,write_strip_batched_kernel
        from .submerged_flora_kernels import write_strip_into_overlay_window_batched_kernel
        env = self.environment
        workspace,state = self.refill_workspaces[axis],self.refill_regions[axis]
        self._prepare(self.refill_selections[axis].indices_wp,state,REFILL_REGION,axis)
        if self.tree_specs:
            self.tree_scratch.zero_()
            wp.launch(generation.shift_tree_cache_kernel,dim=self.tree_scratch.shape,
                      inputs=[wp.from_torch(env._tree_basez),state.worlds,state.cache_dx,state.cache_dy,
                              WINDOW_PAGE_SIZE_XY,self.rx,self.ry,self.tree_scratch],device=env.device)
            for band_axis in (0,1):
                self._prepare(state.worlds,self.band_regions[band_axis],TREE_CACHE_FRONTIER,band_axis)
                self._launch(self.band_selections[band_axis],
                             lambda band_axis=band_axis: self._write_tree_band(band_axis))
            wp.launch(generation.gather_strip_rec_kernel,dim=workspace.tree_record.shape,
                      inputs=[self.tree_scratch,state.dx,state.dy,axis,self.wx,self.wy,
                              WINDOW_PAGE_SIZE_XY,workspace.tree_record],device=env.device)
            self._commit_cache(state,self.tree_scratch)
        if self.profile_flip:
            wp.synchronize_device(env.device)
            self._flip_mark_time = time.perf_counter()
        for front_axis in (0,1):
            self._prepare(state.worlds,self.front_regions[front_axis],TERRAIN_FRONTIER,front_axis)
            self._launch(self.front_selections[front_axis],lambda front_axis=front_axis: self._write_frontier(front_axis))
        self._profile_mark("front")
        wp.launch(gather_strip_fused_kernel,dim=workspace.region.shape,
                  inputs=[env.bindings.world.voxels,env._hm_store_wp,env._biome_store_wp,state.worlds,
                          state.local_x,state.local_y,env.bindings.sliding.ring_base_px,
                          env.bindings.sliding.ring_base_py,workspace.region,workspace.height,workspace.biome],device=env.device)
        self._profile_mark("gather")
        if self.validate_cache and self.tree_specs:
            self._validate_tree_record(axis,state,workspace)
        swx,swy = (WINDOW_PAGE_SIZE_XY,self.wy) if axis == 0 else (self.wx,WINDOW_PAGE_SIZE_XY)
        if self.profile_flip:
            self._feature_mark_time = time.perf_counter()
        generation.stage_features_batched(workspace.region,workspace.overlay,workspace=workspace,world_indices_wp=state.worlds,
            origins_x_wp=state.origin_x,origins_y_wp=state.origin_y,seed_mix_wp=state.seed_mix,
            biome_map=workspace.biome,hm=workspace.height,tables=env._batched_gen_tables,
            tree_tables=env._gen_tree_tables,fused_flora=env._gen_fused_flora,
            submerged_lut_wp=env._gen_submerged_lut,feature_center=(self.halo,self.halo,swx,swy),
            tree_record_in=workspace.tree_record,_mark=self._feature_mark)
        self._profile_mark("feat")
        if self.profile_flip:
            totals = env._flip_prof
            totals["n"] += 1
            if totals["n"] % 500 == 0:
                total = totals["front"]+totals["gather"]+totals["feat"]
                print(f"[flip-prof n={totals['n']:,} axis={axis}] "
                      f"share front={totals['front']/total:.0%} "
                      f"gather={totals['gather']/total:.0%} feat={totals['feat']/total:.0%}")
        dimensions = (self.capacity,swx,swy,self.wz)
        wp.launch(write_strip_batched_kernel,dim=dimensions,
                  inputs=[workspace.region,self.halo,state.worlds,axis,state.dx,state.dy,
                          env._cached_world_storage,env._cached_sliding,env._cached_geometry],device=env.device)
        overlay_window = make_window_voxel_view(voxels=env._submerged_flora_window_wp,
            sliding_enabled=env.bindings.sliding.sliding_enabled,
            ring_base_px=env.bindings.sliding.ring_base_px,ring_base_py=env.bindings.sliding.ring_base_py)
        wp.launch(write_strip_into_overlay_window_batched_kernel,dim=dimensions,
                  inputs=[workspace.overlay,self.halo,state.worlds,axis,state.dx,state.dy,overlay_window,
                          make_grid_shape(self.wx,self.wy,self.wz),env._cached_geometry],device=env.device)
        env._scan_pulse_blossoms_batched(self.refill_selections[axis].indices)

    def _initialize_mob_state(self):
        from .mob_hatch_kernels import _build_spec_table
        from .spawn_specs import GLOBO_SPAWN_SPECS
        from .blocks import SOIL_BLOCKS
        env = self.environment
        self.mob_specs = _build_spec_table(GLOBO_SPAWN_SPECS,frozenset(map(int,SOIL_BLOCKS)),0,env.device)
        shape = (self.capacity,len(GLOBO_SPAWN_SPECS))
        self.mob_roll = wp.zeros(shape,dtype=wp.int32,device=env.device)
        self.mob_noise = wp.zeros(shape,dtype=wp.int32,device=env.device)
        self.mob_field = wp.zeros((self.capacity,self.wx,self.wy),dtype=wp.int32,device=env.device)
        self.mob_nodes = wp.zeros_like(self.mob_field)
        self.mob_homes = env._mob_window_state.homes

    def _hatch_mobs(self, state, workspace):
        from .mob_hatch_kernels import (
            prepare_mob_seeds_kernel,hatch_mob_field_batched_kernel,emit_herds_batched_kernel,
            compact_batched_mob_homes_kernel,reset_batched_mob_homes_kernel,
        )
        env,h = self.environment,self.halo
        center = (slice(None),slice(h,h+self.wx),slice(h,h+self.wy))
        voxels = workspace.region[(*center,slice(None))]
        height = workspace.prefeature_height[center]
        seabed,stone = workspace.seabed[center],workspace.stone_height[center]
        wp.launch(generation.derive_heightmaps_batched_kernel,dim=(self.capacity,self.wx,self.wy),
                  inputs=[state.worlds,voxels,self.wz,height,seabed,stone],device=env.device)
        self.mob_field.zero_()
        wp.launch(prepare_mob_seeds_kernel,dim=self.mob_roll.shape,
                  inputs=[state,self.mob_specs,self.world_seed,self.mob_roll,self.mob_noise],device=env.device)
        wp.launch(hatch_mob_field_batched_kernel,dim=self.mob_field.shape,
                  inputs=[state,voxels,height,self.mob_specs,self.mob_roll,self.mob_noise,h,
                          self.mob_field,self.mob_nodes],device=env.device)
        wp.launch(emit_herds_batched_kernel,dim=self.mob_field.shape,
                  inputs=[state,voxels,height,self.mob_specs,self.mob_roll,self.mob_noise,h,
                          self.mob_field,self.mob_nodes],device=env.device)
        wp.launch(compact_batched_mob_homes_kernel,dim=self.capacity,
                  inputs=[state,self.mob_field,height,self.mob_homes,h,env.window_origin_z,env._mob_home_count],device=env.device)
        wp.launch(reset_batched_mob_homes_kernel,dim=(self.capacity,env.mobs.alive.shape[1]),
                  inputs=[state.worlds,self.mob_homes,env._cached_mob_storage,
                          wp.from_torch(env._mob_species_max_hp_cpu),wp.from_torch(env._mob_species_energy_max_cpu)],device=env.device)

    def _validate_tree_record(self, axis, state, workspace):
        env = self.environment
        validation = self.validation_workspaces[axis]
        generation.stage_terrain_batched(validation.region,workspace=validation,world_indices_wp=state.worlds,
            origins_x_wp=state.origin_x,origins_y_wp=state.origin_y,seed_mix_wp=state.seed_mix,
            tables=env._batched_gen_tables)
        validation.tree_record.zero_()
        wp.launch(generation.record_trees_kernel,dim=validation.tree_record.shape,
                  inputs=[state.worlds,validation.region,validation.biome,validation.height,env._gen_tree_tables.is_soil,
                          self.wz,env._gen_tree_tables.spec,env._gen_tree_tables.schem,
                          state.origin_x,state.origin_y,state.seed_mix,validation.tree_record],device=env.device)
        from .terrain_dispatch import validate_tree_record_kernel
        wp.launch(validate_tree_record_kernel,dim=workspace.tree_record.shape,
                  inputs=[state,workspace.tree_record,validation.tree_record,self.validation_errors],device=env.device)
