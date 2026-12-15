from __future__ import annotations

# A Globo reset combines the engine's terrain/spawn phases with task-owned
# survival, inventory, flora and actor state. The selection stays resident on
# device, including empty ticks; resetting one world leaves siblings intact.
import warp as wp

from warpcraft.engine.kernel_components import PlayerState, SlidingWindowState, PersistentEditOverlay
from warpcraft.engine.block_breaking import BlockBreakProgress
from warpcraft.engine.item_storage import DroppedItemWarpView
from .kernels import GloboEggState, GloboSurvivalOutputs, GloboInventoryState
from .temperature_state import GloboFireState
from .runtime_rules import GloboComponent
from .blocks import BLOCK_EGG


@wp.struct
class GloboEpisodeGenerationState:
    counter: wp.array(dtype=wp.int64)
    seed_mix: wp.array(dtype=wp.int64)


@wp.kernel
def advance_episode_generation_kernel(indices: wp.array(dtype=wp.int32), state: GloboEpisodeGenerationState):
    world = indices[wp.tid()]
    if world >= 0:
        state.counter[world] += wp.int64(1)
        state.seed_mix[world] = ((wp.int64(world)*wp.int64(2654435761)) ^
                                (state.counter[world]*wp.int64(2246822519))) & wp.int64(0x7fffffff)


@wp.struct
class GloboResetState:
    time: wp.array(dtype=wp.float32)
    eggs: GloboEggState
    survival: GloboSurvivalOutputs
    inventory: GloboInventoryState
    fire: GloboFireState
    breaking: BlockBreakProgress
    items: DroppedItemWarpView
    lightning_burst: wp.array(dtype=wp.int32)
    lightning_flash: wp.array(dtype=wp.int32)
    previous_x: wp.array(dtype=wp.int32)
    previous_y: wp.array(dtype=wp.int32)
    active_count: wp.array(dtype=wp.int32)
    home_count: int


@wp.kernel
def reset_auxiliary_state_kernel(indices: wp.array(dtype=wp.int32), player: PlayerState,
        sliding: SlidingWindowState, rules: GloboComponent, state: GloboResetState):
    world = indices[wp.tid()]
    if world < 0:
        return
    player.health[world] = rules.survival.health_max
    player.hunger[world] = rules.survival.hunger_max
    player.thirst[world] = rules.survival.thirst_max
    player.energy[world] = rules.survival.energy_max
    player.air[world] = rules.breathing.air_max
    player.body_temp[world] = 37.0
    player.fall_distance[world] = 0.0
    player.selected_block[world] = BLOCK_EGG
    player.score[world] = 0.0
    for slot in range(player.inventory.shape[1]):
        player.inventory[world,slot] = 0
    state.time[world] = rules.clock.day_start_time
    state.survival.is_sleeping[world] = 0
    # Hit and strike effects end with the episode instead of carrying a red
    # vignette, a punch cooldown or a lightning burst into the next one.
    state.survival.damage_flash[world] = 0.0
    state.survival.punch_timer[world] = 0.0
    state.lightning_burst[world] = 0
    state.lightning_flash[world] = 0
    state.survival.heal_rate[world] = 0.0
    state.survival.hunger_rate[world] = 0.0
    state.survival.thirst_rate[world] = 0.0
    state.survival.energy_rate[world] = 0.0
    state.survival.external_temp[world] = 0.0
    state.inventory.selected_hotbar_slot[world] = 0
    for slot in range(state.inventory.loot_count.shape[1]):
        state.inventory.loot_count[world,slot] = 0
        state.inventory.loot_block_id[world,slot] = 0
    for slot in range(state.eggs.egg_timer.shape[1]):
        state.eggs.egg_timer[world,slot] = 0
    state.breaking.x[world] = -1
    state.breaking.y[world] = -1
    state.breaking.z[world] = -1
    state.breaking.ticks[world] = 0
    state.active_count[world] = state.home_count
    state.previous_x[world] = sliding.window_origin_x[world]
    state.previous_y[world] = sliding.window_origin_y[world]
    state.items.count[world] = 0
    for slot in range(state.items.max_count):
        state.items.block_id[world,slot] = 0
        state.items.stack_count[world,slot] = 0
        state.items.vel_z[world,slot] = 0.0
    state.fire.flame_count[world] = 0
    state.fire.ember_count[world] = 0
    for slot in range(state.fire.flame_ttl.shape[1]):
        state.fire.flame_ttl[world,slot] = 0.0
    for slot in range(state.fire.ember_ttl.shape[1]):
        state.fire.ember_ttl[world,slot] = 0.0


# A reset clears the placed-block mask: blocks placed last episode are
# terrain again.
@wp.kernel
def clear_placed_mask_kernel(indices: wp.array(dtype=wp.int32), placed: wp.array4d(dtype=wp.uint8)):
    slot,x,y,z = wp.tid()
    world = indices[slot]
    if world < 0:
        return
    placed[world,x,y,z] = wp.uint8(0)



@wp.kernel
def clear_reset_edit_coordinates_kernel(indices: wp.array(dtype=wp.int32), edits: PersistentEditOverlay):
    slot,edit = wp.tid()
    world = indices[slot]
    if world >= 0:
        edits.source_x[world,edit] = -1
        edits.source_y[world,edit] = -1
        edits.source_z[world,edit] = -1

def reset_pending_worlds(self):
    self.collect_pending_reset_world_indices()
    # A reset world's point light comes from the engine propagation, like after
    # any edit, so the first frames of an episode match the rest of it.
    self.point_light.dirty.masked_fill_(self.reset_selection.mask, 1)
    self.point_light.needs_update = True
    if self.profile_host_dispatch:
        if self.reset_selection.any_selected.numpy()[0] != 0:
            _reset_selected_worlds(self)
    else:
        self.reset_selection.launch(lambda: _reset_selected_worlds(self))


def _reset_selected_worlds(self):
    from warpcraft.engine.runtime_api import advance_spawn_jitter_seed
    from warpcraft.engine.runtime_packets import build_standard_reset_inputs
    from warpcraft.engine.runtime_kernels import maybe_reset_prep_kernel, maybe_reset_finalize_kernel
    from warpcraft.engine.reset_kernels import (
        parallel_reset_hash_clear_kernel, parallel_reset_refill_kernel, RESET_REFILL_LANES_PER_WORLD,
    )
    from warpcraft.engine.world_selection import clear_selected_flags_kernel
    from warpcraft.engine.worldgen_noise import WorldGenMode
    from .mob_hatch_kernels import reset_batched_mob_homes_kernel

    indices = self.reset_selection.indices
    context = build_standard_reset_inputs(self)
    advance_spawn_jitter_seed(self)
    wp.launch(maybe_reset_prep_kernel,dim=self.num_worlds,
        inputs=[context.world_storage,context.episode_state,context.sliding_window,
                context.world_layout,context.reset_policy],device=self.device)
    if self.edit_hash_capacity:
        wp.launch(parallel_reset_hash_clear_kernel,dim=(self.num_worlds,self.edit_hash_capacity),
            inputs=[context.world_storage.edits,context.episode_state,context.reset_policy],device=self.device)
    wp.launch(clear_reset_edit_coordinates_kernel,dim=(self.num_worlds,self.edit_capacity),
        inputs=[wp.from_torch(indices),context.world_storage.edits],device=self.device)
    if self.terrain.is_generated:
        from .flora_kernels import (advance_pulse_reset_seed_kernel,
            clear_pulse_blossom_identities_kernel, reset_globo_pulse_blossom_state_kernel)
        # Only an episode reset discards phases and advances dormant RNG.
        # The terrain provider also serves position recenters, which preserve
        # surviving plants instead of starting a new episode's hazard cycle.
        indices_wp = wp.from_torch(indices)
        wp.launch(advance_pulse_reset_seed_kernel,dim=1,
                  inputs=[indices_wp,wp.from_torch(self._pb_reset_seed)],device=self.device)
        wp.launch(clear_pulse_blossom_identities_kernel,
                  dim=(self.num_worlds,self._MAX_PULSE_BLOSSOMS_PER_WORLD),
                  inputs=[indices_wp,self._pb_phases],device=self.device)
        if self.config.seed_mode == WorldGenMode.RANDOM:
            state = GloboEpisodeGenerationState()
            state.counter,state.seed_mix = wp.from_torch(self._terrain_episode_counter),wp.from_torch(self._terrain_seed_mix)
            wp.launch(advance_episode_generation_kernel,dim=self.num_worlds,
                      inputs=[wp.from_torch(indices),state],device=self.device)
        self.terrain.fill_windows(self,indices)
        wp.launch(reset_globo_pulse_blossom_state_kernel,
                  dim=(self.num_worlds,self._MAX_PULSE_BLOSSOMS_PER_WORLD),
                  inputs=[indices_wp,self._pb_state_wp,self._pb_timer_wp,
                          wp.from_torch(self._pb_reset_seed),
                          self.config.pulse_blossom_dormant_min_seconds,
                          self.config.pulse_blossom_dormant_max_seconds],device=self.device)
    else:
        wp.launch(parallel_reset_refill_kernel,dim=(self.num_worlds,int(RESET_REFILL_LANES_PER_WORLD)),
            inputs=[context.world_storage,context.sliding_window,context.world_layout,
                    context.episode_state,context.reset_policy],device=self.device)
    wp.launch(maybe_reset_finalize_kernel,dim=self.num_worlds,
        inputs=[context.world_storage,context.block_rules,context.episode_state,context.player_state,
                context.sliding_window,context.world_layout,context.reset_policy],device=self.device)
    packets = self.step_kernel_inputs()
    state = GloboResetState()
    state.time,state.eggs,state.survival,state.inventory = self._time_of_day_wp,packets[9],packets[10],packets[11]
    state.fire,state.breaking,state.items = packets[16],self.block_breaking.wp,self._dropped_items.wp
    state.previous_x,state.previous_y = self._prev_window_origin_x_wp,self._prev_window_origin_y_wp
    state.lightning_burst,state.lightning_flash = self._lightning_burst_counter_wp,self._lightning_flash_active_wp
    state.active_count,state.home_count = self._mob_active_count_wp,self._mob_home_count
    wp.launch(reset_auxiliary_state_kernel,dim=self.num_worlds,
        inputs=[wp.from_torch(indices),context.player_state,context.sliding_window,
                self._cached_globo_component,state],device=self.device)
    wp.launch(clear_placed_mask_kernel,dim=tuple(self.world.voxels.shape),
        inputs=[wp.from_torch(indices),self.bindings.world.placed_mask],device=self.device)
    if not self.terrain.is_generated:
        wp.launch(clear_selected_flags_kernel,dim=self.num_worlds,
                  inputs=[wp.from_torch(indices),self.point_light.dirty_wp],device=self.device)
        self._reset_globo_pulse_blossom_state(indices)
        wp.launch(reset_batched_mob_homes_kernel,dim=(self.num_worlds,self.mobs.alive.shape[1]),
            inputs=[wp.from_torch(indices),self._mob_window_state.homes,self._cached_mob_storage,wp.from_torch(self._mob_species_max_hp_cpu),
                    wp.from_torch(self._mob_species_energy_max_cpu)],device=self.device)
