from __future__ import annotations

# Diamond actor state, activation and rendering orchestration.
# The environment calls these hooks after shared movement and window refill.
# Source-space homes persist while window-local actors activate or deactivate;
# Torch device masks and Warp kernels maintain the compact traversal list.
from typing import Any

import torch
import warp as wp

import warpcraft.engine.runtime_api as engine_api
from warpcraft.engine.constants import (
    BLOCK_BEDROCK,
    MAX_MOBS,
    MOB_AI_DEAD,
    SIMULATION_DT,
)
from warpcraft.engine.grid_types import grid_shape, window_voxel_view
from warpcraft.engine.kernel_components import (
    BlockRules,
    EpisodeState,
    MobStorage,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
    make_block_rules,
    make_camera_basis,
    make_episode_state,
    make_frame_targets,
    make_mob_storage,
    make_player_state,
    make_projectile_storage,
)
from warpcraft.engine.light_propagation import recompute_sky_top_column
from .mob_catalog import CREEPER_FUSE_SECONDS
from warpcraft.engine.mobs.constants import ARROW_VISUAL_RADIUS, MAX_PROJECTILES
from warpcraft.engine.mobs.render_kernels import (
    MobTileBins,
    render_projectiles_kernel,
)
from warpcraft.engine.mobs.step_kernels import (
    apply_mob_melee_attacks_kernel,
    capture_mob_tick_kernel,
    fire_mob_projectiles_kernel,
    make_mob_config,
    shift_mobs_for_window_slide_kernel,
    shift_projectiles_for_window_slide_kernel,
    step_mobs_kernel,
    step_projectiles_kernel,
)
from warpcraft.engine.mobs.tick_state import allocate_mob_tick_snapshot, choose_mob_step_max_blocks
from warpcraft.engine.mob_specs import MobSpeciesTable, build_mob_mesh_bank, build_species_table
from warpcraft.engine.blast_effects import blast_crater_reach, carve_blast_crater, damage_player_in_blast
from warpcraft.engine.runtime_state import MobState, ProjectileState


# Creeper detonation — fired each step after the melee pass.  A creeper whose
# species carries `blast_radius > 0` lights its fuse when the player enters the
# blast radius, counts it down, and detonates at zero: craters a sphere of
# blocks (sparing bedrock), deals `blast_damage` to the player and nearby mobs,
# relights the cratered columns, and removes itself.  Stepping out of range
# resets the fuse (CREEPER_FUSE_SECONDS, from mob_catalog).


@wp.func
def _apply_creeper_blast_for_mob(
    mobs: MobStorage,
    species: MobSpeciesTable,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    player: PlayerState,
    episode: EpisodeState,
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    damage_scale: float,
    sky_top_z: wp.array3d(dtype=wp.int32),
    light_dirty_mask: wp.array(dtype=wp.uint8),
    sky_light_dirty_mask: wp.array(dtype=wp.uint8),
    sky_edit_world_xyz: wp.array2d(dtype=wp.int32),
    sky_edit_radius: wp.array(dtype=wp.int32),
    cave_light_radius: int,
    world: int,
    k: int,
) -> None:
    if k >= in_window_count[world]:
        return
    mob = in_window_indices[world, k]
    if mobs.alive[world, mob] == 0:
        return
    if mobs.ai_state[world, mob] == MOB_AI_DEAD:
        return
    sp_id = mobs.species_id[world, mob]
    blast_radius = species.blast_radius[sp_id]
    if blast_radius <= 0.0:
        return

    mx = mobs.pos[world, mob, 0]
    my = mobs.pos[world, mob, 1]
    mz = mobs.pos[world, mob, 2]
    px = player.pos[world, 0]
    py = player.pos[world, 1]
    pz = player.pos[world, 2]
    pdx = px - mx
    pdy = py - my
    pdz = pz - mz
    player_dist_sq = pdx * pdx + pdy * pdy + pdz * pdz

    blast_damage = species.blast_damage[sp_id]
    blast_radius_sq = blast_radius * blast_radius

    if player_dist_sq > blast_radius_sq:
        mobs.fuse_timer[world, mob] = CREEPER_FUSE_SECONDS
        return
    fuse = mobs.fuse_timer[world, mob] - SIMULATION_DT
    mobs.fuse_timer[world, mob] = fuse
    if fuse > 0.0:
        return

    damage_player_in_blast(player, episode, world, mx, my, mz, blast_radius_sq, blast_damage * damage_scale)

    n_iw = in_window_count[world]
    for i in range(n_iw):
        other = in_window_indices[world, i]
        if other == mob:
            continue
        if mobs.alive[world, other] == 0:
            continue
        odx = mobs.pos[world, other, 0] - mx
        ody = mobs.pos[world, other, 1] - my
        odz = mobs.pos[world, other, 2] - mz
        if odx * odx + ody * ody + odz * odz > blast_radius_sq:
            continue
        new_other_hp = mobs.hp[world, other] - blast_damage
        mobs.hp[world, other] = new_other_hp
        if new_other_hp <= 0.0:
            mobs.alive[world, other] = 0
            mobs.ai_state[world, other] = MOB_AI_DEAD

    r_int = blast_crater_reach(blast_radius)
    foot_x = int(wp.floor(mx))
    foot_y = int(wp.floor(my))
    foot_z = int(wp.floor(mz))
    carve_blast_crater(storage, sliding, geometry, world, foot_x, foot_y, foot_z,
                       r_int, blast_radius_sq, int(BLOCK_BEDROCK))
    window = window_voxel_view(
        storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)

    for bx in range(-r_int, r_int + 1):
        for by in range(-r_int, r_int + 1):
            cx = foot_x + bx
            cy = foot_y + by
            if cx >= 0 and cx < shape.x and cy >= 0 and cy < shape.y:
                recompute_sky_top_column(window, materials.collision_solid, shape, world, cx, cy, sky_top_z)

    light_dirty_mask[world] = wp.uint8(1)
    sky_light_dirty_mask[world] = wp.uint8(1)
    # Swept on a later step, possibly after a slide: record the world cell.
    sky_edit_world_xyz[world, 0] = foot_x + sliding.window_origin_x[world]
    sky_edit_world_xyz[world, 1] = foot_y + sliding.window_origin_y[world]
    sky_edit_world_xyz[world, 2] = foot_z + geometry.window_origin_z
    sky_edit_radius[world] = wp.int32(cave_light_radius)

    mobs.hp[world, mob] = 0.0
    mobs.alive[world, mob] = 0
    mobs.ai_state[world, mob] = MOB_AI_DEAD


@wp.kernel
def apply_creeper_blast_kernel(
    mobs: MobStorage,
    species: MobSpeciesTable,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    player: PlayerState,
    episode: EpisodeState,
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    damage_scale: float,
    sky_top_z: wp.array3d(dtype=wp.int32),
    light_dirty_mask: wp.array(dtype=wp.uint8),
    sky_light_dirty_mask: wp.array(dtype=wp.uint8),
    sky_edit_world_xyz: wp.array2d(dtype=wp.int32),
    sky_edit_radius: wp.array(dtype=wp.int32),
    cave_light_radius: int,
) -> None:
    # One thread per world resolves its in-window mobs in order. Detonations
    # write the player's health, other mobs' HP and the persistent edit
    # table, which hold one writer per world; parallel mobs of one world
    # would race on all three.
    world = wp.tid()
    for k in range(in_window_count[world]):
        _apply_creeper_blast_for_mob(
            mobs, species, storage, materials, sliding, geometry, player, episode,
            in_window_indices, in_window_count, damage_scale, sky_top_z, light_dirty_mask,
            sky_light_dirty_mask, sky_edit_world_xyz, sky_edit_radius, cave_light_radius, world, k
        )


class DiamondMobRuntime:
    _HOSTILE_SPECIES_ID_START = 0
    _HOSTILE_SPECIES_ID_END = 7  # exclusive — 0..6 = zombie/skeleton/creeper/spider/witch/enderman/slime

    _DEFAULT_HOSTILE_CAP = 18

    _HOSTILE_SUNBURN_LIGHT_MIN = 7

    _HOSTILE_SPAWN_RADIUS_MIN = 24.0
    _HOSTILE_SPAWN_RADIUS_MAX = 32.0

    _HOSTILE_DESPAWN_DIST = 32.0

    _SURFACE_SCAN_DEPTH = 16

    _PASSIVE_REGION_HALF = 256

    # The world layout comes from the environment's step inputs, which are
    # rebuilt when streaming generation moves the source origin to the middle
    # of an unbounded world. A copy taken at construction kept the old 40x40
    # source at (0, 0), so blast craters were recorded at the wrong source
    # cells: they healed when the window slid away and back, and the edit
    # landed as air 131,072 blocks away.
    @property
    def _cached_geometry(self):
        return self.env._cached_step_inputs.world_layout

    def __init__(
        self,
        env: Any,
        *,
        catalog,
        hostile_cap: int | None = None,
        passive_cap: int = 256,
        passive_source: str = "gpu",
    ) -> None:
        # `passive_source`: "gpu" = homes rolled on the fly by the GPU seeder each
        # reset (streaming + PREGEN_GPU); "metadata" = homes read once from the
        # world's `mob_positions` (PREGEN_CPU / PROVIDED, the classic path).
        self._passive_source = str(passive_source)
        self.env = env
        self.catalog = catalog

        N = env.num_worlds
        dev = env.torch_device
        device_str = env.device

        # Reserve a stable passive prefix (including off-window homes) and a
        # hostile tail that can fill at night. Only generated homes use passive_cap.
        hostile_slots = self._DEFAULT_HOSTILE_CAP if hostile_cap is None else int(hostile_cap)
        self._hostile_slot_count = min(MAX_MOBS, max(0, hostile_slots))
        if self._passive_source == "metadata":
            self._mob_positions = env.world_metadata.get("mob_positions", []) or []
            passive_slots = len(self._mob_positions)
        else:
            self._mob_positions = []
            passive_slots = max(0, int(passive_cap))
        self._passive_count = min(passive_slots, MAX_MOBS - self._hostile_slot_count)
        self._hostile_slot_start = self._passive_count
        self._mob_render_count = self._passive_count + self._hostile_slot_count
        # Keep Warp views backed even when there are no logical slots.
        self._mob_capacity = max(1, self._mob_render_count)
        mob_shape = (N, self._mob_capacity)

        self.mobs = MobState.allocate(num_worlds=N, max_mobs=self._mob_capacity, device=dev)
        self._hostile_reset_epoch = torch.zeros(env.num_worlds, dtype=torch.int32, device=env.torch_device)
        self._mob_warp_views = self.mobs.to_warp()
        self._mob_storage = make_mob_storage(
            type("_DiamondMobViews", (), self._mob_warp_views)(),
            max_mobs=self._mob_capacity,
        )

        self._mob_tick_snapshot = allocate_mob_tick_snapshot(self._mob_storage)
        self._mob_step_max_blocks = choose_mob_step_max_blocks(device_str)

        self._max_projectiles = MAX_PROJECTILES
        self.projectiles = ProjectileState.allocate(
            num_worlds=N, max_projectiles=MAX_PROJECTILES, device=dev,
        )
        self._projectile_warp_views = self.projectiles.to_warp()
        self._projectile_storage = make_projectile_storage(
            type("_DiamondProjectileViews", (), self._projectile_warp_views)(),
            max_projectiles=MAX_PROJECTILES,
        )

        self._species_table = build_species_table(catalog, device=device_str)

        mesh_groups = [(spec,) for spec in catalog]
        self._mob_mesh = build_mob_mesh_bank(
            mesh_groups,
            num_catalog_species=len(catalog),
            device=device_str,
            torch_device=dev,
        )

        self._cached_camera = make_camera_basis(env.bindings.camera)
        self._cached_frame = make_frame_targets(env.bindings.frame)

        # Screen-tile lists for the mob overlay, sized for every renderable slot.
        self._tile_bins = MobTileBins.allocate(
            num_worlds=N, render_width=env.render_width, render_height=env.render_height,
            max_mobs=self._mob_capacity, device=device_str,
        )

        self._initial_sx = torch.zeros(mob_shape, dtype=torch.int32, device=dev)
        self._initial_sy = torch.zeros(mob_shape, dtype=torch.int32, device=dev)
        self._initial_sz = torch.zeros(mob_shape, dtype=torch.int32, device=dev)
        self._initial_species = torch.zeros(mob_shape, dtype=torch.int32, device=dev)
        self._initial_hp = torch.zeros(mob_shape, dtype=torch.float32, device=dev)
        self._initial_alive = torch.zeros(mob_shape, dtype=torch.int32, device=dev)
        self._species_max_hp = torch.tensor(
            [s.max_hp for s in catalog], dtype=torch.float32, device=dev,
        )

        # PREGEN_CPU / PROVIDED: stamp the shared world's animal positions into the template,
        # broadcast to every world (they all share the one pregen world). The GPU
        # seeder stays off (see `_gpu_mob_seeding_enabled`); `seed_pending` copies
        # this template into the live slate each reset.
        n_meta = self._passive_count if self._passive_source == "metadata" else 0
        if n_meta > 0:
            mp = self._mob_positions[:n_meta]
            sx = torch.tensor([m["sx"] for m in mp], dtype=torch.int32, device=dev)
            sy = torch.tensor([m["sy"] for m in mp], dtype=torch.int32, device=dev)
            # Metadata uses global source coordinates on all three axes;
            # the runtime keeps vertical positions local to the fixed slab.
            sz = torch.tensor([m.get("sz", env.window_origin_z + 30) - env.window_origin_z for m in mp],
                              dtype=torch.int32, device=dev)
            sp = torch.tensor([int(m["species_id"]) for m in mp], dtype=torch.int32, device=dev)
            self._initial_sx[:, :n_meta] = sx.unsqueeze(0)
            self._initial_sy[:, :n_meta] = sy.unsqueeze(0)
            self._initial_sz[:, :n_meta] = sz.unsqueeze(0)
            self._initial_species[:, :n_meta] = sp.unsqueeze(0)
            self._initial_alive[:, :n_meta] = 1
            self._initial_hp[:, :n_meta] = self._species_max_hp[sp.long()].unsqueeze(0)

        self._initial_sx_wp = wp.from_torch(self._initial_sx, dtype=wp.int32)
        self._initial_sy_wp = wp.from_torch(self._initial_sy, dtype=wp.int32)
        self._initial_sz_wp = wp.from_torch(self._initial_sz, dtype=wp.int32)
        self._initial_species_wp = wp.from_torch(self._initial_species, dtype=wp.int32)
        self._initial_alive_wp = wp.from_torch(self._initial_alive, dtype=wp.int32)
        self._initial_hp_wp = wp.from_torch(self._initial_hp, dtype=wp.float32)
        self._passive_seed_count = torch.zeros((N,), dtype=torch.int32, device=dev)
        self._passive_seed_count_wp = wp.from_torch(self._passive_seed_count, dtype=wp.int32)

        self._passive_freelist = torch.zeros(mob_shape, dtype=torch.int32, device=dev)
        self._passive_free_count = torch.zeros((N,), dtype=torch.int32, device=dev)
        self._passive_free_cursor = torch.zeros((N,), dtype=torch.int32, device=dev)
        self._passive_freelist_wp = wp.from_torch(self._passive_freelist, dtype=wp.int32)
        self._passive_free_count_wp = wp.from_torch(self._passive_free_count, dtype=wp.int32)
        self._passive_free_cursor_wp = wp.from_torch(self._passive_free_cursor, dtype=wp.int32)

        self._mob_hp_wp = wp.from_torch(self.mobs.hp, dtype=wp.float32)
        self._mob_alive_wp = wp.from_torch(self.mobs.alive, dtype=wp.int32)
        self._mob_species_wp = wp.from_torch(self.mobs.species_id, dtype=wp.int32)
        from warpcraft.env.diamond.world_gen_batched import build_diamond_passive_mob_tables
        with wp.ScopedDevice(device_str):
            self._passive_mob_tables = build_diamond_passive_mob_tables(catalog)
        from warpcraft.env.diamond.world_gen_batched import DiamondGenScratch
        dummy = DiamondGenScratch()
        dummy.blended_height = wp.zeros((1, 1, 1), dtype=wp.int32, device=env.device)
        dummy.raw_biome = wp.zeros((1, 1, 1), dtype=wp.uint8, device=env.device)
        self._empty_gen_scratch = dummy
        from warpcraft.env.diamond.world_gen_batched import DiamondMobSeedQueue
        n_chunks_init = (2 * self._PASSIVE_REGION_HALF) // 16
        # ~3-5% of chunk*4 slots survive pack chance and biome floor filtering;
        # keep backing tensors alive on the runtime (with inline fallback if full).
        qcap = max(4096, env.num_worlds * n_chunks_init * n_chunks_init // 2)
        self._mob_seed_queue_tensors = {
            "count": torch.zeros((1,), dtype=torch.int32, device=dev),
            "world": torch.empty((qcap,), dtype=torch.int32, device=dev),
            "slot": torch.empty((qcap,), dtype=torch.int32, device=dev),
            "mx": torch.empty((qcap,), dtype=torch.int32, device=dev),
            "my": torch.empty((qcap,), dtype=torch.int32, device=dev),
            "species": torch.empty((qcap,), dtype=torch.int32, device=dev),
            "biome": torch.empty((qcap,), dtype=torch.int32, device=dev),
        }
        q = DiamondMobSeedQueue()
        q.count = wp.from_torch(self._mob_seed_queue_tensors["count"], dtype=wp.int32)
        q.world = wp.from_torch(self._mob_seed_queue_tensors["world"], dtype=wp.int32)
        q.slot = wp.from_torch(self._mob_seed_queue_tensors["slot"], dtype=wp.int32)
        q.mx = wp.from_torch(self._mob_seed_queue_tensors["mx"], dtype=wp.int32)
        q.my = wp.from_torch(self._mob_seed_queue_tensors["my"], dtype=wp.int32)
        q.species = wp.from_torch(self._mob_seed_queue_tensors["species"], dtype=wp.int32)
        q.biome = wp.from_torch(self._mob_seed_queue_tensors["biome"], dtype=wp.int32)
        q.capacity = qcap
        self._mob_seed_queue = q
        wp_dev = wp.get_device(str(env.device))
        self._mob_seed_eval_threads = (wp_dev.sm_count * 32 * 128) if wp_dev.is_cuda else qcap

        self._home_sx = self._initial_sx.clone()
        self._home_sy = self._initial_sy.clone()
        self._home_sz = self._initial_sz.clone()
        self._home_species = self._initial_species.clone()
        self._home_species_wp = wp.from_torch(self._home_species, dtype=wp.int32)
        self._home_sx_wp = wp.from_torch(self._home_sx, dtype=wp.int32)
        self._home_sy_wp = wp.from_torch(self._home_sy, dtype=wp.int32)
        self._home_sz_wp = wp.from_torch(self._home_sz, dtype=wp.int32)
        self._mob_active_count = torch.full(
            (N,), int(self._mob_render_count), dtype=torch.int32, device=dev,
        )
        self._mob_active_count_wp = wp.from_torch(self._mob_active_count, dtype=wp.int32)

        self._cached_world_storage = engine_api.build_runtime_world_storage_component(env)
        self._cached_materials = make_block_rules(env.bindings.materials)
        self._cached_sliding = engine_api.build_runtime_sliding_component(env)
        self._cached_mob_config = make_mob_config(
            max_mobs=self._mob_capacity,
            walk_speed=float(env.movement.move_speed),
            gravity=-9.81,
            dt=SIMULATION_DT,
            random_seed=int(env.rand_seed),
        )
        self._cached_step_count_wp = wp.from_torch(env.player.step_count, dtype=wp.int32)
        self._cached_player_pos_wp = wp.from_torch(env.player.pos, dtype=wp.float32)
        self._cached_player_state = make_player_state(env.bindings.player)
        self._cached_episode_state = make_episode_state(env.bindings.episode)

        # Mobs read the environment's day clock: hostiles spawn at night and
        # burn in daylight, and some species idle more at night.
        self._cached_time_of_day_wp = env._time_of_day_wp

        self._prev_window_origin_x = env.sliding.window_origin_x.clone()
        self._prev_window_origin_y = env.sliding.window_origin_y.clone()
        self._prev_window_origin_x_wp = wp.from_torch(self._prev_window_origin_x, dtype=wp.int32)
        self._prev_window_origin_y_wp = wp.from_torch(self._prev_window_origin_y, dtype=wp.int32)
        self._passive_seeded_origin_x = env.sliding.window_origin_x.clone()
        self._passive_seeded_origin_y = env.sliding.window_origin_y.clone()

        self._mob_in_window_indices = torch.zeros(mob_shape, dtype=torch.int32, device=dev)
        self._mob_in_window_count = torch.zeros((N,), dtype=torch.int32, device=dev)
        self._mob_in_window_indices_wp = wp.from_torch(self._mob_in_window_indices, dtype=wp.int32)
        self._mob_in_window_count_wp = wp.from_torch(self._mob_in_window_count, dtype=wp.int32)
        from .mob_reset import MobSpawnTemplate, MobHomeState
        full_cells = ((2 * self._PASSIVE_REGION_HALF)//16)**2
        slide_cells = ((env.window_x+15)//16+3) * ((env.window_y+15)//16+3)
        candidate_capacity = max(full_cells,slide_cells) * 4
        self._passive_candidates = MobSpawnTemplate()
        self._passive_candidate_tensors = {}
        for field in ('x','y','z','species','health','alive'):
            dtype = torch.float32 if field == 'health' else torch.int32
            tensor = torch.zeros((N,candidate_capacity),dtype=dtype,device=dev)
            self._passive_candidate_tensors[field] = tensor
            setattr(self._passive_candidates,field,wp.from_torch(tensor))
        self._reset_templates = MobSpawnTemplate()
        for field, value in (('x', self._initial_sx_wp), ('y', self._initial_sy_wp),
                             ('z', self._initial_sz_wp), ('species', self._initial_species_wp),
                             ('health', self._initial_hp_wp), ('alive', self._initial_alive_wp)):
            setattr(self._reset_templates, field, value)
        self._reset_homes = MobHomeState()
        for field, value in (('x', self._home_sx_wp), ('y', self._home_sy_wp),
                             ('z', self._home_sz_wp), ('previous_origin_x', self._prev_window_origin_x_wp),
                             ('seeded_origin_x', wp.from_torch(self._passive_seeded_origin_x)),
                             ('seeded_origin_y', wp.from_torch(self._passive_seeded_origin_y)),
                             ('previous_origin_y', self._prev_window_origin_y_wp)):
            setattr(self._reset_homes, field, value)


    def seed_passive_homes_streaming(self, reset_idx: torch.Tensor) -> None:
        env = self.env
        if self._passive_count == 0 or reset_idx.numel() == 0:
            return
        from warpcraft.env.diamond.world_gen_batched import (
            diamond_passive_mob_collect_kernel,
            diamond_passive_mob_eval_kernel,
        )

        pc = self._passive_count
        from .mob_reset import clear_passive_templates_kernel, commit_passive_templates_kernel
        widx = wp.from_torch(reset_idx.to(torch.int32), dtype=wp.int32)
        wp.launch(clear_passive_templates_kernel, dim=(reset_idx.numel(), pc),
                  inputs=[widx, self._reset_templates, self._passive_seed_count_wp], device=env.device)

        self._passive_candidate_tensors["alive"].zero_()
        n_chunks = (2 * self._PASSIVE_REGION_HALF) // 16
        use_cache = 1 if env._streaming_gen_enabled else 0
        scratch = env._gen_scratch if use_cache else self._empty_gen_scratch
        queue = self._mob_seed_queue
        queue.count.zero_()
        wp.launch(
            diamond_passive_mob_collect_kernel,
            dim=(int(reset_idx.numel()), n_chunks, n_chunks, 4),
            inputs=[
                widx,
                env._cached_step_inputs.sliding_window,
                env._gen_seed_mix_wp,
                env._gen_base_height, env._gen_amplitude, int(env._gen_max_surface_z),
                int(env.window_x), int(env.window_y), int(self._PASSIVE_REGION_HALF),
                env._gen_biome_tables, self._passive_mob_tables,
                scratch, int(use_cache), n_chunks,
                queue,
                self._passive_seed_count_wp,
                self._passive_candidates,
            ],
            device=env.device,
        )
        eval_threads = min(self._mob_seed_eval_threads, queue.capacity)
        wp.launch(
            diamond_passive_mob_eval_kernel,
            dim=eval_threads,
            inputs=[
                queue, int(eval_threads),
                env._gen_seed_mix_wp,
                env._gen_base_height, env._gen_amplitude, int(env._gen_max_surface_z),
                env._gen_biome_tables, self._passive_mob_tables,
                self._passive_seed_count_wp,
                self._passive_candidates,
            ],
            device=env.device,
            block_dim=128,
        )

        wp.launch(commit_passive_templates_kernel,dim=reset_idx.numel(),
                  inputs=[widx,self._passive_candidates,self._reset_templates,pc],device=env.device)

    def slide_seed_passive_homes_streaming(self, shifted_idx: torch.Tensor, shifted_wp, axis: int = -1) -> None:
        env = self.env
        if self._passive_count == 0 or shifted_idx.numel() == 0:
            return
        if not env._gpu_mob_seeding_enabled:
            return
        from warpcraft.env.diamond.world_gen_batched import (
            diamond_mob_reclaim_freelist_kernel,
            diamond_mob_slide_seed_kernel,
        )

        widx = shifted_wp
        k = int(shifted_idx.numel())
        pc = self._passive_count
        keep_margin = 96
        chunk_pad = 1
        chunks_x = (env.window_x+15)//16 + 1 + 2*chunk_pad
        chunks_y = (env.window_y+15)//16 + 1 + 2*chunk_pad

        self._passive_candidate_tensors["alive"].zero_()
        self._passive_free_count.zero_()
        self._passive_free_cursor.zero_()
        sliding = env._cached_step_inputs.sliding_window
        wp.launch(
            diamond_mob_reclaim_freelist_kernel,
            dim=k,
            inputs=[
                widx, sliding, int(env.window_x), int(env.window_y),
                int(keep_margin), int(pc),
                self._home_sx_wp, self._home_sy_wp, self._mob_hp_wp, self._mob_alive_wp,
                self._passive_free_count_wp, self._passive_freelist_wp,
            ],
            device=env.device,
        )
        use_cache = 1 if (env._streaming_gen_enabled and axis in (0, 1)) else 0
        scratch = env._gen_scratch if use_cache else self._empty_gen_scratch
        wp.launch(
            diamond_mob_slide_seed_kernel,
            dim=(k, chunks_x, chunks_y, 4),
            inputs=[
                widx, sliding, env._gen_seed_mix_wp,
                env._gen_base_height, env._gen_amplitude, int(env._gen_max_surface_z),
                int(env.window_x), int(env.window_y), int(chunk_pad),
                env._gen_biome_tables, self._passive_mob_tables,
                scratch, int(use_cache), int(axis), int(pc),
                self._reset_homes, self._mob_storage, self._passive_candidates, chunks_y,
            ],
            device=env.device,
        )

        from .mob_reset import commit_slide_mobs_kernel
        wp.launch(commit_slide_mobs_kernel,dim=k,
                  inputs=[widx,sliding,self._passive_candidates,self._reset_homes,self._reset_templates,
                          self._mob_storage,self._passive_free_count_wp,self._passive_free_cursor_wp,
                          self._passive_freelist_wp,chunks_x*chunks_y*4],device=env.device)

    def seed_pending(self, reset_idx: torch.Tensor) -> None:
        if reset_idx.numel() == 0:
            return
        from .mob_reset import reset_mobs_kernel

        # The kernel also clears every projectile, even in a world with no mobs.
        wp.launch(
            reset_mobs_kernel,
            dim=(reset_idx.numel(), max(self._mob_capacity, self._max_projectiles)),
            inputs=[
                wp.from_torch(reset_idx.to(torch.int32)), self._reset_templates,
                self._reset_homes, self._mob_storage, self._projectile_storage,
                self._cached_sliding, self._cached_geometry, wp.from_torch(self._hostile_reset_epoch),
            ],
            device=self.env.device,
        )

    def shift_for_window_slide(self) -> None:
        """Shift all live mobs by the per-world window-origin delta.

        When the sliding window pages, `player.pos` is adjusted inside the
        movement kernel so the player stays at the same world location even
        though window-local coords change. This env hook invokes the shared
        `shift_mobs_for_window_slide_kernel` to apply the
        same delta and refreshes `_prev_window_origin_*` so the next tick
        starts with no pending shift.
        """
        if self._mob_render_count == 0:
            return
        wp.launch(
            shift_projectiles_for_window_slide_kernel,
            dim=(self.env.num_worlds,),
            inputs=[
                self._projectile_storage,
                self._cached_sliding,
                self._prev_window_origin_x_wp,
                self._prev_window_origin_y_wp,
                int(self._max_projectiles),
            ],
            device=self.env.device,
        )
        wp.launch(
            shift_mobs_for_window_slide_kernel,
            dim=(self.env.num_worlds,),
            inputs=[
                self._mob_storage,
                self._cached_sliding,
                self._prev_window_origin_x_wp,
                self._prev_window_origin_y_wp,
                self._mob_active_count_wp,
                int(self._mob_render_count),
            ],
            device=self.env.device,
        )

    def maintain_mobs(self) -> None:
        """Maintain source-space homes, window activity and the AI traversal list.

        Torch device masks save living positions and deactivate off-window slots.
        The activation kernel restores eligible homes, then Warp compacts active
        indices in slot order. Killed mobs remain dead until episode reset."""
        n = self._mob_render_count
        if n == 0:
            return
        env = self.env
        wx = env.window_x
        wy = env.window_y
        wz = env.window_z
        margin = 2

        home_sx = self._home_sx[:, :n]
        home_sy = self._home_sy[:, :n]
        home_sz = self._home_sz[:, :n]
        alive = self.mobs.alive[:, :n]
        pos = self.mobs.pos[:, :n]

        win_ox = env.sliding.window_origin_x.unsqueeze(1)
        win_oy = env.sliding.window_origin_y.unsqueeze(1)

        from warpcraft.engine.mobs.window_state import (
            MobHomeView, MobActivationInputs, record_horizontal_mob_homes,
            activate_window_mobs, compact_active_mobs,
        )
        homes = MobHomeView(home_sx, home_sy, home_sz)
        record_horizontal_mob_homes(self.mobs, homes, env.sliding, n)

        hp_slice = self.mobs.hp[:, :n]
        killed_mask = hp_slice <= 0.0
        alive_mask = alive != 0
        living_mask = alive_mask & ~killed_mask

        cur_lz = pos[:, :, 2].to(torch.int32)
        home_sz.copy_(torch.where(living_mask, cur_lz, home_sz))

        local_x = home_sx - win_ox
        local_y = home_sy - win_oy
        in_window = (
            (local_x >= margin) & (local_x < wx - margin)
            & (local_y >= margin) & (local_y < wy - margin)
            & (home_sz >= 0) & (home_sz < wz)
        )

        species_slice = self.mobs.species_id[:, :n]
        is_hostile = (species_slice >= self._HOSTILE_SPECIES_ID_START) & (
            species_slice < self._HOSTILE_SPECIES_ID_END
        )
        deactivate = living_mask & ~in_window
        self.mobs.alive[:, :n].masked_fill_(deactivate, 0)
        self.mobs.hp[:, :n].masked_fill_(deactivate & is_hostile, 0.0)
        activate = ~alive_mask & in_window & ~killed_mask
        activate_window_mobs(
            self.mobs, activate,
            MobActivationInputs(torch.stack((local_x.float()+0.5, local_y.float()+0.5,
                                             home_sz.float()), dim=2),
                                self._initial_species[:, :n], self._initial_hp[:, :n], 0.0),
        )

        compact_active_mobs(self.mobs, self._mob_in_window_indices, self._mob_in_window_count, n)

    def spawn_despawn_hostiles(self) -> None:
        if self._hostile_slot_count == 0:
            return
        from .hostile_spawning import HostileSpawnRules, update_hostile_population_kernel
        env = self.env
        rules = HostileSpawnRules()
        rules.first_slot = self._hostile_slot_start
        rules.slot_count = self._hostile_slot_count
        rules.first_species = self._HOSTILE_SPECIES_ID_START
        rules.species_limit = self._HOSTILE_SPECIES_ID_END
        rules.radius_min = self._HOSTILE_SPAWN_RADIUS_MIN
        rules.radius_max = self._HOSTILE_SPAWN_RADIUS_MAX
        rules.despawn_distance_squared = self._HOSTILE_DESPAWN_DIST**2
        rules.sunburn_light_min = self._HOSTILE_SUNBURN_LIGHT_MIN
        rules.scan_depth = self._SURFACE_SCAN_DEPTH
        rules.random_seed = env.rand_seed
        wp.launch(update_hostile_population_kernel,dim=env.num_worlds,
            inputs=[self._mob_storage,env._cached_step_inputs.player_state,self._cached_world_storage,
                    self._cached_materials,self._cached_sliding,self._cached_geometry,self._species_table,
                    rules,self._cached_time_of_day_wp,env._sky_light_level_wp,
                    int(env.enable_cave_lighting),wp.from_torch(self._hostile_reset_epoch)],device=env.device)

    def step(self) -> None:
        if self._mob_render_count == 0:
            return
        max_iw = self._mob_render_count
        wp.launch(
            capture_mob_tick_kernel,
            dim=self.env.num_worlds,
            inputs=[self._mob_storage, self._mob_tick_snapshot, self._species_table,
                    self._cached_mob_config, self._cached_step_count_wp,
                    self._mob_in_window_indices_wp, self._mob_in_window_count_wp,
                    self._mob_active_count_wp],
            device=self.env.device,
        )
        wp.launch(
            step_mobs_kernel,
            dim=(self.env.num_worlds, max_iw),
            max_blocks=self._mob_step_max_blocks,
            inputs=[
                self._mob_storage,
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
                self._cached_time_of_day_wp,
                self._home_species_wp,
                self._home_sx_wp,
                self._home_sy_wp,
                self._home_sz_wp,
            ],
            device=self.env.device,
        )

        player_half_width = float(self.env.movement.player_half_width)
        player_height = float(self.env.movement.player_height)
        damage_scale = float(self.env.movement.fall_damage_hp_scale)
        wp.launch(
            step_projectiles_kernel,
            dim=(self.env.num_worlds, self._max_projectiles),
            inputs=[
                self._projectile_storage,
                self._cached_world_storage,
                self._cached_materials,
                self._cached_sliding,
                self._cached_geometry,
                self._cached_player_state,
                self._cached_episode_state,
                self._cached_mob_config,
                player_half_width,
                player_height,
                damage_scale,
            ],
            device=self.env.device,
        )

        wp.launch(
            fire_mob_projectiles_kernel,
            dim=(self.env.num_worlds,),
            inputs=[
                self._mob_storage,
                self._species_table,
                self._projectile_storage,
                self._cached_world_storage,
                self._cached_materials,
                self._cached_sliding,
                self._cached_geometry,
                self._cached_mob_config,
                self._cached_player_pos_wp,
                self._mob_in_window_indices_wp,
                self._mob_in_window_count_wp,
                self._cached_step_count_wp,
            ],
            device=self.env.device,
        )

        wp.launch(
            apply_mob_melee_attacks_kernel,
            dim=(self.env.num_worlds, max_iw),
            inputs=[
                self._mob_storage,
                self._species_table,
                self._cached_player_state,
                self._cached_episode_state,
                self._mob_in_window_indices_wp,
                self._mob_in_window_count_wp,
                float(self.env.movement.player_half_width),
                float(self.env.movement.fall_damage_hp_scale),
            ],
            device=self.env.device,
        )

        wp.launch(
            apply_creeper_blast_kernel,
            dim=self.env.num_worlds,
            inputs=[
                self._mob_storage,
                self._species_table,
                self._cached_world_storage,
                self._cached_materials,
                self._cached_sliding,
                self._cached_geometry,
                self._cached_player_state,
                self._cached_episode_state,
                self._mob_in_window_indices_wp,
                self._mob_in_window_count_wp,
                float(self.env.movement.fall_damage_hp_scale),
                self.env._sky_top_z_wp,
                self.env.point_light.dirty_wp,
                self.env._sky_light_dirty_mask_wp,
                self.env._sky_edit_world_xyz_wp,
                self.env._sky_edit_radius_wp,
                int(self.env.cave_light_radius),
            ],
            device=self.env.device,
        )

    def render_overlay(self, dirty_worlds: torch.Tensor) -> None:
        """Cull-then-rasterize all live mobs over the freshly-rendered frame."""
        if self._mob_render_count == 0:
            return
        env = self.env
        from warpcraft.engine.mobs.render_kernels import render_mob_overlay
        from warpcraft.engine.render_pipeline import get_day_night_lighting
        from warpcraft.engine.world_selection import world_mask

        raster = render_mob_overlay(
            env, tiles=self._tile_bins, mob_storage=self._mob_storage,
            camera=self._cached_camera, frame=self._cached_frame,
            world_mask=world_mask(dirty_worlds, env.num_worlds),
            mob_count=self._mob_render_count, mesh=self._mob_mesh,
        )
        lighting = get_day_night_lighting(env)
        wp.launch(
            render_projectiles_kernel,
            dim=(env.num_worlds, env.render_height, env.render_width),
            inputs=[
                self._projectile_storage, self._cached_camera, self._cached_frame,
                env.render_width, env.render_height,
                env.camera_plane_w, env.camera_plane_h,
                lighting,
                float(ARROW_VISUAL_RADIUS),
                int(env.lighting_mode),raster.world_mask,
            ],
            device=env.device, block_dim=128,
        )
