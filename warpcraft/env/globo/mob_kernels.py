from __future__ import annotations

import warp as wp
from warpcraft.engine.blast_effects import blast_crater_reach, carve_blast_crater, damage_player_in_blast
from warpcraft.engine.device_random import spatial_hash_rng

from warpcraft.engine.constants import (
    BLOCK_AIR,
    MOB_AI_DEAD,
    MOB_AI_IDLE,
)
from warpcraft.engine.grid_access import get_block_by_window_coords, is_coord_in_world_bounds
from warpcraft.engine.grid_types import grid_coord, grid_shape, window_voxel_view
from warpcraft.engine.interaction_kernels import apply_window_edit
from warpcraft.engine.kernel_components import (
    BlockRules,
    EpisodeState,
    MobStorage,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from warpcraft.engine.light_propagation import PendingLightEdits, record_light_edit
from warpcraft.engine.mob_specs import MobSpeciesTable
from warpcraft.engine.mobs.step_kernels import (
    MobConfig,
    MobTickSnapshot,
    _mob_aabb_blocked_solid,
    _mob_dest_blocked_liquid,
)

from .blocks import BLOCK_EGG, BLOCK_EMBER
from .flora import BLOCK_GUMBOLINE, BLOCK_PULSE_BLOSSOM, BLOCK_PULSE_BLOSSOM_ON
from .temperature_kernels import _compute_globo_ambient_at_pos
from .temperature_state import GloboTemperatureInputs, GloboFireState
from .runtime_rules import GloboComponent
from .mob_hatch_kernels import GloboMobHomes


_FIREPUFFIN_BLAST_MAX_RADIUS_INT = 8


@wp.func
def _apply_firepuffin_emissions_for_mob(
    mobs: MobStorage,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    species: MobSpeciesTable,
    player_state: PlayerState,
    episode_state: EpisodeState,
    step_count: wp.array(dtype=wp.int32),
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    ember_local_x: wp.array2d(dtype=wp.int32),
    ember_local_y: wp.array2d(dtype=wp.int32),
    ember_local_z: wp.array2d(dtype=wp.int32),
    ember_ttl: wp.array2d(dtype=wp.float32),
    ember_count: wp.array(dtype=wp.int32),
    max_embers: int,
    light_dirty_mask: wp.array(dtype=wp.uint8),
    corpse_duration_seconds: float,
    random_seed: int,
    dt: float,
    world: int,
    k: int,
) -> None:
    if k >= in_window_count[world]:
        return
    mob = in_window_indices[world, k]
    if mobs.alive[world, mob] == 0:
        return
    species_id = mobs.species_id[world, mob]

    emission_block = species.emission_block_id[species_id]
    emission_chance = species.emission_chance_per_second[species_id] * dt
    blast_radius = species.blast_radius[species_id]
    blast_chance = species.blast_chance_per_second[species_id] * dt
    if emission_block == 0 and blast_radius <= 0.0:
        return

    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    current_step = step_count[world]

    px = mobs.pos[world, mob, 0]
    py = mobs.pos[world, mob, 1]
    pz = mobs.pos[world, mob, 2]
    foot_x = int(wp.floor(px))
    foot_y = int(wp.floor(py))
    foot_z = int(wp.floor(pz))

    if emission_block != 0 and emission_chance > 0.0:
        rng_emit = spatial_hash_rng(random_seed, world, mob, current_step, 50)
        if wp.randf(rng_emit) < emission_chance:
            rng_dx = spatial_hash_rng(random_seed, world, mob, current_step, 51)
            rng_dy = spatial_hash_rng(random_seed, world, mob, current_step, 52)
            rng_dz = spatial_hash_rng(random_seed, world, mob, current_step, 53)
            ox = int(wp.randf(rng_dx) * 3.0) - 1
            oy = int(wp.randf(rng_dy) * 3.0) - 1
            oz = int(wp.randf(rng_dz) * 3.0) - 1
            target_x = foot_x + ox
            target_y = foot_y + oy
            target_z = foot_z + oz
            existing = get_block_by_window_coords(
                window, world,
                grid_coord(target_x, target_y, target_z),
                shape,
            )
            # The emitted ember joins the fire list, so it is placed only
            # inside the window (reads outside it return air whatever the
            # block) and only when the list has a free slot; an untracked
            # ember would never burn out.
            in_window = (target_x >= 0 and target_x < shape.x and target_y >= 0 and target_y < shape.y
                         and target_z >= 0 and target_z < shape.z)
            if in_window and existing == 0 and ember_count[world] < max_embers:  # BLOCK_AIR
                final_z = target_z
                if materials.gravity_affected[emission_block] != wp.uint8(0):
                    while final_z > 0:
                        below_block = get_block_by_window_coords(
                            window, world,
                            grid_coord(target_x, target_y, final_z - 1),
                            shape,
                        )
                        if materials.collision_solid[below_block] != wp.uint8(0):
                            break
                        final_z = final_z - 1
                apply_window_edit(
                    storage, sliding, geometry, world,
                    grid_coord(target_x, target_y, final_z),
                    emission_block,
                    0,
                )
                light_dirty_mask[world] = wp.uint8(1)
                ember_idx = ember_count[world]
                ember_count[world] = ember_idx + 1
                ember_local_x[world, ember_idx] = target_x
                ember_local_y[world, ember_idx] = target_y
                ember_local_z[world, ember_idx] = final_z
                ember_ttl[world, ember_idx] = 30.0

    if blast_radius > 0.0 and blast_chance > 0.0:
        rng_blast = spatial_hash_rng(random_seed, world, mob, current_step, 60)
        if wp.randf(rng_blast) < blast_chance:
            ground_z = int(-1000000)
            for ds in range(24):
                tz = foot_z - ds
                gb = get_block_by_window_coords(
                    window, world, grid_coord(foot_x, foot_y, tz), shape,
                )
                if materials.collision_solid[gb] != wp.uint8(0):
                    ground_z = tz
                    break
            if ground_z != int(-1000000):
                r_int = int(wp.ceil(blast_radius))
                if r_int > _FIREPUFFIN_BLAST_MAX_RADIUS_INT:
                    r_int = _FIREPUFFIN_BLAST_MAX_RADIUS_INT
                r_sq = blast_radius * blast_radius
                side = 2 * r_int + 1
                total = side * side * side
                # Clear the struck ground node plus flora/replaceable/flammable
                # nodes across a +-r cube.
                for flat in range(total):
                    bz = (flat // (side * side)) - r_int
                    rem = flat - (bz + r_int) * side * side
                    by = (rem // side) - r_int
                    bx = (rem - (by + r_int) * side) - r_int
                    cell = get_block_by_window_coords(
                        window, world,
                        grid_coord(foot_x + bx, foot_y + by, ground_z + bz),
                        shape,
                    )
                    is_center = (bx == 0 and by == 0 and bz == 0)
                    is_clearable = (
                        is_center
                        or materials.replaceable[cell] != wp.uint8(0)
                        or materials.flammable_level[cell] != wp.uint8(0)
                    )
                    if cell != 0 and is_clearable:
                        apply_window_edit(
                            storage, sliding, geometry, world,
                            grid_coord(foot_x + bx, foot_y + by, ground_z + bz),
                            int(0),
                            0,
                        )
                        if (materials.light_emission[cell] != materials.light_emission[0]
                                or materials.collision_solid[cell] != materials.collision_solid[0]):
                            light_dirty_mask[world] = wp.uint8(1)

                blast_damage = species.blast_damage[species_id]
                if blast_damage > 0.0:
                    cx = wp.float(foot_x) + 0.5
                    cy = wp.float(foot_y) + 0.5
                    cz = wp.float(ground_z) + 0.5
                    pl_x = player_state.pos[world, 0]
                    pl_y = player_state.pos[world, 1]
                    pl_z = player_state.pos[world, 2]
                    pdx = pl_x - cx
                    pdy = pl_y - cy
                    pdz = pl_z - cz
                    if pdx * pdx + pdy * pdy + pdz * pdz <= r_sq:
                        new_hp = player_state.health[world] - blast_damage
                        if new_hp < 0.0:
                            new_hp = 0.0
                        player_state.health[world] = new_hp
                        if new_hp <= 0.0 and episode_state.done[world] == 0:
                            episode_state.done[world] = 1
                    n_mobs = in_window_count[world]
                    for mi in range(n_mobs):
                        other = in_window_indices[world, mi]
                        if other == mob or mobs.alive[world, other] == 0:
                            continue
                        if mobs.ai_state[world, other] == MOB_AI_DEAD:
                            continue
                        if species.non_physical[mobs.species_id[world, other]] != wp.uint8(0):
                            continue
                        mdx = mobs.pos[world, other, 0] - cx
                        mdy = mobs.pos[world, other, 1] - cy
                        mdz = mobs.pos[world, other, 2] - cz
                        if mdx * mdx + mdy * mdy + mdz * mdz <= r_sq:
                            m_hp = mobs.hp[world, other] - blast_damage
                            if m_hp <= 0.0:
                                mobs.hp[world, other] = 0.0
                                mobs.ai_state[world, other] = MOB_AI_DEAD
                                mobs.ai_timer[world, other] = corpse_duration_seconds
                            else:
                                mobs.hp[world, other] = m_hp


@wp.kernel
def apply_firepuffin_emissions_kernel(
    mobs: MobStorage,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    species: MobSpeciesTable,
    player_state: PlayerState,
    episode_state: EpisodeState,
    step_count: wp.array(dtype=wp.int32),
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    ember_local_x: wp.array2d(dtype=wp.int32),
    ember_local_y: wp.array2d(dtype=wp.int32),
    ember_local_z: wp.array2d(dtype=wp.int32),
    ember_ttl: wp.array2d(dtype=wp.float32),
    ember_count: wp.array(dtype=wp.int32),
    max_embers: int,
    light_dirty_mask: wp.array(dtype=wp.uint8),
    corpse_duration_seconds: float,
    random_seed: int,
    dt: float,
) -> None:
    # One thread per world resolves its in-window mobs in order. Detonations
    # write the player's health, other mobs' HP and the persistent edit
    # table, which hold one writer per world; parallel mobs of one world
    # would race on all three.
    world = wp.tid()
    for k in range(in_window_count[world]):
        _apply_firepuffin_emissions_for_mob(
            mobs, storage, materials, sliding, geometry, species, player_state, episode_state,
            step_count, in_window_indices, in_window_count, ember_local_x, ember_local_y,
            ember_local_z, ember_ttl, ember_count, max_embers, light_dirty_mask,
            corpse_duration_seconds, random_seed, dt,
            world, k
        )


@wp.kernel
def apply_globo_mob_temperature_tolerance_kernel(
    mobs: MobStorage,
    species: MobSpeciesTable,
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    globo: GloboComponent,
    temperature: GloboTemperatureInputs,
    fire: GloboFireState,
    active_count: wp.array(dtype=wp.int32),
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    step_count: wp.array(dtype=wp.int32),
    corpse_duration_seconds: float,
) -> None:
    world = wp.tid()
    # Temperature stress runs on the 1 s animal brain tick:
    # -100 HP above 4 * max_temp and instant death above 100 C.
    if step_count[world] % 60 != 0:
        return
    n = in_window_count[world]
    if n <= 0:
        return
    live_cap = wp.min(active_count[world], mobs.max_mobs)
    for k in range(n):
        mob = in_window_indices[world, k]
        if mobs.alive[world, mob] == 0:
            continue
        if mobs.ai_state[world, mob] == MOB_AI_DEAD:
            continue
        sp_id = mobs.species_id[world, mob]
        if species.non_physical[sp_id] != wp.uint8(0):
            continue
        min_t = species.min_temp_celsius[sp_id]
        max_t = species.max_temp_celsius[sp_id]
        if min_t <= -1.0e8 and max_t >= 1.0e8:
            continue

        mx = mobs.pos[world, mob, 0]
        my = mobs.pos[world, mob, 1]
        mz = mobs.pos[world, mob, 2]
        eye_z = mz + 0.5
        ambient = _compute_globo_ambient_at_pos(
            storage, sliding, geometry,
            mobs, live_cap, globo, world,
            mx, my, mz, eye_z, mob,
            temperature, fire,
        )
        if ambient > 100.0:
            mobs.hp[world, mob] = 0.0
            mobs.ai_state[world, mob] = MOB_AI_DEAD
            mobs.ai_timer[world, mob] = corpse_duration_seconds
        elif ambient > 4.0 * max_t:
            new_hp = mobs.hp[world, mob] - 100.0
            if new_hp <= 0.0:
                mobs.hp[world, mob] = 0.0
                mobs.ai_state[world, mob] = MOB_AI_DEAD
                mobs.ai_timer[world, mob] = corpse_duration_seconds
            else:
                mobs.hp[world, mob] = new_hp


@wp.func
def _tick_globo_skipfungus_blast_for_mob(
    mobs: MobStorage,
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    player: PlayerState,
    episode: EpisodeState,
    globo: GloboComponent,
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    light_dirty_mask: wp.array(dtype=wp.uint8),
    world: int,
    k: int,
) -> None:
    if globo.mob_hazards.skipfungus_species_id < 0:
        return
    if k >= in_window_count[world]:
        return
    mob = in_window_indices[world, k]
    if mobs.alive[world, mob] == 0:
        return
    sp_id = mobs.species_id[world, mob]
    if sp_id != globo.mob_hazards.skipfungus_species_id:
        return
    if mobs.ai_state[world, mob] == MOB_AI_DEAD:
        return

    mx = mobs.pos[world, mob, 0]
    my = mobs.pos[world, mob, 1]
    mz = mobs.pos[world, mob, 2]

    trigger = int(0)
    if mobs.hp[world, mob] <= 0.0:
        trigger = 1

    if trigger == 0:
        px = player.pos[world, 0]
        py = player.pos[world, 1]
        pz = player.pos[world, 2]
        dx = px - mx
        dy = py - my
        dz_ = pz - mz
        prox_sq = globo.mob_hazards.skipfungus_proximity_trigger_radius_sq
        if dx * dx + dy * dy + dz_ * dz_ <= prox_sq:
            trigger = 1
        else:
            # Skipfungus also detonates when any other live mob approaches
            # within 2 blocks.
            n_win = in_window_count[world]
            for i in range(n_win):
                other = in_window_indices[world, i]
                if other == mob or mobs.alive[world, other] == 0:
                    continue
                if mobs.ai_state[world, other] == MOB_AI_DEAD:
                    continue
                odx = mobs.pos[world, other, 0] - mx
                ody = mobs.pos[world, other, 1] - my
                odz = mobs.pos[world, other, 2] - mz
                if odx * odx + ody * ody + odz * odz <= prox_sq:
                    trigger = 1
                    break

    if trigger == 0:
        return

    blast_radius_sq = globo.mob_hazards.skipfungus_blast_radius_sq
    blast_damage = globo.mob_hazards.skipfungus_blast_damage

    damage_player_in_blast(player, episode, world, mx, my, mz, blast_radius_sq, blast_damage)

    max_in_window = in_window_count[world]
    for i in range(max_in_window):
        other = in_window_indices[world, i]
        if other == mob:
            continue
        if mobs.alive[world, other] == 0:
            continue
        if mobs.ai_state[world, other] == MOB_AI_DEAD:
            continue
        ox = mobs.pos[world, other, 0]
        oy = mobs.pos[world, other, 1]
        oz = mobs.pos[world, other, 2]
        odx = ox - mx
        ody = oy - my
        odz = oz - mz
        if odx * odx + ody * ody + odz * odz > blast_radius_sq:
            continue
        new_other_hp = mobs.hp[world, other] - blast_damage
        mobs.hp[world, other] = new_other_hp
        if new_other_hp <= 0.0:
            mobs.ai_state[world, other] = MOB_AI_DEAD
            mobs.ai_timer[world, other] = globo.mob_hazards.corpse_duration_seconds

    # Unlike Diamond's creeper, the skipfungus blast also clears bedrock.
    carve_blast_crater(storage, sliding, geometry, world,
                       int(wp.floor(mx)), int(wp.floor(my)), int(wp.floor(mz)),
                       blast_crater_reach(wp.sqrt(blast_radius_sq)), blast_radius_sq, -1)
    light_dirty_mask[world] = wp.uint8(1)

    mobs.hp[world, mob] = 0.0
    mobs.alive[world, mob] = 0
    mobs.ai_state[world, mob] = MOB_AI_DEAD


@wp.kernel
def tick_globo_skipfungus_blast_kernel(
    mobs: MobStorage,
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    player: PlayerState,
    episode: EpisodeState,
    globo: GloboComponent,
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    light_dirty_mask: wp.array(dtype=wp.uint8),
) -> None:
    # One thread per world resolves its in-window mobs in order. Detonations
    # write the player's health, other mobs' HP and the persistent edit
    # table, which hold one writer per world; parallel mobs of one world
    # would race on all three.
    world = wp.tid()
    for k in range(in_window_count[world]):
        _tick_globo_skipfungus_blast_for_mob(
            mobs, storage, sliding, geometry, player, episode, globo, in_window_indices,
            in_window_count, light_dirty_mask, world, k
        )


@wp.kernel
def tick_globo_skipfungus_corpse_spawn_kernel(
    mobs: MobStorage,
    homes: GloboMobHomes,
    species: MobSpeciesTable,
    globo: GloboComponent,
    active_count: wp.array(dtype=wp.int32),
    max_mobs: int,
    random_seed: int,
    dt: float,
    step_count_arr: wp.array(dtype=wp.int32),
) -> None:
    world = wp.tid()
    skipfungus_id = globo.mob_hazards.skipfungus_species_id
    if skipfungus_id < 0:
        return
    chance = globo.mob_hazards.skipfungus_corpse_spawn_chance_per_second * dt
    if chance <= 0.0:
        return
    limit = wp.min(active_count[world], max_mobs)
    step = step_count_arr[world]
    for mob in range(limit):
        if mobs.alive[world, mob] == 0:
            continue
        if mobs.ai_state[world, mob] != MOB_AI_DEAD:
            continue
        sp_id = mobs.species_id[world, mob]
        if species.drops_skipfungus_carcass[sp_id] == wp.uint8(0):
            continue
        # Each step rolls a fresh number. A constant step term rolled the same
        # number for a corpse every step, so it hatched at once or never.
        rng = spatial_hash_rng(random_seed, world, mob, step, 71)
        if wp.randf(rng) >= chance:
            continue

        # The home record keeps the new species, or the mob turns back into its
        # old species when it leaves and re-enters the window.
        mobs.species_id[world, mob] = skipfungus_id
        homes.species[world, mob] = skipfungus_id
        mobs.hp[world, mob] = species.max_hp[skipfungus_id]
        mobs.ai_state[world, mob] = MOB_AI_IDLE
        mobs.ai_timer[world, mob] = 2.0
        mobs.attack_timer[world, mob] = 0.0
        mobs.energy[world, mob] = globo.mob_hazards.skipfungus_egg_energy
        mobs.age[world, mob] = 0.0
        mobs.vel[world, mob, 0] = 0.0
        mobs.vel[world, mob, 1] = 0.0
        mobs.vel[world, mob, 2] = 0.0


# Hungry carcass eaters eat the nearest corpse in reach. One thread per world
# walks its in-window mobs in slot order, so each corpse feeds the first
# predator that reaches for it and later predators take the next one in
# reach, the same way on every run. A thread per predator claimed corpses
# with atomics: which wolf ate depended on thread timing, and the others read
# corpses' `alive` flags while they were being cleared.
@wp.kernel
def tick_globo_carcass_eat_kernel(
    mobs: MobStorage,
    species: MobSpeciesTable,
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    episode: EpisodeState,
    egg_x: wp.array2d(dtype=wp.int32),
    egg_y: wp.array2d(dtype=wp.int32),
    egg_z: wp.array2d(dtype=wp.int32),
    egg_timer: wp.array2d(dtype=wp.int32),
    max_eggs: int,
    max_mobs: int,
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
) -> None:
    world = wp.tid()
    n = in_window_count[world]
    corpses = int(0)
    for i in range(n):
        other = in_window_indices[world, i]
        if other < max_mobs and mobs.alive[world, other] != 0 and mobs.ai_state[world, other] == MOB_AI_DEAD:
            corpses += 1
    active_eggs = int(0)
    for e in range(max_eggs):
        if egg_timer[world, e] > 0:
            active_eggs += 1
    if corpses == 0 and active_eggs == 0:
        return
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    origin_x = sliding.window_origin_x[world]
    origin_y = sliding.window_origin_y[world]
    for k in range(n):
        if corpses == 0 and active_eggs == 0:
            return
        pred = in_window_indices[world, k]
        if pred >= max_mobs:
            continue
        if mobs.alive[world, pred] == 0:
            continue
        if mobs.ai_state[world, pred] == MOB_AI_DEAD:
            continue
        pred_sp = mobs.species_id[world, pred]
        pred_energy = mobs.energy[world, pred]
        pred_energy_max = species.energy_max[pred_sp]
        if pred_energy_max <= 0.0 or pred_energy >= pred_energy_max:
            continue

        px = mobs.pos[world, pred, 0]
        py = mobs.pos[world, pred, 1]
        pz = mobs.pos[world, pred, 2]

        # Hungry pumas and mongooses eat active player eggs within 3 blocks.
        # Egg x/y are stored in world coords so convert to window-local
        # coordinates before distance/edit checks.
        if active_eggs > 0 and species.eats_player_eggs[pred_sp] != wp.uint8(0):
            hunt_frac = species.hunt_energy_fraction[pred_sp]
            is_hungry = (hunt_frac <= 0.0) or (pred_energy < hunt_frac * pred_energy_max)
            if is_hungry:
                for e in range(max_eggs):
                    if egg_timer[world, e] <= 0:
                        continue
                    lx = egg_x[world, e] - origin_x
                    ly = egg_y[world, e] - origin_y
                    lz = egg_z[world, e]
                    ec = grid_coord(lx, ly, lz)
                    if is_coord_in_world_bounds(ec, shape) == 0:
                        continue
                    ex = wp.float(lx) + 0.5
                    ey = wp.float(ly) + 0.5
                    ez = wp.float(lz) + 0.5
                    edx = ex - px
                    edy = ey - py
                    edz = ez - pz
                    if edx * edx + edy * edy + edz * edz <= 9.0:
                        if get_block_by_window_coords(window, world, ec, shape) != BLOCK_EGG:
                            egg_timer[world, e] = 0
                            active_eggs -= 1
                            continue
                        apply_window_edit(
                            storage, sliding, geometry, world,
                            ec, int(BLOCK_AIR), 0,
                        )
                        record_light_edit(light_edits, world, ec, BLOCK_EGG, BLOCK_AIR)
                        episode.render_dirty[world] = 1
                        egg_timer[world, e] = 0
                        active_eggs -= 1
                        new_energy = pred_energy + 300.0
                        if new_energy > pred_energy_max:
                            new_energy = pred_energy_max
                        mobs.energy[world, pred] = new_energy
                        pred_energy = new_energy
                        break

        if corpses == 0 or species.eats_carcass[pred_sp] == wp.uint8(0):
            continue
        if pred_energy >= pred_energy_max:
            continue

        min_lvl = species.eats_carcass_min_level[pred_sp]
        max_lvl = species.eats_carcass_max_level[pred_sp]
        best_corpse = int(-1)
        best_dist_sq = species.eats_carcass_radius_sq[pred_sp]
        for i in range(n):
            other = in_window_indices[world, i]
            if other == pred or other >= max_mobs:
                continue
            if mobs.alive[world, other] == 0:
                continue
            if mobs.ai_state[world, other] != MOB_AI_DEAD:
                continue
            lvl = species.carcass_level[mobs.species_id[world, other]]
            if lvl < min_lvl or lvl > max_lvl:
                continue
            dx = mobs.pos[world, other, 0] - px
            dy = mobs.pos[world, other, 1] - py
            dz = mobs.pos[world, other, 2] - pz
            d_sq = dx * dx + dy * dy + dz * dz
            if d_sq <= best_dist_sq:
                best_dist_sq = d_sq
                best_corpse = other
        if best_corpse < 0:
            continue
        mobs.alive[world, best_corpse] = 0
        corpses -= 1
        new_energy = pred_energy + species.carcass_energy_value[mobs.species_id[world, best_corpse]]
        if new_energy > pred_energy_max:
            new_energy = pred_energy_max
        mobs.energy[world, pred] = new_energy


@wp.kernel
def tick_globo_mob_grazing_kernel(
    mobs: MobStorage,
    species: MobSpeciesTable,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    episode: EpisodeState,
    config: MobConfig,
    step_count: wp.array(dtype=wp.int32),
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
    light_edits: PendingLightEdits,
) -> None:
    # Single thread per world walks in-window grazers in deterministic order so
    # voxel mutations never race on CUDA and stay persistent across slides.
    world = wp.tid()
    n = in_window_count[world]
    if n <= 0:
        return
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    current_step = step_count[world]
    for k in range(n):
        mob = in_window_indices[world, k]
        if mobs.alive[world, mob] == 0:
            continue
        if mobs.ai_state[world, mob] == MOB_AI_DEAD:
            continue
        species_id = mobs.species_id[world, mob]
        chance = species.flora_eat_chance_per_second[species_id]
        energy_max = species.energy_max[species_id]
        energy = mobs.energy[world, mob]
        if chance <= 0.0 or energy_max <= 0.0 or energy >= energy_max:
            continue
        rng_eat = spatial_hash_rng(config.random_seed, world, mob, current_step, 70)
        if wp.randf(rng_eat) >= chance * config.dt:
            continue
        foot_x = int(wp.floor(mobs.pos[world, mob, 0]))
        foot_y = int(wp.floor(mobs.pos[world, mob, 1]))
        foot_z = int(wp.floor(mobs.pos[world, mob, 2]))
        rng_choice = spatial_hash_rng(config.random_seed, world, mob, current_step, 71)
        rng_destroy = spatial_hash_rng(config.random_seed, world, mob, current_step, 72)
        # 25% graze grass underfoot (+6 energy, 0.2% strips to sediment drop),
        # else 75% eat passable flora at feet (+100 energy, 50% destroys it)
        # with soil fallback.
        ate_flora = int(0)
        if wp.randf(rng_choice) >= 0.25:
            fc = grid_coord(foot_x, foot_y, foot_z)
            if is_coord_in_world_bounds(fc, shape) != 0:
                flora_cell = get_block_by_window_coords(window, world, fc, shape)
                if (
                    flora_cell != BLOCK_AIR
                    and flora_cell != BLOCK_GUMBOLINE
                    and flora_cell != BLOCK_PULSE_BLOSSOM
                    and flora_cell != BLOCK_PULSE_BLOSSOM_ON
                    and flora_cell != BLOCK_EMBER
                    and materials.collision_solid[flora_cell] == wp.uint8(0)
                    and materials.is_drownable[flora_cell] == wp.uint8(0)
                    and materials.flammable_level[flora_cell] > wp.uint8(0)
                    and materials.damage_per_second[flora_cell] == wp.uint8(0)
                ):
                    energy_new = energy + 100.0
                    if energy_new > energy_max:
                        energy_new = energy_max
                    mobs.energy[world, mob] = energy_new
                    if wp.randf(rng_destroy) < 0.5:
                        apply_window_edit(storage, sliding, geometry, world, fc, int(BLOCK_AIR), 0)
                        record_light_edit(light_edits, world, fc, flora_cell, BLOCK_AIR)
                        episode.render_dirty[world] = 1
                    ate_flora = 1
        if ate_flora == 0:
            sc = grid_coord(foot_x, foot_y, foot_z - 1)
            if is_coord_in_world_bounds(sc, shape) != 0:
                cell = get_block_by_window_coords(window, world, sc, shape)
                if materials.food_for_grazing[cell] != wp.uint8(0):
                    energy_new = energy + species.flora_eat_energy_gain[species_id]
                    if energy_new > energy_max:
                        energy_new = energy_max
                    mobs.energy[world, mob] = energy_new
                    if species.flora_eat_destroys_block[species_id] != 0:
                        apply_window_edit(storage, sliding, geometry, world, sc, int(BLOCK_AIR), 0)
                        record_light_edit(light_edits, world, sc, cell, BLOCK_AIR)
                        episode.render_dirty[world] = 1
                    elif wp.randf(rng_destroy) < 0.002:
                        stripped = int(materials.drop_item_id[cell])
                        if stripped != 0 and stripped != cell:
                            apply_window_edit(storage, sliding, geometry, world, sc, stripped, 0)
                            record_light_edit(light_edits, world, sc, cell, stripped)
                            episode.render_dirty[world] = 1


@wp.kernel
def apply_globo_mob_gumboline_kernel(
    mobs: MobStorage,
    snapshot: MobTickSnapshot,
    species: MobSpeciesTable,
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    config: MobConfig,
    in_window_indices: wp.array2d(dtype=wp.int32),
    in_window_count: wp.array(dtype=wp.int32),
) -> None:
    # Stepping into gumboline launches physical mobs upward (vz = 8) and
    # triples horizontal movement.
    world = wp.tid()
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    hw = config.mob_half_width
    n = in_window_count[world]
    for k in range(n):
        mob = in_window_indices[world, k]
        if mobs.alive[world, mob] == 0:
            continue
        if mobs.ai_state[world, mob] == MOB_AI_DEAD:
            continue
        sp_id = mobs.species_id[world, mob]
        if species.non_physical[sp_id] != wp.uint8(0):
            continue
        mx = mobs.pos[world, mob, 0]
        my = mobs.pos[world, mob, 1]
        mz = mobs.pos[world, mob, 2]
        cell = get_block_by_window_coords(
            window, world,
            grid_coord(int(wp.floor(mx)), int(wp.floor(my)), int(wp.floor(mz))),
            shape,
        )
        if cell == BLOCK_GUMBOLINE:
            if mobs.on_ground[world, mob] != 0 or mobs.vel[world, mob, 2] <= 0.0:
                mobs.vel[world, mob, 2] = 8.0
                mobs.on_ground[world, mob] = 0
            dx = mx - snapshot.pos[world, mob, 0]
            dy = my - snapshot.pos[world, mob, 1]
            if dx != 0.0 or dy != 0.0:
                tx = mx + 2.0 * dx
                ty = my + 2.0 * dy
                tc = grid_coord(int(wp.floor(tx)), int(wp.floor(ty)), int(wp.floor(mz)))
                if (
                    is_coord_in_world_bounds(tc, shape) != 0
                    and _mob_aabb_blocked_solid(window, world, shape, materials, tx, ty, mz, hw, config.mob_height) == 0
                    and _mob_dest_blocked_liquid(window, world, shape, materials, tx, ty, mz, hw) == 0
                ):
                    mobs.pos[world, mob, 0] = tx
                    mobs.pos[world, mob, 1] = ty


__all__ = [
    "apply_firepuffin_emissions_kernel",
    "apply_globo_mob_gumboline_kernel",
    "apply_globo_mob_temperature_tolerance_kernel",
    "tick_globo_carcass_eat_kernel",
    "tick_globo_mob_grazing_kernel",
    "tick_globo_skipfungus_blast_kernel",
    "tick_globo_skipfungus_corpse_spawn_kernel",
]
