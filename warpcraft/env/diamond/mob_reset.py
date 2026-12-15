from __future__ import annotations

# Episode reset restores the authored mob templates and clears projectiles.
# Fixed-capacity work lists leave -1 in inactive world slots; both kernels
# reject them before touching a sibling's state.
import warp as wp

from .mob_catalog import CREEPER_FUSE_SECONDS

from warpcraft.engine.kernel_components import (
    MobStorage, ProjectileStorage, SlidingWindowState, WorldLayout,
)


@wp.struct
class MobSpawnTemplate:
    x: wp.array2d(dtype=wp.int32)
    y: wp.array2d(dtype=wp.int32)
    z: wp.array2d(dtype=wp.int32)
    species: wp.array2d(dtype=wp.int32)
    health: wp.array2d(dtype=wp.float32)
    alive: wp.array2d(dtype=wp.int32)


@wp.struct
class MobHomeState:
    x: wp.array2d(dtype=wp.int32)
    y: wp.array2d(dtype=wp.int32)
    z: wp.array2d(dtype=wp.int32)
    previous_origin_x: wp.array(dtype=wp.int32)
    previous_origin_y: wp.array(dtype=wp.int32)
    # Window origin the passive seeder last covered. A slide or recenter seeds
    # only chunks outside that window, then moves it to the current origin.
    seeded_origin_x: wp.array(dtype=wp.int32)
    seeded_origin_y: wp.array(dtype=wp.int32)


@wp.kernel
def clear_passive_templates_kernel(indices: wp.array(dtype=wp.int32),
                                    spawn: MobSpawnTemplate,
                                    counts: wp.array(dtype=wp.int32)):
    slot, mob = wp.tid()
    world = indices[slot]
    if world < 0:
        return
    spawn.alive[world,mob] = 0
    spawn.health[world,mob] = 0.0
    if mob == 0:
        counts[world] = 0


@wp.kernel
def reset_mobs_kernel(indices: wp.array(dtype=wp.int32), spawn: MobSpawnTemplate,
                     homes: MobHomeState, mobs: MobStorage, projectiles: ProjectileStorage,
                     sliding: SlidingWindowState, geometry: WorldLayout, reset_epoch: wp.array(dtype=wp.int32)):
    slot, mob = wp.tid()
    world = indices[slot]
    if world < 0:
        return
    if mob == 0:
        reset_epoch[world] = wp.int32(wp.uint32(reset_epoch[world])+wp.uint32(1))
        projectiles.spawn_head[world] = 0
        homes.previous_origin_x[world] = sliding.window_origin_x[world]
        homes.previous_origin_y[world] = sliding.window_origin_y[world]
        homes.seeded_origin_x[world] = sliding.window_origin_x[world]
        homes.seeded_origin_y[world] = sliding.window_origin_y[world]
    if mob < projectiles.max_projectiles:
        projectiles.alive[world,mob] = 0
    if mob >= mobs.max_mobs:
        return
    x = float(spawn.x[world,mob] - sliding.window_origin_x[world]) + 0.5
    y = float(spawn.y[world,mob] - sliding.window_origin_y[world]) + 0.5
    z = float(spawn.z[world,mob])
    visible = (x >= 0.0 and x < float(geometry.window_x)
               and y >= 0.0 and y < float(geometry.window_y)
               and z >= 0.0 and z < float(geometry.window_z))
    mobs.pos[world,mob,0] = x
    mobs.pos[world,mob,1] = y
    mobs.pos[world,mob,2] = z
    for axis in range(3):
        mobs.vel[world,mob,axis] = 0.0
    mobs.yaw[world,mob] = 0.0
    mobs.target_yaw[world,mob] = 0.0
    mobs.alive[world,mob] = 0
    if visible:
        mobs.alive[world,mob] = spawn.alive[world,mob]
    mobs.on_ground[world,mob] = 1
    mobs.ai_state[world,mob] = 0
    mobs.ai_timer[world,mob] = 0.0
    mobs.species_id[world,mob] = spawn.species[world,mob]
    mobs.hp[world,mob] = spawn.health[world,mob]
    mobs.attack_timer[world,mob] = 0.0
    mobs.fuse_timer[world,mob] = CREEPER_FUSE_SECONDS
    homes.x[world,mob] = spawn.x[world,mob]
    homes.y[world,mob] = spawn.y[world,mob]
    homes.z[world,mob] = spawn.z[world,mob]


@wp.kernel
def commit_passive_templates_kernel(indices: wp.array(dtype=wp.int32),
                                    candidates: MobSpawnTemplate, spawn: MobSpawnTemplate,
                                    passive_cap: int):
    world = indices[wp.tid()]
    if world < 0:
        return
    slot = int(0)
    for candidate in range(candidates.alive.shape[1]):
        if candidates.alive[world,candidate] != 0 and slot < passive_cap:
            spawn.x[world,slot] = candidates.x[world,candidate]
            spawn.y[world,slot] = candidates.y[world,candidate]
            spawn.z[world,slot] = candidates.z[world,candidate]
            spawn.species[world,slot] = candidates.species[world,candidate]
            spawn.health[world,slot] = candidates.health[world,candidate]
            spawn.alive[world,slot] = 1
            slot += 1


@wp.kernel
def commit_slide_mobs_kernel(indices: wp.array(dtype=wp.int32), sliding: SlidingWindowState,
                            candidates: MobSpawnTemplate,
                            homes: MobHomeState, spawn: MobSpawnTemplate, mobs: MobStorage,
                            free_count: wp.array(dtype=wp.int32), free_cursor: wp.array(dtype=wp.int32),
                            freelist: wp.array2d(dtype=wp.int32), candidate_count: int):
    world = indices[wp.tid()]
    if world < 0:
        return
    homes.seeded_origin_x[world] = sliding.window_origin_x[world]
    homes.seeded_origin_y[world] = sliding.window_origin_y[world]
    cursor = int(0)
    for candidate in range(candidate_count):
        if candidates.alive[world,candidate] == 0:
            continue
        if cursor < free_count[world]:
            slot = freelist[world,cursor]
            homes.x[world,slot] = candidates.x[world,candidate]
            homes.y[world,slot] = candidates.y[world,candidate]
            homes.z[world,slot] = candidates.z[world,candidate]
            spawn.species[world,slot] = candidates.species[world,candidate]
            spawn.health[world,slot] = candidates.health[world,candidate]
            mobs.species_id[world,slot] = candidates.species[world,candidate]
            mobs.hp[world,slot] = candidates.health[world,candidate]
            mobs.fuse_timer[world,slot] = CREEPER_FUSE_SECONDS
            mobs.alive[world,slot] = 0
        cursor += 1
    free_cursor[world] = cursor
