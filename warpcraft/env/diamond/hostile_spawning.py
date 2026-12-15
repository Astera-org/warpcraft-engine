from __future__ import annotations

# Hostile lifecycle is a per-world device transaction: retire distant/daylit
# slots, propose one night spawn, then commit the first free slot. Randomness
# is keyed by the environment, reset epoch and simulation tick, so unrelated
# environments and Torch callers cannot consume one another's random stream.
import warp as wp

from .mob_catalog import CREEPER_FUSE_SECONDS

from warpcraft.engine.kernel_components import (
    MobStorage, PlayerState, WorldStorage, BlockRules, SlidingWindowState, WorldLayout,
)
from warpcraft.engine.mob_specs import MobSpeciesTable
from warpcraft.engine.grid_types import grid_coord, grid_shape, window_voxel_view
from warpcraft.engine.grid_access import get_block_by_window_coords
from warpcraft.engine.light_propagation import read_light_level


@wp.struct
class HostileSpawnRules:
    first_slot: int
    slot_count: int
    first_species: int
    species_limit: int
    radius_min: float
    radius_max: float
    despawn_distance_squared: float
    sunburn_light_min: int
    scan_depth: int
    random_seed: int


@wp.kernel
def update_hostile_population_kernel(mobs: MobStorage, player: PlayerState,
        storage: WorldStorage, materials: BlockRules, sliding: SlidingWindowState,
        geometry: WorldLayout, species: MobSpeciesTable, rules: HostileSpawnRules,
        time: wp.array(dtype=wp.float32), sky: wp.array4d(dtype=wp.uint8),
        has_sky: int, reset_seed: wp.array(dtype=wp.int32)):
    world = wp.tid()
    t = time[world]
    day = t >= 0.25 and t <= 0.75
    first_free = int(-1)
    for slot in range(rules.first_slot,rules.first_slot+rules.slot_count):
        if mobs.alive[world,slot] != 0:
            delta = wp.vec3(mobs.pos[world,slot,0]-player.pos[world,0],
                            mobs.pos[world,slot,1]-player.pos[world,1],
                            mobs.pos[world,slot,2]-player.pos[world,2])
            retire = wp.dot(delta,delta) > rules.despawn_distance_squared
            if day and has_sky != 0:
                x = wp.clamp(int(mobs.pos[world,slot,0]),0,geometry.window_x-1)
                y = wp.clamp(int(mobs.pos[world,slot,1]),0,geometry.window_y-1)
                z = wp.clamp(int(mobs.pos[world,slot,2]),0,geometry.window_z-1)
                window = window_voxel_view(storage.voxels,sliding.sliding_enabled,
                    sliding.ring_base_px,sliding.ring_base_py)
                shape = grid_shape(geometry.window_x,geometry.window_y,geometry.window_z)
                retire = retire or read_light_level(sky,window,world,x,y,z,shape) > rules.sunburn_light_min
            if retire:
                mobs.alive[world,slot] = 0
                mobs.hp[world,slot] = 0.0
        if mobs.alive[world,slot] == 0 and first_free < 0:
            first_free = slot
    if day or first_free < 0:
        return
    seed = wp.uint32(rules.random_seed) ^ wp.uint32(reset_seed[world])
    seed = seed ^ (wp.uint32(player.step_count[world])*wp.uint32(2246822519))
    rng = wp.rand_init(wp.int32(seed),world)
    radius = wp.randf(rng,rules.radius_min,rules.radius_max)
    angle = wp.randf(rng,0.0,6.283185307179586)
    x = int(player.pos[world,0]+radius*wp.cos(angle))
    y = int(player.pos[world,1]+radius*wp.sin(angle))
    if x < 0 or y < 0 or x >= geometry.window_x or y >= geometry.window_y:
        return
    window = window_voxel_view(storage.voxels,sliding.sliding_enabled,sliding.ring_base_px,sliding.ring_base_py)
    shape = grid_shape(geometry.window_x,geometry.window_y,geometry.window_z)
    top = wp.clamp(int(player.pos[world,2])+1,0,geometry.window_z-1)
    spawn_z = int(-1)
    for depth in range(rules.scan_depth):
        z = wp.max(top-depth,0)
        block = int(get_block_by_window_coords(window,world,grid_coord(x,y,z),shape))
        if materials.collision_solid[block] != wp.uint8(0):
            spawn_z = wp.min(z+1,geometry.window_z-1)
            break
    if spawn_z < 0:
        return
    z = wp.min(spawn_z,geometry.window_z-2)
    if (get_block_by_window_coords(window,world,grid_coord(x,y,z),shape) != wp.uint8(0) or
        get_block_by_window_coords(window,world,grid_coord(x,y,z+1),shape) != wp.uint8(0)):
        return
    slot = first_free
    species_id = wp.randi(rng,rules.first_species,rules.species_limit)
    mobs.pos[world,slot,0] = float(x)+0.5
    mobs.pos[world,slot,1] = float(y)+0.5
    mobs.pos[world,slot,2] = float(spawn_z)
    for axis in range(3):
        mobs.vel[world,slot,axis] = 0.0
    mobs.yaw[world,slot] = 0.0
    mobs.target_yaw[world,slot] = 0.0
    mobs.alive[world,slot] = 1
    mobs.on_ground[world,slot] = 1
    mobs.ai_state[world,slot] = 0
    mobs.ai_timer[world,slot] = 0.0
    mobs.species_id[world,slot] = species_id
    mobs.hp[world,slot] = species.max_hp[species_id]
    mobs.attack_timer[world,slot] = 0.0
    mobs.fuse_timer[world,slot] = CREEPER_FUSE_SECONDS
