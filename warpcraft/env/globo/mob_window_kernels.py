from __future__ import annotations

# A populated slot belongs to a world even while its home is off-window.
# Device counts bound that population as births append slots; physical window
# activity is compacted separately, in stable slot order, for AI traversal.
import warp as wp

from warpcraft.engine.kernel_components import MobStorage, SlidingWindowState, WorldLayout
from warpcraft.engine.mob_specs import MobSpeciesTable
from .mob_hatch_kernels import GloboMobHomes


@wp.struct
class GloboMobWindowState:
    homes: GloboMobHomes
    active_count: wp.array(dtype=wp.int32)
    indices: wp.array2d(dtype=wp.int32)
    in_window_count: wp.array(dtype=wp.int32)


@wp.kernel
def maintain_mob_window_kernel(mobs: MobStorage, sliding: SlidingWindowState,
                               geometry: WorldLayout, species: MobSpeciesTable, state: GloboMobWindowState):
    world,mob = wp.tid()
    if mob >= wp.min(state.active_count[world],mobs.max_mobs):
        return
    homes = state.homes
    alive = mobs.alive[world,mob] != 0
    killed = mobs.hp[world,mob] <= 0.0
    living = alive and not killed
    sid = homes.species[world,mob]
    hover = species.hover_height[sid]
    if living:
        homes.home_x[world,mob] = int(wp.floor(mobs.pos[world,mob,0]))+sliding.window_origin_x[world]
        homes.home_y[world,mob] = int(wp.floor(mobs.pos[world,mob,1]))+sliding.window_origin_y[world]
        if hover <= 0.0:
            homes.home_z[world,mob] = int(mobs.pos[world,mob,2])+geometry.window_origin_z
    x = homes.home_x[world,mob]-sliding.window_origin_x[world]
    y = homes.home_y[world,mob]-sliding.window_origin_y[world]
    visible = x >= 2 and x < geometry.window_x-2 and y >= 2 and y < geometry.window_y-2
    if living and not visible:
        mobs.alive[world,mob] = 0
    if not alive and visible and not killed:
        mobs.pos[world,mob,0] = float(x)+0.5
        mobs.pos[world,mob,1] = float(y)+0.5
        mobs.pos[world,mob,2] = float(homes.home_z[world,mob])-float(geometry.window_origin_z)-0.01+hover
        mobs.yaw[world,mob] = 0.0
        mobs.target_yaw[world,mob] = 0.0
        mobs.alive[world,mob] = 1
        mobs.on_ground[world,mob] = 1
        mobs.ai_state[world,mob] = 0
        mobs.ai_timer[world,mob] = 2.0
        mobs.species_id[world,mob] = sid
        mobs.attack_timer[world,mob] = 0.0
        # Health, energy and age carry over from when the mob left the window;
        # reset and hatching set them for a new mob. Re-entering used to
        # restore a wounded, tired or old mob to full health as a newborn.
        # Only the mob entering the window starts at rest. This used to be a
        # pool-wide flag that zeroed every mob in every world whenever any
        # single mob anywhere was activated.
        for axis in range(3):
            mobs.vel[world,mob,axis] = 0.0


@wp.kernel
def compact_window_population_kernel(mobs: MobStorage, state: GloboMobWindowState):
    world = wp.tid()
    count = int(0)
    for mob in range(wp.min(state.active_count[world],mobs.max_mobs)):
        if mobs.alive[world,mob] != 0:
            state.indices[world,count] = mob
            count += 1
    state.in_window_count[world] = count
