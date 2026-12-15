from __future__ import annotations

# Environments can override the stock floor-search spawn after terrain reset.
# These writes consume the same fixed-capacity selection as terrain generation
# and rebuild debug output from the resulting player state, without compaction.
import warp as wp

from .kernel_components import PlayerState, SlidingWindowState
from .debug_kernels import build_reset_debug_snapshot, write_standard_player_debug


@wp.func
def refresh_reset_player_debug(player: PlayerState, sliding: SlidingWindowState, world: int):
    pos = wp.vec3(player.pos[world,0],player.pos[world,1],player.pos[world,2])
    debug = build_reset_debug_snapshot(pos,player.yaw[world],sliding.window_origin_x[world],sliding.window_origin_y[world])
    debug.pitch = player.pitch[world]
    debug.health = player.health[world]
    debug.hunger = player.hunger[world]
    debug.thirst = player.thirst[world]
    debug.energy = player.energy[world]
    debug.air = player.air[world]
    debug.score = player.score[world]
    debug.on_ground = player.on_ground[world]
    write_standard_player_debug(player.player_debug,world,debug)


@wp.kernel
def write_selected_spawn_pose_kernel(indices: wp.array(dtype=wp.int32), player: PlayerState,
                                     sliding: SlidingWindowState, position: wp.vec3, yaw: float):
    world = indices[wp.tid()]
    if world < 0:
        return
    for axis in range(3):
        player.pos[world,axis] = position[axis]
    player.yaw[world] = yaw
    player.pitch[world] = 0.0
    player.on_ground[world] = 1
    refresh_reset_player_debug(player,sliding,world)


@wp.struct
class PlayerSurvivalResetRules:
    health: float
    hunger: float
    thirst: float


@wp.kernel
def write_selected_survival_reset_kernel(indices: wp.array(dtype=wp.int32), player: PlayerState,
                                         sliding: SlidingWindowState, rules: PlayerSurvivalResetRules):
    world = indices[wp.tid()]
    if world < 0:
        return
    player.health[world] = rules.health
    player.hunger[world] = rules.hunger
    player.thirst[world] = rules.thirst
    player.score[world] = 0.0
    refresh_reset_player_debug(player,sliding,world)
