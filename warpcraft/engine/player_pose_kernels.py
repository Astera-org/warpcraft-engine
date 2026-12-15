from __future__ import annotations

# Reading and writing the player pose from inside an extension kernel.
#
# Big picture:
#   Systems added before or after the env step (torus wraps, portal seams,
#   elevators) move the player inside a Warp kernel. A correct pose write has
#   four parts, and forgetting any one of them fails silently:
#
#     global -> window-local    player.pos is relative to the sliding window
#     clamp to the window       outside coordinates have no loaded terrain
#     mirror into player_debug  viewers and tests read the debug snapshot,
#                               which the env step wrote before this system ran
#     invalidate the frame      otherwise render() keeps the stale image
#
#   These two functions are the one place that does all four, so extension
#   kernels deal in global coordinates. A kernel cannot slide or refill the
#   window, so a written pose must lie inside the current window: in-window
#   wraps and seams are fine (the next movement step shifts the window page
#   by page), long teleports belong to the host-side `set_player_position`.
#
#   Callers usually skip worlds with `episode.reset` set: the reset that
#   follows the step rewrites their pose anyway, and extension state derived
#   from the pre-reset pose (a portal face, an elevator transition) would be
#   wrong.
import warp as wp

from .contracts import PlayerDebugField, RenderDirtyState
from .kernel_components import EpisodeState, PlayerState, SlidingWindowState, WorldLayout


_WINDOW_EDGE_MARGIN = wp.constant(1.0e-3)


@wp.func
def _window_origin(sliding: SlidingWindowState, layout: WorldLayout, world: int) -> wp.vec3:
    return wp.vec3(
        wp.float(sliding.window_origin_x[world]),
        wp.float(sliding.window_origin_y[world]),
        wp.float(layout.window_origin_z),
    )


@wp.func
def read_player_global_pos(
    player: PlayerState,
    sliding: SlidingWindowState,
    layout: WorldLayout,
    world: int,
) -> wp.vec3:
    local = wp.vec3(player.pos[world, 0], player.pos[world, 1], player.pos[world, 2])
    return local + _window_origin(sliding, layout, world)


# Precondition: `pos_global` lies inside the world's current window; a target
# outside it is clamped to the window edge, with no shift or refill.
@wp.func
def write_player_global_pose(
    player: PlayerState,
    episode: EpisodeState,
    sliding: SlidingWindowState,
    layout: WorldLayout,
    world: int,
    pos_global: wp.vec3,
    vel: wp.vec3,
    yaw: float,
):
    local = pos_global - _window_origin(sliding, layout, world)
    local_x = wp.clamp(local[0], 0.0, wp.float(layout.window_x) - _WINDOW_EDGE_MARGIN)
    local_y = wp.clamp(local[1], 0.0, wp.float(layout.window_y) - _WINDOW_EDGE_MARGIN)
    local_z = wp.clamp(local[2], 0.0, wp.float(layout.window_z) - _WINDOW_EDGE_MARGIN)

    player.pos[world, 0] = local_x
    player.pos[world, 1] = local_y
    player.pos[world, 2] = local_z
    player.vel[world, 0] = vel[0]
    player.vel[world, 1] = vel[1]
    player.vel[world, 2] = vel[2]
    player.yaw[world] = yaw

    player.player_debug[world, int(PlayerDebugField.POS_X)] = local_x
    player.player_debug[world, int(PlayerDebugField.POS_Y)] = local_y
    player.player_debug[world, int(PlayerDebugField.POS_Z)] = local_z
    player.player_debug[world, int(PlayerDebugField.VEL_X)] = vel[0]
    player.player_debug[world, int(PlayerDebugField.VEL_Y)] = vel[1]
    player.player_debug[world, int(PlayerDebugField.VEL_Z)] = vel[2]
    player.player_debug[world, int(PlayerDebugField.YAW)] = yaw

    episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)


__all__ = ["read_player_global_pos", "write_player_global_pose"]
