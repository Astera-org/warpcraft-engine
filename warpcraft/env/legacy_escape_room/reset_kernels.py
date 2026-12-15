from __future__ import annotations

# Legacy benchmark spawn noise belongs to each world's reset sequence. Device
# epochs keep idle steps and sibling resets from consuming its random draws.
import warp as wp

from warpcraft.engine.kernel_components import PlayerState, SlidingWindowState
from warpcraft.engine.selected_reset_kernels import refresh_reset_player_debug


@wp.struct
class LegacySpawnRules:
    position: wp.vec3
    yaw: float
    noise: float
    random_yaw: int
    random_seed: int


@wp.kernel
def reset_legacy_spawn_kernel(indices: wp.array(dtype=wp.int32), player: PlayerState,
        sliding: SlidingWindowState, epochs: wp.array(dtype=wp.int32), rules: LegacySpawnRules):
    world = indices[wp.tid()]
    if world < 0:
        return
    epochs[world] += 1
    seed = wp.uint32(rules.random_seed) ^ (wp.uint32(epochs[world])*wp.uint32(2246822519))
    rng = wp.rand_init(wp.int32(seed),world)
    x,y = rules.position[0],rules.position[1]
    if rules.noise > 0.0:
        x += (wp.randf(rng)-0.5)*rules.noise
        y += (wp.randf(rng)-0.5)*rules.noise
    yaw = rules.yaw
    if rules.random_yaw != 0:
        yaw = wp.randf(rng)*6.283185307179586
    player.pos[world,0] = x
    player.pos[world,1] = y
    player.pos[world,2] = rules.position[2]
    player.yaw[world] = yaw
    player.pitch[world] = 0.0
    player.on_ground[world] = 1
    refresh_reset_player_debug(player,sliding,world)
