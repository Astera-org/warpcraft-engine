from __future__ import annotations

# Apply Minecraft fall damage after the shared tracker detects a landing.
# The task supplies its health scale; the policy updates health and terminal
# output without changing the common movement/collision implementation.

import warp as wp

from warpcraft.engine.kernel_components import EpisodeState, MovementParams, PlayerState
from warpcraft.engine.movement_kernels import track_fall_distance
from warpcraft.engine.runtime_packets import StepState


@wp.func
def apply_fall_damage(
    movement: MovementParams,
    player: PlayerState,
    episode: EpisodeState,
    world: int,
    state: StepState,
) -> None:
    if track_fall_distance(player, state, world) == 0:
        return

    fall_distance = player.fall_distance[world]
    if fall_distance > 3.0:
        damage_mc = fall_distance - 3.0
        damage = damage_mc * movement.fall_damage_hp_scale
        new_health = player.health[world] - damage
        if new_health < 0.0:
            new_health = 0.0
        player.health[world] = new_health
        if player.health[world] <= 0.0:
            episode.done[world] = 1
    player.fall_distance[world] = 0.0
