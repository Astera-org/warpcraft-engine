from __future__ import annotations

# Convert the shared fall-distance tracker into Luanti-style impact damage.
# Movement supplies gravity and the task's health scale; this policy consumes
# a completed landing and updates player health plus terminal episode state.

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

    g = wp.abs(movement.gravity)
    fall_speed = wp.sqrt(2.0 * g * fall_distance)

    # Luanti's tolerance is 14 blocks/s; each block/s above it costs one
    # unscaled hit point before the task's health scale.
    impact_points = fall_speed - 14.0
    if impact_points <= 0.0:
        player.fall_distance[world] = 0.0
        return

    damage = impact_points * movement.fall_damage_hp_scale
    new_health = player.health[world] - damage
    if new_health < 0.0:
        new_health = 0.0
    player.health[world] = new_health
    if player.health[world] <= 0.0:
        episode.done[world] = 1
    player.fall_distance[world] = 0.0
