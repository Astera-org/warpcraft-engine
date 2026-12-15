from __future__ import annotations

# Standard room step kernel — shared by escape_room, many_rooms, and
# legacy_escape_room.
#
#   standard movement
#       |
#       v
#   maybe push a movable block
#       |
#       v
#   maybe open a nearby door cluster
#       |
#       v
#   break/place (bedrock protected, gravity settle)
#       |
#       v
#   check whether player left the source world
import torch
import warp as wp

from warpcraft.engine.constants import BLOCK_BEDROCK
from warpcraft.engine.contracts import ActionChannel, InteractAction, RenderDirtyState
from warpcraft.engine.interaction_kernels import (
    check_source_boundary_escape,
    perform_block_interaction,
    try_open_nearby_door,
)
from warpcraft.engine.kernel_components import (
    BlockRules,
    EpisodeState,
    MovementParams,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from warpcraft.engine.push_gravity_kernels import (
    maybe_push_block_in_move_direction,
    settle_gravity_affected_blocks_above_coord,
)
from warpcraft.engine.grid_types import grid_coord
from warpcraft.engine.runtime_kernels import (
    advance_standard_mechanics,
    episode_reset_requested,
    begin_standard_step,
    finalize_standard_step,
)


@wp.struct
class RoomStepConfig:
    # Per-env config for the shared room step kernel.
    door_z_min: int
    door_z_max: int
    door_proximity_sq: float
    door_open_reward: float
    boundary_escape_reward: float
    allows_interaction: int
    protected_block: int


# What one room step reports per world besides its reward. RL rewards that
# weigh a door separately from the step's total read `door_opened`; the
# kernel clears it at the start of every step.
@wp.struct
class RoomStepEvents:
    door_opened: wp.array(dtype=wp.int32)   # [N] 1 when this step opened a door


def make_room_step_events(door_opened: torch.Tensor) -> RoomStepEvents:
    events = RoomStepEvents()
    events.door_opened = wp.from_torch(door_opened, dtype=wp.int32)
    return events


def make_room_step_config(
    *,
    door_z_min: int,
    door_z_max: int,
    door_proximity: float,
    door_open_reward: float,
    boundary_escape_reward: float,
    allows_interaction: bool = True,
    protected_block: int = BLOCK_BEDROCK,
) -> RoomStepConfig:
    # Freeze the small room-specific policy packet used by the shared room
    # kernel. Room-like envs all share the same hot path and differ only in a
    # few knobs: door height, door radius, rewards, interaction allowance, and
    # which block type may never be broken.
    config = RoomStepConfig()
    config.door_z_min = int(door_z_min)
    config.door_z_max = int(door_z_max)
    config.door_proximity_sq = float(door_proximity * door_proximity)
    config.door_open_reward = float(door_open_reward)
    config.boundary_escape_reward = float(boundary_escape_reward)
    config.allows_interaction = int(bool(allows_interaction))
    config.protected_block = int(protected_block)
    return config


@wp.kernel(enable_backward=False)
def step_room_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    room: RoomStepConfig,
    events: RoomStepEvents,
    max_episode_steps: int,
) -> None:
    # Run one full step for the shared "room-like env" hot path.
    #
    # This kernel is the common mechanics layer for many_rooms, escape_room,
    # and legacy_escape_room:
    # - standard movement and collisions
    # - pushing movable blocks
    # - opening nearby door clusters
    # - break/place interaction with one protected block type
    # - source-boundary escape detection
    #
    # Env differences are meant to stay in the tiny `RoomStepConfig`, not in
    # separate copies of this kernel.
    world = wp.tid()
    events.door_opened[world] = 0

    begin_standard_step(episode, world)
    if episode_reset_requested(episode, world) != 0:
        return

    state = advance_standard_mechanics(
        storage, materials, episode, player, sliding, geometry, movement, world,
    )

    if maybe_push_block_in_move_direction(
        storage, materials, sliding, geometry, world,
        state.pos_x, state.pos_y, state.pos_z,
        state.move_step_x, state.move_step_y,
    ) != 0:
        episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)

    opened = try_open_nearby_door(
        storage, sliding, geometry, world,
        state.pos_x, state.pos_y,
        room.door_z_min, room.door_z_max, room.door_proximity_sq,
    )
    if opened != 0:
        events.door_opened[world] = 1
        episode.reward[world] = episode.reward[world] + room.door_open_reward
        episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)

    interact = episode.action[world, int(ActionChannel.INTERACT)]
    if room.allows_interaction == 0:
        interact = int(InteractAction.NOOP)
    interaction = perform_block_interaction(
        storage, materials, player, sliding, geometry, movement,
        world, interact, state, room.protected_block,
    )
    if interaction.did_break != 0:
        if settle_gravity_affected_blocks_above_coord(
            storage, materials, sliding, geometry, world,
            grid_coord(interaction.broken_x, interaction.broken_y, interaction.broken_z),
        ) >= 0:
            interaction.dirty = 1
    if interaction.dirty != 0:
        episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)

    if check_source_boundary_escape(sliding, geometry, world, state.pos_x, state.pos_y) != 0:
        episode.reward[world] = episode.reward[world] + room.boundary_escape_reward
        episode.done[world] = 1

    finalize_standard_step(episode, player, sliding, world, state, max_episode_steps)
