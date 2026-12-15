from __future__ import annotations

# Shared mini-packets and packet builders used by the live runtime.
#
# The Warp hot path needs small structs such as `StepState` and
# `InteractionResult`. Python env runtimes also need one canonical place for
# the shared standard step/reset context. Keeping both here avoids duplicating
# ABI shape in every env.
from dataclasses import dataclass

import warp as wp

from .kernel_components import (
    BlockRules,
    EpisodeState,
    MovementParams,
    PlayerState,
    ResetPolicy,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
    make_episode_state,
    make_block_rules,
    make_movement_params,
    make_player_state,
    make_reset_policy,
    make_sliding_window_state,
    make_world_layout,
    make_world_storage,
)


@wp.struct
class StepState:
    planar_clipped: int  # derived collision result; read-only command probes consume it
    pos_x: float
    pos_y: float
    pos_z: float
    vel_x: float
    vel_y: float
    vel_z: float
    yaw: float
    pitch: float
    yaw_vel: float
    pitch_vel: float
    jump_buffer: float
    coyote: float
    on_ground: int
    step_count: int
    move_step_x: int
    move_step_y: int
    contact: int


@wp.struct
class InteractionResult:
    dirty: int
    did_break: int
    did_place: int
    broken_block: int
    broken_was_placed: int
    broken_x: int
    broken_y: int
    broken_z: int


@dataclass(frozen=True)
class StandardStepInputs:
    world_storage: WorldStorage
    block_rules: BlockRules
    episode_state: EpisodeState
    player_state: PlayerState
    sliding_window: SlidingWindowState
    world_layout: WorldLayout
    movement_params: MovementParams

    # Every step kernel built on the standard mechanics takes these seven
    # packets first, in this order; envs append their own task inputs.
    def kernel_prefix(self) -> list[object]:
        return [
            self.world_storage,
            self.block_rules,
            self.episode_state,
            self.player_state,
            self.sliding_window,
            self.world_layout,
            self.movement_params,
        ]


@dataclass(frozen=True)
class StandardResetInputs:
    world_storage: WorldStorage
    block_rules: BlockRules
    episode_state: EpisodeState
    player_state: PlayerState
    sliding_window: SlidingWindowState
    world_layout: WorldLayout
    reset_policy: ResetPolicy


def build_standard_step_inputs(world) -> StandardStepInputs:
    return StandardStepInputs(
        world_storage=make_world_storage(
            world.bindings.world,
            edit_capacity=world.edit_capacity,
            edit_hash_capacity=world.edit_hash_capacity,
        ),
        block_rules=make_block_rules(world.bindings.materials),
        episode_state=make_episode_state(world.bindings.episode),
        player_state=make_player_state(world.bindings.player),
        sliding_window=make_sliding_window_state(world.bindings.sliding),
        world_layout=make_world_layout(world),
        movement_params=make_movement_params(world.movement),
    )


def build_standard_reset_inputs(world) -> StandardResetInputs:
    return StandardResetInputs(
        world_storage=make_world_storage(
            world.bindings.world,
            edit_capacity=world.edit_capacity,
            edit_hash_capacity=world.edit_hash_capacity,
        ),
        block_rules=make_block_rules(world.bindings.materials),
        episode_state=make_episode_state(world.bindings.episode),
        player_state=make_player_state(world.bindings.player),
        sliding_window=make_sliding_window_state(world.bindings.sliding),
        world_layout=make_world_layout(world),
        reset_policy=make_reset_policy(world),
    )


__all__ = [
    "InteractionResult",
    "StandardResetInputs",
    "StandardStepInputs",
    "StepState",
    "build_standard_reset_inputs",
    "build_standard_step_inputs",
]
