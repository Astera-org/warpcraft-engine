#!/usr/bin/env python3
from __future__ import annotations

# Python helpers for writing directly into simulation tensors.
#
# File map:
#   validate tensor shape -> clear tensor -> write one action/reset request
#
# Viewers and scripts use this instead of manually memorizing tensor columns.
from warpcraft.engine.contracts import (
    ACTION_TENSOR_WIDTH,
    ActionChannel,
    ActionStep,
    InteractAction,
    LocomotionAction,
    LookAction,
    ResetRequest,
)
from enum import IntEnum


class MemoryMazeAction(IntEnum):
    NOOP = 0
    FORWARD = 1
    TURN_LEFT = 2
    TURN_RIGHT = 3
    FORWARD_LEFT = 4
    FORWARD_RIGHT = 5


def validate_action_tensor(action_tensor) -> None:

    # The action tensor is the low-level mailbox the engine reads every step.
    # Its shape is always:
    #
    #   [num_worlds, ACTION_TENSOR_WIDTH]
    #
    # where each row is one world's action and each column is one action lane
    # (locomotion, look, interact, craft). This validator fails fast if a caller hands
    # us the wrong shape.
    if action_tensor.ndim != 2:
        raise ValueError(f"action tensor must have rank 2, got shape {tuple(action_tensor.shape)}")
    if int(action_tensor.shape[1]) != ACTION_TENSOR_WIDTH:
        raise ValueError(f"action tensor second dimension must be {ACTION_TENSOR_WIDTH}, got {tuple(action_tensor.shape)}")


def validate_reset_tensor(reset_tensor) -> None:

    # Reset requests are stored as one scalar per world, so the reset tensor must
    # be rank-1:
    #
    #   [num_worlds]
    if reset_tensor.ndim != 1:
        raise ValueError(f"reset tensor must have rank 1, got shape {tuple(reset_tensor.shape)}")


def clear_actions(action_tensor) -> None:

    # Zeroing the action tensor means "do nothing in every action lane for every
    # world on the next step".
    validate_action_tensor(action_tensor)
    action_tensor.zero_()


def write_action(action_tensor, world_idx: int, step: ActionStep) -> None:

    # `ActionStep` is the readable Python object:
    #
    #   locomotion enum
    #   look enum
    #   interact enum
    #
    # The engine kernels, however, read a raw integer row from the action tensor.
    # This writes the three ActionStep channels for one world. Craft is
    # a separate task action written directly into the fourth tensor channel.
    validate_action_tensor(action_tensor)
    locomotion, look, interact = step.as_tensor_row()
    action_tensor[world_idx, ActionChannel.LOCOMOTION] = locomotion
    action_tensor[world_idx, ActionChannel.LOOK] = look
    action_tensor[world_idx, ActionChannel.INTERACT] = interact


def clear_resets(reset_tensor) -> None:

    # Zeroing the reset tensor means "no world is requesting a reset right now".
    validate_reset_tensor(reset_tensor)
    reset_tensor.zero_()


def write_memory_maze_action(action_tensor, world_idx: int, action: MemoryMazeAction) -> None:

    # Memory Maze uses a 6-action control set, but the engine action tensor is a
    # generic four-channel mailbox (craft stays NOOP for this task). This helper performs the env-specific packing.
    mapping = {
        MemoryMazeAction.NOOP: ActionStep(),
        MemoryMazeAction.FORWARD: ActionStep(locomotion=LocomotionAction.FORWARD),
        MemoryMazeAction.TURN_LEFT: ActionStep(look=LookAction.LOOK_LEFT),
        MemoryMazeAction.TURN_RIGHT: ActionStep(look=LookAction.LOOK_RIGHT),
        MemoryMazeAction.FORWARD_LEFT: ActionStep(
            locomotion=LocomotionAction.FORWARD,
            look=LookAction.LOOK_LEFT,
        ),
        MemoryMazeAction.FORWARD_RIGHT: ActionStep(
            locomotion=LocomotionAction.FORWARD,
            look=LookAction.LOOK_RIGHT,
        ),
    }
    write_action(action_tensor, world_idx, mapping[MemoryMazeAction(action)])


def request_reset(reset_tensor, world_idx: int) -> None:

    # Reset is modeled as a one-step request flag inside the tensor, not an
    # immediate Python method call into the kernels.
    #
    # In other words:
    #
    #   write reset request now
    #   -> next simulation step observes it
    #   -> reset kernel rebuilds that world's episode
    validate_reset_tensor(reset_tensor)
    reset_tensor[world_idx] = int(ResetRequest.RESET_EPISODE)


__all__ = [
    "ActionChannel",
    "ActionStep",
    "InteractAction",
    "LocomotionAction",
    "LookAction",
    "MemoryMazeAction",
    "clear_actions",
    "clear_resets",
    "request_reset",
    "validate_action_tensor",
    "validate_reset_tensor",
    "write_action",
    "write_memory_maze_action",
]
