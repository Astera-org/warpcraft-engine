from __future__ import annotations

# Viewer input normalization.
#
# File map:
#   viewer JSON flags -> validated booleans -> ActionStep for the engine
#
# The browser speaks in human-readable button names. The engine has four
# discrete action channels, including the craft action index.
from collections.abc import Mapping, MutableMapping

from warpcraft.utils.action_tensor_contract import (
    ActionStep,
    InteractAction,
    LocomotionAction,
    LookAction,
)


VIEWER_MESSAGE_KEYS = (
    "move_forward",
    "move_backward",
    "turn_left",
    "turn_right",
    "strafe_left",
    "strafe_right",
    "look_up",
    "look_down",
    "jump",
    "break_block",
    "place_block",
    "craft",
    "reset",
    "sleep",
    "drop_item",
    "look_yaw_delta",
    "look_pitch_delta",
)
VIEWER_ONESHOT_KEYS = ("place_block", "craft", "reset", "sleep", "drop_item")

VIEWER_LOOK_DELTA_KEYS = ("look_yaw_delta", "look_pitch_delta")


def _read_flag(message: Mapping[str, object], key: str) -> bool:

    # Browser input arrives as JSON, and in the real world some clients will send
    # booleans as:
    #
    #   true / false
    #
    # while others may send:
    #
    #   1 / 0
    #
    # We accept both representations, but reject anything ambiguous. The goal is
    # to be convenient without making the control contract fuzzy.
    value = message.get(key, False)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"viewer key {key!r} must be false/true (or 0/1), got {value!r}")


def _read_int(message: Mapping[str, object], key: str, *, max_value: int = 255) -> int:
    # Read an integer action code from the viewer message.
    # Used for the craft channel where the browser sends an action index
    # rather than a boolean flag.
    value = message.get(key, 0)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and 0 <= value <= max_value:
        return value
    if isinstance(value, float) and value == int(value) and 0 <= int(value) <= max_value:
        return int(value)
    raise ValueError(f"viewer key {key!r} must be int in [0, {max_value}], got {value!r}")


def _read_float(message: Mapping[str, object], key: str) -> float:
    value = message.get(key, 0.0)
    if isinstance(value, bool):
        raise ValueError(f"viewer key {key!r} must be a number, got {value!r}")
    if isinstance(value, (int, float)):
        result = float(value)
        if result == result and result not in (float("inf"), float("-inf")):
            return result
    raise ValueError(f"viewer key {key!r} must be a finite number, got {value!r}")


_INT_KEYS = {"craft"}
_FLOAT_KEYS = set(VIEWER_LOOK_DELTA_KEYS)


def validate_viewer_message(message: Mapping[str, object]) -> None:

    # Before translating viewer input into engine actions, validate the message
    # shape strictly:
    #
    #   unknown keys -> error
    #   malformed values -> error
    #
    # That is better than silently ignoring typos, because silent input failure is
    # extremely confusing when debugging an interactive viewer.
    unknown_keys = sorted(set(message) - set(VIEWER_MESSAGE_KEYS))
    if unknown_keys:
        raise ValueError(
            "unknown viewer input keys: "
            + ", ".join(unknown_keys)
            + "; allowed keys: "
            + ", ".join(VIEWER_MESSAGE_KEYS)
        )
    for key in VIEWER_MESSAGE_KEYS:
        if key in _INT_KEYS:
            _read_int(message, key)
        elif key in _FLOAT_KEYS:
            _read_float(message, key)
        else:
            _read_flag(message, key)


def snapshot_viewer_message(message: Mapping[str, object]) -> dict[str, object]:
    validate_viewer_message(message)
    snapshot: dict[str, object] = {}
    for key in VIEWER_MESSAGE_KEYS:
        if key in _INT_KEYS:
            snapshot[key] = _read_int(message, key)
        elif key in _FLOAT_KEYS:
            snapshot[key] = _read_float(message, key)
        else:
            snapshot[key] = _read_flag(message, key)
    if isinstance(message, MutableMapping):
        for key in VIEWER_LOOK_DELTA_KEYS:
            if snapshot[key]:
                message[key] = 0.0
        for key in VIEWER_ONESHOT_KEYS:
            if snapshot[key]:
                message[key] = False if key not in _INT_KEYS else 0
    return snapshot


def viewer_message_to_action_step(message: Mapping[str, object]) -> ActionStep:

    # The browser speaks in many named buttons:
    #
    #   move_forward
    #   move_backward
    #   turn_left
    #   ...
    #
    # This helper resolves the three ActionStep lanes:
    #
    #   locomotion
    #   look
    #   interact
    #
    # So this function is the input translator from UI language to engine
    # language. The server handles the fourth, integer craft channel separately.
    #
    # Precedence rules matter because each lane can hold only one enum value.
    # Example:
    #
    #   if jump and move_forward are both true
    #   -> locomotion becomes JUMP_FORWARD
    #
    # so the viewer can preserve "jump in place" vs "jump while moving".
    validate_viewer_message(message)

    move_forward = _read_flag(message, "move_forward")
    move_backward = _read_flag(message, "move_backward")
    turn_left = _read_flag(message, "turn_left")
    turn_right = _read_flag(message, "turn_right")
    strafe_left = _read_flag(message, "strafe_left")
    strafe_right = _read_flag(message, "strafe_right")
    look_up = _read_flag(message, "look_up")
    look_down = _read_flag(message, "look_down")
    jump = _read_flag(message, "jump")
    break_block = _read_flag(message, "break_block")
    place_block = _read_flag(message, "place_block")
    sleep = _read_flag(message, "sleep")
    drop_item = _read_flag(message, "drop_item")

    locomotion = LocomotionAction.NOOP
    if jump and move_forward and not move_backward:
        locomotion = LocomotionAction.JUMP_FORWARD
    elif jump and move_backward and not move_forward:
        locomotion = LocomotionAction.JUMP_BACKWARD
    elif jump:
        locomotion = LocomotionAction.JUMP
    elif move_forward and not move_backward:
        locomotion = LocomotionAction.FORWARD
    elif move_backward and not move_forward:
        locomotion = LocomotionAction.BACKWARD
    elif strafe_left and not strafe_right:
        locomotion = LocomotionAction.STRAFE_LEFT
    elif strafe_right and not strafe_left:
        locomotion = LocomotionAction.STRAFE_RIGHT

    look = LookAction.NOOP
    if turn_right and not turn_left:
        look = LookAction.LOOK_RIGHT
    elif turn_left and not turn_right:
        look = LookAction.LOOK_LEFT
    elif look_up and not look_down:
        look = LookAction.LOOK_UP
    elif look_down and not look_up:
        look = LookAction.LOOK_DOWN

    interact = InteractAction.NOOP
    if sleep:
        interact = InteractAction.SLEEP
    elif break_block:
        interact = InteractAction.BREAK_BLOCK
    elif place_block:
        interact = InteractAction.PLACE_BLOCK
    elif drop_item:
        interact = InteractAction.DROP_ITEM

    return ActionStep(locomotion, look, interact)
