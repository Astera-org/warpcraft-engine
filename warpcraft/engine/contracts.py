from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, IntFlag


ACTION_TENSOR_WIDTH = 4


class DrawType(IntEnum):
    CUBE = 0
    XCROSS = 1
    TRANSPARENT = 2
    NODEBOX = 3


class RayMask(IntFlag):
    SOLID = 1
    VISIBLE = 2


# Every environment reads the same four action channels. The engine owns the
# first three vocabularies; the fourth carries a task's own crafting or
# inventory actions (Diamond's CraftAction, Globo's GloboInventoryAction).
class ActionChannel(IntEnum):
    LOCOMOTION = 0
    LOOK = 1
    INTERACT = 2
    CRAFT = 3


class LocomotionAction(IntEnum):
    NOOP = 0
    FORWARD = 1
    BACKWARD = 2
    STRAFE_LEFT = 3
    STRAFE_RIGHT = 4
    JUMP = 5
    JUMP_FORWARD = 6
    JUMP_BACKWARD = 7
    SPRINT_FORWARD = 8
    SPRINT_JUMP_FORWARD = 9
    NUM_ACTIONS = 10


class LookAction(IntEnum):
    NOOP = 0
    LOOK_UP = 1
    LOOK_DOWN = 2
    LOOK_LEFT = 3
    LOOK_RIGHT = 4
    NUM_ACTIONS = 5


class InteractAction(IntEnum):
    NOOP = 0
    BREAK_BLOCK = 1
    PLACE_BLOCK = 2
    SLEEP = 3       # Globo only today; other environments ignore it
    DROP_ITEM = 4   # Globo only today; other environments ignore it
    NUM_ACTIONS = 5


class ResetRequest(IntEnum):
    KEEP_EPISODE = 0
    RESET_EPISODE = 1


class ContactFlag(IntFlag):
    # What the body touched while resolving one tick's motion (player.contact,
    # rewritten every tick, cleared on reset).
    #
    # X/Y_BLOCKED mean the axis move did not complete. Under the legacy
    # resolve the whole axis move was cancelled, possibly short of the wall;
    # under the swept resolve the body stopped at contact. A grazing slide
    # along a wall it is not moving into does not set them. They stay set when
    # auto-step then lifts the body over the obstacle (STEPPED is set too), so
    # a "bump" is X/Y_BLOCKED without STEPPED.
    # With topology, axes belong to the chart where the motion stopped.
    X_BLOCKED = 1    # x motion did not complete
    Y_BLOCKED = 2    # y motion did not complete
    STEPPED = 4      # auto-step lifted the body onto a ledge
    BELOW = 8        # downward motion stopped on a surface (standing or landing)
    ABOVE = 16       # upward motion stopped at a ceiling
    TOPOLOGY_LIMIT = 32  # travel stopped after 64 chart transitions


class RenderDirtyState(IntEnum):
    CLEAN = 0
    VISUALS_INVALIDATED = 1


class PlayerDebugField(IntEnum):
    POS_X = 0
    POS_Y = 1
    POS_Z = 2
    VEL_X = 3
    VEL_Y = 4
    VEL_Z = 5
    YAW = 6
    PITCH = 7
    HEALTH = 8
    HUNGER = 9
    THIRST = 10
    SCORE = 11
    ON_GROUND = 12
    STEP_COUNT = 13
    WORLD_ORIGIN_X = 14
    WORLD_ORIGIN_Y = 15
    TOTAL_FACES = 16
    TOTAL_FACE_ENTITIES = 17
    TASK_DEBUG_0 = 18
    TASK_DEBUG_1 = 19
    TASK_DEBUG_2 = 20
    TASK_DEBUG_3 = 21
    ENERGY = 22
    AIR = 23
    NUM_FIELDS = 24


@dataclass(frozen=True)
class ActionStep:
    locomotion: LocomotionAction = LocomotionAction.NOOP
    look: LookAction = LookAction.NOOP
    interact: InteractAction = InteractAction.NOOP

    def as_tensor_row(self) -> tuple[int, int, int]:
        return (
            int(_require_action_enum(LocomotionAction, self.locomotion, "locomotion")),
            int(_require_action_enum(LookAction, self.look, "look")),
            int(_require_action_enum(InteractAction, self.interact, "interact")),
        )


def _require_action_enum(enum_cls: type[IntEnum], value: IntEnum | int, field_name: str) -> IntEnum:
    try:
        resolved = enum_cls(int(value))
    except ValueError as exc:
        max_code = int(enum_cls.NUM_ACTIONS) - 1
        raise ValueError(
            f"invalid {field_name} action code {value}; expected {enum_cls.__name__} in [0, {max_code}]"
        ) from exc
    if resolved is enum_cls.NUM_ACTIONS:
        max_code = int(enum_cls.NUM_ACTIONS) - 1
        raise ValueError(
            f"invalid {field_name} action code {value}; expected {enum_cls.__name__} in [0, {max_code}]"
        )
    return resolved
