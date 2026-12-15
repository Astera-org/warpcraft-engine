#!/usr/bin/env python3
from __future__ import annotations

# Many-rooms viewer interaction regressions.
#
# These lock browser-style interaction behavior that is easy to miss when the
# generic interaction kernel still passes its own tests.
from pathlib import Path
import sys
import math

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from warpcraft.env.many_rooms import create_many_rooms
from tests.test_many_rooms import read_absolute_block, set_player_absolute
from warpcraft.utils.action_tensor_contract import ActionStep, InteractAction, LookAction, clear_actions, clear_resets, write_action
from warpcraft.utils.viewer_tuning import VIEWER_PITCH_LOOK_DELTA_DEG, viewer_tuned_movement


def test_viewer_tuned_many_rooms_can_break_floor_grass() -> None:
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)
    environment.movement = viewer_tuned_movement(environment.movement)

    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    origin_x, origin_y = environment.read_window_origin_xy_for(0)
    spawn_abs_x = float(environment.player.pos[0, 0].item()) + float(origin_x)
    spawn_abs_y = float(environment.player.pos[0, 1].item()) + float(origin_y)
    floor_x = int(spawn_abs_x)
    floor_y = int(spawn_abs_y) + 2
    floor_z = 7

    set_player_absolute(environment, spawn_abs_x + 0.5, spawn_abs_y + 0.5, 8.0, yaw=0.0)
    environment.player.pitch[0] = 0.0

    assert read_absolute_block(environment, floor_x, floor_y, floor_z) != 0

    # Match the viewer's steeper-downward target acquisition without assuming a
    # specific hard-coded pitch step.
    look_down_steps = int(math.ceil(40.0 / VIEWER_PITCH_LOOK_DELTA_DEG))

    for _ in range(look_down_steps):
        clear_actions(action)
        write_action(action, 0, ActionStep(look=LookAction.LOOK_DOWN))
        environment.step()

    clear_actions(action)
    write_action(action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
    environment.step()

    assert read_absolute_block(environment, floor_x, floor_y, floor_z) == 0
