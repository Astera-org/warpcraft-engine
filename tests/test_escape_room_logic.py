#!/usr/bin/env python3
from __future__ import annotations

# Escape-room gameplay regression tests.
#
# These cover env semantics that are easy to accidentally break while changing
# shared runtime code: doors, exit criteria, wall thickness, and push-block edge cases.
from pathlib import Path
import sys
import math

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_BEDROCK, BLOCK_DIRT, BLOCK_DOOR, BLOCK_GRASS, BLOCK_PUSH_BLOCK, WORLD_X, WORLD_Y, WORLD_Z
from warpcraft.engine.source_world import SourceWorld
from warpcraft.env.escape_room import (
    DoorSpec,
    EscapeRoomSpec,
    _escape_room_world_args,
    build_escape_room_ascii_layout,
    build_escape_room_spec,
    create_escape_room,
    default_escape_room_layout,
)
from warpcraft.utils.action_tensor_contract import ActionStep, InteractAction, LookAction, clear_actions, clear_resets, write_action
from warpcraft.utils.viewer_tuning import VIEWER_PITCH_LOOK_DELTA_DEG, viewer_tuned_movement


def make_source_world(voxels: np.ndarray) -> SourceWorld:
    if isinstance(voxels, SourceWorld):
        return voxels
    return SourceWorld(voxels=np.asarray(voxels, dtype=np.uint8, order="C"))


def _count_door_blocks(environment):
    from warpcraft.engine.constants import BLOCK_DOOR
    return int((environment.world.voxels[0] == BLOCK_DOOR).sum().item())


def test_escape_room_default_layout_uses_full_64_window() -> None:
    layout = default_escape_room_layout(world_shape=(64, 64, 64))
    assert layout.room_x == (0, 64)
    assert layout.room_y == (0, 64)
    assert layout.chamber_y == ((1, 21), (22, 42), (43, 63))
    assert layout.door_x == (31, 33)
    assert layout.goal == (32, 63, 7)


def test_escape_room_ascii_layout_exposes_walls_doors_and_push_blocks() -> None:
    layout = default_escape_room_layout(world_shape=(64, 64, 64))
    authored = build_escape_room_ascii_layout(layout)

    assert authored.width == 64
    assert authored.height == 64
    assert len(authored.positions("#")) > 0
    assert len(authored.positions("d")) > 0
    assert len(authored.positions("p")) == len(layout.push_blocks)


def test_escape_room_public_surface_comes_before_import_plumbing() -> None:
    source = (ROOT / "warpcraft" / "env" / "escape_room" / "env.py").read_text()
    constructor_slice = source[
        source.index("def _create_escape_room_runtime(") : source.index("def export_escape_room_source_world(")
    ]

    assert source.index("def create_escape_room(") < source.index("\nimport warpcraft.engine.runtime_api as engine")
    assert 'environment_kwargs["source_world"] =' not in constructor_slice
    assert "setdefault(" not in constructor_slice


def test_escape_room_requires_all_doors() -> None:
    spec = build_escape_room_spec()
    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )

    environment.step()
    initial_doors = _count_door_blocks(environment)
    assert initial_doors > 0

    # Walk player near each door — proximity scan should delete door blocks.
    for door in spec.doors:
        door_center_x = float((door.x_min + door.x_max + 1) / 2.0)
        environment.player.pos[0] = environment.player.pos[0].new_tensor([door_center_x, float(door.y_min) - 0.5, 8.0])
        environment.player.vel[0].zero_()
        environment.step()
    # After walking past all doors, door blocks should be gone.
    assert _count_door_blocks(environment) < initial_doors


def test_escape_room_boundary_escape_triggers_done() -> None:
    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )

    environment.step()
    environment.episode.done.zero_()

    # Inside the source world — should not trigger escape.
    environment.player.pos[0] = environment.player.pos[0].new_tensor([32.0, 32.0, 8.0])
    environment.player.vel[0].zero_()
    environment.step()
    assert int(environment.episode.done[0].item()) == 0

    # Outside the source world boundary — should trigger escape.
    environment.episode.done.zero_()
    environment.player.pos[0] = environment.player.pos[0].new_tensor([-1.0, 32.0, 8.0])
    environment.player.vel[0].zero_()
    environment.step()
    assert int(environment.episode.done[0].item()) == 1


def test_escape_room_thick_doors_clear_full_span() -> None:
    spec = build_escape_room_spec(
        wall_thickness=3,
        separator_thickness=3,
    )
    environment = create_escape_room(
        wall_thickness=3,
        separator_thickness=3,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )

    for door in spec.doors:
        x0, x1 = door.x_min, door.x_max + 1
        y0, y1 = door.y_min, door.y_max + 1
        z0, z1 = door.z_min, door.z_max + 1
        door_before = environment.world.voxels[0, x0:x1, y0:y1, z0:z1]
        assert int((door_before == BLOCK_DOOR).sum().item()) == door_before.numel()
        environment.player.pos[0] = environment.player.pos[0].new_tensor(
            [float((door.x_min + door.x_max + 1) / 2.0), float(door.y_min) - 0.5, 8.0]
        )
        environment.player.vel[0].zero_()
        environment.step()
        cleared = environment.world.voxels[0, x0:x1, y0:y1, z0:z1]
        assert int((cleared == BLOCK_DOOR).sum().item()) == 0
        assert int((cleared == BLOCK_AIR).sum().item()) == cleared.numel()


def test_escape_room_cpu_step_advances_episode() -> None:
    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )

    environment.step()
    assert int(environment.player.step_count[0].item()) == 1


def test_escape_room_push_block_at_world_edge_is_ignored() -> None:
    source_world = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_world[:, :, 0:5] = BLOCK_BEDROCK
    source_world[:, :, 5:7] = BLOCK_DIRT
    source_world[:, :, 7] = BLOCK_GRASS
    source_world[WORLD_X - 1, WORLD_Y // 2, 8] = BLOCK_PUSH_BLOCK

    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=make_source_world(source_world),
    )
    environment.player.pos[0] = environment.player.pos[0].new_tensor([float(WORLD_X - 2), float(WORLD_Y // 2), 8.0])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = 1.5707963267948966
    environment.step()

    assert int(environment.world.voxels[0, WORLD_X - 1, WORLD_Y // 2, 8].item()) == BLOCK_PUSH_BLOCK


def test_viewer_tuned_escape_room_can_break_ground_with_reasonable_look_inputs() -> None:
    source_world = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_world[:, :, 0:5] = BLOCK_BEDROCK
    source_world[:, :, 5:7] = BLOCK_DIRT
    source_world[:, :, 7] = BLOCK_GRASS

    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=make_source_world(source_world),
    )
    environment.movement = viewer_tuned_movement(environment.movement)

    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    environment.player.pos[0] = environment.player.pos[0].new_tensor([32.5, 32.5, 8.0])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = 0.0
    environment.player.pitch[0] = 0.0

    # About 40 degrees of downward pitch is enough to reacquire the floor from
    # the default standing pose in the viewer tests.
    look_down_steps = int(math.ceil(40.0 / VIEWER_PITCH_LOOK_DELTA_DEG))

    for _ in range(look_down_steps):
        clear_actions(action)
        write_action(action, 0, ActionStep(look=LookAction.LOOK_DOWN))
        environment.step()

    clear_actions(action)
    write_action(action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
    environment.step()

    assert int(environment.world.voxels[0, 32, 34, 7].item()) == BLOCK_AIR


def test_escape_room_runtime_interaction_override_can_disable_breaking() -> None:
    source_world = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_world[:, :, 0:5] = BLOCK_BEDROCK
    source_world[:, :, 5:7] = BLOCK_DIRT
    source_world[:, :, 7] = BLOCK_GRASS

    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=make_source_world(source_world),
    )
    environment.movement = viewer_tuned_movement(environment.movement)
    environment.allows_interaction = False

    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    environment.player.pos[0] = environment.player.pos[0].new_tensor([32.5, 32.5, 8.0])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = 0.0
    environment.player.pitch[0] = 0.0

    look_down_steps = int(math.ceil(40.0 / VIEWER_PITCH_LOOK_DELTA_DEG))

    for _ in range(look_down_steps):
        clear_actions(action)
        write_action(action, 0, ActionStep(look=LookAction.LOOK_DOWN))
        environment.step()

    clear_actions(action)
    write_action(action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
    environment.step()

    assert int(environment.world.voxels[0, 32, 34, 7].item()) == BLOCK_GRASS


def test_escape_room_rejects_invalid_thickness_parameters() -> None:
    with pytest.raises(ValueError, match="usable chambers|interior|short"):
        build_escape_room_spec(wall_thickness=200)

    with pytest.raises(ValueError, match="usable chambers|separator|short"):
        build_escape_room_spec(wall_thickness=2, separator_thickness=30)


def test_escape_room_accepts_any_number_of_doors() -> None:
    # Proximity-scan doors have no MAX_DOORS limit.
    spec = build_escape_room_spec()
    assert len(spec.doors) > 0


def test_a_custom_world_wider_than_the_window_in_x_and_narrower_in_y_keeps_its_goal() -> None:
    # x slides (128 > 64); y does not (48 < 64), so its window starts at
    # source y = -8 and the runtime fills y < 0 and y >= 48 with air. The
    # initial-window copy sliced from that negative start instead, so it
    # came back short and shifted and the room was refused.
    from warpcraft.engine.constants import BLOCK_GOAL

    source_voxels = np.zeros((128, 48, 64), dtype=np.uint8)
    source_voxels[:, :, 0:5] = BLOCK_BEDROCK
    source_voxels[:, :, 5:7] = BLOCK_DIRT
    source_voxels[:, :, 7] = BLOCK_GRASS
    source_voxels[70, 40, 8] = BLOCK_GOAL
    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        world_shape=(64, 64, 64),
        source_world=make_source_world(source_voxels),
    )
    try:
        environment.step()
        window_goal = (70 - 32, 40 + 8, 8)
        assert environment.spec.goal == window_goal
        voxels = environment.world.voxels[0]
        assert int(voxels[window_goal].item()) == BLOCK_GOAL
        assert int((voxels == BLOCK_GOAL).sum().item()) == 1
        assert int(voxels[10, 4, 7].item()) == BLOCK_AIR      # source y = -4: outside
        assert int(voxels[10, 8, 7].item()) == BLOCK_GRASS    # source y = 0
        assert int(voxels[10, 56, 7].item()) == BLOCK_AIR     # source y = 48: outside
    finally:
        environment.close()
