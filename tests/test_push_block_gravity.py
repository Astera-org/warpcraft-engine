#!/usr/bin/env python3
from __future__ import annotations

# Push-block gravity integration tests.
#
# These cover the user-facing behavior that motivated the change:
# movable blocks should not remain suspended after a push, and pushable
# placement in many_rooms should settle onto supporting terrain as well.
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_BEDROCK,
    BLOCK_DIRT,
    BLOCK_GRASS,
    BLOCK_PUSH_BLOCK,
    BLOCK_STONE,
    WORLD_X,
    WORLD_Y,
    WORLD_Z,
)
from warpcraft.env.many_rooms.blocks import BLOCK_COLOR_0
from warpcraft.engine.source_world import SourceWorld
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_xy_to_physical_xy
from warpcraft.env.escape_room import create_escape_room
from warpcraft.env.many_rooms import ManyRoomsConfig, create_many_rooms
from warpcraft.utils.action_tensor_contract import ActionStep, InteractAction, LocomotionAction, clear_actions, clear_resets, write_action


def make_source_world(voxels: np.ndarray) -> SourceWorld:
    if isinstance(voxels, SourceWorld):
        return voxels
    return SourceWorld(voxels=np.asarray(voxels, dtype=np.uint8, order="C"))


def set_many_rooms_player_absolute(environment, abs_x: float, abs_y: float, abs_z: float, *, yaw: float = 0.0, pitch: float = 0.0) -> None:
    origin_x, origin_y = environment.read_window_origin_xy_for(0)
    environment.player.pos[0] = environment.player.pos[0].new_tensor(
        [
            float(abs_x) - float(origin_x),
            float(abs_y) - float(origin_y),
            float(abs_z),
        ]
    )
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = float(yaw)
    environment.player.pitch[0] = float(pitch)


def read_many_rooms_absolute_block(environment, abs_x: int, abs_y: int, abs_z: int) -> int:
    origin_x, origin_y = environment.read_window_origin_xy_for(0)
    local_x = int(abs_x) - int(origin_x)
    local_y = int(abs_y) - int(origin_y)
    physical_x, physical_y = page_ring_local_xy_to_physical_xy(
        local_x,
        local_y,
        ring_base_px=int(environment.sliding.ring_base_px[0].item()),
        ring_base_py=int(environment.sliding.ring_base_py[0].item()),
        world_x=int(environment.window_shape[0]),
        world_y=int(environment.window_shape[1]),
        page_size_xy=WINDOW_PAGE_SIZE_XY,
    )
    return int(environment.world.voxels[0, physical_x, physical_y, int(abs_z)].item())


def read_many_rooms_absolute_placed(environment, abs_x: int, abs_y: int, abs_z: int) -> int:
    origin_x, origin_y = environment.read_window_origin_xy_for(0)
    local_x = int(abs_x) - int(origin_x)
    local_y = int(abs_y) - int(origin_y)
    physical_x, physical_y = page_ring_local_xy_to_physical_xy(
        local_x,
        local_y,
        ring_base_px=int(environment.sliding.ring_base_px[0].item()),
        ring_base_py=int(environment.sliding.ring_base_py[0].item()),
        world_x=int(environment.window_shape[0]),
        world_y=int(environment.window_shape[1]),
        page_size_xy=WINDOW_PAGE_SIZE_XY,
    )
    return int(environment.world.placed_mask[0, physical_x, physical_y, int(abs_z)].item())


def test_escape_room_pushed_block_falls_into_gap() -> None:
    source_world = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_world[:, :, 0:5] = BLOCK_BEDROCK
    source_world[:, :, 5:7] = BLOCK_DIRT
    source_world[:, :, 7] = BLOCK_GRASS

    push_x = 20
    push_y = 20
    push_z = 8
    source_world[push_x, push_y, push_z] = BLOCK_PUSH_BLOCK
    source_world[push_x + 1, push_y, 7] = BLOCK_AIR

    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=make_source_world(source_world),
    )
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    environment.player.pos[0] = environment.player.pos[0].new_tensor([float(push_x - 1), float(push_y), float(push_z)])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = math.pi / 2.0
    environment.player.pitch[0] = 0.0

    write_action(action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
    environment.step()

    assert int(environment.world.voxels[0, push_x, push_y, push_z].item()) == BLOCK_AIR
    assert int(environment.world.voxels[0, push_x + 1, push_y, push_z].item()) == BLOCK_AIR
    assert int(environment.world.voxels[0, push_x + 1, push_y, 7].item()) == BLOCK_PUSH_BLOCK


def test_many_rooms_pushed_block_falls_into_gap() -> None:
    config = ManyRoomsConfig()

    push_x = 165
    push_y = 165
    push_z = config.push_block_z

    environment = create_many_rooms(
        config=config,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    environment.world.source_world[push_x, push_y, push_z] = BLOCK_PUSH_BLOCK
    environment.world.source_world[push_x, push_y + 1, push_z] = BLOCK_AIR
    environment.world.source_world[push_x, push_y + 1, 7] = BLOCK_AIR
    environment.episode.reset[:] = 1
    environment.reset_requested_worlds()

    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    set_many_rooms_player_absolute(environment, push_x + 0.5, push_y - 0.5, float(push_z), yaw=0.0)
    write_action(action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
    environment.step()

    assert read_many_rooms_absolute_block(environment, push_x, push_y, push_z) == BLOCK_AIR
    assert read_many_rooms_absolute_block(environment, push_x, push_y + 1, push_z) == BLOCK_AIR
    assert read_many_rooms_absolute_block(environment, push_x, push_y + 1, 7) == BLOCK_PUSH_BLOCK


def test_many_rooms_placed_push_block_falls_into_gap() -> None:
    config = ManyRoomsConfig()

    anchor_x = 165
    anchor_y = 168
    hole_x = 165
    hole_y = 167

    environment = create_many_rooms(
        config=config,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    environment.world.source_world[anchor_x, anchor_y, 7] = BLOCK_STONE
    environment.world.source_world[anchor_x, anchor_y, 8] = BLOCK_STONE
    environment.world.source_world[anchor_x, anchor_y, 9] = BLOCK_STONE
    environment.world.source_world[hole_x, hole_y, 7] = BLOCK_AIR
    environment.world.source_world[hole_x, hole_y, 8] = BLOCK_AIR
    environment.world.source_world[hole_x, hole_y, 9] = BLOCK_AIR
    environment.episode.reset[:] = 1
    environment.reset_requested_worlds()

    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    set_many_rooms_player_absolute(environment, 165.5, 165.5, 7.0, yaw=0.0, pitch=0.0)
    write_action(action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
    environment.step()

    assert read_many_rooms_absolute_block(environment, hole_x, hole_y, 9) == BLOCK_AIR
    assert read_many_rooms_absolute_block(environment, hole_x, hole_y, 8) == BLOCK_AIR
    assert read_many_rooms_absolute_block(environment, hole_x, hole_y, 7) == BLOCK_PUSH_BLOCK


def test_escape_room_breaking_support_settles_push_block() -> None:
    source_world = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_world[:, :, 0:5] = BLOCK_BEDROCK
    source_world[:, :, 5:7] = BLOCK_DIRT
    source_world[:, :, 7] = BLOCK_GRASS
    source_world[20, 20, 8] = BLOCK_STONE
    source_world[20, 20, 9] = BLOCK_PUSH_BLOCK

    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=make_source_world(source_world),
    )
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    environment.player.pos[0] = environment.player.pos[0].new_tensor([20.5, 18.5, 8.0])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = 0.0
    environment.player.pitch[0] = -0.35

    write_action(action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
    environment.step()

    assert int(environment.world.voxels[0, 20, 20, 8].item()) == BLOCK_PUSH_BLOCK
    assert int(environment.world.voxels[0, 20, 20, 9].item()) == BLOCK_AIR


def test_many_rooms_breaking_support_settles_colored_push_block() -> None:
    config = ManyRoomsConfig()

    environment = create_many_rooms(
        config=config,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    environment.world.source_world[165, 170, 8] = BLOCK_STONE
    environment.world.source_world[165, 170, 9] = BLOCK_COLOR_0
    environment.episode.reset[:] = 1
    environment.reset_requested_worlds()

    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    set_many_rooms_player_absolute(environment, 165.5, 167.5, 8.0, yaw=0.0, pitch=-0.35)
    write_action(action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
    environment.step()

    assert read_many_rooms_absolute_block(environment, 165, 170, 8) == BLOCK_COLOR_0
    assert read_many_rooms_absolute_block(environment, 165, 170, 9) == BLOCK_AIR


def test_escape_room_pushed_player_placed_block_keeps_placed_mask() -> None:
    source_world = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_world[:, :, 0:5] = BLOCK_BEDROCK
    source_world[:, :, 5:7] = BLOCK_DIRT
    source_world[:, :, 7] = BLOCK_GRASS

    push_x = 20
    push_y = 20
    push_z = 8

    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=make_source_world(source_world),
    )
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    environment.world.voxels[0, push_x, push_y, push_z] = BLOCK_PUSH_BLOCK
    environment.world.placed_mask[0, push_x, push_y, push_z] = 1
    environment.player.pos[0] = environment.player.pos[0].new_tensor([float(push_x - 1), float(push_y), float(push_z)])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = math.pi / 2.0
    environment.player.pitch[0] = 0.0

    write_action(action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
    environment.step()

    assert int(environment.world.voxels[0, push_x, push_y, push_z].item()) == BLOCK_AIR
    assert int(environment.world.placed_mask[0, push_x, push_y, push_z].item()) == 0
    assert int(environment.world.voxels[0, push_x + 1, push_y, push_z].item()) == BLOCK_PUSH_BLOCK
    assert int(environment.world.placed_mask[0, push_x + 1, push_y, push_z].item()) == 1


def test_many_rooms_pushed_player_placed_block_keeps_placed_mask() -> None:
    config = ManyRoomsConfig()

    push_x = 165
    push_y = 165
    push_z = config.push_block_z

    environment = create_many_rooms(
        config=config,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    origin_x, origin_y = environment.read_window_origin_xy_for(0)
    local_x = push_x - int(origin_x)
    local_y = push_y - int(origin_y)
    physical_x, physical_y = page_ring_local_xy_to_physical_xy(
        local_x,
        local_y,
        ring_base_px=int(environment.sliding.ring_base_px[0].item()),
        ring_base_py=int(environment.sliding.ring_base_py[0].item()),
        world_x=int(environment.window_shape[0]),
        world_y=int(environment.window_shape[1]),
        page_size_xy=WINDOW_PAGE_SIZE_XY,
    )
    environment.world.voxels[0, physical_x, physical_y, push_z] = BLOCK_COLOR_0
    environment.world.placed_mask[0, physical_x, physical_y, push_z] = 1
    set_many_rooms_player_absolute(environment, push_x + 0.5, push_y - 0.5, float(push_z), yaw=0.0)

    write_action(action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
    environment.step()

    assert read_many_rooms_absolute_block(environment, push_x, push_y, push_z) == BLOCK_AIR
    assert read_many_rooms_absolute_placed(environment, push_x, push_y, push_z) == 0
    assert read_many_rooms_absolute_block(environment, push_x, push_y + 1, push_z) == BLOCK_COLOR_0
    assert read_many_rooms_absolute_placed(environment, push_x, push_y + 1, push_z) == 1
