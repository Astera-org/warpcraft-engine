#!/usr/bin/env python3
from __future__ import annotations

# Relaxed block placement integration tests.
#
# These cover intent-based placement:
# the chosen empty cell should match the surface the player is actually
# pointing at, with side hits placing on the side and top hits placing on top.
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_BEDROCK, BLOCK_DIRT, BLOCK_GRASS, BLOCK_PUSH_BLOCK, BLOCK_STONE, WORLD_X, WORLD_Y, WORLD_Z
from warpcraft.engine.source_world import SourceWorld
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_xy_to_physical_xy
from warpcraft.env.escape_room import create_escape_room
from warpcraft.env.many_rooms import ManyRoomsConfig, create_many_rooms
from warpcraft.utils.action_tensor_contract import ActionStep, InteractAction, clear_actions, clear_resets, write_action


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


def test_escape_room_side_hit_places_on_side_of_anchor() -> None:
    source_world = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_world[:, :, 0:5] = BLOCK_BEDROCK
    source_world[:, :, 5:7] = BLOCK_DIRT
    source_world[:, :, 7] = BLOCK_GRASS
    source_world[32, 35, 9] = BLOCK_STONE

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

    environment.player.pos[0] = environment.player.pos[0].new_tensor([32.75, 32.5, 8.0])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = 0.0
    environment.player.pitch[0] = 0.10

    write_action(action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
    environment.step()

    assert int(environment.world.voxels[0, 32, 34, 9].item()) == BLOCK_STONE
    assert int(environment.world.voxels[0, 32, 35, 10].item()) == BLOCK_AIR


def test_many_rooms_side_hit_places_on_side_of_anchor() -> None:
    config = ManyRoomsConfig()

    environment = create_many_rooms(
        config=config,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    environment.world.source_world[165, 170, 9] = BLOCK_STONE
    environment.episode.reset[:] = 1
    environment.reset_requested_worlds()
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    set_many_rooms_player_absolute(environment, 165.75, 167.5, 8.0, yaw=0.0, pitch=0.10)

    write_action(action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
    environment.step()

    assert read_many_rooms_absolute_block(environment, 165, 169, 8) == BLOCK_PUSH_BLOCK
    assert read_many_rooms_absolute_block(environment, 165, 169, 9) == BLOCK_AIR
    assert read_many_rooms_absolute_block(environment, 165, 170, 10) == BLOCK_AIR


def test_escape_room_neutral_side_hit_still_places_on_side_of_anchor() -> None:
    source_world = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_world[:, :, 0:5] = BLOCK_BEDROCK
    source_world[:, :, 5:7] = BLOCK_DIRT
    source_world[:, :, 7] = BLOCK_GRASS
    source_world[32, 35, 9] = BLOCK_STONE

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

    environment.player.pos[0] = environment.player.pos[0].new_tensor([32.75, 32.5, 8.0])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = 0.0
    environment.player.pitch[0] = 0.0

    write_action(action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
    environment.step()

    assert int(environment.world.voxels[0, 32, 34, 9].item()) == BLOCK_STONE
    assert int(environment.world.voxels[0, 32, 35, 10].item()) == BLOCK_AIR


def test_escape_room_blocked_side_hit_does_not_leak_diagonally() -> None:
    source_world = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_world[:, :, 0:5] = BLOCK_BEDROCK
    source_world[:, :, 5:7] = BLOCK_DIRT
    source_world[:, :, 7] = BLOCK_GRASS
    source_world[32, 35, 9] = BLOCK_STONE
    source_world[32, 34, 9] = BLOCK_STONE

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

    environment.player.pos[0] = environment.player.pos[0].new_tensor([32.75, 32.5, 8.0])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = 0.0
    environment.player.pitch[0] = 0.10
    inventory_before = int(environment.player.inventory[0, BLOCK_STONE].item())

    write_action(action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
    environment.step()

    assert int(environment.player.inventory[0, BLOCK_STONE].item()) == inventory_before
    assert int(environment.world.voxels[0, 33, 34, 9].item()) == BLOCK_AIR
    assert int(environment.world.placed_mask.sum().item()) == 0


def test_many_rooms_neutral_side_hit_still_places_on_side_of_anchor() -> None:
    config = ManyRoomsConfig()

    environment = create_many_rooms(
        config=config,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    environment.world.source_world[165, 170, 9] = BLOCK_STONE
    environment.episode.reset[:] = 1
    environment.reset_requested_worlds()
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    set_many_rooms_player_absolute(environment, 165.75, 167.5, 8.0, yaw=0.0, pitch=0.0)

    write_action(action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
    environment.step()

    assert read_many_rooms_absolute_block(environment, 165, 169, 8) == BLOCK_PUSH_BLOCK
    assert read_many_rooms_absolute_block(environment, 165, 169, 9) == BLOCK_AIR
    assert read_many_rooms_absolute_block(environment, 165, 170, 10) == BLOCK_AIR


def test_escape_room_top_face_hit_places_on_top_of_anchor() -> None:
    source_world = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_world[:, :, 0:5] = BLOCK_BEDROCK
    source_world[:, :, 5:7] = BLOCK_DIRT
    source_world[:, :, 7] = BLOCK_GRASS
    source_world[32, 35, 9] = BLOCK_STONE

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

    environment.player.pos[0] = environment.player.pos[0].new_tensor([32.5, 33.5, 10.0])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = 0.0
    environment.player.pitch[0] = -0.61

    write_action(action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
    environment.step()

    assert int(environment.world.voxels[0, 32, 34, 9].item()) == BLOCK_AIR
    assert int(environment.world.voxels[0, 32, 35, 10].item()) == BLOCK_STONE


def test_many_rooms_top_face_hit_places_on_top_of_anchor() -> None:
    config = ManyRoomsConfig()

    environment = create_many_rooms(
        config=config,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    environment.world.source_world[165, 170, 9] = BLOCK_STONE
    environment.episode.reset[:] = 1
    environment.reset_requested_worlds()
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    set_many_rooms_player_absolute(environment, 165.5, 168.5, 10.0, yaw=0.0, pitch=-0.61)

    write_action(action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
    environment.step()

    assert read_many_rooms_absolute_block(environment, 165, 169, 9) == BLOCK_AIR
    assert read_many_rooms_absolute_block(environment, 165, 170, 10) == BLOCK_PUSH_BLOCK
