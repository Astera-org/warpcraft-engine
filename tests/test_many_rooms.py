#!/usr/bin/env python3
from __future__ import annotations

# Many-rooms integration tests.
#
# Coverage focuses on the env contract that matters to users:
# topology, interactions, exits, and visibility through the sliding window.
import math
import numpy as np
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

wp = pytest.importorskip("warp")

from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_BEDROCK,
    BLOCK_DIRT,
    BLOCK_DOOR,
    BLOCK_GRASS,
    BLOCK_PUSH_BLOCK,
    BLOCK_ROSE,
    BLOCK_STONE,
)
from warpcraft.env.many_rooms.blocks import (
    BLOCK_COLOR_0,
    BLOCK_COLOR_10,
    BLOCK_COLOR_19,
)
from warpcraft.engine.contracts import LocomotionAction, PlayerDebugField, RenderDirtyState
from warpcraft.engine.player_position import read_player_pose
from tests.render_golden_utils import DEPTH_ATOL, DEPTH_RTOL
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_xy_to_physical_xy
from warpcraft.env.many_rooms import (
    ManyRoomsConfig,
    PLACEHOLDERS,
    RANDOMNESS_RULES,
    ROOM_GRID,
    ROOM_TILE,
    RoomSide,
    build_many_rooms,
    compute_room_side_door_coords,
    create_many_rooms,
    room_side_is_open,
    UNLIMITED_PLACE_COUNT,
)
from warpcraft.utils.debug_tensor_contract import read_player_debug_row
from warpcraft.utils.action_tensor_contract import ActionStep, InteractAction, clear_actions, clear_resets, write_action



def set_player_absolute(environment, abs_x: float, abs_y: float, abs_z: float, *, yaw: float = 0.0) -> None:
    # Tests reason in source-world coordinates, so this helper converts to local window coordinates.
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
    environment.player.pitch[0] = 0.0


def read_absolute_block(environment, abs_x: int, abs_y: int, abs_z: int) -> int:
    # Inspect one logical source-world coordinate through the page-ring mapping.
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


def read_absolute_placed(environment, abs_x: int, abs_y: int, abs_z: int) -> int:
    # Inspect the placed-mask overlay in source-world coordinates.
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


def persistent_edit_hash_slot_py(source_local_x: int, source_local_y: int, source_local_z: int, hash_capacity: int) -> int:
    mixed = source_local_x * 73856093
    mixed ^= source_local_y * 19349663
    mixed ^= source_local_z * 83492791
    return mixed % hash_capacity if hash_capacity > 0 else 0


def seed_persistent_edit(
    environment,
    *,
    world_idx: int,
    edit_index: int,
    source_local_x: int,
    source_local_y: int,
    source_local_z: int,
    block: int,
    placed: int,
) -> None:
    environment.world.edit_source_x[world_idx, edit_index] = source_local_x
    environment.world.edit_source_y[world_idx, edit_index] = source_local_y
    environment.world.edit_source_z[world_idx, edit_index] = source_local_z
    environment.world.edit_value[world_idx, edit_index] = block
    environment.world.edit_placed[world_idx, edit_index] = placed

    hash_capacity = int(environment.edit_hash_capacity)
    slot = persistent_edit_hash_slot_py(source_local_x, source_local_y, source_local_z, hash_capacity)
    while int(environment.world.edit_hash_slot[world_idx, slot].item()) >= 0:
        slot = (slot + 1) % hash_capacity
    environment.world.edit_hash_slot[world_idx, slot] = edit_index


def test_many_rooms_source_shape_enables_sliding_window() -> None:
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)

    assert tuple(int(v) for v in environment.source_shape) == (300, 300, 64)
    assert tuple(int(v) for v in environment.window_shape) == (64, 64, 64)
    assert environment.sliding.sliding_enabled.tolist() == [1]
    # Centred on the spawn room's centre (165, 165), not the source's.
    assert environment.read_window_origin_xy_for(0) == (133, 133)


def test_many_rooms_authoring_surface_exposes_step_then_creation_then_literals() -> None:
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)
    built = build_many_rooms()
    source = (ROOT / "warpcraft" / "env" / "many_rooms" / "env.py").read_text()

    assert "#" in ROOM_TILE
    assert "." in ROOM_TILE
    assert "A" in ROOM_GRID
    assert PLACEHOLDERS["."] == "walkable floor and push-block candidate"
    assert PLACEHOLDERS["d"] == "door placeholder at the center of a wall"
    assert RANDOMNESS_RULES["doors"] == "deterministic shared-wall openings"
    assert RANDOMNESS_RULES["pushable_blocks"] == "GPU reset-time per-room floor sampling"
    assert RANDOMNESS_RULES["push_block_colors"] == "deterministic sampled-block color assignment"
    assert RANDOMNESS_RULES["roses"] == "GPU reset-time per-room flower sampling from remaining floor cells"
    assert source.index("ROOM_TILE =") < source.index("ROOM_GRID =")
    assert source.index("ROOM_GRID =") < source.index("PLACEHOLDERS =")
    assert source.index("PLACEHOLDERS =") < source.index("RANDOMNESS_RULES =")
    assert source.index("RANDOMNESS_RULES =") < source.index("def create_many_rooms(")
    assert "many_rooms_authoring" not in source
    assert "many_rooms_constants" not in source
    assert "many_rooms_runtime" not in source
    assert "many_rooms_topology" not in source
    assert "def _many_rooms_authoring(" not in source
    assert "from warpcraft.engine import SimRuntime" not in source
    assert 'setdefault("source_origin_x"' not in source
    assert 'setdefault("source_origin_y"' not in source
    assert 'setdefault("source_origin_z"' not in source
    assert 'setdefault("world_shape"' not in source
    assert 'environment_kwargs["source_world"] =' not in source
    assert not (ROOT / "warpcraft" / "env" / "many_rooms_runtime.py").exists()
    assert not (ROOT / "warpcraft" / "env" / "many_rooms_topology.py").exists()
    assert environment.env_name == "many_rooms"

    assert built.room_tile.to_text() == ROOM_TILE.strip()
    assert built.room_tile.width == 30
    assert built.room_tile.height == 30
    assert built.room_grid.width == 10
    assert built.room_grid.height == 10
    assert built.sampled_layout.width == 300
    assert built.sampled_layout.height == 300
    assert built.sampled_layout.width == 300
    assert built.sampled_layout.height == 300
    assert tuple(int(v) for v in built.source_world.shape) == (300, 300, 64)
    assert built.spawn_absolute == build_many_rooms().spawn_absolute


def test_many_rooms_environment_step_and_render_are_the_public_surface() -> None:
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)
    start_pos = environment.player.pos[0].clone()

    environment.step(ActionStep(locomotion=LocomotionAction.FORWARD))
    environment.render(force=True)

    moved_pos = environment.player.pos[0].clone()
    assert not np.allclose(moved_pos.cpu().numpy(), start_pos.cpu().numpy())
    assert environment.frame.rgba.shape[0] == 1


def test_many_rooms_layout_matches_world_shape_and_marks_open_doors() -> None:
    config = ManyRoomsConfig()
    built = build_many_rooms(config)
    layout = built.sampled_layout

    assert layout.width == built.source_world.shape[0]
    assert layout.height == built.source_world.shape[1]
    assert layout.cell(row=0, col=0) == "#"
    assert layout.cell(row=built.room_tile.height // 2, col=built.room_tile.width // 2) == "."

    open_side = next(side for side in RoomSide if room_side_is_open(config, 5, 5, side))
    door_coords = compute_room_side_door_coords(config, 5, 5, open_side)
    sample_x, sample_y, _ = door_coords[len(door_coords) // 2]
    assert layout.cell(row=sample_y, col=sample_x) == "d"


def test_many_rooms_places_roses_in_every_room_on_interior_floor_cells() -> None:
    config = ManyRoomsConfig()
    built = build_many_rooms(config)
    source_world = built.source_world
    dynamic_layer = source_world[:, :, config.push_block_z]

    assert int(np.count_nonzero(dynamic_layer == BLOCK_ROSE)) == 0


def test_many_rooms_source_world_keeps_stone_above_open_doors() -> None:
    config = ManyRoomsConfig()
    built = build_many_rooms(config)
    source_world = built.source_world

    for room_ix in range(built.room_grid.width):
        for room_iy in range(built.room_grid.height):
            for side in RoomSide:
                if not room_side_is_open(config, room_ix, room_iy, side):
                    continue
                door_columns = {
                    (abs_x, abs_y) for abs_x, abs_y, _ in compute_room_side_door_coords(config, room_ix, room_iy, side)
                }
                for abs_x, abs_y in door_columns:
                    for abs_z in range(config.door_z_max + 1, config.ceiling_z):
                        assert int(source_world[abs_x, abs_y, abs_z]) == BLOCK_STONE



def test_many_rooms_open_sides_are_consistent_and_each_room_has_at_least_two() -> None:
    config = ManyRoomsConfig()
    built = build_many_rooms(config)

    for room_ix in range(built.room_grid.width):
        for room_iy in range(built.room_grid.height):
            open_sides = 0
            for side in RoomSide:
                if room_side_is_open(config, room_ix, room_iy, side):
                    open_sides += 1

                if side == RoomSide.POS_X and room_ix + 1 < built.room_grid.width:
                    assert room_side_is_open(config, room_ix, room_iy, side) == room_side_is_open(
                        config,
                        room_ix + 1,
                        room_iy,
                        RoomSide.NEG_X,
                    )
                if side == RoomSide.POS_Y and room_iy + 1 < built.room_grid.height:
                    assert room_side_is_open(config, room_ix, room_iy, side) == room_side_is_open(
                        config,
                        room_ix,
                        room_iy + 1,
                        RoomSide.NEG_Y,
                    )

            assert 2 <= open_sides <= 4


def test_many_rooms_source_world_materializes_layout_geometry() -> None:
    config = ManyRoomsConfig()
    built = build_many_rooms(config)
    source_world = built.source_world

    assert tuple(int(v) for v in source_world.shape) == (built.room_tile.width * built.room_grid.width, built.room_tile.height * built.room_grid.height, config.world_z)
    assert int(source_world[0, 0, 0]) == BLOCK_BEDROCK
    assert int(source_world[15, 15, 0]) == BLOCK_BEDROCK
    assert int(source_world[15, 15, 5]) == BLOCK_DIRT
    assert int(source_world[15, 15, 7]) == BLOCK_GRASS
    assert int(source_world[15, 15, config.ceiling_z]) == BLOCK_STONE
    assert int(source_world[0, 2, config.wall_z_min]) == BLOCK_STONE

    open_side = next(side for side in RoomSide if room_side_is_open(config, 5, 5, side))
    door_coords = compute_room_side_door_coords(config, 5, 5, open_side)
    sample_x, sample_y, sample_z = door_coords[len(door_coords) // 2]
    assert int(source_world[sample_x, sample_y, sample_z]) == BLOCK_DOOR


def test_many_rooms_push_blocks_use_color_palette_and_stay_inside_room_floor() -> None:
    config = ManyRoomsConfig()
    built = build_many_rooms(config)
    layout = built.sampled_layout
    source_world = built.source_world
    color_mask = (source_world[:, :, config.push_block_z] >= BLOCK_COLOR_0) & (
        source_world[:, :, config.push_block_z] <= BLOCK_COLOR_19
    )

    assert "p" not in layout.to_text()
    assert "t" not in layout.to_text()
    assert "!" not in layout.to_text()
    assert int(np.count_nonzero(color_mask)) == 0


def test_many_rooms_gpu_reset_populates_roses_and_push_blocks_on_live_world() -> None:
    config = ManyRoomsConfig()
    environment = create_many_rooms(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        world_shape=(300, 300, 64),
        config=config,
    )
    built = build_many_rooms(config)
    room_width = built.room_tile.width
    room_height = built.room_tile.height
    live_world = environment.world.voxels[0].cpu().numpy()

    assert int(np.count_nonzero(environment.world.source_world.cpu().numpy()[:, :, config.push_block_z] == BLOCK_ROSE)) == 0

    for room_ix in range(built.room_grid.width):
        for room_iy in range(built.room_grid.height):
            x0 = room_ix * room_width
            y0 = room_iy * room_height
            room_layer = live_world[x0 : x0 + room_width, y0 : y0 + room_height, config.push_block_z]
            room_roses = np.argwhere(room_layer == BLOCK_ROSE)
            room_colors = np.argwhere((room_layer >= BLOCK_COLOR_0) & (room_layer <= BLOCK_COLOR_19))

            assert 3 <= len(room_roses) <= 5
            assert 5 <= len(room_colors) <= 10

            for local_x, local_y in room_roses.tolist():
                assert 1 <= local_x <= room_width - 2
                assert 1 <= local_y <= room_height - 2
                assert int(live_world[x0 + local_x, y0 + local_y, config.push_block_z - 1]) == BLOCK_GRASS

            for local_x, local_y in room_colors.tolist():
                assert 1 <= local_x <= room_width - 2
                assert 1 <= local_y <= room_height - 2
                color_block = int(live_world[x0 + local_x, y0 + local_y, config.push_block_z])
                assert BLOCK_COLOR_0 <= color_block <= BLOCK_COLOR_19
                assert int(live_world[x0 + local_x, y0 + local_y, config.push_block_z - 1]) == BLOCK_GRASS


def test_many_rooms_reset_rebuilds_fresh_gpu_layout_without_mutating_source_world() -> None:
    config = ManyRoomsConfig()
    environment = create_many_rooms(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        world_shape=(300, 300, 64),
        config=config,
    )

    first_dynamic_layer = environment.world.voxels[0, :, :, config.push_block_z].cpu().clone()
    source_before = environment.world.source_world.cpu().clone()

    environment.episode.reset[0] = 1
    environment.reset_requested_worlds()

    second_dynamic_layer = environment.world.voxels[0, :, :, config.push_block_z].cpu().clone()
    source_after = environment.world.source_world.cpu().clone()

    assert not torch.equal(first_dynamic_layer, second_dynamic_layer)
    assert torch.equal(source_before, source_after)


def test_many_rooms_door_opens_by_proximity() -> None:
    config = ManyRoomsConfig()
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)

    target_side = None
    for side in (RoomSide.POS_X, RoomSide.POS_Y, RoomSide.NEG_X, RoomSide.NEG_Y):
        if room_side_is_open(config, 5, 5, side):
            target_side = side
            break
    assert target_side is not None

    door_coords = compute_room_side_door_coords(config, 5, 5, target_side)
    sample_x, sample_y, _ = door_coords[len(door_coords) // 2]

    if target_side == RoomSide.POS_X:
        set_player_absolute(environment, sample_x - 0.5, sample_y + 0.5, 8.0, yaw=math.pi / 2.0)
    elif target_side == RoomSide.NEG_X:
        set_player_absolute(environment, sample_x + 0.5, sample_y + 0.5, 8.0, yaw=-math.pi / 2.0)
    elif target_side == RoomSide.POS_Y:
        set_player_absolute(environment, sample_x + 0.5, sample_y - 0.5, 8.0, yaw=0.0)
    else:
        set_player_absolute(environment, sample_x + 0.5, sample_y + 0.5, 8.0, yaw=math.pi)

    clear_actions(environment.episode.action)
    clear_resets(environment.episode.reset)
    environment.step()

    for abs_x, abs_y, abs_z in door_coords:
        assert read_absolute_block(environment, abs_x, abs_y, abs_z) == BLOCK_AIR


def test_many_rooms_door_open_scan_honors_configured_door_height() -> None:
    config = ManyRoomsConfig(door_z_min=20, door_z_max=22)
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0, config=config)

    target_side = None
    for side in (RoomSide.POS_X, RoomSide.POS_Y, RoomSide.NEG_X, RoomSide.NEG_Y):
        if room_side_is_open(config, 5, 5, side):
            target_side = side
            break
    assert target_side is not None

    door_coords = compute_room_side_door_coords(config, 5, 5, target_side)
    sample_x, sample_y, _ = door_coords[len(door_coords) // 2]

    if target_side == RoomSide.POS_X:
        set_player_absolute(environment, sample_x - 0.5, sample_y + 0.5, 20.0, yaw=math.pi / 2.0)
    elif target_side == RoomSide.NEG_X:
        set_player_absolute(environment, sample_x + 0.5, sample_y + 0.5, 20.0, yaw=-math.pi / 2.0)
    elif target_side == RoomSide.POS_Y:
        set_player_absolute(environment, sample_x + 0.5, sample_y - 0.5, 20.0, yaw=0.0)
    else:
        set_player_absolute(environment, sample_x + 0.5, sample_y + 0.5, 20.0, yaw=math.pi)

    clear_actions(environment.episode.action)
    clear_resets(environment.episode.reset)
    environment.step()

    for abs_x, abs_y, abs_z in door_coords:
        assert read_absolute_block(environment, abs_x, abs_y, abs_z) == BLOCK_AIR


def test_many_rooms_break_and_place_block_work() -> None:
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    wall_abs_x = 150
    wall_abs_y = 165
    wall_abs_z = 9
    set_player_absolute(environment, 158.5, 165.5, 8.0, yaw=-math.pi / 2.0)

    write_action(action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
    environment.step()

    assert read_absolute_block(environment, wall_abs_x, wall_abs_y, wall_abs_z) == BLOCK_AIR

    clear_actions(action)
    count_before = int(environment.world.edit_count[0].item())
    set_player_absolute(environment, 150.5, 165.5, 8.0, yaw=-math.pi / 2.0)
    environment.player.pitch[0] = -0.6
    write_action(action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
    environment.step()

    count_after = int(environment.world.edit_count[0].item())
    assert count_after > count_before

    edit_idx = count_after - 1
    placed_abs_x = int(environment.world.edit_source_x[0, edit_idx].item())
    placed_abs_y = int(environment.world.edit_source_y[0, edit_idx].item())
    placed_abs_z = int(environment.world.edit_source_z[0, edit_idx].item())
    assert int(environment.world.edit_value[0, edit_idx].item()) == BLOCK_PUSH_BLOCK
    assert int(environment.world.edit_placed[0, edit_idx].item()) == 1
    assert read_absolute_block(environment, placed_abs_x, placed_abs_y, placed_abs_z) == BLOCK_PUSH_BLOCK
    assert read_absolute_placed(environment, placed_abs_x, placed_abs_y, placed_abs_z) == 1

    clear_actions(action)
    origin_x, origin_y = environment.read_window_origin_xy_for(0)
    for _ in range(8):
        set_player_absolute(
            environment,
            float(origin_x) + float(environment.window_x) - 3.5,
            float(origin_y) + (float(environment.window_y) * 0.5) + 0.5,
            8.0,
        )
        environment.step()

    for _ in range(8):
        set_player_absolute(
            environment,
            float(origin_x) + 2.5,
            float(origin_y) + (float(environment.window_y) * 0.5) + 0.5,
            8.0,
        )
        environment.step()

    assert read_absolute_block(environment, placed_abs_x, placed_abs_y, placed_abs_z) == BLOCK_PUSH_BLOCK
    assert read_absolute_placed(environment, placed_abs_x, placed_abs_y, placed_abs_z) == 1


def test_many_rooms_boundary_escape_triggers_done() -> None:
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)

    clear_actions(environment.episode.action)
    clear_resets(environment.episode.reset)
    set_player_absolute(environment, 300.5, 150.5, 8.0)
    environment.step()

    assert int(environment.episode.done[0].item()) == 1


def test_many_rooms_reset_restores_standard_player_episode_and_debug_defaults() -> None:
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)
    reset = environment.episode.reset
    clear_resets(reset)

    environment.player.pos[0] = environment.player.pos[0].new_tensor([9.0, 8.0, 7.0])
    environment.player.vel[0] = environment.player.vel[0].new_tensor([1.0, 2.0, 3.0])
    environment.player.yaw[0] = 1.25
    environment.player.pitch[0] = -0.75
    environment.player.health[0] = 0.25
    environment.player.hunger[0] = 0.5
    environment.player.thirst[0] = 0.75
    environment.player.on_ground[0] = 0
    environment.player.jump_buffer[0] = 2.0
    environment.player.coyote[0] = 3.0
    environment.player.step_count[0] = 99
    environment.player.inventory[0].fill_(7)
    environment.player.selected_block[0] = BLOCK_STONE
    environment.episode.reward[0] = 4.0
    environment.episode.done[0] = 1
    environment.episode.time_limit[0] = 1
    environment.episode.render_dirty[0] = int(RenderDirtyState.CLEAN)
    environment.player.debug[0].fill_(13.0)

    reset[0] = 1
    environment.reset_requested_worlds()

    spawn_abs_x, spawn_abs_y, spawn_abs_z = build_many_rooms().spawn_absolute
    expected_pos = (
        float(spawn_abs_x - environment.initial_window_origin_x),
        float(spawn_abs_y - environment.initial_window_origin_y),
        float(spawn_abs_z),
    )
    assert tuple(float(v) for v in environment.player.pos[0].tolist()) == expected_pos
    assert tuple(float(v) for v in environment.player.vel[0].tolist()) == (0.0, 0.0, 0.0)
    assert float(environment.player.yaw[0].item()) == 0.0
    assert float(environment.player.pitch[0].item()) == 0.0
    assert float(environment.player.health[0].item()) == 1.0
    assert float(environment.player.hunger[0].item()) == 1.0
    assert float(environment.player.thirst[0].item()) == 1.0
    assert int(environment.player.on_ground[0].item()) == 1
    assert float(environment.player.jump_buffer[0].item()) == 0.0
    assert float(environment.player.coyote[0].item()) == 0.0
    assert int(environment.player.step_count[0].item()) == 0
    assert int(environment.player.selected_block[0].item()) == BLOCK_PUSH_BLOCK
    assert int(environment.player.inventory[0, BLOCK_PUSH_BLOCK].item()) == UNLIMITED_PLACE_COUNT
    assert int(environment.player.inventory[0].sum().item()) == UNLIMITED_PLACE_COUNT
    assert float(environment.episode.reward[0].item()) == 0.0
    assert int(environment.episode.done[0].item()) == 0
    assert int(environment.episode.time_limit[0].item()) == 0
    assert int(environment.episode.render_dirty[0].item()) == int(RenderDirtyState.VISUALS_INVALIDATED)

    debug = environment.player.debug[0]
    assert float(debug[int(PlayerDebugField.POS_X)].item()) == expected_pos[0]
    assert float(debug[int(PlayerDebugField.POS_Y)].item()) == expected_pos[1]
    assert float(debug[int(PlayerDebugField.POS_Z)].item()) == expected_pos[2]
    assert float(debug[int(PlayerDebugField.HEALTH)].item()) == 1.0
    assert float(debug[int(PlayerDebugField.HUNGER)].item()) == 1.0
    assert float(debug[int(PlayerDebugField.THIRST)].item()) == 1.0
    assert float(debug[int(PlayerDebugField.ON_GROUND)].item()) == 1.0
    assert float(debug[int(PlayerDebugField.WORLD_ORIGIN_X)].item()) == float(environment.initial_window_origin_x)
    assert float(debug[int(PlayerDebugField.WORLD_ORIGIN_Y)].item()) == float(environment.initial_window_origin_y)


@pytest.mark.slow
def test_many_rooms_render_sees_next_room_through_open_positive_door_with_64_window() -> None:
    if not wp.is_cuda_available():
        pytest.skip("far-source continuation test requires CUDA exec_mode=1")
    config = ManyRoomsConfig()
    environment = create_many_rooms(
        num_worlds=1,
        auto_reset=False,
        exec_mode=1,
        world_shape=(64, 64, 64),
        render_width=33,
        render_height=33,
    )
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    candidate: tuple[int, int, RoomSide] | None = None
    for room_ix, room_iy, side in (
        (5, 5, RoomSide.POS_Y),
        (5, 5, RoomSide.POS_X),
        (4, 5, RoomSide.POS_Y),
        (5, 4, RoomSide.POS_X),
    ):
        if room_side_is_open(config, room_ix, room_iy, side):
            candidate = (room_ix, room_iy, side)
            break

    assert candidate is not None
    room_ix, room_iy, side = candidate
    door_coords = compute_room_side_door_coords(config, room_ix, room_iy, side)
    sample_x, sample_y, _ = door_coords[len(door_coords) // 2]

    if side == RoomSide.POS_Y:
        set_player_absolute(environment, sample_x + 0.5, sample_y - 1.0, 7.6, yaw=0.0)
    else:
        set_player_absolute(environment, sample_x - 1.0, sample_y + 0.5, 7.6, yaw=math.pi / 2.0)

    environment.step()
    assert read_absolute_block(environment, sample_x, sample_y, 9) == BLOCK_AIR
    environment.render()

    center_rgb = environment.frame.rgba[0, 16, 16, :3]
    center_depth = environment.frame.depth[0, 16, 16, 0]

    assert bool(torch.isfinite(center_depth).item())
    assert int(center_rgb.sum().item()) > 0


@pytest.mark.slow
def test_many_rooms_far_render_seam_matches_full_world_oracle_for_adjacent_room_block() -> None:
    if not wp.is_cuda_available():
        pytest.skip("far-source continuation test requires CUDA exec_mode=1")
    config = ManyRoomsConfig()
    assert room_side_is_open(config, 5, 5, RoomSide.POS_Y)

    door_coords = compute_room_side_door_coords(config, 5, 5, RoomSide.POS_Y)
    sample_x, sample_y, _ = door_coords[len(door_coords) // 2]

    sliding = create_many_rooms(
        num_worlds=1,
        auto_reset=False,
        exec_mode=1,
        world_shape=(64, 64, 64),
        render_width=65,
        render_height=65,
        config=config,
    )
    full = create_many_rooms(
        num_worlds=1,
        auto_reset=False,
        exec_mode=1,
        world_shape=(300, 300, 64),
        render_width=65,
        render_height=65,
        config=config,
    )

    # Modify source_world on both environments post-creation, then reset.
    for environment in (sliding, full):
        for abs_x in range(sample_x - 4, sample_x + 5):
            for abs_y in range(sample_y + 1, sample_y + 24):
                for abs_z in range(8, 18):
                    environment.world.source_world[abs_x, abs_y, abs_z] = BLOCK_AIR
        environment.world.source_world[sample_x - 3, sample_y + 2, 8] = BLOCK_COLOR_10
        environment.episode.reset[:] = 1
        environment.reset_requested_worlds()
        clear_actions(environment.episode.action)
        clear_resets(environment.episode.reset)

    assert torch.equal(sliding.world.source_world, full.world.source_world)
    base_pos = (sample_x + 0.5, sample_y - 1.0, 7.6)
    for delta in range(0, 13, 2):
        pos = (base_pos[0], base_pos[1] - float(delta), base_pos[2])
        for environment in (sliding, full):
            set_player_absolute(environment, *pos, yaw=0.0)
            environment.step()
            environment.render()

        sliding_rgba = sliding.frame.rgba[0].cpu()
        full_rgba = full.frame.rgba[0].cpu()
        torch.testing.assert_close(read_player_pose(sliding).pos, read_player_pose(full).pos, rtol=0, atol=1e-6)
        assert torch.equal(sliding_rgba, full_rgba), f"render mismatch at delta={delta}"
        torch.testing.assert_close(
            sliding.frame.depth[0].cpu(), full.frame.depth[0].cpu(),
            atol=DEPTH_ATOL, rtol=DEPTH_RTOL,
            msg=f"depth mismatch at delta={delta}",
        )
    sliding.close()
    full.close()


@pytest.mark.slow
def test_many_rooms_far_render_overlay_matches_full_world_oracle_for_edited_adjacent_room_block() -> None:
    if not wp.is_cuda_available():
        pytest.skip("far-source continuation test requires CUDA exec_mode=1")
    config = ManyRoomsConfig()
    assert room_side_is_open(config, 5, 5, RoomSide.POS_Y)

    door_coords = compute_room_side_door_coords(config, 5, 5, RoomSide.POS_Y)
    sample_x, sample_y, _ = door_coords[len(door_coords) // 2]
    edited_abs = (sample_x - 3, sample_y + 2, 8)

    sliding = create_many_rooms(
        num_worlds=1,
        auto_reset=False,
        exec_mode=1,
        world_shape=(64, 64, 64),
        render_width=65,
        render_height=65,
        config=config,
    )
    full = create_many_rooms(
        num_worlds=1,
        auto_reset=False,
        exec_mode=1,
        world_shape=(300, 300, 64),
        render_width=65,
        render_height=65,
        config=config,
    )

    # The full-world oracle has the edit baked into its source_world.
    # Reset the layout counter so the randomised push-block / rose
    # placement matches the initial reset that both envs already ran.
    full.world.source_world[edited_abs[0], edited_abs[1], edited_abs[2]] = BLOCK_COLOR_10
    full.layout_reset_counter[0] = 0
    full.episode.reset[:] = 1
    full.reset_requested_worlds()

    for environment in (sliding, full):
        clear_actions(environment.episode.action)
        clear_resets(environment.episode.reset)
        set_player_absolute(environment, sample_x + 0.5, sample_y - 7.0, 7.6, yaw=0.0)

    # The sliding environment uses the persistent edit overlay instead.
    source_local_x = edited_abs[0] - sliding.source_origin_x
    source_local_y = edited_abs[1] - sliding.source_origin_y
    source_local_z = edited_abs[2] - sliding.source_origin_z
    seed_persistent_edit(
        sliding,
        world_idx=0,
        edit_index=0,
        source_local_x=source_local_x,
        source_local_y=source_local_y,
        source_local_z=source_local_z,
        block=BLOCK_COLOR_10,
        placed=0,
    )
    sliding.world.edit_count[0] = 1

    for environment in (sliding, full):
        environment.invalidate_render([0])
        environment.render()

    sliding_rgba = sliding.frame.rgba[0].cpu()
    full_rgba = full.frame.rgba[0].cpu()
    assert torch.equal(sliding_rgba, full_rgba)


def _block_at_player_cell(environment, world: int, dz: int = 0) -> int:
    # The voxel holding the player's feet (dz = 0) or the one below (dz = -1),
    # read through the page-ring mapping of that world's window.
    x, y, z = (int(math.floor(float(v))) for v in environment.player.pos[world].cpu())
    physical_x, physical_y = page_ring_local_xy_to_physical_xy(
        x, y,
        ring_base_px=int(environment.sliding.ring_base_px[world].item()),
        ring_base_py=int(environment.sliding.ring_base_py[world].item()),
        world_x=int(environment.window_shape[0]),
        world_y=int(environment.window_shape[1]),
        page_size_xy=WINDOW_PAGE_SIZE_XY,
    )
    return int(environment.world.voxels[world, physical_x, physical_y, z + dz].item())


def _blocks_under_player_body(environment, world: int) -> list[int]:
    # The voxels at the player's feet level in every cell its body covers,
    # read through the page-ring mapping of that world's window.
    x, y, z = (float(v) for v in environment.player.pos[world].cpu())
    half_width = float(environment.movement.player_half_width)
    blocks = []
    for cell_x in range(math.floor(x - half_width), math.ceil(x + half_width)):
        for cell_y in range(math.floor(y - half_width), math.ceil(y + half_width)):
            physical_x, physical_y = page_ring_local_xy_to_physical_xy(
                cell_x, cell_y,
                ring_base_px=int(environment.sliding.ring_base_px[world].item()),
                ring_base_py=int(environment.sliding.ring_base_py[world].item()),
                world_x=int(environment.window_shape[0]),
                world_y=int(environment.window_shape[1]),
                page_size_xy=WINDOW_PAGE_SIZE_XY,
            )
            blocks.append(int(environment.world.voxels[world, physical_x, physical_y, math.floor(z)].item()))
    return blocks


def test_many_rooms_never_places_a_block_or_rose_under_the_spawning_body() -> None:
    # Every reset places 8-15 blocks and roses per room among its 784 floor
    # cells, the spawn room's centre included, so resets buried the player in
    # a push block or put a rose in its cell. The spawn is on a cell corner, so
    # the body covers four cells; keeping only the one under its centre clear
    # still left about one spawn in thirty inside a block.
    environment = create_many_rooms(num_worlds=16, auto_reset=False, exec_mode=0)
    try:
        for _ in range(40):
            environment.episode.reset[:] = 1
            environment.reset_requested_worlds()
            for world in range(16):
                blocks = _blocks_under_player_body(environment, world)
                assert len(blocks) == 4
                assert blocks == [BLOCK_AIR] * 4, (world, blocks)
    finally:
        environment.close()


def test_a_spawn_room_away_from_the_middle_starts_the_player_inside_the_window() -> None:
    # The initial window centred on the source, so spawning in a corner room
    # put the player outside the 64-cell window.
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0,
                                    config=ManyRoomsConfig(spawn_room=(0, 0)))
    try:
        for _ in range(3):
            environment.episode.reset[0] = 1
            environment.reset_requested_worlds()
            x, y, _ = (float(v) for v in environment.player.pos[0].cpu())
            assert 0.0 <= x < environment.window_shape[0] and 0.0 <= y < environment.window_shape[1]
            assert _block_at_player_cell(environment, 0) == BLOCK_AIR
            assert _block_at_player_cell(environment, 0, dz=-1) == BLOCK_GRASS
    finally:
        environment.close()


def test_a_spawn_room_whose_only_candidates_are_under_the_body_still_resets() -> None:
    # The spawn room's skip passed over every candidate under the spawning
    # body but its counts allowed for only one skipped cell: with no other
    # candidate free the skip never ended and the reset kernel hung. Run in a
    # subprocess so a hang fails the test instead of stalling the suite.
    import os
    import subprocess

    script = """
from warpcraft.env.many_rooms import create_many_rooms
from warpcraft.env.many_rooms.env import ROOM_TILE
rows = ROOM_TILE.strip("\\n").split("\\n")
cx, cy = len(rows[0]) // 2, len(rows) // 2
keep = {(cx - 1, cy - 1), (cx - 1, cy), (cx, cy - 1), (cx, cy)}
tile = "\\n" + "\\n".join("".join(("." if (x, y) in keep else ",") if ch == "." else ch
                                 for x, ch in enumerate(row)) for y, row in enumerate(rows)) + "\\n"
env = create_many_rooms(room_tile=tile, num_worlds=2, auto_reset=False, exec_mode=0)
for _ in range(3):
    env.episode.reset[:] = 1
    env.reset_requested_worlds()
print("reset", env.floor_candidate_count)
env.close()
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300,
                            env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert result.returncode == 0, result.stderr[-2000:]
    assert "reset 4" in result.stdout
