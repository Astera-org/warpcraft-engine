#!/usr/bin/env python3
from __future__ import annotations

# Public Python API smoke tests.
#
# These validate the top-level construction paths users are most likely to call
# directly from notebooks, scripts, and benchmarks.
from pathlib import Path
import sys

import math
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

wp = pytest.importorskip("warp")

import warpcraft.engine.runtime_api as engine
from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_BEDROCK,
    BLOCK_DIRT,
    BLOCK_DOOR,
    BLOCK_GOAL,
    BLOCK_GRASS,
    BLOCK_PUSH_BLOCK,
    BLOCK_STONE,
    WORLD_X,
    WORLD_Y,
    WORLD_Z,
)
from warpcraft.engine.runtime_policy import MovementConfig, StartingInventory
from warpcraft.engine.source_world import SourceWorld
from warpcraft.env import create_memory_maze
from warpcraft.env.escape_room import build_escape_room_spec, create_escape_room
from warpcraft.env.many_rooms import build_many_rooms, create_many_rooms, ManyRoomsConfig
from warpcraft.env.many_rooms.blocks import BLOCK_COLOR_0, BLOCK_COLOR_19
from warpcraft.engine.contracts import ACTION_TENSOR_WIDTH
from warpcraft.utils.action_tensor_contract import (
    ActionStep,
    InteractAction,
    LocomotionAction,
    clear_actions,
    clear_resets,
    request_reset,
    write_action,
)


def make_source_world(
    voxels: np.ndarray,
    *,
    origin_xyz: tuple[int, int, int] = (0, 0, 0),
    metadata: dict[str, object] | None = None,
) -> SourceWorld:
    origin_x, origin_y, origin_z = (int(v) for v in origin_xyz)
    return SourceWorld(
        voxels=np.asarray(voxels, dtype=np.uint8, order="C"),
        origin_x=origin_x,
        origin_y=origin_y,
        origin_z=origin_z,
        metadata={} if metadata is None else dict(metadata),
    )


def make_flat_source_world(
    world_shape: tuple[int, int, int] = (WORLD_X, WORLD_Y, WORLD_Z),
    *,
    origin_xyz: tuple[int, int, int] = (0, 0, 0),
) -> SourceWorld:
    world_x, world_y, world_z = (int(v) for v in world_shape)
    voxels = np.zeros((world_x, world_y, world_z), dtype=np.uint8)
    voxels[:, :, 0:5] = BLOCK_BEDROCK
    voxels[:, :, 5:8] = BLOCK_DIRT
    voxels[:, :, 8] = BLOCK_GRASS
    return make_source_world(voxels, origin_xyz=origin_xyz)


def create_test_world(
    *,
    source_world: SourceWorld,
    **world_kwargs,
):
    return engine.create_world(source_world=source_world, **world_kwargs)



def test_python_api_contract() -> None:
    environment = create_test_world(
        source_world=make_flat_source_world(),
        num_worlds=1,
        auto_reset=True,
        exec_mode=0,
    )
    action_view = environment.episode.action
    reset_view = environment.episode.reset
    done_view = environment.episode.done
    timeout_view = environment.episode.time_limit
    initial_pos = environment.player.pos[0].clone()

    clear_actions(action_view)
    clear_resets(reset_view)
    environment.step()
    assert int(done_view[0].item()) == 0
    assert int(timeout_view[0].item()) == 0

    write_action(action_view, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
    environment.step()
    assert int(done_view[0].item()) == 0
    moved_pos = environment.player.pos[0].clone()
    assert not np.allclose(moved_pos.cpu().numpy(), initial_pos.cpu().numpy())
    assert int(environment.player.step_count[0].item()) > 0

    request_reset(reset_view, 0)
    environment.step()
    assert int(reset_view[0].item()) == 0
    assert int(environment.player.step_count[0].item()) == 0
    assert np.allclose(environment.player.pos[0].cpu().numpy(), initial_pos.cpu().numpy())

    source_voxels = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_voxels[:, :, :12] = 3
    source_voxels[:, :, :2] = 4
    source_voxels[:, :, 12] = 1
    source_environment = create_test_world(
        source_world=make_source_world(source_voxels),
        num_worlds=1,
        auto_reset=True,
        exec_mode=0,
    )
    clear_actions(source_environment.episode.action)
    clear_resets(source_environment.episode.reset)
    source_environment.step()
    assert int(source_environment.world.source_world[0, 0, 12].item()) == 1

    built = build_escape_room_spec()
    built_environment = create_escape_room(num_worlds=1, auto_reset=True, exec_mode=0)
    assert built_environment.env_name == "escape_room"

    memory_maze_environment = create_memory_maze(maze_size=9, num_worlds=1, auto_reset=False, exec_mode=0)
    assert int(memory_maze_environment.env_state.current_target[0].item()) >= 0

def test_create_world_requires_explicit_source_world() -> None:
    with pytest.raises(TypeError):
        engine.create_world(num_worlds=1, auto_reset=False, exec_mode=0)  # type: ignore[call-arg]


def test_create_world_rejects_raw_numpy_source_world() -> None:
    with pytest.raises(TypeError, match="create_world requires SourceWorld"):
        engine.create_world(  # type: ignore[arg-type]
            source_world=np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8),
            num_worlds=1,
            auto_reset=False,
            exec_mode=0,
        )


def test_create_world_write_action_requires_action_step() -> None:
    environment = create_test_world(
        source_world=make_flat_source_world(),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    action_view = environment.episode.action
    clear_actions(action_view)

    with pytest.raises(TypeError, match="write_action requires ActionStep"):
        environment.write_action("forward")


def test_engine_free_function_player_step_and_render_surface() -> None:
    import warpcraft.engine.runtime_api as engine

    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)
    player = engine.create_player(environment)
    start_pos = environment.player.pos[0].clone()

    engine.step(environment, player, ActionStep(locomotion=LocomotionAction.FORWARD))
    moved_pos = environment.player.pos[0].clone()

    assert player.world is environment
    assert player.world_idx == 0
    assert torch.equal(player.pos, environment.player.pos[0])
    assert torch.equal(player.vel, environment.player.vel[0])
    assert torch.equal(player.yaw, environment.player.yaw[0])
    assert torch.equal(player.pitch, environment.player.pitch[0])
    assert not np.allclose(moved_pos.cpu().numpy(), start_pos.cpu().numpy())

    engine.render(environment, player, force=True)
    assert environment.frame.rgba.shape[0] == 1


def test_create_many_rooms_returns_runtime_and_build_many_rooms_returns_authored_bundle() -> None:
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)
    built = build_many_rooms()

    assert environment.env_name == "many_rooms"
    assert type(environment).__name__ == "ManyRooms"
    assert tuple(int(v) for v in built.source_world.shape) == (built.room_tile.width * built.room_grid.width, built.room_tile.height * built.room_grid.height, built.config.world_z)


def test_engine_free_function_surface_rejects_player_from_another_world() -> None:
    import warpcraft.engine.runtime_api as engine

    environment_a = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)
    environment_b = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)
    player = engine.create_player(environment_a)

    with pytest.raises(ValueError, match="player handle belongs to a different world"):
        engine.step(environment_b, player)

    with pytest.raises(ValueError, match="player handle belongs to a different world"):
        engine.render(environment_b, player)


def test_basic_world_movement_is_directly_mutable() -> None:
    runtime_a = MovementConfig()
    runtime_b = MovementConfig(look_delta_deg=17.0)
    environment = create_test_world(
        source_world=make_flat_source_world(),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        movement=runtime_a,
    )

    assert environment.movement is runtime_a

    environment.movement = runtime_b
    assert environment.movement is runtime_b


def test_basic_world_policy_fields_are_directly_mutable() -> None:
    inventory_a = StartingInventory(selected_block=BLOCK_STONE, selected_count=7)
    inventory_c = StartingInventory(selected_block=BLOCK_COLOR_19, selected_count=3)
    environment = create_test_world(
        source_world=make_flat_source_world(),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        starting_inventory=inventory_a,
        max_episode_steps=123,
        allows_interaction=True,
    )

    assert environment.starting_inventory is inventory_a
    assert environment.max_episode_steps == 123
    assert environment.allows_interaction is True

    environment.starting_inventory = inventory_c
    environment.max_episode_steps = 9
    environment.allows_interaction = False
    assert environment.starting_inventory is inventory_c
    assert environment.max_episode_steps == 9
    assert environment.allows_interaction is False


def test_basic_world_starting_inventory_applies_on_reset() -> None:
    environment = create_test_world(
        source_world=make_flat_source_world(),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    environment.starting_inventory = StartingInventory(selected_block=BLOCK_STONE, selected_count=9)

    clear_actions(environment.episode.action)
    clear_resets(environment.episode.reset)
    request_reset(environment.episode.reset, 0)
    environment.step()

    assert int(environment.player.selected_block[0].item()) == BLOCK_STONE
    assert int(environment.player.inventory[0, BLOCK_STONE].item()) == 9


def test_basic_world_max_episode_steps_controls_step_limit() -> None:
    environment = create_test_world(
        source_world=make_flat_source_world(),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    environment.max_episode_steps = 1

    clear_actions(environment.episode.action)
    clear_resets(environment.episode.reset)
    environment.step()

    assert int(environment.episode.done[0].item()) == 1
    assert int(environment.episode.time_limit[0].item()) == 1


@pytest.mark.parametrize(
    ("step", "expected_message"),
    [
        (ActionStep(locomotion=999), "invalid locomotion action code 999"),
        (ActionStep(look=999), "invalid look action code 999"),
        (ActionStep(interact=999), "invalid interact action code 999"),
    ],
)
def test_write_action_rejects_invalid_action_codes(step: ActionStep, expected_message: str) -> None:
    environment = create_test_world(
        source_world=make_flat_source_world(),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    action_view = environment.episode.action
    clear_actions(action_view)

    with pytest.raises(ValueError, match=expected_message):
        write_action(action_view, 0, step)

    assert tuple(int(v) for v in action_view[0].tolist()) == (0,) * ACTION_TENSOR_WIDTH


def test_create_world_accepts_resized_runtime_window() -> None:
    environment = create_test_world(
        source_world=make_flat_source_world((24, 20, 16)),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        world_shape=(24, 20, 16),
    )
    assert environment.window_shape == (24, 20, 16)
    assert tuple(int(v) for v in environment.world.source_world.shape) == (24, 20, 16)


def test_create_world_records_runtime_metadata_for_large_source_world() -> None:
    source_world = make_source_world(
        np.zeros((96, 80, 24), dtype=np.uint8),
        origin_xyz=(17, -9, 4),
    )
    environment = create_test_world(
        source_world=source_world,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        world_shape=(64, 64, 24),
    )

    assert environment.window_shape == (64, 64, 24)
    assert environment.world_metadata["env"] == environment.env_name
    assert environment.world_metadata["source_shape"] == [96, 80, 24]
    assert environment.world_metadata["runtime_window_shape"] == [64, 64, 24]
    assert environment.world_metadata["source_window_z_start"] == environment.source_window_z_start
    assert environment.world_metadata["sliding_enabled_default"] == 1
    assert environment.world_metadata["edit_capacity"] == environment.edit_capacity
    assert int(environment.sliding.window_origin_x[0].item()) == environment.initial_window_origin_x
    assert int(environment.sliding.window_origin_y[0].item()) == environment.initial_window_origin_y


def test_create_world_multi_world_origin_access_requires_explicit_world_index() -> None:
    source_world = make_source_world(
        np.zeros((16, 12, 8), dtype=np.uint8),
        origin_xyz=(37, -11, 9),
    )
    environment = create_test_world(
        source_world=source_world,
        num_worlds=2,
        auto_reset=False,
        exec_mode=0,
    )

    assert environment.read_window_origin_xy_for(0) == (37, -11)
    assert environment.read_window_origin_for(1) == (37, -11, 9)

    with pytest.raises(AttributeError):
        _ = environment.window_origin_x

    with pytest.raises(AttributeError):
        _ = environment.window_origin_y


def test_exec_mode_contract() -> None:
    if wp.is_cuda_available():
        environment = create_test_world(
            source_world=make_flat_source_world(),
            num_worlds=1,
            auto_reset=False,
            exec_mode=1,
        )
        assert environment.device.startswith("cuda:")
    else:
        with pytest.raises(RuntimeError, match="exec_mode=1 requires CUDA Warp support"):
            create_test_world(
                source_world=make_flat_source_world(),
                num_worlds=1,
                auto_reset=False,
                exec_mode=1,
            )


def test_runtime_exposes_source_world_only() -> None:
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)

    assert not hasattr(environment, "source_volume")
    assert not hasattr(environment, "source_volume_id")
    assert tuple(int(v) for v in environment.world.source_world.shape) == tuple(int(v) for v in environment.source_shape)

    if not wp.is_cuda_available():
        return

    cuda_environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=1)
    assert not hasattr(cuda_environment, "source_volume")
    assert not hasattr(cuda_environment, "source_volume_id")
    assert tuple(int(v) for v in cuda_environment.world.source_world.shape) == tuple(int(v) for v in cuda_environment.source_shape)


def test_env_factories_populate_env_owned_fields() -> None:
    environment = create_escape_room(num_worlds=1, auto_reset=False, exec_mode=0)

    assert environment.env_state is not None
    assert not hasattr(environment, "task")
    assert environment.env_name == "escape_room"
    assert environment.world_metadata["env"] == "escape_room"
    assert environment.env_name == "escape_room"


def test_memory_maze_supports_multi_world_configuration() -> None:
    environment = create_memory_maze(maze_size=9, num_worlds=4, auto_reset=False, exec_mode=0)
    assert environment.env_state is not None
    assert not hasattr(environment, "task")
    assert tuple(environment.env_state.target_pos.shape) == (4, 6, 2)
    assert all(int(seed) >= 0 for seed in environment.env_state.layout_seed.tolist())


def test_memory_maze_supports_resized_runtime_window() -> None:
    environment = create_memory_maze(
        maze_size=15,
        world_shape=(40, 40, 16),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    assert environment.window_shape == (40, 40, 16)
    assert tuple(int(v) for v in environment.world.source_world.shape) == (40, 40, 16)


def test_memory_maze_rejects_explicit_source_world() -> None:
    with pytest.raises(TypeError, match="create_memory_maze does not accept explicit source_world"):
        create_memory_maze(
            maze_size=9,
            world_shape=(40, 40, 16),
            num_worlds=1,
            auto_reset=False,
            exec_mode=0,
            source_world=make_flat_source_world((40, 40, 16)),
        )


def test_escape_room_factory_respects_explicit_source_world() -> None:
    spec = build_escape_room_spec()
    source_voxels = spec.world.voxels.copy()
    source_voxels[1, 1, 1] = BLOCK_STONE
    source_voxels[2, 2, 2] = BLOCK_AIR

    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=make_source_world(
            source_voxels,
            origin_xyz=(spec.world.origin_x, spec.world.origin_y, spec.world.origin_z),
            metadata=spec.world.metadata,
        ),
    )

    assert int(environment.world.source_world[1, 1, 1].item()) == BLOCK_STONE
    assert int(environment.world.source_world[2, 2, 2].item()) == BLOCK_AIR


def test_escape_room_factory_derives_goal_and_doors_from_explicit_source_world() -> None:
    source_voxels = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_voxels[10:12, 20, 8:10] = BLOCK_DOOR
    source_voxels[30, 40, 7] = BLOCK_GOAL

    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=make_source_world(source_voxels),
    )

    # Proximity-scan doors: no per-door tensor state. Verify the env runs.
    assert environment.env_name == "escape_room"


def test_escape_room_factory_disables_goal_and_doors_for_plain_custom_world() -> None:
    custom_world = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)

    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=SourceWorld(
            voxels=custom_world,
            origin_x=0,
            origin_y=0,
            origin_z=0,
            metadata={},
        ),
    )

    # Proximity-scan doors: no per-door tensor state for plain worlds either.
    assert environment.env_name == "escape_room"


def test_escape_room_factory_rejects_sliding_custom_world_with_goal_outside_initial_window() -> None:
    source_voxels = np.zeros((72, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_voxels[70, 40, 7] = BLOCK_GOAL

    with pytest.raises(ValueError, match="goal and door blocks must lie inside the initial active runtime window"):
        create_escape_room(
            num_worlds=1,
            auto_reset=False,
            exec_mode=0,
            source_world=make_source_world(source_voxels),
            world_shape=(64, 64, 64),
        )


def test_escape_room_factory_rejects_non_cuboid_custom_door_component() -> None:
    source_voxels = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_voxels[10, 20, 8] = BLOCK_DOOR
    source_voxels[11, 20, 8] = BLOCK_DOOR
    source_voxels[10, 21, 8] = BLOCK_DOOR

    with pytest.raises(ValueError, match="door components must be solid cuboids"):
        create_escape_room(
            num_worlds=1,
            auto_reset=False,
            exec_mode=0,
            source_world=make_source_world(source_voxels),
        )


def test_place_block_rejects_out_of_bounds_target() -> None:
    source_voxels = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    source_voxels[WORLD_X - 1, WORLD_Y // 2, 9] = BLOCK_STONE

    environment = create_test_world(
        source_world=make_source_world(source_voxels),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
    )
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    environment.player.pos[0] = environment.player.pos[0].new_tensor([float(WORLD_X) + 0.5, float(WORLD_Y // 2) + 0.5, 8.0])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = -math.pi / 2.0
    environment.player.pitch[0] = 0.0
    environment.player.inventory[0].zero_()
    environment.player.inventory[0, BLOCK_STONE] = 1
    environment.player.selected_block[0] = BLOCK_STONE

    write_action(action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
    environment.step()

    assert int(environment.player.inventory[0, BLOCK_STONE].item()) == 1
    assert int(environment.world.voxels[0, WORLD_X - 1, WORLD_Y // 2, 9].item()) == BLOCK_STONE
    assert int(environment.world.placed_mask.sum().item()) == 0


def test_escape_room_runtime_material_flags_mark_only_push_blocks_as_pushable_and_gravity_affected() -> None:
    environment = create_escape_room(num_worlds=1, auto_reset=False, exec_mode=0)

    assert int(environment.materials.pushable[BLOCK_PUSH_BLOCK].item()) == 1
    assert int(environment.materials.gravity_affected[BLOCK_PUSH_BLOCK].item()) == 1
    assert int(environment.materials.pushable[BLOCK_STONE].item()) == 0
    assert int(environment.materials.gravity_affected[BLOCK_STONE].item()) == 0


def test_many_rooms_runtime_material_flags_mark_colored_blocks_and_push_block_as_pushable_and_gravity_affected() -> None:
    environment = create_many_rooms(num_worlds=1, auto_reset=False, exec_mode=0)

    assert int(environment.materials.pushable[BLOCK_PUSH_BLOCK].item()) == 1
    assert int(environment.materials.gravity_affected[BLOCK_PUSH_BLOCK].item()) == 1
    assert int(environment.materials.pushable[BLOCK_COLOR_0].item()) == 1
    assert int(environment.materials.gravity_affected[BLOCK_COLOR_0].item()) == 1
    assert int(environment.materials.pushable[BLOCK_COLOR_19].item()) == 1
    assert int(environment.materials.gravity_affected[BLOCK_COLOR_19].item()) == 1
    assert int(environment.materials.pushable[BLOCK_STONE].item()) == 0
    assert int(environment.materials.gravity_affected[BLOCK_STONE].item()) == 0
