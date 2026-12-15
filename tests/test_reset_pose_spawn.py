from __future__ import annotations

# Reset, pose and authored-spawn contract.
#
# Research worlds author where the agent starts, reset individual worlds
# between trials, and record poses in one global frame. These tests drive the
# real step/reset pipeline on CPU and check those three promises on both a
# dense world and a sliding-window world, where window-local and global
# coordinates differ.
import math

import numpy as np
import pytest
import torch

from warpcraft.engine.constants import BLOCK_STONE
from warpcraft.engine.contracts import LocomotionAction, PlayerDebugField
from warpcraft.engine.player_position import read_player_pose, set_player_position
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.runtime_policy import MovementConfig
from warpcraft.engine.source_world import SourceWorld, SpawnPose
from warpcraft.utils.action_tensor_contract import ActionStep, clear_actions, write_action


def _floor_world(size_xy: int, size_z: int = 16) -> np.ndarray:
    voxels = np.zeros((size_xy, size_xy, size_z), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    return voxels


def _walk_forward(environment, world_indices, steps: int) -> None:
    clear_actions(environment.episode.action)
    for world_idx in world_indices:
        write_action(environment.episode.action, world_idx, ActionStep(locomotion=LocomotionAction.FORWARD))
    for _ in range(steps):
        environment.step()
    clear_actions(environment.episode.action)


def test_authored_spawn_is_used_by_initial_and_later_resets() -> None:
    voxels = _floor_world(32)
    # A pillar over the window centre: the generic spawn search would avoid it
    # and land somewhere near the centre. The authored spawn is far from it.
    voxels[15:18, 15:18, 1:6] = BLOCK_STONE
    spawn = SpawnPose(x=5.5, y=20.5, z=1.0, yaw=1.0)
    environment = create_world(
        source_world=SourceWorld(voxels=voxels, spawn=spawn),
        world_shape=voxels.shape,
        num_worlds=2,
        exec_mode=0,
        auto_reset=False,
        render_width=8,
        render_height=8,
    )
    try:
        expected = torch.tensor([[5.5, 20.5, 1.0]] * 2)
        assert torch.allclose(environment.player.pos, expected)
        assert torch.allclose(environment.player.yaw, torch.full((2,), 1.0))

        _walk_forward(environment, [0, 1], steps=20)
        moved = environment.player.pos.clone()
        steps_before = environment.player.step_count.clone()
        assert float((moved - expected).norm(dim=1).min()) > 0.5

        environment.reset([0])

        # World 0 is back at the authored spawn with a fresh episode.
        assert torch.allclose(environment.player.pos[0], expected[0])
        assert math.isclose(float(environment.player.yaw[0]), 1.0, abs_tol=1e-6)
        assert int(environment.player.step_count[0]) == 0
        # World 1 was neither reset nor advanced by the reset call.
        assert torch.equal(environment.player.pos[1], moved[1])
        assert int(environment.player.step_count[1]) == int(steps_before[1])
        assert int(environment.episode.reset.sum()) == 0
    finally:
        environment.close()


def test_sliding_world_poses_are_global_and_spawn_survives_reset() -> None:
    voxels = _floor_world(256)
    spawn = SpawnPose(x=200.5, y=40.5, z=1.0, yaw=0.0)
    environment = create_world(
        source_world=SourceWorld(voxels=voxels, spawn=spawn),
        world_shape=(64, 64, 16),
        num_worlds=1,
        exec_mode=0,
        auto_reset=False,
        render_width=8,
        render_height=8,
    )
    try:
        assert environment.sliding_enabled_default == 1
        pose = read_player_pose(environment)
        assert torch.allclose(pose.pos, torch.tensor([[200.5, 40.5, 1.0]]))
        # Window-local and global differ on a sliding world.
        assert not torch.allclose(environment.player.pos, pose.pos)

        set_player_position(environment, pos=(150.5, 90.5, 1.0), yaw=0.5)
        pose = read_player_pose(environment)
        assert torch.allclose(pose.pos, torch.tensor([[150.5, 90.5, 1.0]]))
        assert math.isclose(float(pose.yaw[0]), 0.5, abs_tol=1e-6)

        environment.reset()
        pose = read_player_pose(environment)
        assert torch.allclose(pose.pos, torch.tensor([[200.5, 40.5, 1.0]]))
    finally:
        environment.close()


def test_spawn_outside_the_initial_window_is_rejected() -> None:
    voxels = _floor_world(32)
    with pytest.raises(ValueError, match="outside the initial runtime window"):
        create_world(
            source_world=SourceWorld(voxels=voxels, spawn=SpawnPose(x=5.5, y=5.5, z=40.0)),
            world_shape=voxels.shape,
            num_worlds=1,
            exec_mode=0,
        )


def test_placing_a_body_clears_angular_inertia() -> None:
    voxels = _floor_world(32)
    environment = create_world(
        source_world=SourceWorld(voxels=voxels),
        world_shape=voxels.shape,
        num_worlds=1,
        exec_mode=0,
        auto_reset=False,
        render_width=8,
        render_height=8,
        movement=MovementConfig(camera_inertia_enabled=True, camera_inertia_retain=0.9),
    )
    try:
        environment.player.yaw_vel.fill_(0.2)
        environment.player.pitch_vel.fill_(0.1)
        set_player_position(environment, pos=(10.5, 10.5, 1.0), yaw=0.0, pitch=0.0)
        assert float(environment.player.yaw_vel.abs().max()) == 0.0
        assert float(environment.player.pitch_vel.abs().max()) == 0.0
        environment.step()
        assert math.isclose(float(environment.player.yaw[0]), 0.0, abs_tol=1e-6)
    finally:
        environment.close()


def test_reset_touches_only_requested_worlds_under_auto_reset() -> None:
    # Worlds that finished in the last step were already reset by that step;
    # `done` stays set as its output. reset([0]) must not reset them again.
    from warpcraft.env.memory_maze import create_memory_maze

    environment = create_memory_maze(
        maze_size=9, num_worlds=2, auto_reset=True, exec_mode=0,
        render_width=16, render_height=16, max_episode_steps=2,
    )
    try:
        state = environment.env_state
        environment.step()
        environment.step()
        assert environment.episode.done.tolist() == [1, 1]
        episodes = state.episode_index.clone()
        seeds = state.layout_seed.clone()

        environment.reset([0])

        assert int(state.episode_index[0]) == int(episodes[0]) + 1
        assert int(state.episode_index[1]) == int(episodes[1])
        assert int(state.layout_seed[1]) == int(seeds[1])
        # The step's output for the untouched world is preserved; the reset world starts clean.
        assert environment.episode.done.tolist() == [0, 1]
    finally:
        environment.close()


def test_upper_floor_spawn_on_a_world_taller_than_the_window() -> None:
    voxels = np.zeros((128, 128, 64), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[:, :, 40] = BLOCK_STONE
    environment = create_world(
        source_world=SourceWorld(voxels=voxels, spawn=SpawnPose(x=64.5, y=64.5, z=41.0, yaw=0.5)),
        world_shape=(64, 64, 32),
        num_worlds=1,
        exec_mode=0,
        auto_reset=False,
        render_width=8,
        render_height=8,
    )
    try:
        assert environment.window_origin_z > 0
        pose = read_player_pose(environment)
        assert torch.allclose(pose.pos, torch.tensor([[64.5, 64.5, 41.0]]))
        # The reset's debug snapshot mirrors the authored pose, not a cell or yaw 0.
        debug = environment.player.debug[0]
        assert float(debug[int(PlayerDebugField.POS_X)]) == pytest.approx(float(environment.player.pos[0, 0]))
        assert float(debug[int(PlayerDebugField.POS_Z)]) == pytest.approx(41.0 - environment.window_origin_z)
        assert float(debug[int(PlayerDebugField.YAW)]) == pytest.approx(0.5, abs=1e-6)
        # The body stands on the upper floor instead of falling to the ground floor.
        for _ in range(10):
            environment.step()
        assert float(read_player_pose(environment).pos[0, 2]) == pytest.approx(41.0, abs=1e-4)
    finally:
        environment.close()


def test_spawn_near_the_source_edge_keeps_the_window_inside_the_source() -> None:
    environment = create_world(
        source_world=SourceWorld(voxels=_floor_world(256), spawn=SpawnPose(x=5.5, y=5.5, z=1.0)),
        world_shape=(64, 64, 16),
        num_worlds=1,
        exec_mode=0,
        auto_reset=False,
        render_width=8,
        render_height=8,
    )
    try:
        assert int(environment.sliding.window_origin_x[0]) == 0
        assert int(environment.sliding.window_origin_y[0]) == 0
        assert torch.allclose(read_player_pose(environment).pos, torch.tensor([[5.5, 5.5, 1.0]]))
    finally:
        environment.close()


def test_setting_only_yaw_clears_turning_inertia() -> None:
    environment = create_world(
        source_world=SourceWorld(voxels=_floor_world(32)),
        world_shape=(32, 32, 16),
        num_worlds=1,
        exec_mode=0,
        auto_reset=False,
        render_width=8,
        render_height=8,
        movement=MovementConfig(camera_inertia_enabled=True, camera_inertia_retain=0.9),
    )
    try:
        environment.player.yaw_vel.fill_(0.2)
        set_player_position(environment, yaw=0.0)
        assert float(environment.player.yaw_vel.abs().max()) == 0.0
        environment.step()
        assert math.isclose(float(environment.player.yaw[0]), 0.0, abs_tol=1e-6)
    finally:
        environment.close()


def test_spawn_does_not_move_the_window_on_an_axis_that_does_not_slide() -> None:
    # x fits the window (64 = 64) and never slides; y slides. The spawn may
    # only place the sliding axis.
    voxels = np.zeros((64, 256, 16), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    environment = create_world(
        source_world=SourceWorld(voxels=voxels, spawn=SpawnPose(x=5.5, y=100.5, z=1.0)),
        world_shape=(64, 64, 16),
        num_worlds=1,
        exec_mode=0,
        auto_reset=False,
        render_width=8,
        render_height=8,
    )
    try:
        assert int(environment.sliding.window_origin_x[0]) == 0
        assert int(environment.sliding.window_origin_y[0]) == 100 - 32
        assert torch.allclose(read_player_pose(environment).pos, torch.tensor([[5.5, 100.5, 1.0]]))
    finally:
        environment.close()


def test_reset_keeps_resets_the_caller_already_requested() -> None:
    environment = create_world(
        source_world=SourceWorld(voxels=_floor_world(32), spawn=SpawnPose(x=5.5, y=5.5, z=1.0)),
        world_shape=(32, 32, 16),
        num_worlds=3,
        exec_mode=0,
        auto_reset=False,
        render_width=8,
        render_height=8,
    )
    try:
        set_player_position(environment, pos=(20.5, 20.5, 1.0))
        environment.episode.reset[1] = 1
        environment.reset([0])
        global_pos = read_player_pose(environment).pos
        assert torch.allclose(global_pos[0], torch.tensor([5.5, 5.5, 1.0]))
        assert torch.allclose(global_pos[1], torch.tensor([5.5, 5.5, 1.0]))
        assert torch.allclose(global_pos[2], torch.tensor([20.5, 20.5, 1.0]))
        assert int(environment.episode.reset.sum()) == 0
    finally:
        environment.close()
