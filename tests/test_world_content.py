from __future__ import annotations

# Runtime content edits: lifetime and visibility.
#
# A barrier is placed in front of walking players and the test checks, through
# real collision and real renders, which worlds it affects and whether it
# survives a reset, on CPU and CUDA. Material updates are checked the same
# way: a wall stops colliding without being rebuilt. CUDA graph tests issue
# edits immediately before a captured step to exercise Torch/Warp ordering.
import numpy as np
import pytest
import torch

from warpcraft.engine.constants import BLOCK_STONE
from warpcraft.engine.contracts import LocomotionAction
from warpcraft.engine.player_position import set_player_position
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.runtime_policy import MovementConfig
from warpcraft.engine.source_world import SourceWorld
from warpcraft.utils.action_tensor_contract import ActionStep, clear_actions, write_action

BARRIER_BLOCK = 2
START = (8.5, 4.5, 1.0)
BARRIER_Y = 8


@pytest.fixture(
    params=[0, pytest.param(1, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
    ids=["cpu", "cuda"],
)
def exec_mode(request) -> int:
    return request.param


def _make(voxels: np.ndarray, world_shape, *, exec_mode: int, num_worlds: int = 2):
    return create_world(
        source_world=SourceWorld(voxels=voxels),
        world_shape=world_shape,
        num_worlds=num_worlds,
        exec_mode=exec_mode,
        auto_reset=False,
        render_width=16,
        render_height=16,
    )


def _floor(size_xy: int) -> np.ndarray:
    voxels = np.zeros((size_xy, size_xy, 16), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    return voxels


def _barrier_cells(origin_xy=(0, 0)) -> np.ndarray:
    ox, oy = origin_xy
    return np.array([[ox + x, oy + BARRIER_Y, z] for x in range(4, 13) for z in range(1, 4)], dtype=np.int32)


def _walk_north_from_start(environment, origin_xy=(0, 0), steps: int = 90) -> torch.Tensor:
    ox, oy = origin_xy
    set_player_position(environment, pos=(START[0] + ox, START[1] + oy, START[2]), yaw=0.0)
    clear_actions(environment.episode.action)
    for world_idx in range(environment.num_worlds):
        write_action(environment.episode.action, world_idx, ActionStep(locomotion=LocomotionAction.FORWARD))
    for _ in range(steps):
        environment.step()
    clear_actions(environment.episode.action)
    return environment.player.pos[:, 1] + environment.sliding.window_origin_y.float() - oy


def test_episode_edits_touch_only_chosen_worlds_and_end_at_reset(exec_mode) -> None:
    environment = _make(_floor(24), (24, 24, 16), exec_mode=exec_mode)
    try:
        environment.edit_voxels(_barrier_cells(), BARRIER_BLOCK, world_indices=[0, 0])
        assert bool((environment.episode.render_dirty != 0).all())
        y = _walk_north_from_start(environment)
        assert float(y[0]) < BARRIER_Y          # blocked
        assert float(y[1]) > BARRIER_Y + 1.0    # walked through open floor

        environment.reset([0])
        y = _walk_north_from_start(environment)
        assert float(y[0]) > BARRIER_Y + 1.0    # the episode edit is gone
    finally:
        environment.close()


def test_source_edits_reach_every_world_now_and_after_reset(exec_mode) -> None:
    environment = _make(_floor(24), (24, 24, 16), exec_mode=exec_mode)
    try:
        environment.edit_source_voxels(_barrier_cells(), BARRIER_BLOCK)
        assert bool((_walk_north_from_start(environment) < BARRIER_Y).all())
        environment.reset([0, 1])
        assert bool((_walk_north_from_start(environment) < BARRIER_Y).all())

        # The renderer sees the new block too.
        set_player_position(environment, pos=START, yaw=0.0, pitch=0.0)
        environment.render()
        center = environment.frame.hit_block[:, 8, 8, 0]
        assert bool((center == BARRIER_BLOCK).all())
    finally:
        environment.close()


def test_episode_edits_on_a_sliding_world_use_global_coordinates(exec_mode) -> None:
    environment = _make(_floor(256), (64, 64, 16), num_worlds=1, exec_mode=exec_mode)
    try:
        assert environment.sliding_enabled_default == 1
        origin = (150, 90)
        set_player_position(environment, pos=(origin[0] + 8.5, origin[1] + 4.5, 1.0), yaw=0.0)
        environment.edit_voxels(_barrier_cells(origin), BARRIER_BLOCK, world_indices=[0, 0])
        assert float(_walk_north_from_start(environment, origin)[0]) < BARRIER_Y
    finally:
        environment.close()


def test_material_updates_change_collision_on_cpu_and_device_together(exec_mode) -> None:
    environment = _make(_floor(24), (24, 24, 16), exec_mode=exec_mode)
    try:
        environment.edit_source_voxels(_barrier_cells(), BARRIER_BLOCK)
        environment.update_materials([BARRIER_BLOCK], collision_solid=0)
        assert int(environment.material_tables.collision_solid[BARRIER_BLOCK]) == 0
        assert int(environment.materials.collision_solid[BARRIER_BLOCK]) == 0
        assert bool((environment.episode.render_dirty != 0).all())
        assert bool((_walk_north_from_start(environment) > BARRIER_Y + 1.0).all())

        environment.update_materials([BARRIER_BLOCK], collision_solid=1)
        assert bool((_walk_north_from_start(environment) < BARRIER_Y).all())

        # Validated before anything is written.
        with pytest.raises(ValueError, match="block ids"):
            environment.update_materials([-1], collision_solid=0)
        with pytest.raises(ValueError, match="build-time"):
            environment.update_materials([BARRIER_BLOCK], drawtype=1)
        assert int(environment.material_tables.collision_solid[255]) == int(environment.materials.collision_solid[255])
    finally:
        environment.close()


def test_source_edits_on_a_sliding_world_leave_the_gameplay_overlay_empty(exec_mode) -> None:
    environment = _make(_floor(256), (64, 64, 16), num_worlds=1, exec_mode=exec_mode)
    try:
        origin = (150, 90)
        set_player_position(environment, pos=(origin[0] + 8.5, origin[1] + 4.5, 1.0), yaw=0.0)
        environment.edit_source_voxels(_barrier_cells(origin), BARRIER_BLOCK)
        assert int(environment.world.edit_count[0]) == 0
        assert float(_walk_north_from_start(environment, origin)[0]) < BARRIER_Y
    finally:
        environment.close()


def _fast_sliding_world(exec_mode: int):
    # 256x256 source, 64x64 window, 30 blocks/s: a 70-block walk slides the
    # window by whole pages within a few hundred steps.
    return create_world(
        source_world=SourceWorld(voxels=_floor(256)),
        world_shape=(64, 64, 16),
        num_worlds=1,
        exec_mode=exec_mode,
        auto_reset=False,
        render_width=8,
        render_height=8,
        movement=MovementConfig(move_speed=30.0),
    )


def _walk(environment, yaw: float, steps: int) -> None:
    environment.player.yaw.fill_(yaw)
    clear_actions(environment.episode.action)
    write_action(environment.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
    for _ in range(steps):
        environment.step()
    clear_actions(environment.episode.action)


def _global_y(environment) -> float:
    return float(environment.player.pos[0, 1] + environment.sliding.window_origin_y[0].float())


def test_episode_edits_survive_window_slides_and_far_teleports(exec_mode) -> None:
    environment = _fast_sliding_world(exec_mode)
    try:
        origin = (150, 90)
        set_player_position(environment, pos=(origin[0] + 8.5, origin[1] + 4.5, 1.0), yaw=0.0)
        environment.edit_voxels(_barrier_cells(origin), BARRIER_BLOCK)

        # Walk 75 blocks south (the window pages slide away), then back north.
        window_before = int(environment.sliding.window_origin_y[0])
        _walk(environment, yaw=float(np.pi), steps=150)
        assert int(environment.sliding.window_origin_y[0]) < window_before - 32
        _walk(environment, yaw=0.0, steps=200)
        assert _global_y(environment) < origin[1] + BARRIER_Y

        # Far teleport away and back rebuilds the window from the source.
        set_player_position(environment, pos=(30.5, 200.5, 1.0))
        assert float(_walk_north_from_start(environment, origin)[0]) < BARRIER_Y
    finally:
        environment.close()


def test_episode_edits_outside_the_current_window_appear_when_reached(exec_mode) -> None:
    environment = _fast_sliding_world(exec_mode)
    try:
        set_player_position(environment, pos=(30.5, 30.5, 1.0))
        origin = (180, 180)  # far outside the current window
        environment.edit_voxels(_barrier_cells(origin), BARRIER_BLOCK)
        assert int(environment.world.edit_count[0]) == len(_barrier_cells())
        assert float(_walk_north_from_start(environment, origin)[0]) < BARRIER_Y
    finally:
        environment.close()


def test_a_permanent_edit_wins_over_an_older_episode_edit_after_a_refill(exec_mode) -> None:
    environment = _fast_sliding_world(exec_mode)
    try:
        origin = (150, 90)
        set_player_position(environment, pos=(origin[0] + 8.5, origin[1] + 4.5, 1.0), yaw=0.0)
        environment.edit_voxels(_barrier_cells(origin), BARRIER_BLOCK)   # stands in for player-placed blocks
        environment.edit_source_voxels(_barrier_cells(origin), 0)        # then the experiment removes them
        _walk(environment, yaw=float(np.pi), steps=150)
        _walk(environment, yaw=0.0, steps=200)
        assert _global_y(environment) > origin[1] + BARRIER_Y + 1.0
    finally:
        environment.close()


def test_episode_edits_that_could_overflow_the_overlay_raise(exec_mode) -> None:
    environment = _fast_sliding_world(exec_mode)
    try:
        too_many = np.array([[x, y, 1] for x in range(100, 200) for y in range(100, 100 + 64)], dtype=np.int32)
        assert len(too_many) > environment.edit_capacity
        with pytest.raises(ValueError, match="overlay capacity"):
            environment.edit_voxels(too_many, BARRIER_BLOCK)
        with pytest.raises(ValueError, match="inside the source"):
            environment.edit_voxels([[300, 10, 1]], BARRIER_BLOCK)
    finally:
        environment.close()


def test_permanent_edits_survive_resets_that_rebuild_from_a_maze_bank(exec_mode) -> None:
    from warpcraft.env.memory_maze import create_memory_maze

    environment = create_memory_maze(maze_size=9, num_worlds=2, auto_reset=False, exec_mode=exec_mode, render_width=8, render_height=8)
    try:
        voxels = environment.world.voxels[0]
        air = (voxels[:, :, 1:] == 0).nonzero()[0]
        local = (int(air[0]), int(air[1]), int(air[2]) + 1)
        cell = (
            local[0] + int(environment.sliding.window_origin_x[0]),
            local[1] + int(environment.sliding.window_origin_y[0]),
            local[2] + int(environment.window_origin_z),
        )
        environment.edit_source_voxels([cell], BARRIER_BLOCK)
        assert environment.world.voxels[:, local[0], local[1], local[2]].tolist() == [BARRIER_BLOCK] * 2

        environment.reset([0, 1])
        assert environment.world.voxels[:, local[0], local[1], local[2]].tolist() == [BARRIER_BLOCK] * 2
    finally:
        environment.close()


def test_worlds_generated_on_the_fly_reject_permanent_edits(exec_mode) -> None:
    from warpcraft.env.diamond import create_diamond_env

    environment = create_diamond_env(world_size=(64, 64, 64), world_shape=(32, 32, 64), num_worlds=1, exec_mode=exec_mode, render_width=8, render_height=8)
    try:
        with pytest.raises(ValueError, match="on the fly"):
            environment.edit_source_voxels([[10, 10, 40]], BARRIER_BLOCK)
    finally:
        environment.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_content_changes_are_seen_by_the_next_captured_step() -> None:
    environment = _make(_floor(24), (24, 24, 16), exec_mode=1)
    try:
        environment.use_graph_capture = True
        environment.step()
        environment.step()
        assert environment._systems_capture_state["graph"] is not None

        # Start close enough that the next forward step would cross the wall.
        # All edit/step pairs below deliberately have no intervening readback.
        start = (START[0], BARRIER_Y - 0.31, START[2])
        set_player_position(environment, pos=start, yaw=0.0, pitch=0.0)
        for world_idx in range(environment.num_worlds):
            write_action(environment.episode.action, world_idx, ActionStep(locomotion=LocomotionAction.FORWARD))
        cells = _barrier_cells()
        # Duplicate coordinates must agree in the source and live world on CUDA.
        environment.edit_source_voxels(np.concatenate((cells, cells)), [0] * len(cells) + [BARRIER_BLOCK] * len(cells))
        environment.step()
        assert bool((environment.player.pos[:, 1] < BARRIER_Y - 0.29).all())
        environment.render()
        assert bool((environment.frame.hit_block[:, 8, 8, 0] == BARRIER_BLOCK).all())

        environment.update_materials([BARRIER_BLOCK], collision_solid=0)
        environment.step()
        assert bool((environment.player.pos[:, 1] > BARRIER_Y - 0.29).all())

        set_player_position(environment, pos=start, yaw=0.0)
        environment.update_materials([BARRIER_BLOCK], collision_solid=1)
        environment.step()
        assert bool((environment.player.pos[:, 1] < BARRIER_Y - 0.29).all())

        environment.edit_source_voxels(cells, 0)
        environment.step()
        assert bool((environment.player.pos[:, 1] > BARRIER_Y - 0.29).all())
    finally:
        environment.close()


@pytest.mark.parametrize("maze_name", ["memory_maze", "new_memory_maze"])
def test_permanent_edits_replay_after_captured_auto_resets(exec_mode, maze_name) -> None:
    from pathlib import Path

    from warpcraft.env.memory_maze import create_memory_maze
    from warpcraft.env import new_memory_maze
    from warpcraft.env.new_memory_maze import create_new_memory_maze

    options = dict(num_worlds=2, auto_reset=True, exec_mode=exec_mode, render_width=8, render_height=8, max_episode_steps=3)
    if maze_name == "memory_maze":
        environment = create_memory_maze(maze_size=9, **options)
    else:
        environment = create_new_memory_maze(bank_path=Path(new_memory_maze.__file__).with_name("bank.npz"), **options)
    try:
        environment.step()
        environment.step()
        if exec_mode == 1:
            assert environment._systems_capture_state["graph"] is not None
        # Editing a non-target cell avoids collecting a target as a side effect.
        cell = (2, 2, 1)
        environment.edit_source_voxels([cell], BARRIER_BLOCK)
        environment.step()
        assert environment.episode.done.tolist() == [1, 1]
        assert environment.world.voxels[:, 2, 2, 1].tolist() == [BARRIER_BLOCK] * 2

        # Replace the cached replay inputs after graph capture, then reset just
        # one world. Both reset entry points must use the newest permanent list.
        environment.edit_source_voxels([cell], 0)
        environment.reset([0])
        environment.step()
        assert environment.world.voxels[:, 2, 2, 1].tolist() == [0, 0]
        environment.step()
        environment.step()
        assert environment.episode.done.tolist() == [1, 1]
        assert environment.world.voxels[:, 2, 2, 1].tolist() == [0, 0]
    finally:
        environment.close()
