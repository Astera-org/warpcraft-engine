from __future__ import annotations

# GPU integration test for the optional `movement` override on
# create_new_memory_maze.
#
# The stock memory-maze movement takes many small steps per cell. Benchmarks
# that plan on the maze's cell lattice instead want one FORWARD action to
# translate exactly one 2.0-unit cell and one LOOK action to turn exactly 90
# degrees. dataclasses.replace(MEMORY_MAZE_MOVEMENT, move_speed=120.0,
# look_delta_deg=90.0) achieves that: move_speed * SIMULATION_DT = 120 / 60
# = 2.0 units per step.

import dataclasses
import inspect
import math

import numpy as np
import pytest
import warp as wp

gpu_only = pytest.mark.skipif(
    not wp.is_cuda_available(),
    reason="requires CUDA warp runtime (exec_mode=1)",
)

POSE_TOLERANCE = 1e-4


def _make_bank(path) -> None:
    from warpcraft.utils.generate_new_memory_maze_bank import build_bank_array
    from warpcraft.env.new_memory_maze.bank import save_memory_maze_bank

    layouts = build_bank_array(16, seed=42, maze_size=9, n_targets=3)
    save_memory_maze_bank(str(path), layouts)


def _find_open_vertical_cell_pair(env) -> tuple[int, int]:
    """Return (row, col) of an open cell whose row+1 (+y) neighbor cell is also open."""
    from warpcraft.env.new_memory_maze import MEMORY_MAZE_CELL_SCALE, MEMORY_MAZE_WALL_Z_MIN

    voxels = env.world.voxels[0].cpu().numpy()
    origin_x, origin_y = (int(v) for v in env.env_state.grid_origin[0].cpu().numpy())
    grid_side = int(env.maze_bank.entries[0].grid_side)
    wall_level = voxels[:, :, MEMORY_MAZE_WALL_Z_MIN]

    def cell_open(row: int, col: int) -> bool:
        x0 = origin_x + col * MEMORY_MAZE_CELL_SCALE
        y0 = origin_y + row * MEMORY_MAZE_CELL_SCALE
        span = MEMORY_MAZE_CELL_SCALE
        return not wall_level[x0:x0 + span, y0:y0 + span].any()

    for row in range(grid_side - 1):
        for col in range(grid_side):
            if cell_open(row, col) and cell_open(row + 1, col):
                return row, col
    raise AssertionError("bank layout has no open vertically-adjacent cell pair")


@gpu_only
def test_movement_override_gives_cell_strides_and_quarter_turns(tmp_path):
    """movement=replace(..., move_speed=120, look_delta_deg=90) must yield exact
    2.0-unit strides on the cell lattice and exact 90-degree turns."""
    from warpcraft.engine.player_position import set_player_position
    from warpcraft.env.new_memory_maze import (
        MEMORY_MAZE_CELL_SCALE,
        MEMORY_MAZE_FLOOR_Z,
        MEMORY_MAZE_MOVEMENT,
        create_new_memory_maze,
    )

    bank_path = tmp_path / "bank.npz"
    _make_bank(bank_path)

    lattice_movement = dataclasses.replace(
        MEMORY_MAZE_MOVEMENT, move_speed=120.0, look_delta_deg=90.0,
    )
    env = create_new_memory_maze(
        bank_path=str(bank_path),
        num_worlds=1,
        render_width=64,
        render_height=64,
        exec_mode=1,
        auto_reset=False,
        freeze_targets=True,
        movement=lattice_movement,
    )
    try:
        assert env.movement is lattice_movement, (
            "create_new_memory_maze must forward the movement override to the runtime"
        )
        env.step()

        # Place the player at the center of an open cell whose +y neighbor is
        # open, facing +y (yaw=0 means forward = (sin 0, cos 0) = (0, 1)).
        row, col = _find_open_vertical_cell_pair(env)
        origin_x, origin_y = (int(v) for v in env.env_state.grid_origin[0].cpu().numpy())
        start = (
            float(origin_x + col * MEMORY_MAZE_CELL_SCALE + 1),
            float(origin_y + row * MEMORY_MAZE_CELL_SCALE + 1),
            float(MEMORY_MAZE_FLOOR_Z + 1),
        )
        set_player_position(env, world_indices=[0], pos=start, yaw=0.0)

        # One FORWARD action must stride exactly one 2.0-unit cell along +y.
        pos_before = env.player.pos[0].cpu().numpy().copy()
        env.step(1)  # FORWARD
        pos_after = env.player.pos[0].cpu().numpy().copy()
        assert abs(float(pos_after[1] - pos_before[1]) - 2.0) < POSE_TOLERANCE, (
            f"FORWARD must advance exactly 2.0 units, moved {pos_after[1] - pos_before[1]}"
        )
        assert abs(float(pos_after[0] - pos_before[0])) < POSE_TOLERANCE, (
            "FORWARD along +y must not drift in x"
        )

        # One LOOK action must turn exactly 90 degrees.
        yaw_before = float(env.player.yaw[0].item())
        env.step(2)  # LOOK_LEFT
        yaw_after = float(env.player.yaw[0].item())
        assert abs((yaw_before - yaw_after) - math.radians(90.0)) < POSE_TOLERANCE, (
            f"LOOK_LEFT must turn exactly 90 degrees, turned {math.degrees(yaw_before - yaw_after)}"
        )
    finally:
        env.close()


def test_default_movement_path_unchanged():
    """CPU-safe: omitting movement must keep the standard memory-maze movement."""
    from warpcraft.env.new_memory_maze import create_new_memory_maze
    from warpcraft.env.new_memory_maze.env import (
        MEMORY_MAZE_LOOK_DELTA_DEG,
        MEMORY_MAZE_MOVEMENT,
        MEMORY_MAZE_PLAYER_SPEED,
    )

    signature = inspect.signature(create_new_memory_maze)
    assert signature.parameters["movement"].default is None, (
        "movement must default to None (standard memory-maze movement)"
    )
    assert MEMORY_MAZE_MOVEMENT.move_speed == MEMORY_MAZE_PLAYER_SPEED
    assert MEMORY_MAZE_MOVEMENT.look_delta_deg == MEMORY_MAZE_LOOK_DELTA_DEG
