#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys
import math

import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from warpcraft.engine.player_position import (
    PITCH_LIMIT_RAD,
    offset_player_position,
    set_player_position,
)
from warpcraft.env.escape_room import create_escape_room
from warpcraft.env.many_rooms import create_many_rooms


def _make_env(num_worlds: int = 4):
    environment = create_escape_room(num_worlds=num_worlds, auto_reset=False, exec_mode=0)
    environment.step()
    return environment


def _window_origin_xyz(environment, world_idx: int):
    return torch.tensor(
        [
            float(environment.sliding.window_origin_x[world_idx].item()),
            float(environment.sliding.window_origin_y[world_idx].item()),
            float(environment.window_origin_z),
        ],
        device=environment.torch_device,
    )


def test_set_player_position_writes_global_and_zeros_velocity() -> None:
    environment = _make_env(num_worlds=2)
    environment.player.vel[0] = environment.player.vel[0].new_tensor([1.0, 2.0, 3.0])

    target_global = torch.tensor([20.0, 24.0, 8.0], device=environment.torch_device)
    set_player_position(environment, world_indices=[0], pos=target_global)

    origin = _window_origin_xyz(environment, 0)
    expected_local = target_global - origin
    assert torch.allclose(environment.player.pos[0], expected_local, atol=1e-4)
    assert torch.allclose(environment.player.vel[0], torch.zeros(3, device=environment.torch_device))

    before_xy = environment.player.pos[0, :2].clone()
    environment.step()
    assert torch.allclose(environment.player.pos[0, :2], before_xy, atol=1.5)


def test_set_player_position_leaves_other_worlds_untouched() -> None:
    environment = _make_env(num_worlds=4)
    untouched_before = environment.player.pos[[1, 2, 3]].clone()

    set_player_position(
        environment,
        world_indices=[0],
        pos=torch.tensor([30.0, 30.0, 9.0], device=environment.torch_device),
    )

    assert torch.allclose(environment.player.pos[[1, 2, 3]], untouched_before)


def test_set_player_position_batched_multi_world() -> None:
    environment = _make_env(num_worlds=3)
    idx = [0, 1, 2]
    targets = torch.tensor(
        [[10.0, 10.0, 8.0], [20.0, 30.0, 8.0], [40.0, 15.0, 8.0]],
        device=environment.torch_device,
    )
    set_player_position(environment, world_indices=idx, pos=targets)

    for row, world_idx in enumerate(idx):
        origin = _window_origin_xyz(environment, world_idx)
        expected_local = targets[row] - origin
        assert torch.allclose(environment.player.pos[world_idx], expected_local, atol=1e-4)


def test_set_player_position_clamps_pitch_and_wraps_yaw() -> None:
    environment = _make_env(num_worlds=1)

    set_player_position(environment, world_indices=[0], pitch=math.radians(150.0))
    assert environment.player.pitch[0].item() == pytest.approx(PITCH_LIMIT_RAD, abs=1e-5)

    set_player_position(environment, world_indices=[0], yaw=2.0 * math.pi + 0.5)
    assert environment.player.yaw[0].item() == pytest.approx(0.5, abs=1e-5)


def test_offset_relative_adds_in_world_axes() -> None:
    environment = _make_env(num_worlds=1)
    set_player_position(environment, world_indices=[0], pos=torch.tensor(
        [25.0, 25.0, 8.0], device=environment.torch_device))
    pos_before = environment.player.pos[0].clone()

    offset_player_position(
        environment,
        world_indices=[0],
        d_pos=torch.tensor([3.0, -2.0, 1.0], device=environment.torch_device),
        local=False,
    )

    delta = environment.player.pos[0] - pos_before
    assert torch.allclose(delta, torch.tensor([3.0, -2.0, 1.0], device=environment.torch_device), atol=1e-4)


def test_offset_local_forward_follows_facing() -> None:
    environment = _make_env(num_worlds=1)
    set_player_position(
        environment,
        world_indices=[0],
        pos=torch.tensor([30.0, 20.0, 8.0], device=environment.torch_device),
        yaw=0.0,
        pitch=0.0,
    )
    pos_before = environment.player.pos[0].clone()

    offset_player_position(
        environment,
        world_indices=[0],
        d_pos=torch.tensor([2.0, 5.0, 3.0], device=environment.torch_device),
        local=True,
    )

    delta = environment.player.pos[0] - pos_before
    expected = torch.tensor([-2.0, 3.0, 5.0], device=environment.torch_device)
    assert torch.allclose(delta, expected, atol=1e-4)


def _make_sliding_env(num_worlds: int = 2):
    environment = create_many_rooms(num_worlds=num_worlds, auto_reset=False, exec_mode=0)
    environment.step()
    assert int(environment.sliding_enabled_default) == 1
    return environment


def test_far_jump_recenters_window_and_refills_from_source() -> None:
    environment = _make_sliding_env(num_worlds=2)
    old_origin_x = int(environment.sliding.window_origin_x[0].item())
    window_x = int(environment.window_x)

    target_x, target_y = 250.0, 250.0
    origin_z = float(environment.window_origin_z)
    set_player_position(
        environment,
        world_indices=[0],
        pos=torch.tensor([target_x, target_y, origin_z + 10.0], device=environment.torch_device),
    )

    new_origin_x = int(environment.sliding.window_origin_x[0].item())
    new_origin_y = int(environment.sliding.window_origin_y[0].item())
    assert new_origin_x != old_origin_x

    assert new_origin_x + float(environment.player.pos[0, 0].item()) == pytest.approx(target_x, abs=1.0)
    assert new_origin_y + float(environment.player.pos[0, 1].item()) == pytest.approx(target_y, abs=1.0)

    assert int(environment.sliding.ring_base_px[0].item()) == 0
    assert int(environment.sliding.ring_base_py[0].item()) == 0

    src_x0 = new_origin_x - int(environment.source_origin_x)
    src_y0 = new_origin_y - int(environment.source_origin_y)
    z0 = int(environment.source_window_z_start)
    expected_slice = environment.world.source_world[
        src_x0 : src_x0 + window_x,
        src_y0 : src_y0 + int(environment.window_y),
        z0 : z0 + int(environment.window_z),
    ].clone()
    # The rebuilt window is the source plus this episode's overlay edits that
    # fall inside it (many_rooms stamps its room content through the overlay),
    # the same cells a page refill would resolve.
    world = environment.world
    for entry in range(min(int(world.edit_count[0]), int(environment.edit_capacity))):
        local = (
            int(world.edit_source_x[0, entry]) - src_x0,
            int(world.edit_source_y[0, entry]) - src_y0,
            int(world.edit_source_z[0, entry]) - z0,
        )
        if 0 <= local[0] < window_x and 0 <= local[1] < int(environment.window_y) and 0 <= local[2] < int(environment.window_z):
            expected_slice[local] = world.edit_value[0, entry]
    assert torch.equal(environment.world.voxels[0], expected_slice)

    assert int(environment.sliding.window_origin_x[1].item()) == old_origin_x

    environment.step()
    assert torch.isfinite(environment.player.pos[0]).all()


def test_in_window_jump_does_not_move_window() -> None:
    environment = _make_sliding_env(num_worlds=1)
    old_origin_x = int(environment.sliding.window_origin_x[0].item())
    old_origin_y = int(environment.sliding.window_origin_y[0].item())

    set_player_position(
        environment,
        world_indices=[0],
        pos=torch.tensor(
            [old_origin_x + 20.0, old_origin_y + 20.0, float(environment.window_origin_z) + 8.0],
            device=environment.torch_device,
        ),
    )

    assert int(environment.sliding.window_origin_x[0].item()) == old_origin_x
    assert int(environment.sliding.window_origin_y[0].item()) == old_origin_y
    assert torch.allclose(
        environment.player.pos[0, :2],
        torch.tensor([20.0, 20.0], device=environment.torch_device),
        atol=1e-4,
    )


def test_far_jump_streams_new_window_for_diamond() -> None:
    from warpcraft.engine.constants import BLOCK_AIR
    from warpcraft.env.diamond.env import create_diamond_env

    environment = create_diamond_env(
        world_seed=11, world_size=(256, 256, 256), world_shape=(64, 64, 256),
        num_worlds=2, spawn_xy_jitter_radius=0,
    )
    environment.step()

    old_origin_x = int(environment.sliding.window_origin_x[0].item())
    target_x, target_y = 3000.0, -2500.0
    z = float(environment.window_origin_z) + 40.0
    set_player_position(
        environment,
        world_indices=[0],
        pos=torch.tensor([target_x, target_y, z], device=environment.torch_device),
    )

    new_origin_x = int(environment.sliding.window_origin_x[0].item())
    new_origin_y = int(environment.sliding.window_origin_y[0].item())
    assert new_origin_x != old_origin_x
    assert new_origin_x + float(environment.player.pos[0, 0].item()) == pytest.approx(target_x, abs=1.0)
    assert new_origin_y + float(environment.player.pos[0, 1].item()) == pytest.approx(target_y, abs=1.0)
    assert bool((environment.world.voxels[0] != BLOCK_AIR).any().item())
    assert int(environment.sliding.window_origin_x[1].item()) == old_origin_x

    environment.step()
    assert torch.isfinite(environment.player.pos[0]).all()


# A pose write is not a simulation transition. The debug snapshot must mirror
# the new pose and recentered window, and keep every other published column:
# air, health, energy, score, step count and task columns from the last step.
def test_pose_write_refreshes_only_pose_debug_columns(execution_mode) -> None:
    import numpy as np

    from warpcraft.engine.constants import BLOCK_STONE
    from warpcraft.engine.contracts import PlayerDebugField
    from warpcraft.engine.player_position import read_player_pose
    from warpcraft.engine.runtime_api import create_world
    from warpcraft.engine.source_world import SourceWorld, SpawnPose

    voxels = np.zeros((16, 16, 16), dtype=np.uint8)
    voxels[:, :, :2] = BLOCK_STONE
    environment = create_world(
        source_world=SourceWorld(voxels, spawn=SpawnPose(8.5, 8.5, 2.0)),
        world_shape=(16, 16, 16), num_worlds=2, exec_mode=execution_mode,
        auto_reset=False, render_width=8, render_height=8,
    )
    pose_fields = {
        PlayerDebugField.POS_X, PlayerDebugField.POS_Y, PlayerDebugField.POS_Z,
        PlayerDebugField.VEL_X, PlayerDebugField.VEL_Y, PlayerDebugField.VEL_Z,
        PlayerDebugField.YAW, PlayerDebugField.PITCH, PlayerDebugField.ON_GROUND,
        PlayerDebugField.WORLD_ORIGIN_X, PlayerDebugField.WORLD_ORIGIN_Y,
    }
    other_columns = [
        int(field) for field in PlayerDebugField
        if field not in pose_fields and field != PlayerDebugField.NUM_FIELDS
    ]
    try:
        environment.reset()
        environment.step()
        environment.render(force=True)
        debug_before = environment.player.debug.clone()
        air_before = environment.player.air.clone()

        pose = read_player_pose(environment)
        target = pose.pos[:1] + pose.pos.new_tensor([[1.0, -1.0, 0.0]])
        set_player_position(environment, world_indices=[0], pos=target, yaw=0.5, pitch=-0.25)
        environment.render()

        debug = environment.player.debug
        assert torch.equal(environment.player.air, air_before)
        assert torch.equal(debug[:, other_columns], debug_before[:, other_columns])
        assert torch.equal(debug[1], debug_before[1])
        assert torch.equal(debug[0, int(PlayerDebugField.AIR)], air_before[0])
        assert torch.allclose(
            debug[0, [int(PlayerDebugField.POS_X), int(PlayerDebugField.POS_Y), int(PlayerDebugField.POS_Z)]],
            environment.player.pos[0],
        )
        assert float(debug[0, int(PlayerDebugField.YAW)]) == pytest.approx(0.5)
        assert float(debug[0, int(PlayerDebugField.PITCH)]) == pytest.approx(-0.25)
        assert float(debug[0, int(PlayerDebugField.ON_GROUND)]) == 0.0

        environment.step()
        environment.render()
        assert torch.isfinite(environment.player.pos).all()
    finally:
        environment.close()


def test_far_jump_keeps_the_fixed_origin_on_an_axis_that_does_not_slide(execution_mode) -> None:
    # The source is wider than the window in x (x slides) and narrower in y,
    # so the window's y origin is fixed at -8, centring the source. A far
    # placement recentred y as well and moved it to the source's own origin,
    # shifting the whole world 8 cells within the window.
    import numpy as np
    from warpcraft.engine.constants import BLOCK_STONE
    from warpcraft.engine.player_position import read_player_pose
    from warpcraft.engine.runtime_api import create_world
    from warpcraft.engine.source_world import SourceWorld

    voxels = np.zeros((192, 48, 16), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[150, 0, 1:4] = BLOCK_STONE
    environment = create_world(source_world=SourceWorld(voxels), world_shape=(64, 64, 16), num_worlds=2,
        exec_mode=execution_mode, auto_reset=False, render_width=8, render_height=8)
    try:
        environment.step()
        assert int(environment.sliding.window_origin_y[0]) == -8
        target = torch.tensor([[150.5, 20.5, 1.0]], device=environment.torch_device)
        with pytest.raises(ValueError, match="repeat"):
            set_player_position(environment, world_indices=[0, 0], pos=target.expand(2, 3))
        assert int(environment.sliding.window_origin_x[0]) == 64

        set_player_position(environment, world_indices=[0], pos=target)
        origin_x = int(environment.sliding.window_origin_x[0])
        assert origin_x == 150 - 32
        assert int(environment.sliding.window_origin_y[0]) == -8
        assert float(environment.player.pos[0, 1]) == pytest.approx(28.5)
        assert int(environment.world.voxels[0, 150 - origin_x, 8, 2]) == BLOCK_STONE
        for _ in range(3):
            environment.step()
        assert int(environment.sliding.window_origin_y[0]) == -8
        torch.testing.assert_close(read_player_pose(environment, world_indices=[0]).pos, target, atol=1e-3, rtol=0)
    finally:
        environment.close()
