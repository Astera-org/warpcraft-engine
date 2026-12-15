from __future__ import annotations

# Camera views independent of the player.
#
# Three promises: the player's own camera, rendered through `render_views`,
# reproduces `render()` exactly; rendering extra views between steps leaves
# the simulation bit-identical; and a camera outside the voxel window (a
# top-down view) sees the scene from where it is placed. Each contract runs
# on CPU and CUDA so host/device camera copies are exercised on both paths.
import math

import numpy as np
import pytest
import torch

from warpcraft.engine.camera_views import CameraPoses
from warpcraft.engine.constants import BLOCK_STONE
from warpcraft.engine.contracts import ActionChannel, LocomotionAction, LookAction
from warpcraft.engine.player_position import read_player_pose, set_player_position
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.runtime_policy import MovementConfig
from warpcraft.engine.source_world import SourceWorld
from warpcraft.utils.action_tensor_contract import ActionStep, clear_actions, write_action

MARKER_BLOCK = 2  # any non-stone, solid default block


@pytest.fixture(
    params=[0, pytest.param(1, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
    ids=["cpu", "cuda"],
)
def exec_mode(request) -> int:
    return request.param


def _arena(size_xy: int) -> np.ndarray:
    voxels = np.zeros((size_xy, size_xy, 16), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[::7, :, 1:4] = BLOCK_STONE  # walls so views have structure
    return voxels


def _make(voxels: np.ndarray, world_shape, *, exec_mode: int, num_worlds: int = 2):
    return create_world(
        source_world=SourceWorld(voxels=voxels),
        world_shape=world_shape,
        num_worlds=num_worlds,
        exec_mode=exec_mode,
        auto_reset=False,
        render_width=24,
        render_height=16,
        # A non-zero forward offset (as memory-maze uses) exercises the full eye math.
        movement=MovementConfig(camera_forward_offset=0.15),
    )


def _camera_basis(environment) -> list[torch.Tensor]:
    # Bit patterns, so never-written (NaN) rows compare equal to themselves.
    camera = environment.camera
    return [rows.clone().view(torch.int32) for rows in (camera.eye, camera.forward, camera.right, camera.up)]


def test_player_camera_through_render_views_reproduces_render_on_a_sliding_world(exec_mode) -> None:
    environment = _make(_arena(256), (64, 64, 16), exec_mode=exec_mode)
    try:
        assert environment.sliding_enabled_default == 1
        set_player_position(environment, pos=((150.5, 90.5, 1.0), (40.3, 200.7, 1.0)), yaw=(0.4, 2.5), pitch=(0.1, -0.2))
        environment.render(force=True)
        rgba, depth = environment.frame.rgba.clone(), environment.frame.depth.clone()

        environment.render_views(environment.player_camera_poses())

        assert torch.equal(environment.frame.rgba, rgba)
        assert torch.allclose(environment.frame.depth, depth, atol=1e-5, equal_nan=True)
        assert bool((environment.episode.render_dirty != 0).all())
    finally:
        environment.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("capture", [False, True], ids=["eager", "captured"])
def test_camera_queries_and_views_follow_steps_after_switching_caller_streams(capture) -> None:
    voxels = _arena(64)
    voxels[8:25, 24, 1:7] = BLOCK_STONE
    environment = _make(voxels, (32, 32, 16), exec_mode=1)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    try:
        environment.use_graph_capture = capture
        set_player_position(environment, pos=((16.5, 16.5, 1.0), (18.5, 16.5, 1.0)))
        for _ in range(2):
            environment.step()
            environment.render(force=True)
        torch.cuda.synchronize()
        previous_y = read_player_pose(environment).pos[:, 1].clone()
        previous_depth = environment.frame.depth.clone()
        torch.cuda.synchronize()

        for iteration in range(10):
            step_stream, view_stream = streams[iteration % 2], streams[1 - iteration % 2]
            with torch.cuda.stream(step_stream):
                # Keep the real step pending while the other caller asks for
                # its camera. A query without the environment's event handoff
                # reads the preceding step even though both calls returned.
                torch.cuda._sleep(200_000_000)
                clear_actions(environment.episode.action)
                environment.episode.action[:, ActionChannel.LOCOMOTION] = int(LocomotionAction.FORWARD)
                environment.step()
            with torch.cuda.stream(view_stream):
                cameras = environment.player_camera_poses()
                current = read_player_pose(environment)
                forward_offset = environment.movement.camera_forward_offset
                eye_offset = torch.stack((
                    torch.sin(current.yaw) * forward_offset,
                    torch.cos(current.yaw) * forward_offset,
                    torch.full_like(current.yaw, environment.movement.eye_height),
                ), dim=1)
                expected_eye = current.pos + eye_offset
                environment.render_views(cameras)
                view_rgba, view_depth = environment.frame.rgba.clone(), environment.frame.depth.clone()
                environment.render(force=True)
                player_rgba, player_depth = environment.frame.rgba.clone(), environment.frame.depth.clone()
            view_stream.synchronize()

            torch.testing.assert_close(cameras.eye, expected_eye, atol=1e-6, rtol=0)
            assert torch.equal(cameras.yaw, current.yaw)
            assert torch.equal(cameras.pitch, current.pitch)
            assert bool((current.pos[:, 1] > previous_y).all())
            assert torch.equal(view_rgba, player_rgba)
            torch.testing.assert_close(view_depth, player_depth, atol=1e-5, rtol=0)
            assert not torch.equal(player_depth, previous_depth)
            previous_y, previous_depth = current.pos[:, 1].clone(), player_depth
            torch.cuda.synchronize()
        if capture:
            assert environment._systems_capture_state["graph"] is not None
    finally:
        environment.close()


def test_extra_views_between_steps_leave_the_simulation_bit_identical(exec_mode) -> None:
    voxels = _arena(32)
    plain = _make(voxels, voxels.shape, exec_mode=exec_mode)
    viewed = _make(voxels, voxels.shape, exec_mode=exec_mode)
    try:
        for environment in (plain, viewed):
            set_player_position(environment, pos=(10.5, 10.5, 1.0), yaw=0.3)
        far = CameraPoses(
            eye=torch.tensor([[2.0, 2.0, 12.0], [30.0, 30.0, 6.0]]),
            yaw=torch.tensor([0.8, -2.0]),
            pitch=torch.tensor([-0.7, -0.3]),
        )
        actions = [
            ActionStep(locomotion=LocomotionAction.FORWARD),
            ActionStep(locomotion=LocomotionAction.FORWARD, look=LookAction.LOOK_LEFT),
            ActionStep(locomotion=LocomotionAction.STRAFE_RIGHT),
        ]
        for step_index in range(24):
            for environment in (plain, viewed):
                clear_actions(environment.episode.action)
                for world_idx in range(2):
                    write_action(environment.episode.action, world_idx, actions[(step_index + world_idx) % len(actions)])
            basis_before = _camera_basis(viewed)
            viewed.render_views(far)
            # The player's camera basis is part of the simulation's state: env
            # step code (Globo's item throw) reads it.
            for before, after in zip(basis_before, _camera_basis(viewed)):
                assert torch.equal(before, after), step_index
            plain.step()
            viewed.step()
            plain.render()
            viewed.render()
            assert torch.equal(plain.frame.rgba, viewed.frame.rgba), step_index

        for name in ("pos", "vel", "yaw", "pitch", "yaw_vel", "pitch_vel", "on_ground", "step_count", "debug"):
            assert torch.equal(getattr(plain.player, name), getattr(viewed.player, name)), name
    finally:
        plain.close()
        viewed.close()


def test_top_down_camera_above_the_window_sees_the_marker_below_it(exec_mode) -> None:
    voxels = _arena(32)
    voxels[16:20, 11:15, 1] = MARKER_BLOCK  # 4x4 pad between the walls at x=14 and x=21
    environment = _make(voxels, voxels.shape, num_worlds=1, exec_mode=exec_mode)
    try:
        eye_z = 24.0  # above the 16-block window
        environment.render_views(
            CameraPoses(
                eye=torch.tensor([[18.0, 13.0, eye_z]]),
                yaw=torch.tensor([0.0]),
                pitch=torch.tensor([-math.pi / 2 + 1e-4]),
            )
        )
        h, w = environment.render_height // 2, environment.render_width // 2
        assert int(environment.frame.hit_block[0, h, w, 0]) == MARKER_BLOCK
        assert math.isclose(float(environment.frame.depth[0, h, w, 0]), eye_z - 2.0, abs_tol=0.1)
    finally:
        environment.close()


def test_one_camera_per_world_per_call(exec_mode) -> None:
    environment = _make(_arena(32), (32, 32, 16), exec_mode=exec_mode)
    try:
        camera = CameraPoses(eye=torch.tensor([[5.0, 5.0, 8.0]]), yaw=torch.tensor([0.0]), pitch=torch.tensor([-0.5]))
        with pytest.raises(ValueError, match="one camera per call"):
            environment.render_views(camera, world_indices=[1, 1])
    finally:
        environment.close()


def test_views_and_player_render_cadence_preserve_simulation_lighting(exec_mode) -> None:
    # Sky light advances on simulation ticks. Frequent, view and absent
    # renders must leave the same light field and player trajectory.
    from warpcraft.env.diamond import create_diamond_env

    def run(render_schedule: str) -> tuple[list[int], torch.Tensor, torch.Tensor]:
        environment = create_diamond_env(
            world_seed=7, world_size=(64, 64, 64), world_shape=(32, 32, 64), num_worlds=1,
            exec_mode=exec_mode, render_width=16, render_height=16, sky_light_recompute_interval=3,
        )
        try:
            counters = []
            for _ in range(10):
                environment.step()
                if render_schedule == "views":
                    before = environment.player.step_count.clone()
                    environment.render_views(environment.player_camera_poses())
                    assert torch.equal(environment.player.step_count, before)
                    environment.render()
                elif render_schedule == "frequent":
                    environment.render(force=True)
                counters.append(int(environment.player.step_count[0]))
            return counters, environment.sky_light_level.clone(), environment.player.pos.clone()
        finally:
            environment.close()

    counters_forced, sky_forced, pos_forced = run("frequent")
    for schedule in ("views", "absent"):
        counters, sky, pos = run(schedule)
        assert counters_forced == counters
        assert torch.equal(sky_forced, sky)
        assert torch.equal(pos_forced, pos)


def test_partial_reset_keeps_sky_propagation_on_each_worlds_device_clock(exec_mode) -> None:
    from warpcraft.engine.light_propagation import MAX_SKY_LIGHT
    from warpcraft.engine.source_world import SpawnPose
    from warpcraft.engine.worldgen_noise import WorldGenMode
    from warpcraft.env.diamond import create_diamond_env

    voxels = np.zeros((32, 32, 16), dtype=np.uint8)
    voxels[:, :, :2] = BLOCK_STONE
    environment = create_diamond_env(
        source_world=SourceWorld(voxels, spawn=SpawnPose(16.5, 16.5, 2.0)),
        world_gen_mode=WorldGenMode.PROVIDED, world_shape=voxels.shape,
        num_worlds=2, exec_mode=exec_mode, auto_reset=False,
        render_width=8, render_height=8, sky_light_recompute_interval=3,
    )
    try:
        for _ in range(10):
            environment.reset()
            environment.step()
            environment.step()
            environment.reset([0])
            # Invalidate the derived light cache in both worlds. The existing
            # sky columns still describe the real floor, so propagation must
            # restore daylight when that world's next scheduled tick arrives.
            environment.sky_light_level.zero_()
            origin = torch.stack((environment.sliding.window_origin_x, environment.sliding.window_origin_y,
                                  torch.full_like(environment.sliding.window_origin_x,
                                                  int(environment.window_origin_z))), dim=1)
            environment._sky_edit_world_xyz[:] = origin + origin.new_tensor([16, 16, 8])
            environment._sky_edit_radius.fill_(MAX_SKY_LIGHT)
            environment._sky_light_dirty_mask.fill_(1)
            environment._any_sky_light_dirty = True
            environment.step()
            assert environment.player.step_count.tolist() == [1, 3]
            assert int(environment.sky_light_level[0].max()) == 0
            assert int(environment.sky_light_level[1, 16, 16, 4]) > 0
            before_render = environment.sky_light_level.clone()
            environment.render(force=True)
            assert torch.equal(environment.sky_light_level, before_render)
            environment.step()
            assert int(environment.sky_light_level[0].max()) == 0
            environment.step()
            environment.render(force=True)
            assert environment.player.step_count.tolist() == [3, 5]
            assert int(environment.sky_light_level[0, 16, 16, 4]) > 0
            assert not torch.isnan(environment.frame.depth).any()
    finally:
        environment.close()


def test_owned_camera_frames_repeat_worlds_and_preserve_first_person_outputs(exec_mode):
    voxels = _arena(32)
    plain = _make(voxels, voxels.shape, exec_mode=exec_mode)
    viewed = _make(voxels, voxels.shape, exec_mode=exec_mode)
    try:
        for env in (plain, viewed):
            set_player_position(env, pos=(10.5, 10.5, 1.), yaw=.3)
            env.render(force=True)
        indices = torch.tensor([1, 0, 1, 0], device=viewed.torch_device)
        for _ in range(10):
            cameras = viewed.player_camera_poses(indices)
            original_rgba = viewed.frame.rgba.clone()
            original_depth = viewed.frame.depth.clone()
            original_dirty = viewed.episode.render_dirty.clone()
            frames = viewed.render_camera_frames(cameras, indices)
            assert frames.rgba.shape == (4, 16, 24, 4)
            assert frames.rgba.device == viewed.torch_device
            assert torch.equal(frames.rgba, original_rgba.index_select(0, indices))
            torch.testing.assert_close(frames.depth, original_depth.index_select(0, indices),
                                       atol=1e-5, rtol=0)
            assert torch.equal(viewed.frame.rgba, original_rgba)
            assert torch.equal(viewed.frame.depth, original_depth)
            assert torch.equal(viewed.episode.render_dirty, original_dirty)
            for env in (plain, viewed):
                env.step(ActionStep(locomotion=LocomotionAction.FORWARD))
                env.render()
            assert torch.equal(plain.player.pos, viewed.player.pos)
            assert torch.equal(plain.frame.rgba, viewed.frame.rgba)
            assert torch.equal(plain.frame.depth, viewed.frame.depth)
    finally:
        plain.close()
        viewed.close()
