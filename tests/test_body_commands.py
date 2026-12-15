from __future__ import annotations

# Command noise and logical time must not depend on native integration count.
# Real movement, collision, resets and rendering run on both execution devices.
import numpy as np
import pytest
import torch

from warpcraft.api import (
    BodyCommand, ContactFlag, MovementConfig, SourceWorld, SpawnPose, create_world,
    read_player_pose,
)


def make_command_world(execution_mode, *, noisy):
    voxels = np.zeros((32, 32, 16), dtype=np.uint8)
    voxels[:, :, :2] = 1
    voxels[:, 18, 2:7] = 1
    return create_world(source_world=SourceWorld(voxels, spawn=SpawnPose(8.5, 8.5, 2.)),
        world_shape=voxels.shape, num_worlds=2, exec_mode=execution_mode, auto_reset=False,
        render_width=16, render_height=16,
        movement=MovementConfig(swept_collision=True, move_speed=60., gravity=-9.81,
            move_noise_enabled=noisy, move_noise_min=.95, move_noise_max=1.05,
            camera_noise_enabled=noisy, camera_noise_min=.95, camera_noise_max=1.05,
            camera_inertia_enabled=noisy, camera_inertia_retain=.35,
            noise_seed=19))


def command(env, forward, yaw=0.):
    def channel(value):
        return torch.full((env.num_worlds,), value, dtype=torch.float32, device=env.torch_device)
    return BodyCommand(channel(forward), channel(0.), channel(yaw), channel(0.))


def test_body_command_noise_and_clocks_are_independent_of_native_ticks(execution_mode):
    one = make_command_world(execution_mode, noisy=True)
    four = make_command_world(execution_mode, noisy=True)
    try:
        trajectories = []
        for _ in range(10):
            one.reset()
            four.reset()
            for turn in (.2, -.1):
                first = one.step_command(command(one, 2., turn), ticks=1)
                second = four.step_command(command(four, 2., turn), ticks=4)
                one.render()
                four.render()
                torch.testing.assert_close(read_player_pose(one).pos, read_player_pose(four).pos,
                                           atol=5e-6, rtol=0)
                assert torch.equal(one.player.yaw, four.player.yaw)
                assert torch.equal(first.command_counter, second.command_counter)
                assert torch.equal(first.native_ticks * 4, second.native_ticks)
                assert torch.equal(one.player.step_count, four.player.step_count)
                assert one.frame.rgba[..., :3].max() > 0
            trajectories.append(read_player_pose(four).pos)
        assert all(torch.equal(trajectories[0], value) for value in trajectories)
        assert four.player.step_count.tolist() == [2, 2]
        assert four.player.command.native_ticks.tolist() == [8, 8]
        assert not four.player.command.active.any()
    finally:
        one.close()
        four.close()


def test_long_body_command_stops_at_contact_and_selected_reset_clears_clocks(execution_mode):
    env = make_command_world(execution_mode, noisy=False)
    try:
        result = env.step_command(command(env, 20.))
        env.render()
        assert torch.allclose(env.player.pos[:, 1], torch.full_like(env.player.yaw, 18. - env.movement.player_half_width))
        assert bool((result.contact & int(ContactFlag.Y_BLOCKED)).all())
        assert env.player.step_count.tolist() == [1, 1]
        env.reset([0])
        assert env.player.command.counter.tolist() == [0, 1]
        assert env.player.command.native_ticks.tolist() == [0, 1]
        before = read_player_pose(env).pos
        before_yaw = env.player.yaw.clone()
        nonfinite = env.step_command(command(env, float('nan')))
        assert torch.equal(read_player_pose(env).pos, before)
        assert torch.equal(env.player.yaw, before_yaw)
        assert bool(torch.isfinite(nonfinite.positions).all())
        assert bool(torch.isfinite(nonfinite.odometry).all())
        assert torch.equal(nonfinite.odometry, torch.zeros_like(nonfinite.odometry))
        with pytest.raises(ValueError, match='ticks'):
            env.step_command(command(env, 1.), ticks=0)
        env.step_command(command(env, 1.), ticks=2)
        env.render()
        assert env.player.step_count.tolist() == [2, 3]
    finally:
        env.close()


def test_strided_body_commands_and_dynamic_movement_changes_match_contiguous(execution_mode):
    from dataclasses import replace

    contiguous_env = make_command_world(execution_mode, noisy=True)
    strided_env = make_command_world(execution_mode, noisy=True)
    try:
        for _ in range(10):
            contiguous_env.reset()
            strided_env.reset()
            for speed, ticks in ((60.0, 1), (30.0, 4), (45.0, 2), (60.0, 1)):
                for target in (contiguous_env, strided_env):
                    target.movement = replace(target.movement, move_speed=speed, allow_strafe=True, allow_pitch=True)
                channels = torch.tensor(
                    [[1.5, 0.35, 0.2, 0.12], [0.75, -0.25, -0.15, -0.08]],
                    dtype=torch.float32,
                    device=strided_env.torch_device,
                )
                assert not channels[:, 0].is_contiguous()
                strided_cmd = BodyCommand(channels[:, 0], channels[:, 1], channels[:, 2], channels[:, 3])
                contiguous_cmd = BodyCommand(
                    channels[:, 0].contiguous(),
                    channels[:, 1].contiguous(),
                    channels[:, 2].contiguous(),
                    channels[:, 3].contiguous(),
                )

                probe_c = contiguous_env.probe_command(contiguous_cmd, ticks=ticks)
                probe_s = strided_env.probe_command(strided_cmd, ticks=ticks)
                assert torch.equal(probe_c.pose.pos, probe_s.pose.pos)
                assert torch.equal(probe_c.pose.yaw, probe_s.pose.yaw)
                assert torch.equal(probe_c.pose.pitch, probe_s.pose.pitch)
                assert torch.equal(probe_c.clipped, probe_s.clipped)
                assert torch.equal(probe_c.contact, probe_s.contact)

                res_c = contiguous_env.step_command(contiguous_cmd, ticks=ticks)
                res_s = strided_env.step_command(strided_cmd, ticks=ticks)
                assert res_s.positions.shape == (ticks + 1, 2, 3)
                assert torch.equal(res_c.positions, res_s.positions)
                assert torch.equal(res_c.yaws, res_s.yaws)
                assert torch.equal(res_c.command_yaw, res_s.command_yaw)
                assert torch.equal(res_c.odometry, res_s.odometry)
                assert torch.equal(res_c.contact, res_s.contact)
                assert torch.equal(res_c.command_counter, res_s.command_counter)
                assert torch.equal(res_c.native_ticks, res_s.native_ticks)
                torch.testing.assert_close(probe_s.pose.pos, res_s.positions[-1], atol=1e-6, rtol=0)
                torch.testing.assert_close(probe_s.pose.pitch, strided_env.player.pitch, atol=1e-6, rtol=0)

            # Also verify zero-stride expanded channels match contiguous zeros.
            zero_expanded = torch.zeros(1, dtype=torch.float32, device=strided_env.torch_device).expand(2)
            assert zero_expanded.stride(0) == 0
            fwd = torch.tensor([0.5, 0.5], dtype=torch.float32, device=strided_env.torch_device)
            res_exp = strided_env.step_command(BodyCommand(fwd, zero_expanded, zero_expanded, zero_expanded), ticks=2)
            res_con = contiguous_env.step_command(
                BodyCommand(fwd, zero_expanded.contiguous(), zero_expanded.contiguous(), zero_expanded.contiguous()),
                ticks=2,
            )
            assert torch.equal(res_exp.positions, res_con.positions)
            contiguous_env.render()
            strided_env.render()
            assert torch.equal(contiguous_env.frame.rgba, strided_env.frame.rgba)
    finally:
        contiguous_env.close()
        strided_env.close()


def test_plain_environment_cached_step_and_conditional_reset_track_policy_changes(execution_mode):
    from warpcraft.api import StartingInventory
    from warpcraft.engine.constants import BLOCK_STONE

    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, :2] = BLOCK_STONE
    env = create_world(
        source_world=SourceWorld(voxels, spawn=SpawnPose(8.5, 8.5, 2.0)),
        world_shape=voxels.shape,
        num_worlds=2,
        exec_mode=execution_mode,
        auto_reset=False,
        max_episode_steps=10,
        render_width=16,
        render_height=16,
    )
    try:
        # Exercise cached PlainEnvironment step launch, then change max_episode_steps and auto_reset.
        env.step()
        assert env.player.step_count.tolist() == [1, 1]
        env.max_episode_steps = 2
        env.step()
        assert env.episode.done.tolist() == [1, 1]
        assert env.player.step_count.tolist() == [2, 2]  # auto_reset=False did not reset

        # Flipping auto_reset=True and updating starting_inventory + permanent edits must apply on next reset.
        env.auto_reset = True
        env.starting_inventory = StartingInventory(selected_block=BLOCK_STONE, selected_count=7)
        env.edit_source_voxels(np.array([[4, 4, 3]], dtype=np.int32), BLOCK_STONE)
        env.step()
        assert env.player.step_count.tolist() == [0, 0]
        assert env.player.inventory[:, BLOCK_STONE].tolist() == [7, 7]
        assert env.world.voxels[:, 4, 4, 3].tolist() == [BLOCK_STONE, BLOCK_STONE]

        # Instance override of step_kernel_inputs falls back to eager launch instead of stale cache.
        calls = []
        original_inputs = env.step_kernel_inputs

        def custom_inputs():
            calls.append(1)
            return original_inputs()

        env.step_kernel_inputs = custom_inputs
        env.step()
        assert len(calls) == 1
        env.render()
        assert env.frame.rgba[..., :3].max() > 0
    finally:
        env.close()


def test_step_command_cancels_active_flag_if_system_raises(execution_mode):
    from warpcraft.api import System, SystemPhase

    env = make_command_world(execution_mode, noisy=False)
    try:
        def fail_step(world):
            raise RuntimeError("injected step failure")

        env.add_system(System(name="fail_after", launch=fail_step, phase=SystemPhase.AFTER_STEP))
        with pytest.raises(RuntimeError, match="injected step failure"):
            env.step_command(command(env, 1.0), ticks=2)
        assert not env.player.command.active.any()
        assert env.player.command.remaining.tolist() == [0, 0]
        env.remove_system("fail_after")
        result = env.step_command(command(env, 1.0), ticks=2)
        env.render()
        assert result.positions.shape == (3, 2, 3)
        assert env.frame.rgba[..., :3].max() > 0
    finally:
        env.close()


def test_command_probe_predicts_noisy_inertial_motion_without_advancing_live_state(execution_mode):
    from dataclasses import replace
    env = make_command_world(execution_mode, noisy=True)
    env.movement = replace(env.movement, move_inertia_enabled=True, move_inertia_retain=.4)
    try:
        for _ in range(10):
            env.reset()
            env.step_command(command(env, .2, .15), ticks=2)
            env.render()
            values = (env.player.pos, env.player.vel, env.player.yaw, env.player.yaw_vel,
                      env.player.step_count, env.player.noise_identity, env.player.command.counter,
                      env.player.command.native_ticks, env.episode.action, env.episode.render_dirty,
                      env.frame.rgba, env.frame.depth)
            before = [value.clone() for value in values]
            controls = command(env, 20., .1)
            first = env.probe_command(controls, ticks=4)
            second = env.probe_command(controls, ticks=4)
            assert first.clipped.all()
            assert torch.equal(first.pose.pos, second.pose.pos)
            assert all(torch.equal(value, original) for value, original in zip(values, before))
            result = env.step_command(controls, ticks=4)
            env.render()
            torch.testing.assert_close(first.pose.pos, read_player_pose(env).pos, atol=1e-6, rtol=0)
            torch.testing.assert_close(first.pose.yaw, env.player.yaw, atol=1e-6, rtol=0)
            assert torch.equal(first.contact, result.contact)
    finally:
        env.close()
