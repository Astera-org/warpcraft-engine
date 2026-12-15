from __future__ import annotations

# The same chart path must explain movement, body clearance and range sensing.
# These integration scenes place real walls across seams and repeat resets to
# catch stale topology pointers in captured CUDA systems.
import math
import numpy as np
import pytest
import torch

from warpcraft.api import (BodyCommand, MovementConfig, Portal, SourceWorld, SpawnPose,
                          ContactFlag, create_world, install_topology, periodic_portals, read_player_pose)


def _world(mode, voxels, spawn):
    return create_world(source_world=SourceWorld(voxels, spawn=spawn), world_shape=voxels.shape,
        num_worlds=2, exec_mode=mode, auto_reset=False, render_width=16, render_height=16,
        movement=MovementConfig(swept_collision=True, move_speed=60.))


def _command(env, forward):
    zero = torch.zeros(env.num_worlds, device=env.torch_device)
    return BodyCommand(torch.full_like(zero, forward), zero, zero, zero)


def test_periodic_movement_and_sensors_follow_the_same_live_world(execution_mode):
    voxels = np.zeros((24, 24, 12), np.uint8)
    voxels[:, :, 0] = 1
    voxels[:, 6, 1:7] = 1
    env = _world(execution_mode, voxels, SpawnPose(8., 17., 1.))
    try:
        install_topology(env, periodic_portals(x_min=3., x_max=20., y_min=3., y_max=20., z_min=1., z_max=10.))
        for _ in range(10):
            env.reset()
            start = read_player_pose(env).pos
            direction = torch.tensor([[0., 1., 0.]] * 2, device=env.torch_device)
            free = env.sweep_body(start, direction, 12.)
            probe = env.probe_body(start, direction, 12.)
            torch.testing.assert_close(free, torch.full_like(free, 6. - env.movement.player_half_width), atol=2e-5, rtol=0)
            torch.testing.assert_close(probe, free)
            ray = env.raycast(start + torch.tensor([0., 0., .5], device=env.torch_device), direction, 12.)
            assert ray.valid.all() and not ray.truncated.any()
            torch.testing.assert_close(ray.distance, torch.full_like(free, 6.), atol=2e-5, rtol=0)
            result = env.step_command(_command(env, 12.))
            env.render()
            torch.testing.assert_close(env.player.pos[:, 1], torch.full_like(free, 6. - env.movement.player_half_width), atol=2e-5, rtol=0)
            assert env.player.command.contact.any()
            torch.testing.assert_close(result.odometry[:, 0], free, atol=2e-5, rtol=0)
            torch.testing.assert_close(result.odometry[:, 3], free, atol=2e-5, rtol=0)
            assert env.frame.rgba[..., :3].max() > 0
    finally:
        env.close()


@pytest.mark.parametrize("ticks", [1, 2, 4])
def test_stacked_one_way_gates_cross_once_even_when_a_tick_ends_on_the_plane(execution_mode, ticks):
    from warpcraft.api import set_player_position

    voxels = np.zeros((24, 24, 12), np.uint8)
    voxels[:, :, 0] = 1
    voxels[:, :, 4] = 1
    env = _world(execution_mode, voxels, SpawnPose(8., 8.5, 1.))
    try:
        install_topology(env, (
            Portal((8., 9., 1.), (0., 1.), (8., 9., 5.), 0., 3., 3.),
            Portal((8., 9., 5.), (0., 1.), (8., 9., 1.), 0., 3., 3.),
        ))
        for _ in range(10):
            env.reset()
            set_player_position(env, world_indices=[1], pos=(8., 8.5, 5.), zero_velocity=True)
            command = _command(env, 1.)
            predicted = env.probe_command(command, ticks=ticks)
            assert not predicted.clipped.any()
            result = env.step_command(command, ticks=ticks)
            expected = torch.tensor([[8., 9.5, 5.], [8., 9.5, 1.]], device=env.torch_device)
            torch.testing.assert_close(result.positions[-1], expected, atol=2e-5, rtol=0)
            torch.testing.assert_close(predicted.pose.pos, expected, atol=2e-5, rtol=0)
            torch.testing.assert_close(result.odometry[:, 0], torch.ones(2, device=env.torch_device), atol=2e-5, rtol=0)
            assert not bool((result.contact & int(ContactFlag.TOPOLOGY_LIMIT)).any())
            env.render()
            assert env.frame.rgba[..., :3].max() > 0
    finally:
        env.close()


@pytest.mark.parametrize("rotation", [0., math.pi / 2., math.pi, 3. * math.pi / 2.])
@pytest.mark.parametrize("ticks", [1, 2, 4])
def test_inverse_seam_reversal_from_target_plane_matches_sensing_and_probe(execution_mode, rotation, ticks):
    voxels = np.zeros((32, 24, 12), np.uint8)
    voxels[:, :, 0] = 1
    voxels[:, 6, 1:7] = 1
    env = _world(execution_mode, voxels, SpawnPose(8., 8., 1.))
    portal = Portal((8., 10., 1.), (0., 1.), (20., 8., 1.), rotation, 3., 8.)
    try:
        install_topology(env, (portal, portal.reverse()))
        direction = torch.tensor([[-math.sin(rotation), -math.cos(rotation), 0.]] * 2, device=env.torch_device)
        expected = torch.tensor([[8., 9., 1.]] * 2, device=env.torch_device)
        for _ in range(10):
            env.reset()
            env.step_command(_command(env, 2.), ticks=ticks)
            start = read_player_pose(env).pos
            torch.testing.assert_close(start, torch.tensor([portal.target] * 2, device=env.torch_device), atol=2e-5, rtol=0)
            ray = env.raycast(start + torch.tensor([0., 0., .5], device=env.torch_device), direction, 5.)
            assert ray.valid.all() and not ray.truncated.any()
            torch.testing.assert_close(ray.distance, torch.full_like(ray.distance, 3.), atol=2e-5, rtol=0)
            free = env.sweep_body(start, direction, 5.)
            torch.testing.assert_close(free, torch.full_like(free, 3. - env.movement.player_half_width), atol=2e-5, rtol=0)
            torch.testing.assert_close(env.probe_body(start, direction, 5.), free, atol=2e-5, rtol=0)
            predicted = env.probe_command(_command(env, -1.))
            result = env.step_command(_command(env, -1.))
            torch.testing.assert_close(predicted.pose.pos, expected, atol=2e-5, rtol=0)
            torch.testing.assert_close(result.positions[-1], expected, atol=2e-5, rtol=0)
            torch.testing.assert_close(env.player.yaw, torch.zeros(2, device=env.torch_device), atol=2e-5, rtol=0)
            assert not predicted.clipped.any()
            env.render()
            assert env.frame.rgba[..., :3].max() > 0
    finally:
        env.close()


@pytest.mark.parametrize("rotation", [math.pi / 4., .37])
@pytest.mark.parametrize("target_xy,extent", [((50., 20.), 64), ((242., 180.), 256)])
@pytest.mark.parametrize("ticks", [1, 4])
def test_off_centre_oblique_seam_reversal_uses_chart_precision(execution_mode, rotation, target_xy, extent, ticks):
    from warpcraft.api import set_player_position

    voxels = np.zeros((extent, extent, 12), np.uint8)
    voxels[:, :, 0] = 1
    voxels[:, 6, 1:7] = 1
    env = _world(execution_mode, voxels, SpawnPose(6.25, 8., 1.))
    portal = Portal((8., 10., 1.), (0., 1.), (*target_xy, 1.), rotation, 3., 8.)
    try:
        install_topology(env, (portal, portal.reverse()))
        direction = torch.tensor([[-math.sin(rotation), -math.cos(rotation), 0.]] * 2, device=env.torch_device)
        expected = torch.tensor([[6.25, 9., 1.]] * 2, device=env.torch_device)
        for _ in range(10):
            env.reset()
            env.step_command(_command(env, 2.), ticks=ticks)
            start = read_player_pose(env).pos
            mapped = torch.tensor([[target_xy[0] - 1.75 * math.cos(rotation),
                                    target_xy[1] + 1.75 * math.sin(rotation), 1.]] * 2, device=env.torch_device)
            torch.testing.assert_close(start, mapped, atol=5e-5, rtol=0)
            ray = env.raycast(start + torch.tensor([0., 0., .5], device=env.torch_device), direction, 5.)
            assert ray.valid.all() and not ray.truncated.any()
            torch.testing.assert_close(ray.distance, torch.full_like(ray.distance, 3.), atol=5e-5, rtol=0)
            free = env.sweep_body(start, direction, 5.)
            torch.testing.assert_close(free, torch.full_like(free, 3. - env.movement.player_half_width), atol=5e-5, rtol=0)
            torch.testing.assert_close(env.probe_body(start, direction, 5.), free, atol=5e-5, rtol=0)
            predicted = env.probe_command(_command(env, -1.))
            result = env.step_command(_command(env, -1.))
            torch.testing.assert_close(predicted.pose.pos, expected, atol=5e-5, rtol=0)
            torch.testing.assert_close(result.positions[-1], expected, atol=5e-5, rtol=0)
            assert not predicted.clipped.any()
            env.render()
            assert env.frame.rgba[..., :3].max() > 0

            # A resolved position beyond the inverse plane is already in the
            # outgoing chart. Numerical tolerance must not transport it back.
            beyond = start + direction * .01
            set_player_position(env, world_indices=[0, 1], pos=beyond, yaw=rotation, zero_velocity=True)
            result = env.step_command(_command(env, -1.))
            continuation = beyond + direction
            torch.testing.assert_close(result.positions[-1], continuation, atol=5e-5, rtol=0)
            env.render()
    finally:
        env.close()


def test_periodic_seam_reverses_from_exact_target_boundary(execution_mode):
    voxels = np.zeros((24, 24, 12), np.uint8)
    voxels[:, :, 0] = 1
    env = _world(execution_mode, voxels, SpawnPose(8., 18., 1.))
    try:
        install_topology(env, periodic_portals(x_min=3., x_max=20., y_min=3., y_max=20., z_min=1., z_max=10.))
        for _ in range(10):
            env.reset()
            env.step_command(_command(env, 2.))
            torch.testing.assert_close(read_player_pose(env).pos[:, 1], torch.full((2,), 3., device=env.torch_device))
            result = env.step_command(_command(env, -1.))
            torch.testing.assert_close(result.positions[-1, :, 1], torch.full((2,), 19., device=env.torch_device))
            env.render()
            assert env.frame.rgba[..., :3].max() > 0
    finally:
        env.close()


@pytest.mark.parametrize("rotated", [False, True])
def test_topology_wall_contacts_only_report_unfinished_chart_axes(execution_mode, rotated):
    voxels = np.zeros((32, 24, 12), np.uint8)
    voxels[:, :, 0] = 1
    if rotated:
        voxels[23, :, 1:7] = 1
    else:
        voxels[:, 12, 1:7] = 1
    env = _world(execution_mode, voxels, SpawnPose(8., 8., 1.))
    try:
        if rotated:
            portal = Portal((8., 10., 1.), (0., 1.), (20., 8., 1.), math.pi / 2., 3., 8.)
            install_topology(env, (portal, portal.reverse()))
        else:
            install_topology(env, periodic_portals(x_min=3., x_max=28., y_min=3., y_max=20., z_min=1., z_max=10.))
        blocked = ContactFlag.X_BLOCKED if rotated else ContactFlag.Y_BLOCKED
        clear = ContactFlag.Y_BLOCKED if rotated else ContactFlag.X_BLOCKED
        for _ in range(10):
            env.reset()
            command = _command(env, 6.)
            predicted = env.probe_command(command)
            result = env.step_command(command)
            assert bool((result.contact & int(blocked)).all())
            assert not bool((result.contact & int(clear)).any())
            torch.testing.assert_close(predicted.contact, result.contact)
            expected = [23. - env.movement.player_half_width, 8., 1.] if rotated else [8., 12. - env.movement.player_half_width, 1.]
            torch.testing.assert_close(result.positions[-1], torch.tensor([expected] * 2, device=env.torch_device), atol=2e-5, rtol=0)
            env.render()
            assert env.frame.rgba[..., :3].max() > 0
    finally:
        env.close()


def test_rotated_portal_checks_destination_clearance_and_rotates_heading(execution_mode):
    voxels = np.zeros((32, 24, 12), np.uint8)
    voxels[:, :, 0] = 1
    voxels[23, :, 1:7] = 1
    env = _world(execution_mode, voxels, SpawnPose(8., 8., 1.))
    portal = Portal((8., 10., 1.), (0., 1.), (20., 8., 1.), math.pi / 2., 3., 8.)
    try:
        install_topology(env, (portal, portal.reverse()))
        for _ in range(10):
            env.reset()
            start = read_player_pose(env).pos
            direction = torch.tensor([[0., 1., 0.]] * 2, device=env.torch_device)
            free = env.sweep_body(start, direction, 10.)
            torch.testing.assert_close(free, torch.full_like(free, 5. - env.movement.player_half_width), atol=2e-5, rtol=0)
            result = env.step_command(_command(env, 10.))
            env.render()
            torch.testing.assert_close(env.player.yaw, torch.full_like(free, math.pi / 2.), atol=2e-5, rtol=0)
            torch.testing.assert_close(env.player.pos[:, 0], torch.full_like(free, 23. - env.movement.player_half_width), atol=2e-5, rtol=0)
            torch.testing.assert_close(env.player.pos[:, 1], torch.full_like(free, 8.), atol=2e-5, rtol=0)
            torch.testing.assert_close(result.odometry[:, 0], free, atol=2e-5, rtol=0)
            assert bool((result.odometry[:, 2] == 0).all())  # chart rotation is not a physical turn

        # A wall flush with the destination must stop the leading side before
        # the source center crosses, instead of teleporting the body into it.
        env.reset()
        env.edit_voxels(torch.tensor([[20, 8, z] for z in range(1, 7)], device=env.torch_device), 1)
        free = env.sweep_body(read_player_pose(env).pos, direction, 4.)
        env.step_command(_command(env, 4.))
        env.render()
        assert bool((free < 2.).all())
        assert bool((env.player.pos[:, 1] < 10.).all())
        assert bool((env.player.yaw == 0).all())
    finally:
        env.close()


def test_transition_budget_is_reported_in_sensing_and_command_contacts(execution_mode):
    voxels = np.zeros((24, 24, 12), np.uint8)
    voxels[:, :, 0] = 1
    env = _world(execution_mode, voxels, SpawnPose(8., 17., 1.))
    try:
        install_topology(env, periodic_portals(x_min=3., x_max=20., y_min=3., y_max=20., z_min=1., z_max=10.))
        direction = torch.tensor([[0., 1., 0.]] * 2, device=env.torch_device)
        for _ in range(10):
            env.reset()
            ray = env.raycast(read_player_pose(env).pos + torch.tensor([0., 0., .5], device=env.torch_device), direction, 2000.)
            assert ray.truncated.all() and not ray.valid.any()
            assert bool((ray.distance < 2000.).all())
            result = env.step_command(_command(env, 2000.))
            env.render()
            assert bool((result.contact & int(ContactFlag.TOPOLOGY_LIMIT)).all())
            assert bool((result.odometry[:, 0] < 2000.).all())
            assert torch.isfinite(env.player.pos).all()
    finally:
        env.close()


def _body_command(env, forward=0.0, strafe=0.0, turn=0.0, pitch=0.0):
    zero = torch.zeros(env.num_worlds, device=env.torch_device)
    return BodyCommand(
        torch.full_like(zero, forward),
        torch.full_like(zero, strafe),
        torch.full_like(zero, turn),
        torch.full_like(zero, pitch),
    )


@pytest.mark.parametrize("move_inertia", [False, True])
def test_moves_away_from_portals_match_plain_worlds_with_sliding_and_stepping(execution_mode, move_inertia):
    from warpcraft.api import LocomotionAction, set_player_position
    from warpcraft.engine.material_tables import build_default_material_tables, set_block_nodebox

    slab = 120
    tables = build_default_material_tables()
    tables.collision_solid[slab] = 1
    set_block_nodebox(tables, slab, (0.0, 0.0, 0.0), (1.0, 1.0, 0.5))

    voxels = np.zeros((28, 28, 12), np.uint8)
    voxels[:, :, 0] = 1
    voxels[:, :, 4] = 1
    # Wall at x = 8 (far from the elevator at x = 22) and an auto-step slab at y = 14.
    voxels[8, 4:18, 1:4] = 1
    voxels[5:8, 14, 1] = slab

    movement = MovementConfig(
        swept_collision=True,
        move_speed=20.0,
        move_inertia_enabled=move_inertia,
        move_inertia_retain=0.5 if move_inertia else 0.0,
        auto_step_height=0.6,
    )
    spawn = SpawnPose(7.2, 6.0, 1.0, yaw=math.pi / 4.0)
    plain = create_world(
        source_world=SourceWorld(voxels, spawn=spawn), world_shape=voxels.shape,
        num_worlds=2, exec_mode=execution_mode, auto_reset=False,
        render_width=16, render_height=16, movement=movement, material_tables=tables,
    )
    with_elevator = create_world(
        source_world=SourceWorld(voxels, spawn=spawn), world_shape=voxels.shape,
        num_worlds=2, exec_mode=execution_mode, auto_reset=False,
        render_width=16, render_height=16, movement=movement, material_tables=tables,
    )
    try:
        elevator = Portal((22.0, 12.0, 1.0), (1.0, 0.0), (22.0, 12.0, 5.0), 0.0, 1.0, 3.0, framed=True)
        install_topology(with_elevator, (elevator, elevator.reverse()))
        for _ in range(10):
            plain.reset()
            with_elevator.reset()
            # Discrete step() diagonal slide along the wall at x = 8.
            for env in (plain, with_elevator):
                env.episode.action[:, 0] = int(LocomotionAction.FORWARD)
            for _step in range(8):
                plain.step()
                with_elevator.step()
            torch.testing.assert_close(with_elevator.player.pos, plain.player.pos, atol=0.0, rtol=0.0)
            torch.testing.assert_close(with_elevator.player.vel, plain.player.vel, atol=0.0, rtol=0.0)
            assert bool((with_elevator.player.pos[:, 1] > 7.5).all())  # actually slid along +y

            # Continuous step_command() diagonal slide + auto-step onto the slab at y = 14.
            for env in (plain, with_elevator):
                set_player_position(env, world_indices=[0, 1], pos=(7.2, 13.0, 1.0), yaw=0.0, zero_velocity=True)
            cmd = _body_command(plain, forward=1.6, strafe=1.2)
            pred_plain = plain.probe_command(cmd, ticks=4)
            pred_elev = with_elevator.probe_command(cmd, ticks=4)
            res_plain = plain.step_command(cmd, ticks=4)
            res_elev = with_elevator.step_command(cmd, ticks=4)
            torch.testing.assert_close(pred_elev.pose.pos, pred_plain.pose.pos, atol=0.0, rtol=0.0)
            torch.testing.assert_close(res_elev.positions, res_plain.positions, atol=0.0, rtol=0.0)
            torch.testing.assert_close(res_elev.odometry, res_plain.odometry, atol=0.0, rtol=0.0)
            torch.testing.assert_close(res_elev.contact, res_plain.contact)
            assert bool((res_elev.positions[-1, :, 2] > 1.4).all())  # stepped onto slab
            assert bool((res_elev.contact & int(ContactFlag.X_BLOCKED)).all())
            assert bool((res_elev.contact & int(ContactFlag.STEPPED)).all())
            if not move_inertia:
                torch.testing.assert_close(res_elev.odometry[:, 0], torch.full((2,), 1.6, device=plain.torch_device), atol=1e-4, rtol=0)
            else:
                assert bool((res_elev.odometry[:, 0] > 1.0).all())
            plain.render()
            with_elevator.render()
            torch.testing.assert_close(with_elevator.frame.rgba, plain.frame.rgba, atol=0.0, rtol=0.0)
    finally:
        plain.close()
        with_elevator.close()


@pytest.mark.parametrize("move_inertia", [False, True])
def test_topology_path_slides_along_walls_near_and_across_rotated_seams(execution_mode, move_inertia):
    from warpcraft.api import set_player_position

    voxels = np.zeros((32, 24, 12), np.uint8)
    voxels[:, :, 0] = 1
    # Destination wall at y = 5 (blocks -y after 90-degree CW rotation, leaving +x free to slide).
    voxels[18:28, 5, 1:7] = 1
    # Wall flanking the framed portal jamb at y = 10, x >= 11 on the source chart.
    voxels[11:16, 10, 1:7] = 1

    movement = MovementConfig(
        swept_collision=True,
        move_speed=60.0,
        move_inertia_enabled=move_inertia,
        move_inertia_retain=0.5 if move_inertia else 0.0,
    )
    env = create_world(
        source_world=SourceWorld(voxels, spawn=SpawnPose(8.0, 9.0, 1.0)),
        world_shape=voxels.shape,
        num_worlds=2,
        exec_mode=execution_mode,
        auto_reset=False,
        render_width=16,
        render_height=16,
        movement=movement,
    )
    portal = Portal((8.0, 10.0, 1.0), (0.0, 1.0), (20.0, 8.0, 1.0), math.pi / 2.0, 3.0, 8.0, framed=True)
    try:
        install_topology(env, (portal, portal.reverse()))
        half_w = env.movement.player_half_width
        for _ in range(10):
            env.reset()
            # Move diagonally: forward (+y) crosses the 90 deg CW portal into +x,
            # while strafe (+x) rotates into -y and hits the wall at y = 5 (contact at y = 6 + half_w).
            # With move_inertia_retain=0.5 from rest, scaling intent by 2 yields the same first-tick velocity.
            scale = 2.0 if move_inertia else 1.0
            cmd = _body_command(env, forward=4.0 * scale, strafe=3.0 * scale)
            predicted = env.probe_command(cmd, ticks=1)
            result = env.step_command(cmd, ticks=1)

            # Free distance along the rotated -y axis is 8 - (6 + half_w) = 2 - half_w;
            # +x slides the full remaining distance (3.0 m past the portal at x = 20).
            expected_x = 20.0 + 3.0
            expected_y = 6.0 + half_w
            expected = torch.tensor([[expected_x, expected_y, 1.0]] * 2, device=env.torch_device)
            torch.testing.assert_close(result.positions[-1], expected, atol=2e-4, rtol=0)
            torch.testing.assert_close(predicted.pose.pos, expected, atol=2e-4, rtol=0)
            torch.testing.assert_close(env.player.yaw, torch.full((2,), math.pi / 2.0, device=env.torch_device), atol=2e-5, rtol=0)
            assert bool((result.contact & int(ContactFlag.Y_BLOCKED)).all())
            assert not bool((result.contact & int(ContactFlag.X_BLOCKED)).any())
            torch.testing.assert_close(predicted.contact, result.contact)
            assert predicted.clipped.all()
            # Intrinsic odometry: forward = 4.0, strafe = 2.0 - half_w, yaw_turn = 0.
            exp_fwd = 4.0
            exp_str = 2.0 - half_w
            exp_path = math.hypot(exp_fwd, exp_str)
            torch.testing.assert_close(result.odometry[:, 0], torch.full((2,), exp_fwd, device=env.torch_device), atol=2e-4, rtol=0)
            torch.testing.assert_close(result.odometry[:, 1], torch.full((2,), exp_str, device=env.torch_device), atol=2e-4, rtol=0)
            torch.testing.assert_close(result.odometry[:, 2], torch.zeros(2, device=env.torch_device), atol=2e-5, rtol=0)
            torch.testing.assert_close(result.odometry[:, 3], torch.full((2,), exp_path, device=env.torch_device), atol=2e-4, rtol=0)
            # Tangential (+x) velocity is preserved while blocked (-y) velocity is zeroed.
            assert bool((env.player.vel[:, 0] > 0.0).all())
            torch.testing.assert_close(env.player.vel[:, 1], torch.zeros(2, device=env.torch_device), atol=1e-5, rtol=0)
            if move_inertia:
                # A follow-up zero-intent tick coasts along +x via retained inertia and stays off the -y wall.
                coast_before = read_player_pose(env).pos.clone()
                env.step_command(_body_command(env, forward=0.0, strafe=0.0), ticks=1)
                coast_after = read_player_pose(env).pos
                assert bool((coast_after[:, 0] > coast_before[:, 0] + 0.5).all())
                torch.testing.assert_close(coast_after[:, 1], coast_before[:, 1], atol=1e-4, rtol=0)

            # probe_body must still stop on first contact without sliding (matching sweep_body).
            env.reset()
            start = read_player_pose(env).pos
            diag = torch.tensor([[0.6, 0.8, 0.0]] * 2, device=env.torch_device)
            sweep_free = env.sweep_body(start, diag, 5.0)
            probe_free = env.probe_body(start, diag, 5.0)
            torch.testing.assert_close(probe_free, sweep_free, atol=2e-4, rtol=0)
            assert bool((probe_free < 5.0).all())

            # Sliding diagonally into the framed doorway jamb slides along +x without leaking through.
            set_player_position(env, world_indices=[0, 1], pos=(10.8, 9.4, 1.0), yaw=0.0, zero_velocity=True)
            jamb_cmd = _body_command(env, forward=1.0 * scale, strafe=1.0 * scale)
            jamb_res = env.step_command(jamb_cmd, ticks=1)
            assert bool((jamb_res.positions[-1, :, 1] < 10.0).all())
            assert bool((jamb_res.positions[-1, :, 0] > 11.4).all())
            assert bool((env.player.yaw == 0.0).all())
            env.render()
            assert env.frame.rgba[..., :3].max() > 0
    finally:
        env.close()


def test_frameless_torus_and_polygon_seams_cross_near_and_through_corners(execution_mode):
    from warpcraft.api import set_player_position

    blocked_mask = int(ContactFlag.X_BLOCKED | ContactFlag.Y_BLOCKED | ContactFlag.TOPOLOGY_LIMIT)

    # 1. Torus (periodic_portals defaults to framed=False): corner & near-corner crossings never block.
    voxels = np.zeros((24, 24, 12), np.uint8)
    voxels[:, :, 0] = 1
    env = _world(execution_mode, voxels, SpawnPose(19.5, 19.5, 1.0))
    try:
        install_topology(env, periodic_portals(x_min=3.0, x_max=20.0, y_min=3.0, y_max=20.0, z_min=1.0, z_max=10.0))
        for _ in range(10):
            # Exact corner crossing along (1, 1) from (19.5, 19.5) -> (3.5, 3.5).
            env.reset()
            corner_cmd = _body_command(env, forward=1.0, strafe=1.0)
            pred = env.probe_command(corner_cmd)
            res = env.step_command(corner_cmd)
            expected = torch.tensor([[3.5, 3.5, 1.0]] * 2, device=env.torch_device)
            torch.testing.assert_close(res.positions[-1], expected, atol=2e-4, rtol=0)
            torch.testing.assert_close(pred.pose.pos, expected, atol=2e-4, rtol=0)
            assert not pred.clipped.any()
            assert not bool((res.contact & blocked_mask).any())
            torch.testing.assert_close(res.odometry[:, 0], torch.ones(2, device=env.torch_device), atol=2e-4, rtol=0)
            torch.testing.assert_close(res.odometry[:, 1], torch.ones(2, device=env.torch_device), atol=2e-4, rtol=0)

            # Grazing 0.05 m from corner (inside the old 0.3 m framed dead zone).
            set_player_position(env, world_indices=[0, 1], pos=(19.5, 19.95, 1.0), yaw=0.0, zero_velocity=True)
            graze = env.step_command(_body_command(env, forward=0.0, strafe=1.0))
            torch.testing.assert_close(
                graze.positions[-1],
                torch.tensor([[3.5, 19.95, 1.0]] * 2, device=env.torch_device),
                atol=2e-4, rtol=0,
            )
            assert not bool((graze.contact & blocked_mask).any())

            # Sensing (sweep_body, probe_body, raycast) aimed directly at the torus corner also crosses cleanly.
            set_player_position(env, world_indices=[0, 1], pos=(19.5, 19.5, 1.0), yaw=0.0, zero_velocity=True)
            start = read_player_pose(env).pos
            diag = torch.tensor([[math.sqrt(0.5), math.sqrt(0.5), 0.0]] * 2, device=env.torch_device)
            torch.testing.assert_close(env.sweep_body(start, diag, 3.0), torch.full((2,), 3.0, device=env.torch_device), atol=2e-4, rtol=0)
            torch.testing.assert_close(env.probe_body(start, diag, 3.0), torch.full((2,), 3.0, device=env.torch_device), atol=2e-4, rtol=0)
            ray = env.raycast(start + torch.tensor([0.0, 0.0, 0.5], device=env.torch_device), diag, 3.0)
            assert not ray.truncated.any()

            # 40-step oblique walk across all 4 seams and corners has 0% blocked steps.
            set_player_position(env, world_indices=[0, 1], pos=(19.2, 19.3, 1.0), yaw=0.73, zero_velocity=True)
            for _step in range(40):
                step_res = env.step_command(_body_command(env, forward=1.1))
                assert not bool((step_res.contact & blocked_mask).any())
            env.render()
            assert env.frame.rgba[..., :3].max() > 0
    finally:
        env.close()

    # 2. Cube-like 3-face vertex (90 deg deficit) with frameless seams crosses cleanly.
    cube_voxels = np.zeros((32, 12, 12), np.uint8)
    cube_voxels[:, :, 0] = 1
    cube = _world(execution_mode, cube_voxels, SpawnPose(6.5, 6.5, 1.0))
    try:
        # Face A: [2, 7]x[2, 7], Face B: [12, 17]x[2, 7], Face C: [22, 27]x[2, 7].
        p_ab = Portal((7.0, 4.5, 1.0), (1.0, 0.0), (12.0, 4.5, 1.0), 0.0, 2.5, 8.0, framed=False)
        p_ac = Portal((4.5, 7.0, 1.0), (0.0, 1.0), (24.5, 2.0, 1.0), 0.0, 2.5, 8.0, framed=False)
        # Glue Face B's y=7 edge to Face C's x=27 edge with -90 deg rotation (+y -> -x, +x -> +y).
        p_bc = Portal((14.5, 7.0, 1.0), (0.0, 1.0), (27.0, 4.5, 1.0), -math.pi / 2.0, 2.5, 8.0, framed=False)
        install_topology(cube, (p_ab, p_ab.reverse(), p_ac, p_ac.reverse(), p_bc, p_bc.reverse()))
        for _ in range(10):
            cube.reset()
            res = cube.step_command(_body_command(cube, forward=1.0, strafe=1.0))
            assert not bool((res.contact & blocked_mask).any())
            # Hit (7,7) -> B(12,7) -> C(27,2) rotated -90 deg -> moves (-0.5, +0.5) to C(26.5, 2.5).
            expected = torch.tensor([[26.5, 2.5, 1.0]] * 2, device=cube.torch_device)
            torch.testing.assert_close(res.positions[-1], expected, atol=2e-4, rtol=0)
            torch.testing.assert_close(cube.player.yaw, torch.full((2,), -math.pi / 2.0, device=cube.torch_device), atol=2e-4, rtol=0)
            cube.render()
            assert cube.frame.rgba[..., :3].max() > 0
    finally:
        cube.close()

    # 3. Non-90 deg rotated seam (soccer-like 72 deg): framed=True blocks near vertex, framed=False crosses;
    #    framed=False still blocks if a solid wall sits on the destination chart.
    poly_voxels = np.zeros((32, 24, 12), np.uint8)
    poly_voxels[:, :, 0] = 1
    framed_env = _world(execution_mode, poly_voxels, SpawnPose(10.95, 9.5, 1.0))
    frameless_env = _world(execution_mode, poly_voxels, SpawnPose(10.95, 9.5, 1.0))
    try:
        angle = 2.0 * math.pi / 5.0  # 72 degrees
        p_framed = Portal((8.0, 10.0, 1.0), (0.0, 1.0), (20.0, 12.0, 1.0), angle, 3.0, 8.0, framed=True)
        p_frameless = Portal((8.0, 10.0, 1.0), (0.0, 1.0), (20.0, 12.0, 1.0), angle, 3.0, 8.0, framed=False)
        install_topology(framed_env, (p_framed, p_framed.reverse()))
        install_topology(frameless_env, (p_frameless, p_frameless.reverse()))
        for _ in range(10):
            framed_env.reset()
            frameless_env.reset()
            cmd = _body_command(framed_env, forward=1.0)
            pred_framed = framed_env.probe_command(cmd)
            res_framed = framed_env.step_command(cmd)
            pred_frameless = frameless_env.probe_command(cmd)
            res_frameless = frameless_env.step_command(cmd)
            # 0.05 m inside edge x=11: framed blocks before the seam, frameless crosses cleanly.
            assert pred_framed.clipped.all()
            assert bool((res_framed.positions[-1, :, 1] < 10.0).all())
            assert not pred_frameless.clipped.any()
            assert not bool((res_frameless.contact & blocked_mask).any())
            torch.testing.assert_close(frameless_env.player.yaw, torch.full((2,), angle, device=frameless_env.torch_device), atol=2e-4, rtol=0)
            dx = 2.95 * math.cos(angle) + 0.5 * math.sin(angle)
            dy = -2.95 * math.sin(angle) + 0.5 * math.cos(angle)
            expected_pos = torch.tensor([[20.0 + dx, 12.0 + dy, 1.0]] * 2, device=frameless_env.torch_device)
            torch.testing.assert_close(res_frameless.positions[-1], expected_pos, atol=2e-4, rtol=0)
            frameless_env.render()
            assert frameless_env.frame.rgba[..., :3].max() > 0

        # A solid destination block at the mapped arrival still blocks frameless crossings.
        frameless_env.reset()
        set_player_position(frameless_env, world_indices=[0, 1], pos=(8.0, 9.5, 1.0), yaw=0.0, zero_velocity=True)
        frameless_env.edit_voxels(torch.tensor([[20, 12, z] for z in range(1, 7)], device=frameless_env.torch_device), 1)
        blocked_res = frameless_env.step_command(_body_command(frameless_env, forward=1.0))
        assert bool((blocked_res.positions[-1, :, 1] <= 10.0 + 1e-4).all())
        assert bool((frameless_env.player.yaw == 0.0).all())
        assert bool((blocked_res.contact & blocked_mask).any())

        # Stopping right on a destination-blocked frameless seam still reports clip/contact and zeros velocity.
        set_player_position(frameless_env, world_indices=[0, 1], pos=(8.0, 9.5, 1.0), yaw=0.0, zero_velocity=True)
        exact_cmd = _body_command(frameless_env, forward=0.5)
        exact_pred = frameless_env.probe_command(exact_cmd)
        exact_res = frameless_env.step_command(exact_cmd)
        assert exact_pred.clipped.all()
        assert bool((exact_res.contact & int(ContactFlag.Y_BLOCKED)).all())
        torch.testing.assert_close(frameless_env.player.vel[:, 1], torch.zeros(2, device=frameless_env.torch_device), atol=1e-5, rtol=0)
    finally:
        framed_env.close()
        frameless_env.close()


def test_frameless_edge_cases_one_way_blocked_small_torus_and_mixed_tie(execution_mode):
    from warpcraft.api import set_player_position

    blocked_mask = int(ContactFlag.X_BLOCKED | ContactFlag.Y_BLOCKED | ContactFlag.TOPOLOGY_LIMIT)

    # 1. One-way frameless portal with solid destination must never let a slide or follow-up tick pass through.
    voxels = np.zeros((28, 16, 12), np.uint8)
    voxels[:, :, 0] = 1
    voxels[3, 8, 1:7] = 1
    one_way = _world(execution_mode, voxels, SpawnPose(19.5, 8.0, 1.0))
    try:
        install_topology(one_way, (Portal((20.0, 8.0, 1.0), (1.0, 0.0), (3.0, 8.0, 1.0), 0.0, 3.0, 8.0, framed=False),))
        for _ in range(10):
            one_way.reset()
            for _step in range(3):
                res = one_way.step_command(_body_command(one_way, strafe=1.0))
                assert bool((res.positions[-1, :, 0] < 20.0).all())
                assert bool((res.contact & int(ContactFlag.X_BLOCKED)).all())
            one_way.render()
            assert one_way.frame.rgba[..., :3].max() > 0
    finally:
        one_way.close()

    # 2. Small [1, 3]x[1, 3] torus (rev_eps < 1e-5) grazing a corner within 1e-5 must cross the closer seam first.
    small_voxels = np.zeros((8, 8, 8), np.uint8)
    small_voxels[:, :, 0] = 1
    small = _world(execution_mode, small_voxels, SpawnPose(2.0, 2.000007, 1.0))
    try:
        install_topology(small, periodic_portals(x_min=1.0, x_max=3.0, y_min=1.0, y_max=3.0, z_min=1.0, z_max=6.0))
        for _ in range(10):
            small.reset()
            res = small.step_command(_body_command(small, forward=1.5, strafe=1.5))
            pos = res.positions[-1]
            assert not bool((res.contact & blocked_mask).any())
            assert bool(((pos[:, 0] >= 1.0) & (pos[:, 0] <= 3.0)).all())
            assert bool(((pos[:, 1] >= 1.0) & (pos[:, 1] <= 3.0)).all())
            torch.testing.assert_close(pos, torch.tensor([[1.5, 1.500007, 1.0]] * 2, device=small.torch_device), atol=2e-4, rtol=0)
            small.render()
            assert small.frame.rgba[..., :3].max() > 0
    finally:
        small.close()

    # 3. Mixed frameless + framed vertex tie at exact remaining distance must block instead of teleporting.
    mixed_voxels = np.zeros((28, 28, 12), np.uint8)
    mixed_voxels[:, :, 0] = 1
    mixed = _world(execution_mode, mixed_voxels, SpawnPose(9.5, 9.5, 1.0))
    try:
        p_frameless = Portal((10.0, 8.0, 1.0), (1.0, 0.0), (20.0, 8.0, 1.0), 0.0, 2.0, 8.0, framed=False)
        p_framed = Portal((8.0, 10.0, 1.0), (0.0, 1.0), (8.0, 20.0, 1.0), 0.0, 2.0, 8.0, framed=True)
        install_topology(mixed, (p_frameless, p_framed))
        for _ in range(10):
            mixed.reset()
            set_player_position(mixed, world_indices=[0, 1], pos=(9.0, 9.0, 1.0), yaw=0.0, zero_velocity=True)
            start = read_player_pose(mixed).pos
            diag = torch.tensor([[math.sqrt(0.5), math.sqrt(0.5), 0.0]] * 2, device=mixed.torch_device)
            exact_dist = math.sqrt(2.0)
            # Both straight-line sensing queries hit the mixed tie at exact remaining distance and stop at the collar.
            free = mixed.sweep_body(start, diag, exact_dist)
            probe = mixed.probe_body(start, diag, exact_dist)
            expected_collar = max(0.0, exact_dist - mixed.movement.player_half_width / math.sqrt(0.5))
            torch.testing.assert_close(free, torch.full_like(free, expected_collar), atol=2e-4, rtol=0)
            torch.testing.assert_close(probe, free, atol=2e-4, rtol=0)
            ray = mixed.raycast(start + torch.tensor([0.0, 0.0, 0.5], device=mixed.torch_device), diag, exact_dist + 0.5)
            assert ray.truncated.all()
            mixed.render()
            assert mixed.frame.rgba[..., :3].max() > 0
    finally:
        mixed.close()
