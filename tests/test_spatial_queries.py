from __future__ import annotations

# Sensors must see the same live edits/material rules as movement and remain
# read-only. In particular, an auto-step-aware probe can pass a half slab while
# a pure body sweep correctly stops at it.
import numpy as np
import pytest
import torch

from warpcraft.api import (
    BodyCommand, MovementConfig, RayMask, SourceWorld, SpawnPose,
    build_default_material_tables, create_world, read_player_pose, set_block_nodebox,
    install_topology, periodic_portals,
)


@pytest.mark.parametrize("with_topology", [False, True], ids=["ordinary", "periodic"])
def test_rays_and_body_probes_follow_live_geometry_without_advancing_state(execution_mode, with_topology):
    slab = 203
    voxels = np.zeros((16, 16, 12), dtype=np.uint8)
    voxels[:, :, 0] = 1
    voxels[2:14, 6, 1] = slab
    voxels[:, 9, 1:5] = 1
    materials = build_default_material_tables()
    set_block_nodebox(materials, slab, (0., 0., 0.), (1., 1., .5))
    materials.collision_solid[slab] = 1
    env = create_world(source_world=SourceWorld(voxels, spawn=SpawnPose(4.5, 3.5, 1.)),
        world_shape=voxels.shape, material_tables=materials, num_worlds=2,
        exec_mode=execution_mode, auto_reset=False, render_width=16, render_height=16,
        movement=MovementConfig(swept_collision=True, auto_step_height=1., move_speed=60.))
    try:
        if with_topology:
            install_topology(env, periodic_portals(x_min=1., x_max=15., y_min=1., y_max=15., z_min=1., z_max=11.))
        env.step()
        env.render()
        pose = read_player_pose(env)
        direction = torch.tensor([[0., 1., 0.], [0., 1., 0.]], device=env.torch_device)
        before_pos = env.player.pos.clone()
        before_ticks = env.player.command.native_ticks.clone()
        for _ in range(10):
            box = env.sweep_body(pose.pos, direction, 7.)
            probe = env.probe_body(pose.pos, direction, 7.)
            torch.testing.assert_close(box, torch.full_like(box, 6. - 3.5 - env.movement.player_half_width), atol=2e-5, rtol=0)
            torch.testing.assert_close(probe, torch.full_like(probe, 9. - 3.5 - env.movement.player_half_width), atol=2e-4, rtol=0)
        assert torch.equal(before_pos, env.player.pos)
        assert torch.equal(before_ticks, env.player.command.native_ticks)
        slots = [1, 0, 1]
        origins = torch.tensor([[4.5, 3.5, 1.25]] * 3, device=env.torch_device)
        headings = direction[[1, 0, 1]]
        hit = env.raycast(origins, headings, 7., world_indices=slots)
        assert hit.valid.all() and hit.block.tolist() == [slab, slab, slab]
        torch.testing.assert_close(hit.distance, torch.full_like(hit.distance, 2.5), atol=1e-5, rtol=0)
        assert hit.normal.tolist() == [[0., -1., 0.]] * 3
        env.update_materials([slab], collision_solid=0)
        physical = env.raycast(origins, headings, 7., world_indices=slots)
        visible = env.raycast(origins, headings, 7., world_indices=slots, mask=RayMask.VISIBLE)
        assert physical.block.tolist() == [1, 1, 1]
        assert visible.block.tolist() == [slab, slab, slab]
        env.update_materials([slab], collision_solid=1)
        env.edit_voxels([[4, 6, 1]], [0], world_indices=[0])
        edited = env.raycast(origins, headings, 7., world_indices=slots)
        assert edited.block.tolist() == [slab, 1, slab]
        env.reset([0])
        assert env.raycast(origins, headings, 7., world_indices=slots).block.tolist() == [slab] * 3
        zeros = torch.zeros(2, device=env.torch_device)
        env.step_command(BodyCommand(torch.ones_like(zeros), zeros, zeros, zeros), ticks=2)
        env.render()
        assert env.frame.rgba[..., :3].max() > 0
        for _ in range(10):
            env.reset()
            short = BodyCommand(torch.full_like(zeros, 3.), zeros, zeros, zeros)
            predicted = env.probe_command(short, ticks=30)
            assert not predicted.clipped.any()
            env.step_command(short, ticks=30)
            torch.testing.assert_close(env.player.pos, predicted.pose.pos, atol=2e-5, rtol=0)
            env.reset()
            env.step_command(BodyCommand(torch.full_like(zeros, 10.), zeros, zeros, zeros), ticks=100)
            env.render()
            torch.testing.assert_close(env.player.pos[:, 1], torch.full_like(zeros, 9. - env.movement.player_half_width), atol=2e-4, rtol=0)
    finally:
        env.close()


def test_a_ray_with_a_subnormal_direction_component_hits_like_an_axis_aligned_one(execution_mode):
    # The DDA treated only an exact zero component as "never crosses this
    # axis"; a subnormal one made the crossing distance infinite and the
    # branchless step update 0 * inf = NaN.
    voxels = np.zeros((16, 16, 12), dtype=np.uint8)
    voxels[:, :, 0] = 1
    voxels[:, 9, 1:5] = 1
    env = create_world(source_world=SourceWorld(voxels, spawn=SpawnPose(4.5, 3.5, 1.)),
        world_shape=voxels.shape, num_worlds=1, exec_mode=execution_mode, auto_reset=False,
        render_width=8, render_height=8)
    try:
        tiny = float(np.float32(1.0e-40))
        assert 0.0 < tiny < float(np.finfo(np.float32).tiny)
        origins = torch.tensor([[4.5, 3.5, 2.5]] * 3, device=env.torch_device)
        directions = torch.tensor([[0., 1., 0.], [tiny, 1., 0.], [-tiny, 1., tiny]], device=env.torch_device)
        hit = env.raycast(origins, directions, 10., world_indices=[0, 0, 0])
        assert hit.valid.all() and hit.block.tolist() == [1, 1, 1]
        assert torch.isfinite(hit.distance).all()
        torch.testing.assert_close(hit.distance, torch.full_like(hit.distance, 5.5), atol=1e-5, rtol=0)
        assert hit.normal.tolist() == [[0., -1., 0.]] * 3
    finally:
        env.close()


def test_breaking_reaches_a_nodebox_only_within_the_interaction_distance(execution_mode):
    # The ray enters the plate's cell at 4.3, within the 4.5 reach, but the
    # plate fills only the cell's far tenth, 5.2 away. The interaction ray
    # took any nodebox hit in a reached cell and broke it out of reach.
    far_plate, near_plate = 121, 122
    voxels = np.zeros((16, 24, 8), dtype=np.uint8)
    voxels[:, :, 0] = 1
    voxels[4, 13, 2] = far_plate
    materials = build_default_material_tables()
    set_block_nodebox(materials, far_plate, (0., .9, 0.), (1., 1., 1.))
    set_block_nodebox(materials, near_plate, (0., 0., 0.), (1., .1, 1.))
    env = create_world(source_world=SourceWorld(voxels, spawn=SpawnPose(4.5, 8.7, 1.)),
        world_shape=voxels.shape, material_tables=materials, num_worlds=1, exec_mode=execution_mode,
        auto_reset=False, render_width=8, render_height=8, movement=MovementConfig(max_interact_distance=4.5))
    try:
        env.step()
        env.player.yaw.zero_()
        env.player.pitch.zero_()

        def break_ahead():
            env.episode.action.zero_()
            env.episode.action[0, 2] = 1  # InteractAction.BREAK_BLOCK
            env.step()
            env.episode.action.zero_()
            return int(env.world.voxels[0, 4, 13, 2])

        assert break_ahead() == far_plate
        env.edit_voxels([[4, 13, 2]], [near_plate], world_indices=[0])
        assert break_ahead() == 0
    finally:
        env.close()
