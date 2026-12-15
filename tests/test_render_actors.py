from __future__ import annotations

# Render-only geometry shares depth with voxels while leaving agent state and
# first-person images intact, even for repeated views of one live world.
import numpy as np
from dataclasses import replace
import pytest
import torch

from warpcraft.api import (CameraPoses, LightingMode, MovementConfig, RenderActors,
                          RenderMesh, SourceWorld, SpawnPose, create_world, render_actors)


def test_render_only_meshes_depth_test_owned_views_without_mutating_simulation(execution_mode):
    voxels = np.zeros((16, 16, 12), np.uint8)
    voxels[:, :, 0] = 1
    voxels[:, 8, 1:8] = 1
    env = create_world(source_world=SourceWorld(voxels, spawn=SpawnPose(4.5, 3.5, 1.)),
        world_shape=voxels.shape, num_worlds=2, exec_mode=execution_mode, auto_reset=False,
        render_width=32, render_height=32, movement=MovementConfig(), lighting_mode=LightingMode.UNLIT)
    try:
        vertices = np.array([[[-1., 0., 0.], [1., 0., 0.], [1., 0., 3.]],
                             [[-1., 0., 0.], [1., 0., 3.], [-1., 0., 3.]]], np.float32)
        mesh = RenderMesh(env, vertices, np.zeros((2, 3, 2), np.float32),
                          np.array([[[239, 17, 53, 255]]], np.uint8))
        device = env.torch_device
        cameras = CameraPoses(torch.tensor([[4.5, 3.5, 2.5]] * 3, device=device),
                             torch.zeros(3, device=device), torch.zeros(3, device=device))
        indices = torch.tensor([0, 1, 0], device=device)
        positions = torch.tensor([[4.5, 6., 1.], [4.5, 10., 1.]], device=device)
        actors = RenderActors(mesh, positions, torch.zeros(2, device=device), torch.arange(2, device=device))
        for _ in range(10):
            env.step()
            env.render()
            player = env.player.pos.clone()
            fpv = env.frame.rgba.clone()
            frames = env.render_camera_frames(cameras, indices)
            base_rgba, base_depth = frames.rgba.clone(), frames.depth.clone()
            with pytest.raises(ValueError, match="camera frames"):
                render_actors(env, replace(frames, depth=frames.depth[:, :, :1]), actors)
            assert torch.equal(frames.rgba, base_rgba)
            render_actors(env, frames, actors, lighting_mode=LightingMode.UNLIT)
            assert torch.equal(frames.rgba[0], frames.rgba[2])
            assert torch.equal(frames.rgba[1], base_rgba[1])  # actor hidden behind the wall
            assert torch.equal(frames.depth[1], base_depth[1])
            assert bool((frames.depth[0] < base_depth[0]).any())
            assert frames.rgba[0, 16, 16, :3].tolist() == [239, 17, 53]
            assert torch.equal(env.player.pos, player)
            assert torch.equal(env.frame.rgba, fpv)
            positions[0, 0] += .01  # update presentation state on device
    finally:
        env.close()
