from __future__ import annotations

# A collector starts an episode at an authored pose and keeps its noise
# identity when moving that episode to another world slot. Exercise the real
# movement/render/reset pipeline, including preservation of unrelated worlds.
import numpy as np
import pytest
import torch

from warpcraft.api import (
    ActionChannel, LocomotionAction, MovementConfig, PlayerPose, ResetState,
    SourceWorld, create_world, read_player_pose,
)


def test_selected_reset_applies_authored_pose_and_noise_identity(execution_mode):
    voxels = np.zeros((32, 32, 16), dtype=np.uint8)
    voxels[:, :, :2] = 1
    env = create_world(source_world=SourceWorld(voxels), world_shape=voxels.shape,
        num_worlds=2, exec_mode=execution_mode, auto_reset=False,
        movement=MovementConfig(move_noise_enabled=True, move_noise_min=.9,
                                move_noise_max=1.1, noise_seed=17),
        render_width=16, render_height=16)
    try:
        env.episode.action[:, ActionChannel.LOCOMOTION] = LocomotionAction.FORWARD
        for _ in range(3):
            env.step()
        env.render()
        state = ResetState(PlayerPose(
            pos=torch.tensor([[8.5, 8.5, 2.]], device=env.torch_device),
            yaw=torch.zeros(1, device=env.torch_device),
            pitch=torch.zeros(1, device=env.torch_device)),
            noise_identity=torch.tensor([97], dtype=torch.int32, device=env.torch_device))
        trajectories = []
        for _ in range(10):
            env.reset([0], state=state)
            assert torch.equal(read_player_pose(env, world_indices=[0]).pos, state.pose.pos)
            assert env.player.noise_identity[0] == 97
            assert env.player.step_count[0] == 0
            start = read_player_pose(env, world_indices=[0]).pos
            env.step()
            env.render()
            trajectories.append(read_player_pose(env, world_indices=[0]).pos - start)
        assert all(torch.equal(trajectories[0], value) for value in trajectories)
        assert trajectories[0][0, 1] > 0
        # An authored reset touches only its selection, even after both worlds
        # have produced real frames and transitions.
        peer = read_player_pose(env, world_indices=[1])
        peer_tick = env.player.step_count[1].clone()
        env.reset([0], state=state)
        assert torch.equal(read_player_pose(env, world_indices=[1]).pos, peer.pos)
        assert torch.equal(env.player.step_count[1], peer_tick)
        assert env.frame.rgba[..., :3].max() > 0
        invalid = ResetState(state.pose, state.noise_identity.float())
        before = read_player_pose(env).pos
        with pytest.raises(ValueError, match='int32'):
            env.reset([0], state=invalid)
        assert torch.equal(read_player_pose(env).pos, before)
        duplicate = ResetState(PlayerPose(state.pose.pos.expand(2, 3), state.pose.yaw.expand(2),
                                          state.pose.pitch.expand(2)), state.noise_identity.expand(2))
        with pytest.raises(ValueError, match='distinct'):
            env.reset([0, 0], state=duplicate)
        assert torch.equal(read_player_pose(env).pos, before)
    finally:
        env.close()
