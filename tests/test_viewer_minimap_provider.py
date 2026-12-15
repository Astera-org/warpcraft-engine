from __future__ import annotations

# Custom worlds publish their minimap through the same real viewer session
# that steps and renders them. No browser or remote transport is needed to
# verify that an alternate provider survives ticks and episode resets.
import torch

from warpcraft.api import read_player_pose
from warpcraft.env.escape_room import create_escape_room
from warpcraft.utils.viewer_minimap import MinimapSnapshot
from warpcraft.utils.web_viewer import ViewerRuntime


def test_custom_minimap_provider_survives_real_viewer_ticks_and_reset(execution_mode):
    env = create_escape_room(num_worlds=1, exec_mode=execution_mode,
        auto_reset=False, render_width=16, render_height=16)
    revisions = []

    def minimap(environment, last_revision):
        pose = read_player_pose(environment)
        revisions.append(last_revision)
        return MinimapSnapshot({
            'seed': 7, 'agent': {'x': float(pose.pos[0, 0]), 'y': float(pose.pos[0, 1]),
                                'yaw': float(pose.yaw[0])}}, 7)

    runtime = ViewerRuntime(env, env.episode.action, env.episode.reset,
                            client_lock=None, minimap_provider=minimap)
    try:
        for _ in range(10):
            runtime.step({'move_forward': True})
            snapshot = runtime.minimap_snapshot
            assert snapshot.revision == 7
            assert snapshot.state['agent']['y'] == float(read_player_pose(env).pos[0, 1])
            assert env.frame.rgba[..., :3].max() > 0
        assert revisions[0] == -1 and all(value == 7 for value in revisions[1:])
        runtime.reset()
        runtime.step({'move_forward': True})
        assert revisions[-1] == -1
        assert runtime.minimap_snapshot.revision == 7
        assert torch.isfinite(env.frame.depth).all()
    finally:
        env.close()
