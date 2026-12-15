from __future__ import annotations

# GPU integration test for shared_episode=True.
#
# With shared_episode=True every world slot in a batched env receives the same
# episode (same maze layout, targets, and spawn position) instead of
# world-idx-dependent shuffles.  This is required for deterministic data
# collection: at an identical pose, every world must render BYTE-IDENTICAL
# frames, regardless of the world slot or the number of worlds in the batch.

import numpy as np
import pytest
import warp as wp

pytestmark = pytest.mark.skipif(
    not wp.is_cuda_available(),
    reason="requires CUDA warp runtime (exec_mode=1)",
)


def _make_bank(path) -> None:
    from warpcraft.utils.generate_new_memory_maze_bank import build_bank_array
    from warpcraft.env.new_memory_maze.bank import save_memory_maze_bank

    layouts = build_bank_array(16, seed=42, maze_size=9, n_targets=3)
    save_memory_maze_bank(str(path), layouts)


def test_shared_episode_identical_frames_across_worlds(tmp_path):
    """With shared_episode=True, num_worlds=4 renders BYTE-IDENTICAL frames
    across all world slots when placed at the same pose.

    This guarantees that batched data collection (worlds_per_batch > 1) sees
    the same benchmark maze in every slot — the frames collected from world 0
    and world 3 must be byte-identical when the poses are identical.
    """
    import torch
    from warpcraft.engine.contracts import RenderDirtyState
    from warpcraft.engine.runtime_api import render_world
    from warpcraft.env.new_memory_maze import create_new_memory_maze

    bank_path = tmp_path / "bank.npz"
    _make_bank(bank_path)

    num_worlds = 4
    env = create_new_memory_maze(
        bank_path=str(bank_path),
        num_worlds=num_worlds,
        render_width=64,
        render_height=64,
        exec_mode=1,
        auto_reset=False,
        freeze_targets=True,
        shared_episode=True,
    )
    try:
        dev = env.torch_device

        # Place all worlds at the same fixed position and yaw.
        fixed_pos = torch.tensor([[10.0, 10.0, 8.0]] * num_worlds, dtype=torch.float32, device=dev)
        fixed_yaw = torch.tensor([0.5] * num_worlds, dtype=torch.float32, device=dev)
        indices = torch.arange(num_worlds, dtype=torch.long, device=dev)

        env.player.pos[:num_worlds] = fixed_pos
        env.player.yaw[:num_worlds] = fixed_yaw
        env.episode.render_dirty.index_fill_(0, indices, int(RenderDirtyState.VISUALS_INVALIDATED))
        render_world(env, force=True)

        # Pull RGBA frames to CPU for comparison.
        frames_rgba = env.frame.rgba[:num_worlds].cpu().numpy()  # (num_worlds, H, W, 4)
        frames_rgb = frames_rgba[:, :, :, :3]  # drop alpha

        # All worlds must render byte-identical frames.
        for w in range(1, num_worlds):
            assert np.array_equal(frames_rgb[0], frames_rgb[w]), (
                f"shared_episode=True: frames differ between world 0 and world {w}; "
                f"num_different_pixels={np.sum(frames_rgb[0] != frames_rgb[w]) // 3}"
            )
    finally:
        env.close()
