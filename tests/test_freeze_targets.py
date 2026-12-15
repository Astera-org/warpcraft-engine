from __future__ import annotations

# GPU integration test for freeze_targets and auto_reset=False.
#
# freeze_targets=True makes target collection a no-op: the kernel proximity
# check never fires (target_proximity_sq is set to -1.0 so dist_sq >= 0 is
# never <= -1.0), so targets_obtained and current_target stay constant and
# episode.reward stays 0 no matter how close the agent gets to a target.
#
# auto_reset=False is also exercised here: we run the world past
# max_episode_steps and verify the episode doesn't reset mid-rollout.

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


def _maze_state(env):
    return env.env_state


def _teleport_to_current_target(env, world_idx: int = 0) -> None:
    """Move world_idx's player directly onto its current active target."""
    maze_state = _maze_state(env)
    ct = int(maze_state.current_target[world_idx].item())
    env.player.pos[world_idx, 0] = maze_state.target_pos[world_idx, ct, 0]
    env.player.pos[world_idx, 1] = maze_state.target_pos[world_idx, ct, 1]
    env.player.vel[world_idx].zero_()


def test_freeze_targets_blocks_collection(tmp_path):
    """With freeze_targets=True the kernel must never collect a target."""
    from warpcraft.env.new_memory_maze import create_new_memory_maze

    bank_path = tmp_path / "bank.npz"
    _make_bank(bank_path)

    env = create_new_memory_maze(
        bank_path=str(bank_path),
        num_worlds=2,
        render_width=64,
        render_height=64,
        exec_mode=1,
        auto_reset=False,
        freeze_targets=True,
    )
    try:
        # Step once to settle, then record baseline state for both worlds.
        env.step()
        maze_state = _maze_state(env)
        ct0_before = int(maze_state.current_target[0].item())
        ct1_before = int(maze_state.current_target[1].item())
        obtained0_before = int(maze_state.targets_obtained[0].item())
        obtained1_before = int(maze_state.targets_obtained[1].item())

        # Teleport both agents directly onto their active targets and step.
        for world_idx in range(2):
            _teleport_to_current_target(env, world_idx)
        env.step()

        # With freeze_targets=True nothing must change.
        assert int(maze_state.current_target[0].item()) == ct0_before, (
            "current_target must not advance when freeze_targets=True"
        )
        assert int(maze_state.current_target[1].item()) == ct1_before, (
            "current_target must not advance when freeze_targets=True (world 1)"
        )
        assert int(maze_state.targets_obtained[0].item()) == obtained0_before, (
            "targets_obtained must not increment when freeze_targets=True"
        )
        assert int(maze_state.targets_obtained[1].item()) == obtained1_before, (
            "targets_obtained must not increment when freeze_targets=True (world 1)"
        )
        assert float(env.episode.reward[0].item()) == 0.0, (
            "reward must be 0.0 when freeze_targets=True"
        )
        assert float(env.episode.reward[1].item()) == 0.0, (
            "reward must be 0.0 when freeze_targets=True (world 1)"
        )

        # Repeat: step several more times to confirm no delayed collection.
        for _ in range(5):
            for world_idx in range(2):
                _teleport_to_current_target(env, world_idx)
            env.step()
        assert int(maze_state.targets_obtained[0].item()) == obtained0_before
        assert int(maze_state.targets_obtained[1].item()) == obtained1_before
        assert float(env.episode.reward[0].item()) == 0.0
        assert float(env.episode.reward[1].item()) == 0.0
    finally:
        env.close()


def test_unfreeze_targets_still_collects(tmp_path):
    """Control: freeze_targets=False (default) must still collect targets."""
    from warpcraft.env.new_memory_maze import create_new_memory_maze

    bank_path = tmp_path / "bank.npz"
    _make_bank(bank_path)

    env = create_new_memory_maze(
        bank_path=str(bank_path),
        num_worlds=1,
        render_width=64,
        render_height=64,
        exec_mode=1,
        auto_reset=False,
        freeze_targets=False,
    )
    try:
        env.step()
        _teleport_to_current_target(env, 0)
        env.step()
        assert float(env.episode.reward[0].item()) == 1.0, (
            "reward must be 1.0 when freeze_targets=False and player is on target"
        )
        assert int(_maze_state(env).targets_obtained[0].item()) == 1, (
            "targets_obtained must be 1 after one collection with freeze_targets=False"
        )
    finally:
        env.close()


def test_auto_reset_false_runs_past_episode_budget(tmp_path):
    """With auto_reset=False the world must NOT reset when max_episode_steps elapses.

    We set step_count to one step before the limit, run two more steps, and
    verify that the episode did not reset (layout_seed stays the same, and
    episode_index stays the same).
    """
    from warpcraft.env.new_memory_maze import create_new_memory_maze

    bank_path = tmp_path / "bank.npz"
    _make_bank(bank_path)

    env = create_new_memory_maze(
        bank_path=str(bank_path),
        num_worlds=1,
        render_width=64,
        render_height=64,
        exec_mode=1,
        auto_reset=False,
        freeze_targets=True,
    )
    try:
        env.step()
        maze_state = _maze_state(env)
        layout_seed_before = int(maze_state.layout_seed[0].item())
        episode_index_before = int(maze_state.episode_index[0].item())

        # Jump step_count to the last frame before the limit fires.
        env.player.step_count[0] = env.max_episode_steps - 1

        # One more step: triggers done=1, time_limit=1.
        env.step()
        assert int(env.episode.done[0].item()) == 1, (
            "done must be set after max_episode_steps with auto_reset=False"
        )

        # Another step: with auto_reset=False the world must NOT reset.
        env.step()
        layout_seed_after = int(maze_state.layout_seed[0].item())
        episode_index_after = int(maze_state.episode_index[0].item())
        assert layout_seed_after == layout_seed_before, (
            "auto_reset=False: layout_seed must not change — world should not reset"
        )
        assert episode_index_after == episode_index_before, (
            "auto_reset=False: episode_index must not advance — world should not reset"
        )
    finally:
        env.close()
