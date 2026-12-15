from __future__ import annotations

# CPU test for shuffle_targets in build_memory_maze_episode.
#
# By default the episode shuffles the layout's target cells before assigning
# colors (slot k -> target color k), so a cell's color varies with the seed.
# shuffle_targets=False keeps the grid's raster target order, giving each cell a
# fixed color across resets — required for a deterministic single-layout eval
# where an external top-down view must color cells the same way the 3D render does.
#
# build_memory_maze_episode is pure numpy (no Warp/CUDA), so this runs on CPU CI.

import numpy as np

from warpcraft.env.new_memory_maze.bank import load_memory_maze_bank, save_memory_maze_bank
from warpcraft.env.new_memory_maze.env import build_memory_maze_episode


def _one_layout_bank(path) -> None:
    from warpcraft.utils.generate_new_memory_maze_bank import build_bank_array
    layouts = build_bank_array(1, seed=7, maze_size=9, n_targets=3)  # single layout
    save_memory_maze_bank(str(path), layouts)


def test_shuffle_targets_false_keeps_raster_order(tmp_path):
    bank_path = tmp_path / "bank.npz"
    _one_layout_bank(bank_path)
    bank = load_memory_maze_bank(bank_path)
    raster = bank.entries[0].target_cells  # np.where order (row-major)

    ep = build_memory_maze_episode(bank, world_seed=42, episode_counter=0, shuffle_targets=False)
    assert ep.active_target_cells == tuple(raster)


def test_shuffle_targets_true_is_a_permutation_of_the_same_cells(tmp_path):
    bank_path = tmp_path / "bank.npz"
    _one_layout_bank(bank_path)
    bank = load_memory_maze_bank(bank_path)

    shuf = build_memory_maze_episode(bank, world_seed=42, episode_counter=0, shuffle_targets=True)
    raster = build_memory_maze_episode(bank, world_seed=42, episode_counter=0, shuffle_targets=False)
    # Default shuffles a permutation of the same target set (no cell added/dropped).
    assert sorted(shuf.active_target_cells) == sorted(raster.active_target_cells)
