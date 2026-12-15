from __future__ import annotations

# Offline bank of pre-generated maze layouts shipped as a .npz asset.
from functools import lru_cache
from pathlib import Path

import numpy as np

from warpcraft.env.maze.bank_records import MemoryMazeBank, MemoryMazeBankEntry

# Bump this whenever the on-disk bank encoding or palette meaning changes so that
# stale banks (generated before the change) are rejected on load instead of
# silently rendering with the wrong colors.
BANK_VERSION = 2


def save_memory_maze_bank(path, layouts: np.ndarray) -> None:
    np.savez_compressed(
        str(path),
        layouts=np.asarray(layouts, dtype=np.uint8),
        bank_version=np.asarray(BANK_VERSION, dtype=np.int64),
    )


@lru_cache(maxsize=4)
def load_memory_maze_bank(path: Path) -> MemoryMazeBank:
    # Load a bank stored as a single `layouts` array of shape [N, G, G] uint8.
    #
    # Each cell holds an ASCII code:
    #   letter 'a'-'t' = wall whose palette index is (ord(ch) - ord('a'))
    #   ord('G')       = target cell
    #   ord(' ')       = floor / spawn candidate
    #
    # maze_size, n_targets, and spawn positions are all derived from the array
    # contents — no separate seed, spawn, or target arrays needed.
    if not path.exists():
        raise RuntimeError(f"memory maze bank asset is missing at {path}.")
    with np.load(path, allow_pickle=False) as f:
        stored_version = int(f["bank_version"]) if "bank_version" in f else None
        if stored_version != BANK_VERSION:
            found = "unversioned (pre-v2)" if stored_version is None else f"v{stored_version}"
            raise RuntimeError(
                f"memory maze bank at {path} is {found}, but this build expects "
                f"bank format v{BANK_VERSION}. Regenerate it with:\n"
                f"  uv run python warpcraft/utils/generate_new_memory_maze_bank.py "
                f"--output {path}"
            )
        layouts = f["layouts"]  # [N, grid_side, grid_side] uint8
    n_layouts, grid_side, _ = layouts.shape
    maze_size = grid_side - 2
    g_code = np.uint8(ord("G"))
    space_code = np.uint8(ord(" "))
    entries: list[MemoryMazeBankEntry] = []
    for i in range(n_layouts):
        grid = layouts[i]
        # target_cells: all cells containing 'G'
        rows_t, cols_t = np.where(grid == g_code)
        target_cells = tuple(
            (int(r), int(c)) for r, c in zip(rows_t, cols_t)
        )
        # spawn_cells: all floor cells (space, not G)
        rows_s, cols_s = np.where(grid == space_code)
        spawn_cells = tuple(
            (int(r), int(c)) for r, c in zip(rows_s, cols_s)
        )
        # grid_lines: replace G with space so wall-stamping ignores target slots
        wall_grid = grid.copy()
        wall_grid[wall_grid == g_code] = space_code
        grid_lines = tuple(
            "".join(chr(int(c)) for c in row) for row in wall_grid
        )
        entries.append(MemoryMazeBankEntry(
            maze_seed=i,
            grid_lines=grid_lines,
            spawn_cells=spawn_cells,
            target_cells=target_cells,
        ))
    return MemoryMazeBank(maze_size=maze_size, entries=tuple(entries))


def select_variant_bank_entry(
    maze_bank: MemoryMazeBank,
    world_seed: int,
    episode_counter: int,
) -> tuple[int, MemoryMazeBankEntry]:
    # Deterministically choose which stored layout this world and episode should
    # use, then return both the index and the entry.
    entry_index = int(
        (
            (int(world_seed) % maze_bank.count)
            + int(episode_counter) * 977
            + int(maze_bank.maze_size) * 37
        )
        % maze_bank.count
    )
    return entry_index, maze_bank.entries[entry_index]


__all__ = [
    "BANK_VERSION",
    "MemoryMazeBankEntry",
    "MemoryMazeBank",
    "save_memory_maze_bank",
    "load_memory_maze_bank",
    "select_variant_bank_entry",
]
