from __future__ import annotations

# Offline bank of pre-generated maze layouts shipped as a .npz asset.
from functools import lru_cache

import numpy as np

from warpcraft.resources import ResourceId
from warpcraft.env.maze.bank_records import MemoryMazeBankEntry
from warpcraft.env.maze.bank_records import MemoryMazeBank as MemoryMazeBankVariant

VALID_MEMORY_MAZE_SIZES = (9, 11, 13, 15)
MEMORY_MAZE_BANK_RESOURCE = ResourceId("warpcraft.env.memory_maze", "bank.npz")

def _grid_lines_from_codes(grid_codes: np.ndarray) -> tuple[str, ...]:
    # Decode the stored integer character codes back into the original readable
    # grid strings.
    return tuple("".join(chr(int(ch)) for ch in row) for row in grid_codes)


def _cell_tuple_array(cells: np.ndarray, count: int) -> tuple[tuple[int, int], ...]:
    # Convert the fixed-width stored cell array into only the live `(row, col)`
    # cells for this entry.
    return tuple((int(cells[idx, 0]), int(cells[idx, 1])) for idx in range(int(count)))


def _variant_from_npz(bank_npz: np.lib.npyio.NpzFile, maze_size: int) -> MemoryMazeBankVariant:
    # Decode all stored layouts for one maze size into typed Python objects.
    key_prefix = f"size{int(maze_size)}"
    seeds = bank_npz[f"{key_prefix}_seeds"]
    grid_codes = bank_npz[f"{key_prefix}_grid_codes"]
    spawn_counts = bank_npz[f"{key_prefix}_spawn_counts"]
    spawn_cells = bank_npz[f"{key_prefix}_spawn_cells"]
    target_counts = bank_npz[f"{key_prefix}_target_counts"]
    target_cells = bank_npz[f"{key_prefix}_target_cells"]

    entries: list[MemoryMazeBankEntry] = []
    for entry_idx in range(int(seeds.shape[0])):
        entries.append(
            MemoryMazeBankEntry(
                maze_seed=int(seeds[entry_idx]),
                grid_lines=_grid_lines_from_codes(grid_codes[entry_idx]),
                spawn_cells=_cell_tuple_array(spawn_cells[entry_idx], int(spawn_counts[entry_idx])),
                target_cells=_cell_tuple_array(target_cells[entry_idx], int(target_counts[entry_idx])),
            )
        )

    return MemoryMazeBankVariant(maze_size=int(maze_size), entries=tuple(entries))


@lru_cache(maxsize=1)
def load_memory_maze_bank() -> dict[int, MemoryMazeBankVariant]:
    # Load and decode the whole bank once per process.
    #
    # Resets and tests can then reuse the decoded entries without repeatedly
    # touching disk.
    with MEMORY_MAZE_BANK_RESOURCE.open_binary() as resource_file, np.load(resource_file, allow_pickle=False) as bank_npz:
        return {
            int(maze_size): _variant_from_npz(bank_npz, int(maze_size))
            for maze_size in VALID_MEMORY_MAZE_SIZES
        }


def choose_bank_variant(maze_size: int) -> MemoryMazeBankVariant:
    # Fetch the stored layout family for one maze size.
    #
    # This is the first lookup step for memory-maze episode generation: map a
    # requested maze size onto the pre-generated layouts shipped with the repo.
    try:
        return load_memory_maze_bank()[int(maze_size)]
    except KeyError as exc:
        raise ValueError(f"unsupported memory maze size: {maze_size}") from exc


def compute_bank_entry_index(maze_size: int, world_seed: int, episode_counter: int) -> int:
    # Deterministically choose which stored layout this world and episode should
    # use.
    #
    # The goal is variety without randomness drift: the same inputs should
    # always pick the same bank entry.
    variant = choose_bank_variant(maze_size)
    return int(
        (
            (int(world_seed) % variant.count)
            + int(episode_counter) * 977
            + int(maze_size) * 37
        )
        % variant.count
    )


def select_memory_maze_bank_entry(
    maze_size: int,
    world_seed: int,
    episode_counter: int,
) -> tuple[int, MemoryMazeBankEntry]:
    # Return both the chosen stored-layout index and the corresponding entry.
    #
    # Episode generation uses both values: the entry for its actual layout data
    # and the index when tests or debug code need to prove which bank slot was
    # selected.
    variant = choose_bank_variant(maze_size)
    entry_index = compute_bank_entry_index(maze_size, world_seed, episode_counter)
    return entry_index, variant.entries[entry_index]


__all__ = [
    "MemoryMazeBankEntry",
    "MemoryMazeBankVariant",
    "load_memory_maze_bank",
    "compute_bank_entry_index",
    "choose_bank_variant",
    "select_memory_maze_bank_entry",
]
