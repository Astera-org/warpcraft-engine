#!/usr/bin/env python3
from __future__ import annotations

# Generate the offline Memory Maze bank from the MuJoCo/labmaze oracle.
#
# Output format:
#   warpcraft/env/memory_maze/bank.npz (default output and packaged runtime bank)
#       size{N}_seeds         [count]
#       size{N}_grid_codes    [count, grid_side, grid_side]
#       size{N}_spawn_counts  [count]
#       size{N}_spawn_cells   [count, max_spawns, 2]
#       size{N}_target_counts [count]
#       size{N}_target_cells  [count, max_targets, 2]
#
# Runtime only reads this asset. The oracle remains test/build-time only.
# Run: uv run --extra memory-maze-gen python -m warpcraft.utils.generate_memory_maze_bank
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from warpcraft.env.memory_maze import VALID_MEMORY_MAZE_SIZES, VARIANTS
from warpcraft.env.memory_maze.bank import MEMORY_MAZE_BANK_RESOURCE
from warpcraft.env.memory_maze.oracle import ensure_memory_maze_oracle_available, load_memory_maze_oracle_layouts


DEFAULT_LAYOUTS_PER_SIZE = 1024
DEFAULT_BATCH_SIZE = 128


def candidate_seed(maze_size: int, ordinal: int) -> int:
    base = 0x9E3779B1 * (int(maze_size) + 17)
    step = 0x85EBCA77
    return int((base + int(ordinal) * step) & 0x7FFFFFFF)


def encode_grid(grid_lines: tuple[str, ...]) -> np.ndarray:
    return np.asarray([[ord(ch) for ch in line] for line in grid_lines], dtype=np.uint8)


def encode_cells(cells: tuple[tuple[int, int], ...], width: int) -> np.ndarray:
    encoded = np.full((width, 2), -1, dtype=np.int16)
    for idx, (row, col) in enumerate(cells):
        encoded[idx, 0] = int(row)
        encoded[idx, 1] = int(col)
    return encoded


def build_variant_arrays(
    maze_size: int,
    *,
    layouts_per_size: int,
    batch_size: int,
) -> dict[str, np.ndarray]:
    variant = VARIANTS[int(maze_size)]
    accepted_seeds: list[int] = []
    accepted_layouts = []
    candidate_ordinal = 0

    while len(accepted_seeds) < layouts_per_size:
        seeds = tuple(
            candidate_seed(maze_size, ordinal)
            for ordinal in range(candidate_ordinal, candidate_ordinal + batch_size)
        )
        layouts = load_memory_maze_oracle_layouts(
            maze_size,
            seeds,
            variant.max_rooms,
            variant.room_min_size,
            variant.room_max_size,
        )
        for seed in seeds:
            layout = layouts[seed]
            if layout.spawn_cells and len(layout.target_cells) >= variant.n_targets:
                accepted_seeds.append(int(seed))
                accepted_layouts.append(layout)
                if len(accepted_seeds) >= layouts_per_size:
                    break
        candidate_ordinal += batch_size

    max_spawns = max(len(layout.spawn_cells) for layout in accepted_layouts)
    max_targets = max(len(layout.target_cells) for layout in accepted_layouts)
    grid_side = variant.grid_side

    seed_arr = np.asarray(accepted_seeds, dtype=np.int32)
    grid_arr = np.zeros((layouts_per_size, grid_side, grid_side), dtype=np.uint8)
    spawn_counts = np.zeros((layouts_per_size,), dtype=np.int16)
    spawn_cells = np.full((layouts_per_size, max_spawns, 2), -1, dtype=np.int16)
    target_counts = np.zeros((layouts_per_size,), dtype=np.int16)
    target_cells = np.full((layouts_per_size, max_targets, 2), -1, dtype=np.int16)

    for entry_idx, layout in enumerate(accepted_layouts):
        grid_arr[entry_idx] = encode_grid(layout.grid_lines)
        spawn_counts[entry_idx] = len(layout.spawn_cells)
        spawn_cells[entry_idx] = encode_cells(layout.spawn_cells, max_spawns)
        target_counts[entry_idx] = len(layout.target_cells)
        target_cells[entry_idx] = encode_cells(layout.target_cells, max_targets)

    prefix = f"size{int(maze_size)}"
    return {
        f"{prefix}_seeds": seed_arr,
        f"{prefix}_grid_codes": grid_arr,
        f"{prefix}_spawn_counts": spawn_counts,
        f"{prefix}_spawn_cells": spawn_cells,
        f"{prefix}_target_counts": target_counts,
        f"{prefix}_target_cells": target_cells,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / Path(*MEMORY_MAZE_BANK_RESOURCE.anchor.split(".")) / MEMORY_MAZE_BANK_RESOURCE.relative_path,
    )
    parser.add_argument(
        "--layouts-per-size",
        type=int,
        default=DEFAULT_LAYOUTS_PER_SIZE,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="*",
        default=list(VALID_MEMORY_MAZE_SIZES),
    )
    args = parser.parse_args()

    ensure_memory_maze_oracle_available()
    arrays: dict[str, np.ndarray] = {}
    for maze_size in args.sizes:
        if maze_size not in VALID_MEMORY_MAZE_SIZES:
            raise ValueError(f"unsupported memory maze size: {maze_size}")
        arrays.update(
            build_variant_arrays(
                maze_size,
                layouts_per_size=int(args.layouts_per_size),
                batch_size=int(args.batch_size),
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
