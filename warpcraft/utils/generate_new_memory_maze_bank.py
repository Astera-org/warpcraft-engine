#!/usr/bin/env python3
from __future__ import annotations

# Generate a single-variant maze bank for new_memory_maze.
#
# Bank format: one `layouts` array of shape [N, grid_side, grid_side] uint8,
# where each cell holds an ASCII code:
#   letter 'a'+k = wall whose palette color index is k
#   ord('G') = target / goal cell
#   ord(' ') = open floor / spawn candidate
#
# maze_size, n_targets, and spawn positions are all derivable from the array
# contents — no separate seed, spawn, or target arrays are stored.
#
# Every layout gets a randomly palette-colored outer border and N_TARGETS
# randomly placed 'G' cells. --maze-type picks how the interior is filled:
#   'random_walls' - INTERIOR_WALL_FRACTION of the interior floor cells are
#                     turned into walls at random, so open areas can end up
#                     disconnected from each other.
#   'maze'         - a depth-first search carves a single-path maze through
#                     the interior, so every open cell is reachable from every
#                     other one and there are no loops.

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from warpcraft.env.new_memory_maze.bank import save_memory_maze_bank
from warpcraft.env.new_memory_maze.env import MEMORY_MAZE_WALL_COLOR_COUNT


MAZE_SIZE = 9
GRID_SIDE = MAZE_SIZE + 2    # 11
N_TARGETS = 3
DEFAULT_N_LAYOUTS = 1024

FLOOR_CODE = ord(" ")
TARGET_CODE = ord("G")
WALL_CODE_BASE = ord("a")             # wall color k is encoded as chr(WALL_CODE_BASE + k)
DEFAULT_N_WALL_COLORS = MEMORY_MAZE_WALL_COLOR_COUNT  # use the whole palette by default
INTERIOR_WALL_FRACTION = 0.10

MAZE_TYPE = 'random_walls'


def build_bank_array(
    n_layouts: int,
    seed: int,
    *,
    maze_size: int = MAZE_SIZE,
    n_targets: int = N_TARGETS,
    n_wall_colors: int = DEFAULT_N_WALL_COLORS,
    interior_wall_fraction: float = INTERIOR_WALL_FRACTION,
    maze_type: str = MAZE_TYPE,
) -> np.ndarray:
    if not (1 <= n_wall_colors <= MEMORY_MAZE_WALL_COLOR_COUNT):
        raise ValueError(
            f"n_wall_colors must be in [1, {MEMORY_MAZE_WALL_COLOR_COUNT}], got {n_wall_colors}"
        )
    grid_side = maze_size + 2
    rng = np.random.default_rng(seed)
    interior = [(row, col) for row in range(1, grid_side - 1) for col in range(1, grid_side - 1)]
    layouts = np.full((n_layouts, grid_side, grid_side), FLOOR_CODE, dtype=np.uint8)

    if maze_type == 'random_walls':
        # Outer border: random wall color per cell.
        for row in range(grid_side):
            for col in range(grid_side):
                if row == 0 or row == grid_side - 1 or col == 0 or col == grid_side - 1:
                    layouts[:, row, col] = WALL_CODE_BASE + rng.integers(0, n_wall_colors, size=n_layouts).astype(np.uint8)

        # Target cells: n_targets distinct random interior cells per layout.
        for i in range(n_layouts):
            chosen = rng.choice(len(interior), size=n_targets, replace=False)
            for idx in chosen:
                row, col = interior[idx]
                layouts[i, row, col] = TARGET_CODE

        # Interior walls: interior_wall_fraction of the remaining floor cells get a random wall color.
        n_interior_walls = max(1, round(len(interior) * interior_wall_fraction))
        for i in range(n_layouts):
            floor_cells = [c for c in interior if layouts[i, c[0], c[1]] == FLOOR_CODE]
            chosen = rng.choice(len(floor_cells), size=n_interior_walls, replace=False)
            for idx in chosen:
                row, col = floor_cells[idx]
                layouts[i, row, col] = WALL_CODE_BASE + int(rng.integers(0, n_wall_colors))
    elif maze_type == 'maze':
        # Outer border: random wall color per cell, same as random_walls.
        for row in range(grid_side):
            for col in range(grid_side):
                if row == 0 or row == grid_side - 1 or col == 0 or col == grid_side - 1:
                    layouts[:, row, col] = WALL_CODE_BASE + rng.integers(0, n_wall_colors, size=n_layouts).astype(np.uint8)

        # Interior: carve one depth-first-search maze per layout. DFS treats
        # every other interior cell as a "room" and the cell between two rooms
        # as a removable wall, so backtracking through unvisited rooms and
        # carving the wall in between produces a fully connected maze with a
        # single path between any two rooms (no loops).
        cell_rows = list(range(0, maze_size, 2))
        cell_cols = list(range(0, maze_size, 2))
        for i in range(n_layouts):
            passable = np.zeros((maze_size, maze_size), dtype=bool)
            start = (cell_rows[0], cell_cols[0])
            passable[start] = True
            visited = {start}
            stack = [start]
            while stack:
                row, col = stack[-1]
                neighbors = [
                    (row + dr, col + dc)
                    for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2))
                    if 0 <= row + dr < maze_size
                    and 0 <= col + dc < maze_size
                    and (row + dr, col + dc) not in visited
                ]
                if not neighbors:
                    stack.pop()
                    continue
                next_row, next_col = neighbors[rng.integers(0, len(neighbors))]
                wall_row, wall_col = (row + next_row) // 2, (col + next_col) // 2
                passable[next_row, next_col] = True
                passable[wall_row, wall_col] = True
                visited.add((next_row, next_col))
                stack.append((next_row, next_col))

            # Cells the DFS never carved through stay walls, each with a
            # random palette color, matching random_walls.
            wall_rows, wall_cols = np.where(~passable)
            layouts[i, wall_rows + 1, wall_cols + 1] = WALL_CODE_BASE + rng.integers(
                0, n_wall_colors, size=len(wall_rows)
            ).astype(np.uint8)

            # Target cells: n_targets distinct random floor cells.
            floor_rows, floor_cols = np.where(passable)
            chosen = rng.choice(len(floor_rows), size=n_targets, replace=False)
            for idx in chosen:
                layouts[i, floor_rows[idx] + 1, floor_cols[idx] + 1] = TARGET_CODE

    return layouts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a single-variant maze bank (random_walls or maze layout) for new_memory_maze"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("maze_bank.npz"),
    )
    parser.add_argument("--n-layouts", type=int, default=DEFAULT_N_LAYOUTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--maze-size", type=int, default=MAZE_SIZE)
    parser.add_argument("--n-targets", type=int, default=N_TARGETS)
    parser.add_argument(
        "--n-wall-colors",
        type=int,
        default=DEFAULT_N_WALL_COLORS,
        help=f"how many of the {MEMORY_MAZE_WALL_COLOR_COUNT}-color wall palette to use (1..{MEMORY_MAZE_WALL_COLOR_COUNT})",
    )
    parser.add_argument("--interior-wall-fraction", type=float, default=INTERIOR_WALL_FRACTION)
    parser.add_argument(
        "--maze-type",
        choices=["random_walls", "maze"],
        default=MAZE_TYPE,
        help="'random_walls' scatters interior walls; 'maze' carves a DFS maze",
    )
    args = parser.parse_args()

    layouts = build_bank_array(
        args.n_layouts, args.seed,
        maze_size=args.maze_size,
        n_targets=args.n_targets,
        n_wall_colors=args.n_wall_colors,
        interior_wall_fraction=args.interior_wall_fraction,
        maze_type=args.maze_type,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_memory_maze_bank(args.output, layouts)
    grid_side = args.maze_size + 2
    print(
        f"wrote {args.output}  "
        f"({args.n_layouts} layouts, size {args.maze_size}x{args.maze_size}, {args.n_targets} targets, "
        f"{args.n_wall_colors} wall colors, "
        f"{args.interior_wall_fraction:.0%} interior walls, grid {grid_side}x{grid_side}, "
        f"maze_type={args.maze_type})"
    )


if __name__ == "__main__":
    main()
