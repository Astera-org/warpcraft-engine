from __future__ import annotations

# Maze layouts for bank generation and validation, generated in-process with
# labmaze (the `memory-maze-gen` extra).
from dataclasses import dataclass


_ORACLE_LAYOUT_CACHE: dict[tuple[int, int, int, int, int], OracleMazeLayout] = {}


@dataclass(frozen=True)
class OracleMazeLayout:
    # Exact layout from the maze generator: grid plus valid spawn/target cells.
    grid_lines: tuple[str, ...]
    spawn_cells: tuple[tuple[int, int], ...]
    target_cells: tuple[tuple[int, int], ...]

    @property
    def grid_side(self) -> int:
        # Square grid side length.
        return len(self.grid_lines)


def ensure_memory_maze_oracle_available() -> None:
    # Probe: raises if the local maze generator (labmaze) is unavailable.
    try:
        import labmaze  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "memory maze bank generation requires labmaze. Install it with "
            "`uv pip install labmaze` (or the `memory-maze-gen` extra)."
        ) from exc


# Coarse spatial grid used to color maze walls: each wall cell becomes a digit
# 0..(_WALL_COLOR_GRID**2 - 1) by its region, and the env maps each digit to a
# distinct wall color (env.choose_maze_wall_block) — the colored landmarks the
# memory task relies on. 3x3 -> digits 0..8, matching the shipped bank's look.
_WALL_COLOR_GRID = 3


def _build_local_layout(
    maze_size: int,
    maze_seed: int,
    max_rooms: int,
    room_min_size: int,
    room_max_size: int,
) -> OracleMazeLayout:
    # Generate one maze layout locally with labmaze (the offline bank-generation
    # dependency; `uv pip install labmaze` / the `memory-maze-gen` extra).
    #
    # Output uses the env's grid convention (see warpcraft/env/memory_maze/env.py): a cell
    # is a WALL iff its char is '*' or a digit (digit selects the wall color), and
    # any other char is floor. We render labmaze's '*' walls as colored digits and
    # leave floor (incl. labmaze's spawn/object tokens) as spaces; spawn/target
    # CELLS are returned separately since the env reads those arrays, not tokens.
    import labmaze

    side = int(maze_size) + 2  # VARIANTS grid_side == maze_size + 2
    maze = labmaze.RandomMaze(
        height=side,
        width=side,
        max_rooms=int(max_rooms),
        room_min_size=int(room_min_size),
        room_max_size=int(room_max_size),
        spawns_per_room=1,
        objects_per_room=1,
        random_seed=(int(maze_seed) & 0x7FFFFFFF) or 1,
    )
    rows = [line for line in str(maze.entity_layer).splitlines() if line]
    grid_lines: list[str] = []
    spawn_cells: list[tuple[int, int]] = []
    target_cells: list[tuple[int, int]] = []
    for r, line in enumerate(rows):
        chars: list[str] = []
        for c, ch in enumerate(line):
            if ch == "*":
                region = (r * _WALL_COLOR_GRID // side) * _WALL_COLOR_GRID + (
                    c * _WALL_COLOR_GRID // side
                )
                chars.append(str(region % 10))
            else:
                chars.append(" ")
                if ch == "P":
                    spawn_cells.append((r, c))
                elif ch == "G":
                    target_cells.append((r, c))
        grid_lines.append("".join(chars))
    return OracleMazeLayout(
        grid_lines=tuple(grid_lines),
        spawn_cells=tuple(spawn_cells),
        target_cells=tuple(target_cells),
    )


def load_memory_maze_oracle_layouts(
    maze_size: int,
    maze_seeds: tuple[int, ...],
    max_rooms: int,
    room_min_size: int,
    room_max_size: int,
) -> dict[int, OracleMazeLayout]:
    # Load layouts for several seeds, generating only the ones not cached yet.
    #
    # Bank generation and validation often need many seeds at once; each
    # (size, seed, room settings) layout is generated once per process.
    if not maze_seeds:
        return {}

    unique_seeds = tuple(sorted({int(seed) for seed in maze_seeds}))
    layouts: dict[int, OracleMazeLayout] = {}
    missing: list[int] = []
    for maze_seed in unique_seeds:
        key = (int(maze_size), int(maze_seed), int(max_rooms), int(room_min_size), int(room_max_size))
        cached = _ORACLE_LAYOUT_CACHE.get(key)
        if cached is not None:
            layouts[maze_seed] = cached
        else:
            missing.append(maze_seed)

    if missing:
        for maze_seed in missing:
            layout = _build_local_layout(
                int(maze_size),
                int(maze_seed),
                int(max_rooms),
                int(room_min_size),
                int(room_max_size),
            )
            key = (int(maze_size), int(maze_seed), int(max_rooms), int(room_min_size), int(room_max_size))
            _ORACLE_LAYOUT_CACHE[key] = layout
            layouts[maze_seed] = layout

    return {int(seed): layouts[int(seed)] for seed in maze_seeds}


__all__ = [
    "OracleMazeLayout",
    "ensure_memory_maze_oracle_available",
    "load_memory_maze_oracle_layouts",
]
