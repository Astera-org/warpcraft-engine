from __future__ import annotations

# Layout records shared by both bank decoders. The on-disk encodings remain
# owned by their respective environments.
from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryMazeBankEntry:
    # One exact stored maze layout plus the cells that can be used for spawn and
    # targets.
    maze_seed: int
    grid_lines: tuple[str, ...]
    spawn_cells: tuple[tuple[int, int], ...]
    target_cells: tuple[tuple[int, int], ...]

    @property
    def grid_side(self) -> int:
        # Number of rows and columns in the stored square grid.
        return len(self.grid_lines)


@dataclass(frozen=True)
class MemoryMazeBank:
    # All stored layouts for one supported maze size.
    maze_size: int
    entries: tuple[MemoryMazeBankEntry, ...]

    @property
    def count(self) -> int:
        # Number of reusable layouts available for this maze size.
        return len(self.entries)
