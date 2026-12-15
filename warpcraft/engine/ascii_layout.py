from __future__ import annotations

# CPU authoring for rectangular character maps. Parsed layouts retain marker
# locations so environment factories can stitch rooms and materialize blocks
# without mixing layout validation into device simulation.

from dataclasses import dataclass, field
from textwrap import dedent


@dataclass(frozen=True, slots=True)
class AsciiCoord:
    row: int
    col: int


@dataclass(frozen=True, slots=True)
class AsciiLayout:
    rows: tuple[str, ...]
    width: int = field(init=False)
    height: int = field(init=False)
    _positions: dict[str, tuple[AsciiCoord, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.rows:
            raise ValueError("ascii layout must contain at least one row")
        width = len(self.rows[0])
        if width == 0:
            raise ValueError("ascii layout rows must be non-empty")
        positions: dict[str, list[AsciiCoord]] = {}
        for row_idx, row in enumerate(self.rows):
            if len(row) != width:
                raise ValueError("ascii layout must be rectangular")
            for col_idx, marker in enumerate(row):
                positions.setdefault(marker, []).append(AsciiCoord(row=row_idx, col=col_idx))
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", len(self.rows))
        object.__setattr__(
            self,
            "_positions",
            {marker: tuple(coords) for marker, coords in positions.items()},
        )

    def cell(self, *, row: int, col: int) -> str:
        return self.rows[row][col]

    def positions(self, marker: str) -> tuple[AsciiCoord, ...]:
        return self._positions.get(marker, ())

    def to_text(self) -> str:
        return "\n".join(self.rows)


def _trim_blank_edges(lines: list[str]) -> list[str]:
    start = 0
    end = len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return lines[start:end]


def parse_ascii_layout(text: str) -> AsciiLayout:
    rows = tuple(line.rstrip() for line in _trim_blank_edges(dedent(text).splitlines()))
    if not rows:
        raise ValueError("ascii layout text must contain at least one non-blank row")
    return AsciiLayout(rows=rows)


def repeat_tile(tile: AsciiLayout | str, *, grid_shape: tuple[int, int]) -> AsciiLayout:
    if isinstance(tile, str):
        tile = parse_ascii_layout(tile)
    grid_rows, grid_cols = (int(grid_shape[0]), int(grid_shape[1]))
    if grid_rows <= 0 or grid_cols <= 0:
        raise ValueError("grid_shape must be positive")
    tiled_rows = tuple(row * grid_cols for _ in range(grid_rows) for row in tile.rows)
    return AsciiLayout(rows=tiled_rows)


def join_tiles(tiles: tuple[tuple[AsciiLayout | str, ...], ...] | list[list[AsciiLayout | str]]) -> AsciiLayout:
    if not tiles or not tiles[0]:
        raise ValueError("tile grid must contain at least one tile")
    grid_height = len(tiles)
    grid_width = len(tiles[0])
    normalized: list[list[AsciiLayout]] = []
    tile_height: int | None = None
    tile_width: int | None = None

    for row in tiles:
        if len(row) != grid_width:
            raise ValueError("tile grid must be rectangular")
        normalized_row: list[AsciiLayout] = []
        for tile in row:
            layout = parse_ascii_layout(tile) if isinstance(tile, str) else tile
            if tile_height is None:
                tile_height = layout.height
                tile_width = layout.width
            elif layout.height != tile_height or layout.width != tile_width:
                raise ValueError("tile grid layouts must all have the same shape")
            normalized_row.append(layout)
        normalized.append(normalized_row)

    assert tile_height is not None
    assert tile_width is not None
    tiled_rows: list[str] = []
    for grid_row in range(grid_height):
        for tile_row in range(tile_height):
            tiled_rows.append("".join(normalized[grid_row][grid_col].rows[tile_row] for grid_col in range(grid_width)))
    return AsciiLayout(rows=tuple(tiled_rows))


def repeat_tile_shared_walls(tile: AsciiLayout | str, *, grid_shape: tuple[int, int]) -> AsciiLayout:
    if isinstance(tile, str):
        tile = parse_ascii_layout(tile)
    grid_rows, grid_cols = (int(grid_shape[0]), int(grid_shape[1]))
    if grid_rows <= 0 or grid_cols <= 0:
        raise ValueError("grid_shape must be positive")
    if tile.width < 2 or tile.height < 2:
        raise ValueError("room tile must be at least 2x2 to share walls")

    stitched_height = grid_rows * (tile.height - 1) + 1
    stitched_width = grid_cols * (tile.width - 1) + 1
    canvas: list[list[str | None]] = [[None for _ in range(stitched_width)] for _ in range(stitched_height)]

    for grid_row in range(grid_rows):
        for grid_col in range(grid_cols):
            row_offset = grid_row * (tile.height - 1)
            col_offset = grid_col * (tile.width - 1)
            for tile_row, row in enumerate(tile.rows):
                for tile_col, marker in enumerate(row):
                    target_row = row_offset + tile_row
                    target_col = col_offset + tile_col
                    existing = canvas[target_row][target_col]
                    if existing is not None and existing != marker:
                        raise ValueError("room tiles overlap with conflicting markers")
                    canvas[target_row][target_col] = marker

    stitched_rows = tuple("".join(marker or " " for marker in row) for row in canvas)
    return AsciiLayout(rows=stitched_rows)
