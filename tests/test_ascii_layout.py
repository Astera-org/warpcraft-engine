#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from warpcraft.engine.ascii_layout import (
    AsciiCoord,
    AsciiLayout,
    join_tiles,
    parse_ascii_layout,
    repeat_tile,
    repeat_tile_shared_walls,
)


def test_parse_ascii_layout_parses_rectangular_map_and_indexes_markers() -> None:
    layout = parse_ascii_layout(
        """
        #####
        #S.d#
        #...#
        #####
        """
    )

    assert isinstance(layout, AsciiLayout)
    assert layout.width == 5
    assert layout.height == 4
    assert layout.rows == ("#####", "#S.d#", "#...#", "#####")
    assert layout.cell(row=1, col=1) == "S"
    assert layout.positions("S") == (AsciiCoord(row=1, col=1),)
    assert layout.positions("d") == (AsciiCoord(row=1, col=3),)
    assert layout.positions(".") == (
        AsciiCoord(row=1, col=2),
        AsciiCoord(row=2, col=1),
        AsciiCoord(row=2, col=2),
        AsciiCoord(row=2, col=3),
    )


def test_parse_ascii_layout_rejects_ragged_rows() -> None:
    with pytest.raises(ValueError, match="rectangular"):
        parse_ascii_layout(
            """
            ####
            #..#
            ###
            """
        )


def test_parse_ascii_layout_to_text_round_trips_back_to_the_same_layout() -> None:
    layout = parse_ascii_layout(
        """
        #####
        #S.d#
        #...#
        #####
        """
    )

    assert parse_ascii_layout(layout.to_text()) == layout


def test_repeat_tile_shared_walls_builds_shared_wall_grid() -> None:
    layout = repeat_tile_shared_walls(
        """
        #####
        #...#
        #.d.#
        #...#
        #####
        """,
        grid_shape=(2, 3),
    )

    assert layout.width == 13
    assert layout.height == 9
    assert layout.rows == (
        "#############",
        "#...#...#...#",
        "#.d.#.d.#.d.#",
        "#...#...#...#",
        "#############",
        "#...#...#...#",
        "#.d.#.d.#.d.#",
        "#...#...#...#",
        "#############",
    )
    assert layout.positions("d") == (
        AsciiCoord(row=2, col=2),
        AsciiCoord(row=2, col=6),
        AsciiCoord(row=2, col=10),
        AsciiCoord(row=6, col=2),
        AsciiCoord(row=6, col=6),
        AsciiCoord(row=6, col=10),
    )


def test_repeat_tile_shared_walls_rejects_conflicting_shared_border_markers() -> None:
    with pytest.raises(ValueError, match="conflicting markers"):
        repeat_tile_shared_walls(
            """
            A#
            ##
            """,
            grid_shape=(1, 2),
        )


def test_repeat_tile_repeats_rooms_without_sharing_borders() -> None:
    layout = repeat_tile(
        """
        ###
        #.#
        ###
        """,
        grid_shape=(2, 3),
    )

    assert layout.width == 9
    assert layout.height == 6
    assert layout.rows == (
        "#########",
        "#.##.##.#",
        "#########",
        "#########",
        "#.##.##.#",
        "#########",
    )


def test_join_tiles_composes_distinct_tiles_in_row_major_order() -> None:
    tile_a = parse_ascii_layout(
        """
        ##
        #.
        """
    )
    tile_b = parse_ascii_layout(
        """
        ..
        ##
        """
    )

    layout = join_tiles(((tile_a, tile_b), (tile_b, tile_a)))

    assert layout.width == 4
    assert layout.height == 4
    assert layout.rows == (
        "##..",
        "#.##",
        "..##",
        "###.",
    )
