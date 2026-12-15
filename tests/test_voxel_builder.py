from __future__ import annotations

import numpy as np
import pytest

from warpcraft.engine.ascii_layout import parse_ascii_layout
from warpcraft.engine.constants import BLOCK_BEDROCK, BLOCK_DIRT, BLOCK_DOOR, BLOCK_GOAL, BLOCK_STONE
from warpcraft.engine.voxel_builder import (
    DoorMarkerSpec,
    ObjectMarkerSpec,
    VoxelBuilderConfig,
    extrude_ascii_layout_to_voxels,
)


def test_extrude_ascii_layout_to_voxels_materializes_floor_walls_doors_and_objects() -> None:
    layout = parse_ascii_layout(
        """
        #D#
        .G.
        ###
        """
    )
    built_world = extrude_ascii_layout_to_voxels(
        layout,
        VoxelBuilderConfig(
            world_height=6,
            floor_blocks=(BLOCK_BEDROCK, BLOCK_DIRT),
            wall_block_id=BLOCK_STONE,
            wall_z_min=2,
            wall_height=3,
            ceiling_block_id=BLOCK_STONE,
            ceiling_z=5,
            door_markers={"D": DoorMarkerSpec(block_id=BLOCK_DOOR, z_min=2, height=2)},
            object_markers={"G": ObjectMarkerSpec(block_id=BLOCK_GOAL, z=2)},
        ),
    )

    assert tuple(int(v) for v in built_world.voxels.shape) == (3, 3, 6)
    assert np.all(built_world.voxels[:, :, 0] == BLOCK_BEDROCK)
    assert np.all(built_world.voxels[:, :, 1] == BLOCK_DIRT)

    assert np.all(built_world.voxels[0, 0, 2:5] == BLOCK_STONE)
    assert np.all(built_world.voxels[2, 2, 2:5] == BLOCK_STONE)
    assert np.all(built_world.voxels[:, :, 5] == BLOCK_STONE)

    assert np.all(built_world.voxels[1, 0, 2:4] == BLOCK_DOOR)
    assert int(built_world.voxels[1, 0, 4]) == 0

    assert int(built_world.voxels[1, 1, 2]) == BLOCK_GOAL
    assert int(built_world.voxels[0, 1, 2]) == 0


def test_extrude_ascii_layout_to_voxels_preserves_origin_and_metadata() -> None:
    layout = parse_ascii_layout(
        """
        ..
        ..
        """
    )
    built_world = extrude_ascii_layout_to_voxels(
        layout,
        VoxelBuilderConfig(world_height=3, floor_blocks=(BLOCK_BEDROCK,)),
        origin_x=10,
        origin_y=20,
        origin_z=30,
        metadata={"scene": "test_scene", "kind": "test"},
    )

    assert built_world.origin_x == 10
    assert built_world.origin_y == 20
    assert built_world.origin_z == 30
    assert built_world.metadata == {"scene": "test_scene", "kind": "test"}


def test_extrude_ascii_layout_to_voxels_rejects_config_that_exceeds_world_height() -> None:
    layout = parse_ascii_layout(
        """
        ##
        ##
        """
    )

    with pytest.raises(ValueError, match="must fit inside world_height"):
        extrude_ascii_layout_to_voxels(
            layout,
            VoxelBuilderConfig(
                world_height=4,
                floor_blocks=(BLOCK_BEDROCK,),
                wall_z_min=2,
                wall_height=3,
            ),
        )


def test_extrude_ascii_layout_to_voxels_rejects_overlapping_marker_meanings() -> None:
    layout = parse_ascii_layout(
        """
        X.
        ..
        """
    )

    with pytest.raises(ValueError, match="must not overlap"):
        extrude_ascii_layout_to_voxels(
            layout,
            VoxelBuilderConfig(
                world_height=4,
                floor_blocks=(BLOCK_BEDROCK,),
                door_markers={"X": DoorMarkerSpec(block_id=BLOCK_DOOR, z_min=1, height=2)},
                object_markers={"X": ObjectMarkerSpec(block_id=BLOCK_GOAL, z=1)},
            ),
        )


def test_extrude_ascii_layout_to_voxels_can_keep_wall_fill_above_a_shorter_door_band() -> None:
    layout = parse_ascii_layout(
        """
        ###
        #D#
        ###
        """
    )

    built_world = extrude_ascii_layout_to_voxels(
        layout,
        VoxelBuilderConfig(
            world_height=6,
            floor_blocks=(BLOCK_BEDROCK,),
            wall_block_id=BLOCK_STONE,
            wall_z_min=1,
            wall_height=4,
            door_markers={"D": DoorMarkerSpec(block_id=BLOCK_DOOR, z_min=1, height=2, keep_wall_fill=True)},
        ),
    )

    assert np.all(built_world.voxels[1, 1, 1:3] == BLOCK_DOOR)
    assert np.all(built_world.voxels[1, 1, 3:5] == BLOCK_STONE)
