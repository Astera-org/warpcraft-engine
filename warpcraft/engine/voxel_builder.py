from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from warpcraft.engine.ascii_layout import AsciiLayout, parse_ascii_layout
from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE
from warpcraft.engine.source_world import SourceWorld


# Extrude authored 2D layouts into the canonical voxel SourceWorld.
#
# Big picture:
#   Env code should stay readable in 2D. This file is the bridge from that
#   authoring surface into the 3D voxel world the runtime actually steps and
#   renders.
#
# Lecture outline:
#   sampled ASCII layout
#         |
#         v
#   floor / wall / door / object rules
#         |
#         v
#   dense voxel grid + origin metadata
#         |
#         v
#   SourceWorld


@dataclass(frozen=True, slots=True)
class ObjectMarkerSpec:
    block_id: int
    z: int
    keep_wall_fill: bool = False


@dataclass(frozen=True, slots=True)
class DoorMarkerSpec:
    block_id: int
    z_min: int
    height: int
    keep_wall_fill: bool = False


@dataclass(frozen=True, slots=True)
class VoxelBuilderConfig:
    world_height: int
    floor_blocks: tuple[int, ...]
    wall_markers: tuple[str, ...] = ("#",)
    wall_block_id: int = BLOCK_STONE
    wall_z_min: int = 1
    wall_height: int = 1
    ceiling_block_id: int | None = None
    ceiling_z: int | None = None
    object_markers: Mapping[str, ObjectMarkerSpec] = field(default_factory=dict)
    door_markers: Mapping[str, DoorMarkerSpec] = field(default_factory=dict)


def _validate_layer_span(*, z_min: int, height: int, world_height: int, label: str) -> None:
    if z_min < 0:
        raise ValueError(f"{label} z_min must be non-negative")
    if height < 0:
        raise ValueError(f"{label} height must be non-negative")
    if z_min + height > world_height:
        raise ValueError(f"{label} must fit inside world_height")


def _validate_config(config: VoxelBuilderConfig) -> None:
    world_height = int(config.world_height)
    if world_height <= 0:
        raise ValueError("world_height must be positive")
    if len(config.floor_blocks) > world_height:
        raise ValueError("floor_blocks must fit inside world_height")
    _validate_layer_span(
        z_min=int(config.wall_z_min),
        height=int(config.wall_height),
        world_height=world_height,
        label="wall band",
    )
    wall_markers = tuple(config.wall_markers)
    if len(wall_markers) != len(set(wall_markers)):
        raise ValueError("wall_markers must not contain duplicates")
    for marker in wall_markers:
        if len(marker) != 1:
            raise ValueError("wall markers must be single characters")
    if config.ceiling_block_id is None:
        if config.ceiling_z is not None:
            raise ValueError("ceiling_z requires ceiling_block_id")
    else:
        if config.ceiling_z is None:
            raise ValueError("ceiling_block_id requires ceiling_z")
        if not 0 <= int(config.ceiling_z) < world_height:
            raise ValueError("ceiling layer must fit inside world_height")
    object_markers = dict(config.object_markers)
    door_markers = dict(config.door_markers)
    for marker, spec in object_markers.items():
        if len(marker) != 1:
            raise ValueError("object marker keys must be single characters")
        z = int(spec.z)
        if not 0 <= z < world_height:
            raise ValueError("object markers must fit inside world_height")
    for marker, spec in door_markers.items():
        if len(marker) != 1:
            raise ValueError("door marker keys must be single characters")
        if int(spec.height) <= 0:
            raise ValueError("door height must be positive")
        _validate_layer_span(
            z_min=int(spec.z_min),
            height=int(spec.height),
            world_height=world_height,
            label="door band",
        )
    overlaps = set(wall_markers) & (set(object_markers) | set(door_markers))
    if overlaps:
        markers = ", ".join(sorted(overlaps))
        raise ValueError(f"wall markers must not overlap door/object markers: {markers}")
    overlaps = set(object_markers) & set(door_markers)
    if overlaps:
        markers = ", ".join(sorted(overlaps))
        raise ValueError(f"object markers must not overlap door markers: {markers}")


def extrude_ascii_layout_to_voxels(
    layout: AsciiLayout | str,
    config: VoxelBuilderConfig,
    *,
    origin_x: int = 0,
    origin_y: int = 0,
    origin_z: int = 0,
    metadata: Mapping[str, Any] | None = None,
) -> SourceWorld:
    # Extrude a 2D ASCII layout into the engine's canonical `SourceWorld`.
    #
    # This is the bridge between readable top-down authoring and the dense voxel
    # world the runtime actually uses. The layout decides where walls, doors,
    # and object markers live in x/y. The config supplies the vertical story:
    # floor stack, wall band, ceiling plane, object heights, and door heights.
    if isinstance(layout, str):
        layout = parse_ascii_layout(layout)
    _validate_config(config)

    world_height = int(config.world_height)
    voxels = np.full((layout.width, layout.height, world_height), BLOCK_AIR, dtype=np.uint8)

    for z, block_id in enumerate(config.floor_blocks):
        voxels[:, :, z] = int(block_id)

    wall_z_min = int(config.wall_z_min)
    wall_z_max = wall_z_min + int(config.wall_height)
    wall_markers = set(config.wall_markers)
    for row_idx, row in enumerate(layout.rows):
        for col_idx, marker in enumerate(row):
            if marker in wall_markers and wall_z_max > wall_z_min:
                voxels[col_idx, row_idx, wall_z_min:wall_z_max] = int(config.wall_block_id)

    if config.ceiling_block_id is not None and config.ceiling_z is not None:
        voxels[:, :, int(config.ceiling_z)] = int(config.ceiling_block_id)

    for marker, spec in dict(config.door_markers).items():
        z_min = int(spec.z_min)
        z_max = z_min + int(spec.height)
        for coord in layout.positions(marker):
            if spec.keep_wall_fill and wall_z_max > wall_z_min:
                voxels[coord.col, coord.row, wall_z_min:wall_z_max] = int(config.wall_block_id)
            voxels[coord.col, coord.row, z_min:z_max] = int(spec.block_id)

    for marker, spec in dict(config.object_markers).items():
        z = int(spec.z)
        for coord in layout.positions(marker):
            if spec.keep_wall_fill and wall_z_max > wall_z_min:
                voxels[coord.col, coord.row, wall_z_min:wall_z_max] = int(config.wall_block_id)
            voxels[coord.col, coord.row, z] = int(spec.block_id)

    return SourceWorld(
        voxels=voxels,
        origin_x=int(origin_x),
        origin_y=int(origin_y),
        origin_z=int(origin_z),
        metadata=dict(metadata or {}),
    )


__all__ = [
    "DoorMarkerSpec",
    "ObjectMarkerSpec",
    "VoxelBuilderConfig",
    "extrude_ascii_layout_to_voxels",
]
