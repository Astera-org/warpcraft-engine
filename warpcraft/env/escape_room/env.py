from __future__ import annotations

from warpcraft.engine.execution_stream import create_on_execution_stream


# Build the live escape-room runtime from either stock authored content or a
# caller-supplied `SourceWorld`.
#
# This is the public constructor. It only normalizes the top-level knobs and
# forwards them to the real runtime builder below. The important contract is
# that callers pass a complete `SourceWorld`, not loose origin arguments or a
# half-assembled bootstrap packet.
@create_on_execution_stream
def create_escape_room(
    *,
    wall_thickness: int = 1,
    separator_thickness: int | None = None,
    world_shape: tuple[int, int, int] | None = None,
    **environment_kwargs,
):
    if world_shape is None:
        world_shape = (WORLD_X, WORLD_Y, WORLD_Z)
    return _create_escape_room_runtime(
        wall_thickness=wall_thickness,
        separator_thickness=separator_thickness,
        world_shape=world_shape,
        **environment_kwargs,
    )

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import warpcraft.engine.runtime_api as engine
import numpy as np
import torch

from warpcraft.engine.ascii_layout import AsciiLayout
from warpcraft.engine.constants import (
    BLOCK_BEDROCK,
    BLOCK_DIRT,
    BLOCK_DOOR,
    BLOCK_GOAL,
    BLOCK_GRASS,
    BLOCK_PUSH_BLOCK,
    BLOCK_STONE,
    MAX_EPISODE_STEPS,
    WORLD_X,
    WORLD_Y,
    WORLD_Z,
)
from warpcraft.engine.material_tables import (
    MaterialTables,
    build_default_collision_solid_table,
    build_default_drawtype_table,
    build_default_face_color_table,
    build_default_gravity_affected_table,
    build_default_pushable_table,
    mark_material_blocks,
)
from warpcraft.engine.runtime_policy import MovementConfig, StartingInventory
from warpcraft.engine.source_world import SourceWorld, extract_initial_runtime_window
from warpcraft.engine.voxel_builder import DoorMarkerSpec, ObjectMarkerSpec, VoxelBuilderConfig, extrude_ascii_layout_to_voxels
from warpcraft.engine.world_converters import exported_world_paths

REWARD_DOOR_OPEN_1 = 50.0
REWARD_ESCAPE_ROOM_EXIT = 500.0
DOOR_PROXIMITY = 1.5
COLOR_GOAL_GOLD = 0xFFCC00
COLOR_DOOR_RED = 0xD93326
COLOR_PUSH_BLOCK_AMBER = 0xE6B84D

ESCAPE_ROOM_SCENE_NAME = "escape_room"
ESCAPE_ROOM_NUM_CHAMBERS = 3
ESCAPE_ROOM_DEFAULT_WALL_THICKNESS = 1
ESCAPE_ROOM_DEFAULT_GOAL_Z = 7
ESCAPE_ROOM_PUSH_BLOCK_Z = 8
ESCAPE_ROOM_DEFAULT_DOOR_WIDTH = 2
ESCAPE_ROOM_WALL_MARKER = "#"
ESCAPE_ROOM_DOOR_MARKER = "d"
ESCAPE_ROOM_PUSH_BLOCK_MARKER = "p"

@dataclass(frozen=True)
class DoorSpec:
    # CPU only. One rectangular door region in block coordinates.
    y_min: int
    y_max: int
    x_min: int
    x_max: int
    z_min: int
    z_max: int


@dataclass(frozen=True)
class EscapeRoomSpec:
    # CPU only. Complete authored puzzle packet consumed by create_escape_room().
    world: SourceWorld              # CPU  numpy voxels (uploaded to GPU by engine)
    doors: tuple[DoorSpec, ...]     # CPU  door metadata
    goal: tuple[int, int, int]      # CPU  goal block coordinates


@dataclass(frozen=True)
class EscapeRoomLayout:
    # CPU only. Intermediate geometric room plan before blocks are stamped.
    room_x: tuple[int, int]
    room_y: tuple[int, int]
    wall_z: tuple[int, int]
    ceiling_z: int
    door_x: tuple[int, int]
    door_z: tuple[int, int]
    separator_y: tuple[int, int]
    chamber_y: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    push_blocks: tuple[tuple[int, int], ...]
    goal: tuple[int, int, int]


class EscapeRoom(engine.Environment):
    # After __init__, the instance holds:
    #   self.spec           CPU  EscapeRoomSpec (frozen dataclass)
    #   self.door_z_min     CPU  int
    #   self.door_z_max     CPU  int
    # All inherited state (world, sliding, player, episode, camera, frame,
    # materials) uses the execution device. See engine/runtime_state.py and render_state.py.
    def __init__(
        self,
        *,
        spec: EscapeRoomSpec,
        door_z_min: int = 8,
        door_z_max: int = 10,
        source_world,
        **world_kwargs,
    ) -> None:
        self.spec = spec                  # CPU
        self.door_z_min = door_z_min      # CPU
        self.door_z_max = door_z_max      # CPU
        super().__init__(source_world=source_world, **world_kwargs)
        # Set by the room step kernel: 1 where this step opened a door.
        self.door_opened_this_step = torch.zeros(self.num_worlds, dtype=torch.int32, device=self.torch_device)
        from warpcraft.engine.system_list import System
        self.systems = [
            System(
                name="step",
                launch=engine.launch_step_kernel,
                reads=("world_storage", "block_rules", "player_state"),
                writes=("world_storage", "player_state", "episode_state"),
            ),
        ]
        self.use_graph_capture = True
        self.reset()

    def initialize_env_state(self) -> dict[str, str]:
        return {"env": self.env_name}

    def step_kernel_inputs(self) -> list[object]:
        # Assemble the standard engine step packet plus the small escape-room
        # policy surface: door height, door proximity, door reward, exit reward,
        # and whether interactions are allowed at all.
        from warpcraft.engine.runtime_packets import build_standard_step_inputs
        from warpcraft.env.room_step_kernel import make_room_step_config, make_room_step_events


        return [
            *build_standard_step_inputs(self).kernel_prefix(),
            make_room_step_config(
                door_z_min=self.door_z_min,
                door_z_max=self.door_z_max,
                door_proximity=DOOR_PROXIMITY,
                door_open_reward=REWARD_DOOR_OPEN_1,
                boundary_escape_reward=REWARD_ESCAPE_ROOM_EXIT,
                allows_interaction=self.allows_interaction,
            ),
            make_room_step_events(self.door_opened_this_step),
            self.max_episode_steps,
        ]

    def source_render_policy(self):
        return None

    def close(self) -> None:
        super().close()


def _distribute_chamber_lengths(total_length: int) -> tuple[int, int, int]:
    # Split the front-to-back length across three chambers while preserving the
    # total exactly.
    base = total_length // ESCAPE_ROOM_NUM_CHAMBERS
    remainder = total_length % ESCAPE_ROOM_NUM_CHAMBERS
    lengths = [base] * ESCAPE_ROOM_NUM_CHAMBERS
    for room_idx in range(remainder):
        lengths[room_idx] += 1
    return (lengths[0], lengths[1], lengths[2])


def _build_escape_room_push_blocks(
    *,
    x_min: int,
    x_max: int,
    chamber_y: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    # Place the stock push blocks for the authored puzzle.
    #
    # The default escape room is meant to stay stable and reproducible, so
    # these coordinates are fixed rather than random.
    interior_width = x_max - x_min
    center_x = x_min + interior_width // 2
    left_x = max(x_min, center_x - 3)
    right_x = min(x_max - 1, center_x + 1)

    def room_y(room_idx: int, numerator: int, denominator: int) -> int:
        # Pick a stable front-to-back position inside one chamber.
        room_start, room_end = chamber_y[room_idx]
        room_length = max(1, room_end - room_start)
        offset = max(0, min(room_length - 1, (room_length * numerator) // denominator))
        return room_start + offset

    return (
        (right_x, room_y(0, 2, 10)),
        (left_x, room_y(0, 1, 10)),
        (center_x, room_y(0, 6, 10)),
        (center_x, room_y(1, 5, 10)),
        (left_x, room_y(1, 6, 10)),
        (center_x - 1 if center_x > x_min else center_x, room_y(1, 4, 10)),
        (center_x, room_y(2, 5, 10)),
        (center_x - 2 if center_x - 2 >= x_min else center_x, room_y(2, 7, 10)),
    )


def default_escape_room_layout(
    *,
    world_shape: tuple[int, int, int] = (WORLD_X, WORLD_Y, WORLD_Z),
    wall_thickness: int = ESCAPE_ROOM_DEFAULT_WALL_THICKNESS,
    separator_thickness: int | None = None,
) -> EscapeRoomLayout:
    # Turn a few high-level puzzle knobs into the full top-down room plan.
    #
    # This is the main geometry function for the stock puzzle. It decides:
    # - how the world is split into three chambers
    # - where the separator walls sit
    # - how wide the three door bands are
    # - where the stock push blocks go
    # - where the goal sits at the exit
    #
    # Everything after this function is mostly materialization of that plan.
    if wall_thickness <= 0:
        raise ValueError("wall_thickness must be positive")
    if separator_thickness is None:
        separator_thickness = wall_thickness
    if separator_thickness <= 0:
        raise ValueError("separator_thickness must be positive")

    world_x, world_y, world_z = world_shape
    if world_x <= 0 or world_y <= 0 or world_z <= 0:
        raise ValueError(f"world_shape must be positive, got {world_shape}")
    if world_z <= 15:
        raise ValueError(f"world_shape {world_shape} is too short for the escape room vertical stack")

    room_width = world_x
    if wall_thickness * 2 >= room_width:
        raise ValueError(
            f"wall_thickness={wall_thickness} leaves no interior room width for world_shape {world_shape}"
        )

    chamber_budget = world_y - (2 * wall_thickness + 2 * separator_thickness)
    if chamber_budget < ESCAPE_ROOM_NUM_CHAMBERS:
        raise ValueError("wall_thickness and separator_thickness leave no usable chambers")
    chamber_lengths = _distribute_chamber_lengths(chamber_budget)
    if min(chamber_lengths) <= 0:
        raise ValueError("world_shape is too short to fit three chambers")

    room0_y = (wall_thickness, wall_thickness + chamber_lengths[0])
    sep0_y = room0_y[1]
    room1_y = (sep0_y + separator_thickness, sep0_y + separator_thickness + chamber_lengths[1])
    sep1_y = room1_y[1]
    room2_y = (sep1_y + separator_thickness, sep1_y + separator_thickness + chamber_lengths[2])

    interior_width = world_x - 2 * wall_thickness
    door_width = min(ESCAPE_ROOM_DEFAULT_DOOR_WIDTH, max(1, interior_width))
    door_x0 = wall_thickness + max(0, (interior_width - door_width) // 2)
    door_x1 = door_x0 + door_width
    push_blocks = _build_escape_room_push_blocks(
        x_min=wall_thickness,
        x_max=world_x - wall_thickness,
        chamber_y=(room0_y, room1_y, room2_y),
    )

    return EscapeRoomLayout(
        room_x=(0, world_x),
        room_y=(0, world_y),
        wall_z=(8, 15),
        ceiling_z=15,
        door_x=(door_x0, door_x1),
        door_z=(8, 11),
        separator_y=(sep0_y, sep1_y),
        chamber_y=(room0_y, room1_y, room2_y),
        push_blocks=push_blocks,
        goal=(world_x // 2, world_y - 1, ESCAPE_ROOM_DEFAULT_GOAL_Z),
    )


def validate_escape_room_special_objects(
    *,
    doors: tuple[DoorSpec, ...],
    goal: tuple[int, int, int],
    world_shape: tuple[int, int, int] = (WORLD_X, WORLD_Y, WORLD_Z),
) -> None:
    # Make sure every special puzzle object fits inside the world.
    world_x, world_y, world_z = world_shape
    for idx, door in enumerate(doors):
        if door.x_min > door.x_max or door.y_min > door.y_max or door.z_min > door.z_max:
            raise ValueError(f"door {idx} has an empty or inverted span: {door}")
        if door.x_min < 0 or door.x_max >= world_x:
            raise ValueError(f"door {idx} x-span is out of world bounds: {door}")
        if door.y_min < 0 or door.y_max >= world_y:
            raise ValueError(f"door {idx} y-span is out of world bounds: {door}")
        if door.z_min < 0 or door.z_max >= world_z:
            raise ValueError(f"door {idx} z-span is out of world bounds: {door}")

    goal_x, goal_y, goal_z = goal
    if (goal_x, goal_y, goal_z) == (-1, -1, -1):
        return
    if not (0 <= goal_x < world_x and 0 <= goal_y < world_y and 0 <= goal_z < world_z):
        raise ValueError(f"goal is out of world bounds: {goal}")


def build_escape_room_ascii_layout(
    layout: EscapeRoomLayout,
    *,
    wall_thickness: int = ESCAPE_ROOM_DEFAULT_WALL_THICKNESS,
    separator_thickness: int = ESCAPE_ROOM_DEFAULT_WALL_THICKNESS,
) -> AsciiLayout:
    # Materialize the geometric room plan into a readable top-down ASCII map.
    #
    # This is the point where the room becomes easy to inspect by eye: walls
    # become `#`, door bands become `d`, empty floor stays `.`, and stock push
    # blocks become `p`. The shared voxel builder later extrudes this 2D plan
    # into the full 3D block world.
    x_min, x_max = layout.room_x
    y_min, y_max = layout.room_y
    door_x0, door_x1 = layout.door_x
    sep0_y, sep1_y = layout.separator_y
    world_x = x_max - x_min
    world_y = y_max - y_min
    rows = [["." for _ in range(world_x)] for _ in range(world_y)]

    def stamp_rect(x0: int, x1: int, y0: int, y1: int, marker: str) -> None:
        for y in range(y0, y1):
            for x in range(x0, x1):
                rows[y][x] = marker

    stamp_rect(x_min, x_max, y_min, y_min + wall_thickness, ESCAPE_ROOM_WALL_MARKER)
    stamp_rect(x_min, x_max, y_max - wall_thickness, y_max, ESCAPE_ROOM_WALL_MARKER)
    stamp_rect(x_min, x_min + wall_thickness, y_min, y_max, ESCAPE_ROOM_WALL_MARKER)
    stamp_rect(x_max - wall_thickness, x_max, y_min, y_max, ESCAPE_ROOM_WALL_MARKER)
    stamp_rect(x_min, x_max, sep0_y, sep0_y + separator_thickness, ESCAPE_ROOM_WALL_MARKER)
    stamp_rect(x_min, x_max, sep1_y, sep1_y + separator_thickness, ESCAPE_ROOM_WALL_MARKER)

    stamp_rect(door_x0, door_x1, sep0_y, sep0_y + separator_thickness, ESCAPE_ROOM_DOOR_MARKER)
    stamp_rect(door_x0, door_x1, sep1_y, sep1_y + separator_thickness, ESCAPE_ROOM_DOOR_MARKER)
    stamp_rect(door_x0, door_x1, y_max - wall_thickness, y_max, ESCAPE_ROOM_DOOR_MARKER)

    for px, py in layout.push_blocks:
        rows[py][px] = ESCAPE_ROOM_PUSH_BLOCK_MARKER

    return AsciiLayout(rows=tuple("".join(row) for row in rows))


def generate_escape_room_voxels(
    *,
    wall_thickness: int = ESCAPE_ROOM_DEFAULT_WALL_THICKNESS,
    separator_thickness: int | None = None,
    world_shape: tuple[int, int, int] = (WORLD_X, WORLD_Y, WORLD_Z),
    layout: EscapeRoomLayout | None = None,
) -> np.ndarray:
    # Extrude the authored ASCII room plan into the dense voxel world.
    #
    # By the time we get here, the interesting design decisions are already
    # made: chamber layout, separator walls, doors, push blocks, and goal
    # coordinates. This function only describes the vertical structure for the
    # shared voxel builder, then writes the goal block as the one explicit
    # post-pass because the goal shares an x/y cell with the final exit door.
    if separator_thickness is None:
        separator_thickness = wall_thickness
    if layout is None:
        layout = default_escape_room_layout(
            world_shape=world_shape,
            wall_thickness=wall_thickness,
            separator_thickness=separator_thickness,
        )
    wall_bot, wall_top = layout.wall_z
    door_z0, door_z1 = layout.door_z
    built_world = extrude_ascii_layout_to_voxels(
        build_escape_room_ascii_layout(
            layout,
            wall_thickness=wall_thickness,
            separator_thickness=separator_thickness,
        ),
        VoxelBuilderConfig(
            world_height=world_shape[2],
            floor_blocks=(BLOCK_BEDROCK,) * 5 + (BLOCK_DIRT,) * 2 + (BLOCK_GRASS,),
            wall_markers=(ESCAPE_ROOM_WALL_MARKER,),
            wall_block_id=BLOCK_STONE,
            wall_z_min=wall_bot,
            wall_height=wall_top - wall_bot,
            ceiling_block_id=BLOCK_STONE,
            ceiling_z=layout.ceiling_z,
            object_markers={
                ESCAPE_ROOM_PUSH_BLOCK_MARKER: ObjectMarkerSpec(
                    block_id=BLOCK_PUSH_BLOCK,
                    z=ESCAPE_ROOM_PUSH_BLOCK_Z,
                ),
            },
            door_markers={
                ESCAPE_ROOM_DOOR_MARKER: DoorMarkerSpec(
                    block_id=BLOCK_DOOR,
                    z_min=door_z0,
                    height=door_z1 - door_z0,
                    keep_wall_fill=True,
                ),
            },
        ),
    )
    voxels = built_world.voxels
    voxels[layout.goal[0], layout.goal[1], layout.goal[2]] = BLOCK_GOAL
    return voxels


def build_escape_room_spec(
    *,
    wall_thickness: int = ESCAPE_ROOM_DEFAULT_WALL_THICKNESS,
    separator_thickness: int | None = None,
    world_shape: tuple[int, int, int] = (WORLD_X, WORLD_Y, WORLD_Z),
) -> EscapeRoomSpec:
    # Bundle the authored room into the runtime packet the env consumes.
    #
    # The spec is the handoff from authoring to runtime: it carries the dense
    # voxel world plus the explicit door cuboids and goal coordinate that the
    # runtime logic still needs to reason about.
    if separator_thickness is None:
        separator_thickness = wall_thickness
    layout = default_escape_room_layout(
        world_shape=world_shape,
        wall_thickness=wall_thickness,
        separator_thickness=separator_thickness,
    )
    voxels = generate_escape_room_voxels(
        wall_thickness=wall_thickness,
        separator_thickness=separator_thickness,
        world_shape=world_shape,
        layout=layout,
    )
    door_x0, door_x1 = layout.door_x
    door_z0, door_z1 = layout.door_z
    sep0_y, sep1_y = layout.separator_y
    _, y_max = layout.room_y

    doors = (
        DoorSpec(
            y_min=sep0_y,
            y_max=sep0_y + separator_thickness - 1,
            x_min=door_x0,
            x_max=door_x1 - 1,
            z_min=door_z0,
            z_max=door_z1 - 1,
        ),
        DoorSpec(
            y_min=sep1_y,
            y_max=sep1_y + separator_thickness - 1,
            x_min=door_x0,
            x_max=door_x1 - 1,
            z_min=door_z0,
            z_max=door_z1 - 1,
        ),
        DoorSpec(
            y_min=y_max - wall_thickness,
            y_max=y_max - 1,
            x_min=door_x0,
            x_max=door_x1 - 1,
            z_min=door_z0,
            z_max=door_z1 - 1,
        ),
    )
    validate_escape_room_special_objects(doors=doors, goal=layout.goal, world_shape=world_shape)
    metadata = {
        "coordinate_system": "z_up",
        "scene": ESCAPE_ROOM_SCENE_NAME,
        "wall_thickness": wall_thickness,
        "separator_thickness": separator_thickness,
    }
    return EscapeRoomSpec(
        world=SourceWorld(
            voxels=voxels,
            origin_x=0,
            origin_y=0,
            origin_z=0,
            metadata=metadata,
        ),
        doors=doors,
        goal=layout.goal,
    )


def _escape_room_world_args(spec: EscapeRoomSpec):
    from warpcraft.env.room_step_kernel import step_room_kernel

    validate_escape_room_special_objects(
        doors=spec.doors,
        goal=spec.goal,
        world_shape=tuple(int(v) for v in spec.world.voxels.shape),
    )

    door_z_min = min(d.z_min for d in spec.doors) if spec.doors else 8
    door_z_max = max(d.z_max for d in spec.doors) if spec.doors else 10

    movement = MovementConfig()
    starting_inventory = StartingInventory(selected_block=BLOCK_STONE, selected_count=64)

    def face_color_table() -> np.ndarray:
        face_colors = build_default_face_color_table()
        face_colors[BLOCK_GOAL, :] = COLOR_GOAL_GOLD
        face_colors[BLOCK_DOOR, :] = COLOR_DOOR_RED
        face_colors[BLOCK_PUSH_BLOCK, :] = COLOR_PUSH_BLOCK_AMBER
        return face_colors

    def collision_solid_table() -> np.ndarray:
        return build_default_collision_solid_table()

    def pushable_table() -> np.ndarray:
        pushable = build_default_pushable_table()
        return mark_material_blocks(pushable, BLOCK_PUSH_BLOCK)

    def gravity_affected_table() -> np.ndarray:
        gravity_affected = build_default_gravity_affected_table()
        return mark_material_blocks(gravity_affected, BLOCK_PUSH_BLOCK)

    def material_tables() -> MaterialTables:
        from warpcraft.engine.default_textures import (
            build_default_texture_tables_rgba,
            build_default_xcross_texture_tables_rgba,
        )
        atlas_rgba, face_tex = build_default_texture_tables_rgba()
        xcross_atlas_rgba, xcross_index = build_default_xcross_texture_tables_rgba()
        return MaterialTables(
            face_colors=face_color_table(),
            collision_solid=collision_solid_table(),
            pushable=pushable_table(),
            gravity_affected=gravity_affected_table(),
            texture_atlas_rgba=atlas_rgba,
            face_texture_index=face_tex,
            drawtype=build_default_drawtype_table(),
            xcross_texture_atlas_rgba=xcross_atlas_rgba,
            xcross_texture_index=xcross_index,
        )

    return dict(
        spec=spec,
        name="escape_room",
        movement=movement,
        starting_inventory=starting_inventory,
        material_tables=material_tables(),
        max_episode_steps=MAX_EPISODE_STEPS,
        allows_interaction=True,
        step_kernel=step_room_kernel,
        door_z_min=door_z_min,
        door_z_max=door_z_max,
    )


def _custom_escape_room_spec(
    *,
    source_world: SourceWorld | None,
    world_shape: tuple[int, int, int],
) -> EscapeRoomSpec | None:
    # Recover escape-room meaning from a caller-supplied `SourceWorld`.
    #
    # Custom worlds are allowed, but the runtime still needs the same puzzle
    # metadata as the stock room: explicit door cuboids and one goal position.
    # This function extracts the initial active window, verifies that all door
    # and goal blocks live inside it, and rebuilds the special-object metadata
    # from the raw voxels.
    if source_world is None:
        return None

    active_voxels, active_shape, source_x0, source_y0, source_z0 = extract_initial_runtime_window(
        source_world,
        requested_window_shape=world_shape,
    )

    _validate_escape_room_special_blocks_in_active_window(
        source_world.voxels,
        source_x0=source_x0,
        source_y0=source_y0,
        source_z0=source_z0,
        active_shape=active_shape,
    )
    doors = _collect_escape_room_door_specs(active_voxels)
    goal = _find_escape_room_goal(active_voxels)
    validate_escape_room_special_objects(doors=doors, goal=goal, world_shape=active_shape)
    metadata = dict(source_world.metadata)
    metadata.setdefault("scene", "escape_room")
    metadata["runtime_window_shape"] = list(active_shape)
    return EscapeRoomSpec(
        world=SourceWorld(
            voxels=active_voxels,
            origin_x=0,
            origin_y=0,
            origin_z=0,
            metadata=metadata,
        ),
        doors=doors,
        goal=goal,
    )


def _validate_escape_room_special_blocks_in_active_window(
    source_voxels: np.ndarray,
    *,
    source_x0: int,
    source_y0: int,
    source_z0: int,
    active_shape: tuple[int, int, int],
) -> None:
    # Make sure custom puzzle objects are visible in the first live window.
    x1 = source_x0 + int(active_shape[0])
    y1 = source_y0 + int(active_shape[1])
    z1 = source_z0 + int(active_shape[2])
    special_coords = np.argwhere((source_voxels == BLOCK_DOOR) | (source_voxels == BLOCK_GOAL))
    for x, y, z in special_coords:
        if source_x0 <= int(x) < x1 and source_y0 <= int(y) < y1 and source_z0 <= int(z) < z1:
            continue
        raise ValueError("custom escape_room goal and door blocks must lie inside the initial active runtime window")


def _collect_escape_room_door_specs(voxels: np.ndarray) -> tuple[DoorSpec, ...]:
    # Recover rectangular door regions from raw door blocks in a custom world.
    #
    # The runtime opens whole cuboids, so custom doors must also be solid
    # cuboids rather than arbitrary shapes.
    door_mask = voxels == BLOCK_DOOR
    if not np.any(door_mask):
        return ()

    visited = np.zeros(door_mask.shape, dtype=bool)
    door_specs: list[DoorSpec] = []
    max_x, max_y, max_z = door_mask.shape
    neighbors = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))

    for start_x, start_y, start_z in np.argwhere(door_mask):
        sx = int(start_x)
        sy = int(start_y)
        sz = int(start_z)
        if visited[sx, sy, sz]:
            continue
        queue: deque[tuple[int, int, int]] = deque([(sx, sy, sz)])
        visited[sx, sy, sz] = True
        x_min = x_max = sx
        y_min = y_max = sy
        z_min = z_max = sz
        while queue:
            x, y, z = queue.popleft()
            x_min = min(x_min, x)
            x_max = max(x_max, x)
            y_min = min(y_min, y)
            y_max = max(y_max, y)
            z_min = min(z_min, z)
            z_max = max(z_max, z)
            for dx, dy, dz in neighbors:
                nx = x + dx
                ny = y + dy
                nz = z + dz
                if nx < 0 or ny < 0 or nz < 0 or nx >= max_x or ny >= max_y or nz >= max_z:
                    continue
                if not door_mask[nx, ny, nz] or visited[nx, ny, nz]:
                    continue
                visited[nx, ny, nz] = True
                queue.append((nx, ny, nz))
        if not np.all(door_mask[x_min : x_max + 1, y_min : y_max + 1, z_min : z_max + 1]):
            raise ValueError("custom escape_room door components must be solid cuboids")
        door_specs.append(
            DoorSpec(
                y_min=y_min,
                y_max=y_max,
                x_min=x_min,
                x_max=x_max,
                z_min=z_min,
                z_max=z_max,
            )
        )

    door_specs.sort(key=lambda door: (door.y_min, door.x_min, door.z_min))
    return tuple(door_specs)


def _find_escape_room_goal(voxels: np.ndarray) -> tuple[int, int, int]:
    # Recover the single goal cell from a custom world.
    goal_cells = np.argwhere(voxels == BLOCK_GOAL)
    if goal_cells.shape[0] == 0:
        return (-1, -1, -1)
    if goal_cells.shape[0] > 1:
        raise ValueError("escape_room supports at most one goal block in the active runtime window")
    goal_x, goal_y, goal_z = goal_cells[0]
    return (int(goal_x), int(goal_y), int(goal_z))


def _create_escape_room_runtime(
    *,
    wall_thickness: int = ESCAPE_ROOM_DEFAULT_WALL_THICKNESS,
    separator_thickness: int | None = None,
    world_shape: tuple[int, int, int] = (WORLD_X, WORLD_Y, WORLD_Z),
    **environment_kwargs,
):
    # Choose the room source, then build the live runtime around it.
    #
    # There are two legal paths:
    # 1. no custom world: build the stock authored puzzle from the layout
    #    helpers above
    # 2. custom world: validate it and reinterpret it as an escape-room puzzle
    #
    # Either path produces the same plain runtime world object.
    source_world = environment_kwargs.get("source_world")
    for removed_arg in ("source_origin_x", "source_origin_y", "source_origin_z"):
        if removed_arg in environment_kwargs:
            raise TypeError(f"create_escape_room uses SourceWorld origin fields directly; remove {removed_arg}")
    if source_world is not None and not isinstance(source_world, SourceWorld):
        raise TypeError(f"create_escape_room requires SourceWorld, got {type(source_world).__name__}")
    runtime_kwargs = {
        key: value
        for key, value in environment_kwargs.items()
        if key != "source_world"
    }
    custom_spec = _custom_escape_room_spec(
        source_world=source_world,
        world_shape=tuple(int(v) for v in world_shape),
    )
    spec = custom_spec or build_escape_room_spec(
        wall_thickness=wall_thickness,
        separator_thickness=separator_thickness,
        world_shape=world_shape,
    )
    runtime_source_world = source_world if source_world is not None else spec.world
    world_kwargs = _escape_room_world_args(spec)
    world_kwargs.update(runtime_kwargs)
    world_kwargs["source_world"] = runtime_source_world
    world_kwargs["world_shape"] = tuple(int(v) for v in world_shape)
    return EscapeRoom(**world_kwargs)


def export_escape_room_source_world(
    output_prefix: Path,
    *,
    wall_thickness: int = ESCAPE_ROOM_DEFAULT_WALL_THICKNESS,
    separator_thickness: int | None = None,
    world_shape: tuple[int, int, int] = (WORLD_X, WORLD_Y, WORLD_Z),
) -> None:
    # Export the stock authored room in the repo's `.npz` + `.json` format.
    #
    # This keeps the authored puzzle portable: importer tests, debugging
    # scripts, and external tools can all consume the same serialized
    # `SourceWorld` without rebuilding the room in Python first.
    spec = build_escape_room_spec(
        wall_thickness=wall_thickness,
        separator_thickness=separator_thickness,
        world_shape=world_shape,
    )
    metadata = dict(spec.world.metadata)
    metadata["origin_block_coords"] = [spec.world.origin_x, spec.world.origin_y, spec.world.origin_z]
    metadata["window_shape"] = list(spec.world.voxels.shape)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    voxels_path, metadata_path = exported_world_paths(output_prefix)
    np.savez_compressed(voxels_path, voxels=spec.world.voxels)
    metadata_path.write_text(json.dumps(metadata, indent=2))


__all__ = [
    "DoorSpec",
    "ESCAPE_ROOM_DEFAULT_WALL_THICKNESS",
    "ESCAPE_ROOM_SCENE_NAME",
    "EscapeRoomLayout",
    "EscapeRoomSpec",
    "build_escape_room_ascii_layout",
    "build_escape_room_spec",
    "create_escape_room",
    "default_escape_room_layout",
    "export_escape_room_source_world",
    "generate_escape_room_voxels",
    "validate_escape_room_special_objects",
]
