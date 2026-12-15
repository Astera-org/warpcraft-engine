from __future__ import annotations

from warpcraft.engine.execution_stream import create_on_execution_stream, on_execution_stream

# Reference implementation of the "library, not framework" env style.
#
# Big picture:
#   This file is meant to read from the outside in:
#   1. step an already-built world
#   2. create the stock many-rooms world
#   3. show the authored room tile and grid
#   4. explain the sampling and world-build helpers underneath
#
# The intent is that a reader can understand the whole env by scrolling top to
# bottom without first learning the engine internals.
from dataclasses import dataclass
from enum import IntEnum
import colorsys
import math

import warpcraft.engine.runtime_api as engine
import torch
import warp as wp

from warpcraft.engine.constants import (
    BLOCK_BEDROCK,
    BLOCK_DIRT,
    BLOCK_DOOR,
    BLOCK_GRASS,
    BLOCK_PUSH_BLOCK,
    BLOCK_STONE,
    MAX_EPISODE_STEPS,
    MAX_PERSISTENT_WINDOW_EDITS,
)
# The host room hash shares its multipliers with the device copy in kernels.py.
from .kernels import _ROOM_HASH_MUL, _ROOM_HASH_S, _ROOM_HASH_X, _ROOM_HASH_Y
from .blocks import (
    BLOCK_COLOR_0,
    BLOCK_COLOR_COUNT,
    BLOCK_COLOR_FIRST,
    BLOCK_COLOR_LAST,
)
from warpcraft.engine.material_tables import (
    MaterialTables,
    build_default_collision_solid_table,
    build_default_drawtype_table,
    build_default_face_color_table,
    build_default_gravity_affected_table,
    build_default_pushable_table,
    mark_material_block_range,
    mark_material_blocks,
)
from warpcraft.engine.runtime_policy import MovementConfig, StartingInventory
from warpcraft.engine.source_world import SourceWorld
from warpcraft.engine.ascii_layout import AsciiLayout, join_tiles, parse_ascii_layout
from warpcraft.engine.voxel_builder import DoorMarkerSpec, VoxelBuilderConfig, extrude_ascii_layout_to_voxels


ROOM_TILE = """
#############dddd#############
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
d............................d
d............................d
d............................d
d............................d
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#............................#
#############dddd#############
"""

ROOM_GRID = """
AAAAAAAAAA
AAAAAAAAAA
AAAAAAAAAA
AAAAAAAAAA
AAAAAAAAAA
AAAAAAAAAA
AAAAAAAAAA
AAAAAAAAAA
AAAAAAAAAA
AAAAAAAAAA
"""

PLACEHOLDERS = {
    "#": "wall ring",
    ".": "walkable floor and push-block candidate",
    "d": "door placeholder at the center of a wall",
    "A": "repeat the standard room tile here",
}

RANDOMNESS_RULES = {
    "doors": "deterministic shared-wall openings",
    "pushable_blocks": "GPU reset-time per-room floor sampling",
    "push_block_colors": "deterministic sampled-block color assignment",
    "roses": "GPU reset-time per-room flower sampling from remaining floor cells",
}

DOOR_PROXIMITY = 1.5
DOOR_OPEN_REWARD = 5.0
BOUNDARY_ESCAPE_REWARD = 500.0
UNLIMITED_PLACE_COUNT = 1_000_000


_WALL_MARKER = "#"
_DOOR_MARKER = "d"
_PUSH_BLOCK_CANDIDATE_MARKER = "."
_ROOM_GRID_ROOM_MARKER = "A"
_ROOM_HASH_SALT_DOOR = 101
_ROOM_HASH_SALT_FORCE = 202
_FORCE_SIDE_OFFSETS = (11, 17, 23, 29)
_FLOOR_BLOCKS = (BLOCK_BEDROCK,) * 5 + (BLOCK_DIRT,) * 2 + (BLOCK_GRASS,)


@create_on_execution_stream
def create_many_rooms(
    config: ManyRoomsConfig | None = None,
    *,
    room_tile: str = ROOM_TILE,
    room_grid: str = ROOM_GRID,
    world_shape: tuple[int, int, int] = (64, 64, 64),
    **environment_kwargs,
):
    from warpcraft.env.room_step_kernel import step_room_kernel

    if config is None:
        config = ManyRoomsConfig()
    built = build_many_rooms(config, room_tile=room_tile, room_grid=room_grid)
    floor_candidate_local_coords = _room_floor_candidate_local_coords(built.room_tile)
    reset_edit_capacity = _many_rooms_reset_edit_capacity(
        built.room_tile,
        built.room_grid,
        floor_candidate_local_coords=floor_candidate_local_coords,
    )
    requested_edit_capacity = int(environment_kwargs.pop("edit_capacity", reset_edit_capacity))
    max_episode_steps = int(environment_kwargs.pop("max_episode_steps", MAX_EPISODE_STEPS))
    return ManyRooms(
        config=config,
        spawn_absolute=built.spawn_absolute,
        room_tile_width=built.room_tile.width,
        room_tile_height=built.room_tile.height,
        room_grid_width=built.room_grid.width,
        room_grid_height=built.room_grid.height,
        floor_candidate_local_coords=floor_candidate_local_coords,
        name="many_rooms",
        movement=MovementConfig(),
        starting_inventory=StartingInventory(
            selected_block=BLOCK_PUSH_BLOCK,
            selected_count=UNLIMITED_PLACE_COUNT,
        ),
        material_tables=_build_block_behavior_tables(),
        step_kernel=step_room_kernel,
        max_episode_steps=max_episode_steps,
        allows_interaction=True,
        source_world=built.source_world,
        world_shape=tuple(int(v) for v in world_shape),
        edit_capacity=max(requested_edit_capacity, reset_edit_capacity, MAX_PERSISTENT_WINDOW_EDITS),
        **environment_kwargs,
    )


# Resolve the full authored many-rooms world in one place.
#
# This is the main "authoring story" function for the env:
#
# 1. parse the visible room tile
# 2. parse the visible room grid
# 3. build the deterministic door topology from those authored layouts
# 4. keep the authored source layout static (doors, floors, walls only)
# 5. extrude that static 2D layout into the final voxel `SourceWorld`
# 6. compute the spawn position inside the chosen spawn room
#
# If a reader understands this function and the constants above it, they
# understand how many-rooms is authored.
def build_many_rooms(
    config: ManyRoomsConfig | None = None,
    *,
    room_tile: str = ROOM_TILE,
    room_grid: str = ROOM_GRID,
) -> ManyRoomsBuild:
    if config is None:
        config = ManyRoomsConfig()
    parsed_tile = parse_ascii_layout(room_tile)
    parsed_grid = parse_ascii_layout(room_grid)
    sampled_layout = _build_static_layout(config, parsed_tile, parsed_grid)
    source_world = _extrude_layout_to_source_world(config, sampled_layout)
    return ManyRoomsBuild(
        config=config,
        room_tile=parsed_tile,
        room_grid=parsed_grid,
        sampled_layout=sampled_layout,
        source_world=source_world,
        spawn_absolute=_compute_spawn_position_in_room(config, parsed_tile, parsed_grid),
    )


# Resolve the authored room plan into one static layout with no reset-only objects.
#
# Floors, walls, and door topology live in the immutable source world. Episode
# objects such as colored push blocks and roses are added later by the GPU reset
# path so every episode can start fresh without rebuilding the source on CPU.
def _build_static_layout(
    config: ManyRoomsConfig,
    room_tile: AsciiLayout,
    room_grid: AsciiLayout,
) -> AsciiLayout:
    tiled = _repeat_room_tile_across_grid(
        room_grid,
        room_tile=room_tile,
    )
    return _carve_door_openings_between_rooms(tiled, config, room_tile=room_tile, room_grid=room_grid)


def _room_floor_candidate_local_coords(room_tile: AsciiLayout) -> tuple[tuple[int, int], ...]:
    return tuple((coord.col, coord.row) for coord in room_tile.positions(_PUSH_BLOCK_CANDIDATE_MARKER))


def _many_rooms_reset_edit_capacity(
    room_tile: AsciiLayout,
    room_grid: AsciiLayout,
    *,
    floor_candidate_local_coords: tuple[tuple[int, int], ...] | None = None,
) -> int:
    candidate_count = len(
        _room_floor_candidate_local_coords(room_tile)
        if floor_candidate_local_coords is None
        else floor_candidate_local_coords
    )
    max_push_count = min(10, candidate_count)
    remaining_after_push = max(candidate_count - max_push_count, 0)
    max_rose_count = min(5, remaining_after_push)
    return room_grid.width * room_grid.height * (max_push_count + max_rose_count)


def _repeat_room_tile_across_grid(
    room_grid: AsciiLayout,
    *,
    room_tile: AsciiLayout | None = None,
    room_tile_lookup=None,
) -> AsciiLayout:
    if room_tile is None and room_tile_lookup is None:
        raise ValueError("room_tile or room_tile_lookup is required")

    tiled_rows: list[tuple[AsciiLayout, ...]] = []
    for room_iy, row in enumerate(room_grid.rows):
        tiled_row: list[AsciiLayout] = []
        for room_ix, marker in enumerate(row):
            if marker != _ROOM_GRID_ROOM_MARKER:
                raise ValueError(f"unsupported room-grid marker: {marker!r}")
            if room_tile_lookup is not None:
                tiled_row.append(room_tile_lookup(room_ix, room_iy))
            else:
                assert room_tile is not None
                tiled_row.append(room_tile)
        tiled_rows.append(tuple(tiled_row))
    return join_tiles(tuple(tiled_rows))


def _carve_door_openings_between_rooms(
    layout: AsciiLayout,
    config: ManyRoomsConfig,
    *,
    room_tile: AsciiLayout,
    room_grid: AsciiLayout,
) -> AsciiLayout:
    rows = [list(row) for row in layout.rows]
    for coord in layout.positions(_DOOR_MARKER):
        rows[coord.row][coord.col] = _WALL_MARKER
    for room_ix in range(room_grid.width):
        for room_iy in range(room_grid.height):
            for side in RoomSide:
                if not _room_side_is_open_in_grid(room_grid, room_ix, room_iy, side):
                    continue
                for abs_x, abs_y in _room_side_door_slots(
                    room_tile,
                    room_ix,
                    room_iy,
                    side,
                    door_marker=_DOOR_MARKER,
                ):
                    rows[abs_y][abs_x] = _DOOR_MARKER
    return AsciiLayout(rows=tuple("".join(row) for row in rows))


# Extrude the sampled top-down layout into the dense voxel SourceWorld.
def _extrude_layout_to_source_world(config: ManyRoomsConfig, sampled_layout: AsciiLayout) -> SourceWorld:
    return extrude_ascii_layout_to_voxels(
        sampled_layout,
        VoxelBuilderConfig(
            world_height=config.world_z,
            floor_blocks=_FLOOR_BLOCKS,
            wall_block_id=BLOCK_STONE,
            wall_z_min=config.wall_z_min,
            wall_height=config.ceiling_z - config.wall_z_min,
            ceiling_block_id=BLOCK_STONE,
            ceiling_z=config.ceiling_z,
            object_markers={},
            door_markers={
                _DOOR_MARKER: DoorMarkerSpec(
                    block_id=BLOCK_DOOR,
                    z_min=config.door_z_min,
                    height=(config.door_z_max - config.door_z_min) + 1,
                    keep_wall_fill=True,
                )
            },
        ),
    )


class RoomSide(IntEnum):
    NEG_X = 0
    POS_X = 1
    NEG_Y = 2
    POS_Y = 3


class ManyRooms(engine.Environment):
    # Live runtime for the many-rooms environment.
    #
    # After __init__, the instance holds:
    #   self.config           CPU   ManyRoomsConfig (frozen scalars)
    #   self.spawn_absolute   CPU   tuple[float, float, float]
    #
    # Inherited from warpcraft.engine.Environment (set by super().__init__):
    #   self.world.source_world   device   [SX, SY, SZ] uint8, immutable base terrain
    #   self.world.voxels         device   [N, WX, WY, WZ] uint8, live mutable terrain
    #   self.world.placed_mask    device   [N, WX, WY, WZ] uint8, provenance
    #   self.world.edit_*         device   persistent edit overlay tensors
    #   self.sliding.*            device   sliding window bookkeeping tensors
    #   self.player.*             device   per-world agent state tensors
    #   self.episode.*            device   action/reward/done I/O tensors
    #   self.camera.*             device   derived camera basis (rebuilt before render)
    #   self.frame.*              device   render output (rgba, depth, hit_block)
    #   self.materials.*          device   block behavior tables (collision, pushable, etc.)
    def __init__(
        self,
        *,
        config: ManyRoomsConfig,
        spawn_absolute: tuple[float, float, float],
        room_tile_width: int,
        room_tile_height: int,
        room_grid_width: int,
        room_grid_height: int,
        floor_candidate_local_coords: tuple[tuple[int, int], ...],
        source_world,
        **world_kwargs,
    ) -> None:
        self.config = config                                              # CPU
        self.spawn_absolute = tuple(float(v) for v in spawn_absolute)     # CPU
        self.room_tile_width = int(room_tile_width)                       # CPU
        self.room_tile_height = int(room_tile_height)                     # CPU
        self.room_grid_width = int(room_grid_width)                       # CPU
        self.room_grid_height = int(room_grid_height)                     # CPU
        # The initial window is placed around the spawn column. Left to
        # default it centres on the source, so a spawn room away from the
        # middle put the player outside the window.
        self.spawn_source_xy = (int(self.spawn_absolute[0]) - int(source_world.origin_x),
                                int(self.spawn_absolute[1]) - int(source_world.origin_y))
        super().__init__(source_world=source_world, **world_kwargs)
        # Set by the room step kernel: 1 where this step opened a door.
        self.door_opened_this_step = torch.zeros(self.num_worlds, dtype=torch.int32, device=self.torch_device)
        candidate_x = [coord[0] for coord in floor_candidate_local_coords]
        candidate_y = [coord[1] for coord in floor_candidate_local_coords]
        if len(candidate_x) == 0:
            candidate_x = [0]
            candidate_y = [0]
        self.floor_candidate_count = int(len(floor_candidate_local_coords))
        self.floor_candidate_local_coords = tuple(floor_candidate_local_coords)            # CPU
        self.floor_candidate_local_x = torch.tensor(candidate_x, dtype=torch.int32, device=self.torch_device)
        self.floor_candidate_local_y = torch.tensor(candidate_y, dtype=torch.int32, device=self.torch_device)
        self.layout_reset_counter = torch.zeros(self.num_worlds, dtype=torch.int32, device=self.torch_device)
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
        # Assemble the one packet the shared room-step kernel needs.
        #
        # Almost everything in this packet is standard engine state: voxels,
        # player tensors, movement config, episode state, sliding-window state.
        # The only many-rooms-specific part is the small room-step config with
        # door height, door rewards, and the boundary escape reward.
        from warpcraft.engine.runtime_packets import build_standard_step_inputs

        from warpcraft.env.room_step_kernel import make_room_step_config, make_room_step_events

        return [
            *build_standard_step_inputs(self).kernel_prefix(),
            make_room_step_config(
                door_z_min=self.config.door_z_min,
                door_z_max=self.config.door_z_max,
                door_proximity=DOOR_PROXIMITY,
                door_open_reward=DOOR_OPEN_REWARD,
                boundary_escape_reward=BOUNDARY_ESCAPE_REWARD,
                allows_interaction=self.allows_interaction,
            ),
            make_room_step_events(self.door_opened_this_step),
            self.max_episode_steps,
        ]

    def _many_rooms_reset_component(self):
        from .kernels import make_many_rooms_reset_component

        footprint = _spawn_body_cells(
            (self.room_tile_width // 2, self.room_tile_height // 2), self.movement.player_half_width)
        (min_x, max_x), (min_y, max_y) = footprint
        return make_many_rooms_reset_component(
            random_seed=self.rand_seed,
            room_tile_width=self.room_tile_width,
            room_tile_height=self.room_tile_height,
            room_grid_width=self.room_grid_width,
            room_grid_height=self.room_grid_height,
            push_block_z=self.config.push_block_z,
            floor_candidate_count=self.floor_candidate_count,
            spawn_room=self.config.spawn_room,
            spawn_footprint=footprint,
            spawn_reserved_candidates=sum(min_x <= x <= max_x and min_y <= y <= max_y
                                          for x, y in self.floor_candidate_local_coords),
        )

    @on_execution_stream
    def reset_pending_worlds(self) -> None:
        # Reset requested worlds back to the authored static room layout, then
        # add fresh episode-specific objects entirely on the GPU.
        #
        # The immutable source world owns only fixed terrain: walls, floors,
        # doors, and spawn geometry. Each reset rebuilds colored push blocks and
        # roses into the persistent edit overlay so refills and far render see
        # the same reset-specific layout without mutating the source.
        self.collect_pending_reset_world_indices()
        self.reset_selection.launch(self._reset_selected_worlds)

    def _reset_selected_worlds(self):
        from warpcraft.engine.runtime_packets import build_standard_reset_inputs
        from warpcraft.engine.runtime_api import reset_basic_worlds
        from warpcraft.engine.selected_reset_kernels import write_selected_spawn_pose_kernel
        from .kernels import randomize_many_rooms_reset_layout_kernel
        reset_basic_worlds(self)
        world_indices = self.reset_selection.indices
        spawn_x,spawn_y,spawn_z = self.spawn_absolute
        position = wp.vec3(spawn_x+self.source_origin_x-self.initial_window_origin_x,
                           spawn_y+self.source_origin_y-self.initial_window_origin_y,
                           spawn_z+self.source_origin_z-self.initial_window_origin_z)
        reset_context = build_standard_reset_inputs(self)
        wp.launch(write_selected_spawn_pose_kernel,dim=self.num_worlds,
            inputs=[self.reset_selection.indices_wp,reset_context.player_state,
                    reset_context.sliding_window,position,0.0],device=self.device)
        world_indices_i32 = world_indices.to(dtype=torch.int32)
        wp.launch(
            randomize_many_rooms_reset_layout_kernel,
            dim=int(world_indices.numel()),
            inputs=[
                reset_context.world_storage,
                reset_context.sliding_window,
                reset_context.world_layout,
                self._many_rooms_reset_component(),
                wp.from_torch(world_indices_i32, dtype=wp.int32),
                wp.from_torch(self.layout_reset_counter, dtype=wp.int32),
                wp.from_torch(self.floor_candidate_local_x, dtype=wp.int32),
                wp.from_torch(self.floor_candidate_local_y, dtype=wp.int32),
            ],
            device=self.device,
            block_dim=64,
        )

    def close(self) -> None:
        super().close()


@dataclass(frozen=True)
class ManyRoomsConfig:
    # CPU only. Frozen scalars controlling vertical layer geometry and spawn room.
    world_z: int = 64
    wall_z_min: int = 8
    door_z_min: int = 8
    door_z_max: int = 10
    ceiling_z: int = 63
    push_block_z: int = 8
    spawn_room: tuple[int, int] = (5, 5)

    # Reject impossible authored room geometry before any layout or voxel work
    # happens. This keeps later helpers simple: they can assume the vertical
    # stack, spawn room, and door band all make physical sense.
    def __post_init__(self) -> None:
        if self.world_z <= 0:
            raise ValueError("many_rooms world_z must be positive")
        if self.wall_z_min < 0:
            raise ValueError("many_rooms wall_z_min must be non-negative")
        if self.door_z_min < self.wall_z_min:
            raise ValueError("many_rooms door_z_min must be at or above wall_z_min")
        if self.door_z_max < self.door_z_min:
            raise ValueError("many_rooms door_z_max must be >= door_z_min")
        if not 0 <= self.push_block_z < self.world_z:
            raise ValueError("many_rooms push_block_z must fit inside world_z")
        if not 0 <= self.ceiling_z < self.world_z:
            raise ValueError("many_rooms ceiling_z must fit inside world_z")
        if self.ceiling_z <= self.wall_z_min:
            raise ValueError("many_rooms ceiling_z must be above wall_z_min")
        spawn_x, spawn_y = self.spawn_room
        if spawn_x < 0 or spawn_y < 0:
            raise ValueError("many_rooms spawn_room must be non-negative")


@dataclass(frozen=True)
class ManyRoomsBuild:
    # CPU only. Build-time result — consumed once by create_many_rooms(),
    # then source_world is copied to the execution device.
    config: ManyRoomsConfig          # CPU  frozen scalars
    room_tile: AsciiLayout           # CPU  parsed ASCII template
    room_grid: AsciiLayout           # CPU  parsed ASCII grid
    sampled_layout: AsciiLayout      # CPU  static 2D floor/wall/door layout
    source_world: SourceWorld        # CPU  numpy voxels (uploaded to GPU by engine)
    spawn_absolute: tuple[float, float, float]


# The room-local cells (inclusive ranges on x and y) a body of the given half
# width covers when it stands at a spawn point on whole-number coordinates.
def _spawn_body_cells(spawn_local: tuple[int, int], half_width: float) -> tuple[tuple[int, int], tuple[int, int]]:
    return tuple((math.floor(centre - half_width), math.ceil(centre + half_width) - 1) for centre in spawn_local)


# Place the spawn point in the center of the configured spawn room.
def _compute_spawn_position_in_room(
    config: ManyRoomsConfig,
    room_tile: AsciiLayout,
    room_grid: AsciiLayout,
) -> tuple[float, float, float]:
    room_ix, room_iy = config.spawn_room
    if not (0 <= room_ix < room_grid.width and 0 <= room_iy < room_grid.height):
        raise ValueError("many_rooms spawn_room must be inside the room grid")
    x0 = room_ix * room_tile.width
    y0 = room_iy * room_tile.height
    center_x = room_tile.width // 2
    center_y = room_tile.height // 2
    return (float(x0 + center_x), float(y0 + center_y), float(config.push_block_z))


# Check whether one room wall is open in the resolved topology.
def room_side_is_open(config: ManyRoomsConfig, room_ix: int, room_iy: int, side: RoomSide) -> bool:
    room_grid = parse_ascii_layout(ROOM_GRID)
    return _room_side_is_open_in_grid(room_grid, room_ix, room_iy, side)


# Return the final voxel-space door coordinates for one room wall.
def compute_room_side_door_coords(
    config: ManyRoomsConfig,
    room_ix: int,
    room_iy: int,
    side: RoomSide,
) -> tuple[tuple[int, int, int], ...]:
    room_tile = parse_ascii_layout(ROOM_TILE)
    return _compute_room_side_door_coords(
        config,
        room_tile,
        room_ix,
        room_iy,
        side,
        door_marker=_DOOR_MARKER,
    )

def _build_block_behavior_tables() -> MaterialTables:
    face_colors = build_default_face_color_table()
    face_colors[BLOCK_DOOR, :] = 0xD93326
    face_colors[BLOCK_PUSH_BLOCK, :] = 0xE6B84D
    for color_idx, rgb in enumerate(_many_rooms_color_palette()):
        face_colors[BLOCK_COLOR_0 + color_idx, :] = rgb

    collision_solid = mark_material_block_range(build_default_collision_solid_table(), BLOCK_COLOR_FIRST, BLOCK_COLOR_LAST)
    collision_solid = mark_material_blocks(collision_solid, BLOCK_PUSH_BLOCK, BLOCK_DOOR)

    pushable = mark_material_block_range(build_default_pushable_table(), BLOCK_COLOR_FIRST, BLOCK_COLOR_LAST)
    pushable = mark_material_blocks(pushable, BLOCK_PUSH_BLOCK)

    gravity_affected = mark_material_block_range(
        build_default_gravity_affected_table(),
        BLOCK_COLOR_FIRST,
        BLOCK_COLOR_LAST,
    )
    gravity_affected = mark_material_blocks(gravity_affected, BLOCK_PUSH_BLOCK)

    from warpcraft.engine.default_textures import (
        build_default_texture_tables_rgba,
        build_default_xcross_texture_tables_rgba,
    )
    atlas_rgba, face_tex = build_default_texture_tables_rgba()
    xcross_atlas_rgba, xcross_index = build_default_xcross_texture_tables_rgba()
    return MaterialTables(
        face_colors=face_colors,
        collision_solid=collision_solid,
        pushable=pushable,
        gravity_affected=gravity_affected,
        texture_atlas_rgba=atlas_rgba,
        face_texture_index=face_tex,
        drawtype=build_default_drawtype_table(),
        xcross_texture_atlas_rgba=xcross_atlas_rgba,
        xcross_texture_index=xcross_index,
    )


def _room_hash(room_ix: int, room_iy: int, salt: int) -> int:
    value = (room_ix * _ROOM_HASH_X) ^ (room_iy * _ROOM_HASH_Y) ^ (salt * _ROOM_HASH_S)
    value &= 0xFFFFFFFF
    value ^= value >> 16
    value = (value * _ROOM_HASH_MUL) & 0xFFFFFFFF
    value ^= value >> 16
    return value & 0xFFFFFFFF


def _opposite_side(side: RoomSide) -> RoomSide:
    if side == RoomSide.NEG_X:
        return RoomSide.POS_X
    if side == RoomSide.POS_X:
        return RoomSide.NEG_X
    if side == RoomSide.NEG_Y:
        return RoomSide.POS_Y
    return RoomSide.NEG_Y


def _neighbor_room(room_ix: int, room_iy: int, side: RoomSide) -> tuple[int, int]:
    if side == RoomSide.NEG_X:
        return (room_ix - 1, room_iy)
    if side == RoomSide.POS_X:
        return (room_ix + 1, room_iy)
    if side == RoomSide.NEG_Y:
        return (room_ix, room_iy - 1)
    return (room_ix, room_iy + 1)


def _room_in_bounds(room_grid: AsciiLayout, room_ix: int, room_iy: int) -> bool:
    return 0 <= room_ix < room_grid.width and 0 <= room_iy < room_grid.height


def _boundary_side_is_open(room_grid: AsciiLayout, room_ix: int, room_iy: int, side: RoomSide) -> bool:
    next_ix, next_iy = _neighbor_room(room_ix, room_iy, side)
    return not _room_in_bounds(room_grid, next_ix, next_iy)


def _interior_wall_seed(room_ix: int, room_iy: int, side: RoomSide) -> int:
    next_ix, next_iy = _neighbor_room(room_ix, room_iy, side)
    ax, bx = sorted((room_ix, next_ix))
    ay, by = sorted((room_iy, next_iy))
    return _room_hash(ax * 1000 + bx, ay * 1000 + by, _ROOM_HASH_SALT_DOOR)


def _room_side_priority(room_ix: int, room_iy: int, side: RoomSide) -> int:
    return _room_hash(room_ix, room_iy, _ROOM_HASH_SALT_FORCE + _FORCE_SIDE_OFFSETS[int(side)])


def _base_room_side_is_open(room_grid: AsciiLayout, room_ix: int, room_iy: int, side: RoomSide) -> bool:
    if _boundary_side_is_open(room_grid, room_ix, room_iy, side):
        return True
    return (_interior_wall_seed(room_ix, room_iy, side) % 4) != 0


def _room_side_forced_open(room_grid: AsciiLayout, room_ix: int, room_iy: int, side: RoomSide) -> bool:
    base_open = {
        candidate: _base_room_side_is_open(room_grid, room_ix, room_iy, candidate)
        for candidate in RoomSide
    }
    open_count = sum(1 for is_open in base_open.values() if is_open)
    if open_count >= 2 or base_open[side]:
        return False

    closed_sides = [candidate for candidate in RoomSide if not base_open[candidate]]
    need = 2 - open_count
    closed_sides.sort(key=lambda candidate: _room_side_priority(room_ix, room_iy, candidate))
    return side in closed_sides[:need]


def _room_side_is_open_in_grid(room_grid: AsciiLayout, room_ix: int, room_iy: int, side: RoomSide) -> bool:
    if _base_room_side_is_open(room_grid, room_ix, room_iy, side):
        return True
    if _room_side_forced_open(room_grid, room_ix, room_iy, side):
        return True

    next_ix, next_iy = _neighbor_room(room_ix, room_iy, side)
    if not _room_in_bounds(room_grid, next_ix, next_iy):
        return False
    return _room_side_forced_open(room_grid, next_ix, next_iy, _opposite_side(side))


def _local_door_slots(room_tile: AsciiLayout, side: RoomSide, *, door_marker: str) -> tuple[tuple[int, int], ...]:
    coords: list[tuple[int, int]] = []
    for row_idx, row in enumerate(room_tile.rows):
        for col_idx, marker in enumerate(row):
            if marker != door_marker:
                continue
            if side == RoomSide.NEG_X and col_idx == 0:
                coords.append((col_idx, row_idx))
            elif side == RoomSide.POS_X and col_idx == room_tile.width - 1:
                coords.append((col_idx, row_idx))
            elif side == RoomSide.NEG_Y and row_idx == 0:
                coords.append((col_idx, row_idx))
            elif side == RoomSide.POS_Y and row_idx == room_tile.height - 1:
                coords.append((col_idx, row_idx))
    return tuple(coords)


def _room_side_door_slots(
    room_tile: AsciiLayout,
    room_ix: int,
    room_iy: int,
    side: RoomSide,
    *,
    door_marker: str,
) -> tuple[tuple[int, int], ...]:
    x0 = room_ix * room_tile.width
    y0 = room_iy * room_tile.height
    return tuple((x0 + local_x, y0 + local_y) for local_x, local_y in _local_door_slots(room_tile, side, door_marker=door_marker))


def _compute_room_side_door_coords(
    config: ManyRoomsConfig,
    room_tile: AsciiLayout,
    room_ix: int,
    room_iy: int,
    side: RoomSide,
    *,
    door_marker: str,
) -> tuple[tuple[int, int, int], ...]:
    coords_2d = _room_side_door_slots(room_tile, room_ix, room_iy, side, door_marker=door_marker)
    return tuple(
        (abs_x, abs_y, local_z)
        for local_z in range(config.door_z_min, config.door_z_max + 1)
        for abs_x, abs_y in coords_2d
    )


# One color per push-block color, with hues spread evenly around the circle;
# saturation and value cycle in threes so neighboring hues stay apart.
def _many_rooms_color_palette() -> list[int]:
    colors: list[int] = []
    for idx in range(BLOCK_COLOR_COUNT):
        hue = idx / BLOCK_COLOR_COUNT
        saturation = 0.7 + float(idx % 3) * 0.1
        value = 0.7 + float((idx + 1) % 3) * 0.1
        red, green, blue = colorsys.hsv_to_rgb(hue, saturation, value)
        colors.append((int(red * 255) << 16) | (int(green * 255) << 8) | int(blue * 255))
    return colors


__all__ = [
    "BOUNDARY_ESCAPE_REWARD",
    "DOOR_OPEN_REWARD",
    "DOOR_PROXIMITY",
    "ManyRoomsBuild",
    "ManyRoomsConfig",
    "PLACEHOLDERS",
    "RANDOMNESS_RULES",
    "ROOM_GRID",
    "ROOM_TILE",
    "RoomSide",
    "UNLIMITED_PLACE_COUNT",
    "build_many_rooms",
    "create_many_rooms",
    "compute_room_side_door_coords",
    "room_side_is_open",
]
