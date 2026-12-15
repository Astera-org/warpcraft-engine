from __future__ import annotations

from warpcraft.engine.execution_stream import create_on_execution_stream, on_execution_stream


# Build the fixed legacy comparison runtime.
#
# Unlike the newer envs, this one is intentionally narrow: it always starts
# from the stock authored benchmark room and only exposes a few benchmark knobs
# like spawn noise and random yaw.
@create_on_execution_stream
def create_legacy_escape_room(
    *,
    world_shape: tuple[int, int, int] | None = None,
    spawn_noise: float = 1.0,
    random_yaw: bool = True,
    **environment_kwargs,
):
    if world_shape is None:
        world_shape = LEGACY_ESCAPE_ROOM_WORLD_SHAPE
    return _create_legacy_escape_room_runtime(
        world_shape=world_shape,
        spawn_noise=spawn_noise,
        random_yaw=random_yaw,
        **environment_kwargs,
    )

from dataclasses import dataclass
import math

import warpcraft.engine.runtime_api as engine
import numpy as np
import torch
import warp as wp

from warpcraft.engine.constants import BLOCK_BEDROCK, BLOCK_DOOR, BLOCK_PUSH_BLOCK, BLOCK_STONE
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
from warpcraft.engine.source_world import SourceWorld

COLOR_DOOR_RED = 0xD93326
COLOR_PUSH_BLOCK_AMBER = 0xE6B84D
LEGACY_ESCAPE_ROOM_WORLD_SHAPE = (30, 10, 8)
LEGACY_ESCAPE_ROOM_SCENE_NAME = "legacy_escape_room"
LEGACY_ESCAPE_ROOM_DOOR_BONUSES = (50.0, 100.0, 200.0)
LEGACY_ESCAPE_ROOM_MAX_EPISODE_STEPS = 500
LEGACY_ESCAPE_ROOM_LOOK_DELTA_DEG = (3.0 * 0.04) * (180.0 / math.pi)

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
class LegacyEscapeRoomSpec:
    # CPU only. Authored packet for the fixed Genesis-compatibility benchmark.
    world: SourceWorld                      # CPU numpy voxels
    doors: tuple[DoorSpec, ...]             # CPU
    spawn_xyz: tuple[float, float, float]   # CPU
    spawn_yaw: float                        # CPU
    escape_x: float                         # CPU


def generate_legacy_escape_room_voxels(
    *,
    world_shape: tuple[int, int, int] = LEGACY_ESCAPE_ROOM_WORLD_SHAPE,
) -> tuple[np.ndarray, tuple[DoorSpec, ...]]:
    # Stamp the fixed benchmark geometry into voxels plus explicit door spans.
    #
    # This is the entire authored content of the legacy benchmark: one narrow
    # corridor, three doors, and the stock push blocks placed exactly where the
    # benchmark expects them.
    world_x, world_y, world_z = world_shape
    voxels = np.zeros(world_shape, dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_BEDROCK

    wall_height = min(world_z - 1, 4)
    wall_z = slice(1, wall_height)
    top_wall_y = 0
    bottom_wall_y = world_y - 1
    right_wall_x = world_x - 1
    door_y_min = 4
    door_y_max = 6

    voxels[:, top_wall_y, wall_z] = BLOCK_STONE
    voxels[:, bottom_wall_y, wall_z] = BLOCK_STONE
    voxels[right_wall_x, :, wall_z] = BLOCK_STONE

    door_specs: list[DoorSpec] = []
    for door_x in (20, 10, 0):
        voxels[door_x, :door_y_min, wall_z] = BLOCK_STONE
        voxels[door_x, door_y_max + 1 :, wall_z] = BLOCK_STONE
        voxels[door_x, door_y_min : door_y_max + 1, wall_z] = BLOCK_DOOR
        door_specs.append(
            DoorSpec(
                y_min=door_y_min,
                y_max=door_y_max,
                x_min=door_x,
                x_max=door_x,
                z_min=1,
                z_max=wall_height - 1,
            )
        )

    for block_x, block_y in (
        (22, 6),
        (23, 4),
        (24, 5),
        (12, 6),
        (12, 4),
        (14, 5),
        (3, 6),
        (2, 4),
    ):
        voxels[block_x, block_y, 1] = BLOCK_PUSH_BLOCK

    return voxels, tuple(door_specs)


def build_legacy_escape_room_spec(
    *,
    world_shape: tuple[int, int, int] = LEGACY_ESCAPE_ROOM_WORLD_SHAPE,
) -> LegacyEscapeRoomSpec:
    # Bundle the fixed benchmark room into the packet the runtime consumes.
    #
    # The spec is the handoff point from authored benchmark content to the
    # live runtime: world voxels, door spans, spawn pose, and escape boundary.
    voxels, doors = generate_legacy_escape_room_voxels(world_shape=world_shape)
    return LegacyEscapeRoomSpec(
        world=SourceWorld(
            voxels=voxels,
            origin_x=0,
            origin_y=0,
            origin_z=0,
            metadata={
                "scene": LEGACY_ESCAPE_ROOM_SCENE_NAME,
                "runtime_window_shape": list(world_shape),
            },
        ),
        doors=doors,
        spawn_xyz=(27.0, 5.0, 1.0),
        spawn_yaw=-0.5 * np.pi,
        escape_x=0.5,
    )


DOOR_PROXIMITY = 1.5
LEGACY_REWARD_ESCAPE = 500.0


class LegacyEscapeRoom(engine.Environment):
    # After __init__, the instance holds:
    #   self.spec           CPU  LegacyEscapeRoomSpec (frozen dataclass)
    #   self.spawn_noise    CPU  float
    #   self.random_yaw     CPU  bool
    #   self.door_z_min     CPU  int
    #   self.door_z_max     CPU  int
    # All inherited state (world, sliding, player, episode, camera, frame,
    # materials) uses the execution device. See engine/runtime_state.py and render_state.py.
    def __init__(
        self,
        *,
        spec: LegacyEscapeRoomSpec,
        spawn_noise: float = 1.0,
        random_yaw: bool = True,
        door_z_min: int = 0,
        door_z_max: int = 7,
        source_world,
        **world_kwargs,
    ) -> None:
        self.spec = spec                          # CPU
        self.spawn_noise = float(spawn_noise)     # CPU
        self.random_yaw = bool(random_yaw)        # CPU
        self.door_z_min = door_z_min              # CPU
        self.door_z_max = door_z_max              # CPU
        super().__init__(source_world=source_world, **world_kwargs)
        # Set by the room step kernel: 1 where this step opened a door.
        self.door_opened_this_step = torch.zeros(self.num_worlds, dtype=torch.int32, device=self.torch_device)
        self._spawn_reset_epoch = torch.zeros(self.num_worlds,dtype=torch.int32,device=self.torch_device)
        self.world_metadata["spawn_xyz"] = list(spec.spawn_xyz)
        self.world_metadata["spawn_yaw"] = float(spec.spawn_yaw)
        self.world_metadata["escape_x"] = float(spec.escape_x)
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
        # Assemble the standard engine step packet plus the small legacy-room
        # policy surface: door band, door proximity, door reward, and exit
        # reward.
        from warpcraft.engine.runtime_packets import build_standard_step_inputs

        from warpcraft.env.room_step_kernel import make_room_step_config, make_room_step_events


        return [
            *build_standard_step_inputs(self).kernel_prefix(),
            make_room_step_config(
                door_z_min=self.door_z_min,
                door_z_max=self.door_z_max,
                door_proximity=DOOR_PROXIMITY,
                door_open_reward=LEGACY_ESCAPE_ROOM_DOOR_BONUSES[0],
                boundary_escape_reward=LEGACY_REWARD_ESCAPE,
                allows_interaction=self.allows_interaction,
            ),
            make_room_step_events(self.door_opened_this_step),
            self.max_episode_steps,
        ]

    @on_execution_stream
    def reset_pending_worlds(self) -> None:
        # Reset only the requested worlds, reusing the fixed source world and
        # re-sampling spawn pose noise when that benchmark option is enabled.
        self.collect_pending_reset_world_indices()
        self.reset_selection.launch(self._reset_selected_worlds)

    def _reset_selected_worlds(self):
        from warpcraft.engine.runtime_packets import build_standard_reset_inputs
        from .reset_kernels import LegacySpawnRules,reset_legacy_spawn_kernel
        engine.reset_basic_worlds(self)
        context = build_standard_reset_inputs(self)
        rules = LegacySpawnRules()
        rules.position = wp.vec3(*self.spec.spawn_xyz)
        rules.yaw,rules.noise = self.spec.spawn_yaw,self.spawn_noise
        rules.random_yaw,rules.random_seed = int(self.random_yaw),self.rand_seed
        wp.launch(reset_legacy_spawn_kernel,dim=self.num_worlds,
            inputs=[self.reset_selection.indices_wp,context.player_state,context.sliding_window,
                    wp.from_torch(self._spawn_reset_epoch),rules],device=self.device)

    def source_render_policy(self):
        return None

    def close(self) -> None:
        super().close()


def _legacy_escape_room_world_args(
    spec: LegacyEscapeRoomSpec,
    *,
    spawn_noise: float = 1.0,
    random_yaw: bool = True,
):
    # Build the runtime policy bundle around the fixed benchmark room spec.
    #
    # This is where the legacy benchmark pins down its movement, inventory,
    # material tables, and room-step kernel config. The room content itself is
    # still authored separately in the spec above.
    from warpcraft.env.room_step_kernel import step_room_kernel

    door_z_min = min(d.z_min for d in spec.doors) if spec.doors else 0
    door_z_max = max(d.z_max for d in spec.doors) if spec.doors else 7

    movement = MovementConfig(
        player_half_width=0.30,
        player_height=0.60,
        eye_height=0.30,
        move_speed=12.0,
        jump_speed=0.0,
        jump_buffer_time=0.0,
        coyote_time=0.0,
        look_delta_deg=LEGACY_ESCAPE_ROOM_LOOK_DELTA_DEG,
        allow_pitch=False,
        fixed_pitch_deg=0.0,
        allow_backward=True,
        allow_strafe=False,
        allow_jump=False,
        camera_fov_deg=90.0,
    )
    starting_inventory = StartingInventory(selected_block=0, selected_count=0)
    spawn_noise = float(spawn_noise)
    random_yaw = bool(random_yaw)

    def face_color_table():
        # Make the key benchmark materials instantly recognizable in renders.
        face_colors = build_default_face_color_table()
        face_colors[BLOCK_DOOR, :] = COLOR_DOOR_RED
        face_colors[BLOCK_PUSH_BLOCK, :] = COLOR_PUSH_BLOCK_AMBER
        return face_colors

    def collision_solid_table():
        return build_default_collision_solid_table()

    def pushable_table():
        # In this benchmark, pushing is a puzzle mechanic tied to one block
        # type, not a general engine behavior.
        pushable = build_default_pushable_table()
        return mark_material_blocks(pushable, BLOCK_PUSH_BLOCK)

    def gravity_affected_table():
        # Keep pushed obstacle blocks subject to gravity once unsupported.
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
        spawn_noise=spawn_noise,
        random_yaw=random_yaw,
        name="legacy_escape_room",
        movement=movement,
        starting_inventory=starting_inventory,
        material_tables=material_tables(),
        max_episode_steps=LEGACY_ESCAPE_ROOM_MAX_EPISODE_STEPS,
        allows_interaction=True,
        step_kernel=step_room_kernel,
        door_z_min=door_z_min,
        door_z_max=door_z_max,
    )


def _create_legacy_escape_room_runtime(
    *,
    world_shape: tuple[int, int, int] = LEGACY_ESCAPE_ROOM_WORLD_SHAPE,
    spawn_noise: float = 1.0,
    random_yaw: bool = True,
    **environment_kwargs,
):
    # Construct the fixed legacy comparison environment.
    #
    # This benchmark is only meaningful if every run starts from the exact same
    # authored room, so the constructor intentionally rejects custom source
    # worlds and always wires in the stock benchmark spec.
    if "source_world" in environment_kwargs:
        raise ValueError("legacy_escape_room currently supports only the stock authored world")

    spec = build_legacy_escape_room_spec(world_shape=world_shape)
    world_kwargs = _legacy_escape_room_world_args(
        spec,
        spawn_noise=spawn_noise,
        random_yaw=random_yaw,
    )
    world_kwargs.update(environment_kwargs)
    world_kwargs["source_world"] = spec.world
    world_kwargs["world_shape"] = world_shape
    return LegacyEscapeRoom(**world_kwargs)


__all__ = [
    "LEGACY_ESCAPE_ROOM_DOOR_BONUSES",
    "LEGACY_ESCAPE_ROOM_SCENE_NAME",
    "LEGACY_ESCAPE_ROOM_WORLD_SHAPE",
    "LegacyEscapeRoomSpec",
    "build_legacy_escape_room_spec",
    "create_legacy_escape_room",
    "generate_legacy_escape_room_voxels",
]
