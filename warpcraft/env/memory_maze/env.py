from __future__ import annotations

from warpcraft.engine.execution_stream import create_on_execution_stream, on_execution_stream

from warpcraft.env.maze.materials import build_maze_material_tables


# Build the live memory-maze runtime for one supported maze size.
#
# Memory maze always generates episodes from the stored maze bank. The only
# caller-controlled geometry knob is the runtime `world_shape`.
@create_on_execution_stream
def create_memory_maze(
    maze_size: int = 9,
    *,
    world_shape: tuple[int, int, int] | None = None,
    **environment_kwargs,
):
    # Build a live Memory Maze env backed by the generated maze-bank episode.
    if world_shape is None:
        world_shape = (WORLD_X, WORLD_Y, WORLD_Z)
    for removed_arg in ("source_origin_x", "source_origin_y", "source_origin_z"):
        if removed_arg in environment_kwargs:
            raise TypeError(f"create_memory_maze uses SourceWorld origin fields directly; remove {removed_arg}")
    if maze_size not in VALID_MEMORY_MAZE_SIZES:
        raise ValueError(f"unsupported memory maze size: {maze_size}")
    maze_size = int(maze_size)
    variant = VARIANTS[maze_size]
    if "source_world" in environment_kwargs:
        raise TypeError("create_memory_maze does not accept explicit source_world; it always generates episodes from the maze bank")
    runtime_window_shape = tuple(int(v) for v in world_shape)
    initial_episode = build_memory_maze_episode(
        maze_size,
        int(environment_kwargs.get("rand_seed", 42)),
        0,
        world_shape=runtime_window_shape,
    )
    source_world = SourceWorld(
        voxels=initial_episode.voxels,
        origin_x=0,
        origin_y=0,
        origin_z=0,
        metadata={
            "coordinate_system": "z_up",
            "scene": "memory_maze",
            "maze_size": int(maze_size),
            "window_shape": list(runtime_window_shape),
        },
    )
    validate_memory_maze_world_shape(maze_size, runtime_window_shape)
    runtime_kwargs = {
        key: value
        for key, value in environment_kwargs.items()
        if key not in {"source_world", "world_shape", "max_episode_steps"}
    }
    max_episode_steps = int(environment_kwargs.get("max_episode_steps", variant.episode_steps))

    from warpcraft.env.maze.kernels import step_memory_maze_kernel

    # Memory Maze's defaults; a standard world option the caller passes (a
    # movement, say) replaces its default instead of colliding with it.
    options = dict(
        name="memory_maze",
        movement=MEMORY_MAZE_MOVEMENT,
        starting_inventory=StartingInventory(),
        material_tables=build_maze_material_tables(
            face_colors=_memory_maze_face_color_table(),
            collision_solid=_memory_maze_collision_solid_table(),
        ),
        max_episode_steps=max_episode_steps,
        allows_interaction=False,
    )
    options.update(runtime_kwargs)
    return MemoryMaze(
        maze_size=maze_size,
        variant=variant,
        step_kernel=step_memory_maze_kernel,
        source_world=source_world,
        world_shape=runtime_window_shape,
        **options,
    )


from dataclasses import dataclass

import warpcraft.engine.runtime_api as engine
import numpy as np
import torch
import warp as wp

from warpcraft.engine.constants import ENV_BLOCK_ID_BASE, WORLD_X, WORLD_Y, WORLD_Z
from warpcraft.engine.contracts import ActionStep, LocomotionAction, LookAction
from warpcraft.engine.material_tables import (
    build_default_collision_solid_table,
    build_default_face_color_table,
)
from warpcraft.engine.runtime_policy import MovementConfig, StartingInventory
from warpcraft.engine.source_world import SourceWorld

from .bank import MemoryMazeBankEntry, select_memory_maze_bank_entry

BLOCK_MEMORY_FLOOR = ENV_BLOCK_ID_BASE + 0
BLOCK_MEMORY_WALL_BLUE = ENV_BLOCK_ID_BASE + 1
BLOCK_MEMORY_WALL_CERISE = ENV_BLOCK_ID_BASE + 2
BLOCK_MEMORY_WALL_GREEN_BRIGHT = ENV_BLOCK_ID_BASE + 3
BLOCK_MEMORY_WALL_GREEN = ENV_BLOCK_ID_BASE + 4
BLOCK_MEMORY_WALL_PURPLE = ENV_BLOCK_ID_BASE + 5
BLOCK_MEMORY_WALL_RED_BRIGHT = ENV_BLOCK_ID_BASE + 6
BLOCK_MEMORY_WALL_RED = ENV_BLOCK_ID_BASE + 7
BLOCK_MEMORY_WALL_YELLOW = ENV_BLOCK_ID_BASE + 8
BLOCK_MEMORY_TARGET_RED = ENV_BLOCK_ID_BASE + 9
BLOCK_MEMORY_TARGET_GREEN = ENV_BLOCK_ID_BASE + 10
BLOCK_MEMORY_TARGET_BLUE = ENV_BLOCK_ID_BASE + 11
BLOCK_MEMORY_TARGET_PURPLE = ENV_BLOCK_ID_BASE + 12
BLOCK_MEMORY_TARGET_YELLOW = ENV_BLOCK_ID_BASE + 13
BLOCK_MEMORY_TARGET_SALMON = ENV_BLOCK_ID_BASE + 14

MAX_MEMORY_MAZE_TARGETS = 6
MEMORY_MAZE_CELL_SCALE = 2
MEMORY_MAZE_FLOOR_Z = 7
MEMORY_MAZE_WALL_Z_MIN = 8
MEMORY_MAZE_WALL_Z_MAX = 10
MEMORY_MAZE_TARGET_Z = MEMORY_MAZE_FLOOR_Z + 1
MEMORY_MAZE_TARGET_PROXIMITY = 0.8
MEMORY_MAZE_PLAYER_HALF_WIDTH = 0.2
MEMORY_MAZE_PLAYER_HEIGHT = 1.2
MEMORY_MAZE_PLAYER_SPEED = 12.0
MEMORY_MAZE_LOOK_DELTA_DEG = 6.875
MEMORY_MAZE_EYE_HEIGHT = 1.1
MEMORY_MAZE_CAMERA_FORWARD_OFFSET = 0.15
MEMORY_MAZE_CAMERA_FOV_DEG = 80.0
MEMORY_MAZE_FIXED_PITCH_DEG = -5.712

COLOR_MEMORY_FLOOR = 0x596B8C
COLOR_MEMORY_WALL_BLUE = 0x1F73B0
COLOR_MEMORY_WALL_CERISE = 0xA84066
COLOR_MEMORY_WALL_GREEN_BRIGHT = 0xA6C49C
COLOR_MEMORY_WALL_GREEN = 0x54784C
COLOR_MEMORY_WALL_PURPLE = 0x454FB0
COLOR_MEMORY_WALL_RED_BRIGHT = 0xD67A69
COLOR_MEMORY_WALL_RED = 0x8F211A
COLOR_MEMORY_WALL_YELLOW = 0xC4A826
COLOR_MEMORY_TARGET_RED = 0xC52C23
COLOR_MEMORY_TARGET_GREEN = 0x73C566
COLOR_MEMORY_TARGET_BLUE = 0x2DA2FC
COLOR_MEMORY_TARGET_PURPLE = 0x6C7AE7
COLOR_MEMORY_TARGET_YELLOW = 0xFFE044
COLOR_MEMORY_TARGET_SALMON = 0xFF947C

TARGET_BORDER_RGB = (
    (170, 38, 30),
    (99, 170, 88),
    (39, 140, 217),
    (93, 105, 199),
    (220, 193, 59),
    (220, 128, 107),
)

VALID_MEMORY_MAZE_SIZES = (9, 11, 13, 15)


@dataclass(frozen=True)
class MemoryMazeVariant:
    # CPU only. One supported maze size with generation limits and episode budget.
    maze_size: int
    grid_side: int
    n_targets: int
    episode_steps: int
    max_rooms: int
    room_min_size: int
    room_max_size: int


VARIANTS = {
    9: MemoryMazeVariant(9, 11, 3, 1000, 6, 3, 5),
    11: MemoryMazeVariant(11, 13, 4, 2000, 6, 3, 5),
    13: MemoryMazeVariant(13, 15, 5, 3000, 6, 3, 5),
    15: MemoryMazeVariant(15, 17, 6, 4000, 9, 3, 3),
}

WALL_TEXTURE_BLOCKS = (
    BLOCK_MEMORY_WALL_BLUE,
    BLOCK_MEMORY_WALL_CERISE,
    BLOCK_MEMORY_WALL_GREEN_BRIGHT,
    BLOCK_MEMORY_WALL_GREEN,
    BLOCK_MEMORY_WALL_PURPLE,
    BLOCK_MEMORY_WALL_RED_BRIGHT,
    BLOCK_MEMORY_WALL_RED,
    BLOCK_MEMORY_WALL_YELLOW,
)

TARGET_BLOCKS = (
    BLOCK_MEMORY_TARGET_RED,
    BLOCK_MEMORY_TARGET_GREEN,
    BLOCK_MEMORY_TARGET_BLUE,
    BLOCK_MEMORY_TARGET_PURPLE,
    BLOCK_MEMORY_TARGET_YELLOW,
    BLOCK_MEMORY_TARGET_SALMON,
)


def choose_maze_wall_block(texture_index: int) -> int:
    return WALL_TEXTURE_BLOCKS[texture_index % len(WALL_TEXTURE_BLOCKS)]


def choose_maze_target_block(target_index: int) -> int:
    return TARGET_BLOCKS[target_index % len(TARGET_BLOCKS)]


def compute_maze_border_width(render_height: int) -> int:
    return max(1, int(2 * (render_height // 64) ** 0.5))


@dataclass(frozen=True)
class MemoryMazeEpisode:
    # CPU reference episode used for authoring and validation.
# Live resets select and stamp episodes on the execution device.
    layout: MemoryMazeBankEntry                         # CPU
    variant: MemoryMazeVariant                          # CPU
    maze_seed: int                                      # CPU
    grid_origin_x: int                                  # CPU
    grid_origin_y: int                                  # CPU
    spawn_cell: tuple[int, int]                         # CPU
    spawn_pos: tuple[float, float, float]               # CPU
    active_target_cells: tuple[tuple[int, int], ...]    # CPU
    target_positions: tuple[tuple[float, float], ...]   # CPU
    current_target: int                                 # CPU
    voxels: np.ndarray                                  # CPU numpy uint8


def validate_memory_maze_world_shape(
    size: int,
    world_shape: tuple[int, int, int],
) -> None:
    if size not in VARIANTS:
        raise ValueError(f"unsupported memory maze size: {size}")

    world_x, world_y, world_z = (int(v) for v in world_shape)
    if world_x <= 0 or world_y <= 0 or world_z <= 0:
        raise ValueError(f"world_shape must be positive, got {world_shape}")

    variant = VARIANTS[size]
    world_span = variant.grid_side * MEMORY_MAZE_CELL_SCALE
    min_world_z = MEMORY_MAZE_WALL_Z_MAX + 1
    if world_x < world_span or world_y < world_span:
        raise ValueError(
            f"world_shape {world_shape} is too small for memory maze size {size}; "
            f"need at least ({world_span}, {world_span}, {min_world_z})"
        )
    if world_z < min_world_z:
        raise ValueError(
            f"world_shape {world_shape} is too short for memory maze vertical stack; "
            f"need z >= {min_world_z}"
        )


def compute_maze_cell_center(
    grid_origin_x: int,
    grid_origin_y: int,
    cell: tuple[int, int],
) -> tuple[float, float, float]:
    row, col = cell
    return (
        float(grid_origin_x + col * MEMORY_MAZE_CELL_SCALE + 1),
        float(grid_origin_y + row * MEMORY_MAZE_CELL_SCALE + 1),
        float(MEMORY_MAZE_FLOOR_Z + 1),
    )


def compute_maze_episode_seed(world_seed: int, maze_size: int, episode_counter: int, salt: int) -> int:
    return (
        (world_seed & 0xFFFFFFFF)
        ^ ((maze_size * 0x9E3779B9) & 0xFFFFFFFF)
        ^ ((episode_counter * 0x85EBCA6B) & 0xFFFFFFFF)
        ^ (salt & 0xFFFFFFFF)
    ) & 0x7FFFFFFF


def build_memory_maze_episode(
    size: int,
    world_seed: int,
    episode_counter: int,
    *,
    world_shape: tuple[int, int, int] = (WORLD_X, WORLD_Y, WORLD_Z),
) -> MemoryMazeEpisode:
    # Build one full playable episode from the pre-generated layout bank.
    #
    # This is the main authored-content function for memory maze. It chooses
    # one stored layout, samples the spawn cell and active target order, then
    # stamps the floor, walls, and active targets into the dense voxel world
    # used for that episode reset.
    validate_memory_maze_world_shape(size, world_shape)
    variant = VARIANTS[size]
    _, layout = select_memory_maze_bank_entry(size, int(world_seed), int(episode_counter))
    maze_seed = int(layout.maze_seed)
    world_x, world_y, world_z = (int(v) for v in world_shape)

    world_span = variant.grid_side * MEMORY_MAZE_CELL_SCALE
    grid_origin_x = (world_x - world_span) // 2
    grid_origin_y = (world_y - world_span) // 2
    rng = np.random.RandomState(compute_maze_episode_seed(world_seed, size, episode_counter, 0x1234ABCD))

    spawn_cell = layout.spawn_cells[int(rng.randint(len(layout.spawn_cells)))]
    shuffled_targets = list(layout.target_cells)
    rng.shuffle(shuffled_targets)
    active_target_cells = tuple(shuffled_targets[: variant.n_targets])
    current_target = int(rng.randint(variant.n_targets))

    voxels = np.zeros((world_x, world_y, world_z), dtype=np.uint8)
    voxels[
        grid_origin_x:grid_origin_x + world_span,
        grid_origin_y:grid_origin_y + world_span,
        MEMORY_MAZE_FLOOR_Z,
    ] = BLOCK_MEMORY_FLOOR

    for row, line in enumerate(layout.grid_lines):
        for col, ch in enumerate(line):
            if ch != "*" and not ch.isdigit():
                continue
            x0 = grid_origin_x + col * MEMORY_MAZE_CELL_SCALE
            y0 = grid_origin_y + row * MEMORY_MAZE_CELL_SCALE
            block = choose_maze_wall_block(7 if ch == "*" else int(ch))
            voxels[
                x0:x0 + MEMORY_MAZE_CELL_SCALE,
                y0:y0 + MEMORY_MAZE_CELL_SCALE,
                MEMORY_MAZE_WALL_Z_MIN:MEMORY_MAZE_WALL_Z_MAX + 1,
            ] = block

    target_positions: list[tuple[float, float]] = []
    for target_idx, cell in enumerate(active_target_cells):
        tx, ty, _ = compute_maze_cell_center(grid_origin_x, grid_origin_y, cell)
        voxels[int(tx), int(ty), MEMORY_MAZE_TARGET_Z] = choose_maze_target_block(target_idx)
        target_positions.append((tx, ty))

    spawn_pos = compute_maze_cell_center(grid_origin_x, grid_origin_y, spawn_cell)
    return MemoryMazeEpisode(
        layout=layout,
        variant=variant,
        maze_seed=maze_seed,
        grid_origin_x=grid_origin_x,
        grid_origin_y=grid_origin_y,
        spawn_cell=spawn_cell,
        spawn_pos=spawn_pos,
        active_target_cells=active_target_cells,
        target_positions=tuple(target_positions),
        current_target=current_target,
        voxels=voxels,
    )

MEMORY_MAZE_BORDER_SCALE = 255.0 * 0.7 / 220.0


@dataclass(frozen=True)
class MemoryMazeState:
    # All tensors live on GPU (or CPU in exec_mode=0).
    target_pos: torch.Tensor            # [N, 6, 2] float32
    current_target: torch.Tensor        # [N] int32
    targets_obtained: torch.Tensor      # [N] int32
    layout_seed: torch.Tensor           # [N] int32
    episode_index: torch.Tensor         # [N] int32
    spawn_cell: torch.Tensor            # [N, 2] int32
    grid_origin: torch.Tensor           # [N, 2] int32
    target_border_colors: torch.Tensor  # [6, 3] uint8
    target_border_colors_wp: object     # Warp view of target_border_colors


class MemoryMaze(engine.Environment):
    # After __init__, the instance holds:
    #   self.maze_size    CPU  int
    #   self.variant      CPU  MemoryMazeVariant (frozen dataclass)
    #   self.env_state    GPU  MemoryMazeState (episode tensors + shared color table/view)
    # All inherited state (world, sliding, player, episode, camera, frame,
    # materials) uses the execution device. See engine/runtime_state.py and render_state.py.
    def __init__(self, *, maze_size: int, variant: MemoryMazeVariant, source_world, **world_kwargs) -> None:
        self.maze_size = int(maze_size)       # CPU
        self.variant = variant                # CPU
        super().__init__(source_world=source_world, **world_kwargs)
        from warpcraft.engine.system_list import System
        self.systems = [
            System(
                name="step",
                launch=engine.launch_step_kernel,
                reads=("world_storage", "block_rules", "player_state", "memory_maze_state"),
                writes=("world_storage", "player_state", "episode_state", "memory_maze_state"),
            ),
        ]
        self.use_graph_capture = True
        self.reset()

    def initialize_env_state(self) -> MemoryMazeState:
        return _configure_memory_maze_runtime(self)

    def step_kernel_inputs(self) -> list[object]:
        # Assemble the standard engine step packet plus the memory-maze target
        # state used by the maze-specific Warp kernel.
        from warpcraft.engine.runtime_packets import build_standard_step_inputs

        from warpcraft.env.maze.kernels import make_memory_maze_component

        maze_state = _memory_maze_state(self)
        return [
            *build_standard_step_inputs(self).kernel_prefix(),
            make_memory_maze_component(
                target_pos=wp.from_torch(maze_state.target_pos, dtype=wp.float32),
                current_target=wp.from_torch(maze_state.current_target, dtype=wp.int32),
                targets_obtained=wp.from_torch(maze_state.targets_obtained, dtype=wp.int32),
                layout_seed=wp.from_torch(maze_state.layout_seed, dtype=wp.int32),
                n_targets=self.variant.n_targets,
                target_proximity_sq=float(MEMORY_MAZE_TARGET_PROXIMITY * MEMORY_MAZE_TARGET_PROXIMITY),
                maze_size=self.maze_size,
            ),
            self.max_episode_steps,
        ]

    def convert_action(self, action: object) -> ActionStep:
        # Translate the small discrete RL action space into the richer engine
        # action struct used by the shared step pipeline.
        if isinstance(action, ActionStep):
            return action
        try:
            action_code = int(action)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"memory_maze action must be an int-like code or ActionStep, got {action!r}") from exc
        mapping = {
            0: ActionStep(),
            1: ActionStep(locomotion=LocomotionAction.FORWARD),
            2: ActionStep(look=LookAction.LOOK_LEFT),
            3: ActionStep(look=LookAction.LOOK_RIGHT),
            4: ActionStep(locomotion=LocomotionAction.FORWARD, look=LookAction.LOOK_LEFT),
            5: ActionStep(locomotion=LocomotionAction.FORWARD, look=LookAction.LOOK_RIGHT),
        }
        if action_code not in mapping:
            raise ValueError(f"invalid memory_maze action code {action_code}; expected 0..5")
        return mapping[action_code]

    def close(self) -> None:
        super().close()

    def render_overlay(self, world_indices=None) -> None:
        # Draw the colored target border after the main world render.
        #
        # The maze gameplay depends on a UI-like border that shows the current
        # target color. That overlay is env-specific, so it lives here rather
        # than in the shared render pipeline.
        from warpcraft.env.maze.kernels import (
            draw_memory_maze_target_border_for_worlds_kernel,
            draw_memory_maze_target_border_kernel,
        )

        maze_state = _memory_maze_state(self)
        # A player render passes one slot per world with -1 for the worlds it
        # skipped; drawing the whole batch used to repaint those cached frames.
        if world_indices is not None:
            wp.launch(
                draw_memory_maze_target_border_for_worlds_kernel,
                dim=(int(world_indices.numel()), self.render_height, self.render_width),
                inputs=[
                    wp.from_torch(world_indices.to(dtype=torch.int32), dtype=wp.int32),
                    maze_state.current_target,
                    maze_state.target_border_colors_wp,
                    self.bindings.frame.rgba,
                    self.render_width,
                    self.render_height,
                    compute_maze_border_width(self.render_height),
                ],
                device=self.device,
                block_dim=128,
            )
            return

        wp.launch(
            draw_memory_maze_target_border_kernel,
            dim=(self.num_worlds, self.render_height, self.render_width),
            inputs=[
                maze_state.current_target,
                maze_state.target_border_colors_wp,
                self.bindings.frame.rgba,
                self.render_width,
                self.render_height,
                compute_maze_border_width(self.render_height),
            ],
            device=self.device,
            block_dim=128,
        )

    @on_execution_stream
    def reset_pending_worlds(self):
        self.reset_selection.launch_pending_resets(self.bindings.episode,self.auto_reset,
            lambda: _reset_memory_maze_worlds(self,self.reset_selection.indices))

    def source_render_policy(self):
        return None


def _memory_maze_state(environment) -> MemoryMazeState:
    state = environment.env_state
    if isinstance(state, MemoryMazeState):
        return state
    raise RuntimeError("memory maze runtime state is not configured")


def _configure_memory_maze_runtime(environment) -> MemoryMazeState:
    # Allocate the extra per-world tensors memory maze needs beyond the shared
    # engine runtime: active targets, collected targets, episode counters, and
    # the small color table used by the render overlay.
    environment.env_name = "memory_maze"
    border_colors = torch.from_numpy(build_border_color_table()).to(environment.torch_device)
    state = MemoryMazeState(
        target_pos=torch.zeros(
            (environment.num_worlds, MAX_MEMORY_MAZE_TARGETS, 2),
            dtype=torch.float32,
            device=environment.torch_device,
        ),
        current_target=torch.full((environment.num_worlds,), -1, dtype=torch.int32, device=environment.torch_device),
        targets_obtained=torch.zeros((environment.num_worlds,), dtype=torch.int32, device=environment.torch_device),
        layout_seed=torch.full((environment.num_worlds,), -1, dtype=torch.int32, device=environment.torch_device),
        episode_index=torch.zeros((environment.num_worlds,), dtype=torch.int32, device=environment.torch_device),
        spawn_cell=torch.zeros((environment.num_worlds, 2), dtype=torch.int32, device=environment.torch_device),
        grid_origin=torch.zeros((environment.num_worlds, 2), dtype=torch.int32, device=environment.torch_device),
        target_border_colors=border_colors,
        target_border_colors_wp=wp.from_torch(border_colors, dtype=wp.uint8),
    )

    from warpcraft.env.maze.reset_pipeline import allocate_maze_reset
    from .bank import choose_bank_variant
    entries = choose_bank_variant(environment.maze_size).entries
    size, count = environment.maze_size, environment.variant.n_targets
    shuffle, shared = True, False
    environment.maze_reset = allocate_maze_reset(environment,state,entries,
        maze_size=size,num_targets=count,shuffle_targets=shuffle,shared_episode=shared,
        letter_walls=False,wall_blocks=WALL_TEXTURE_BLOCKS,
        target_blocks=TARGET_BLOCKS,floor_block=BLOCK_MEMORY_FLOOR)
    return state


def _reset_memory_maze_worlds(environment, pending_worlds: torch.Tensor) -> None:
    from warpcraft.env.maze.reset_pipeline import reset_maze_worlds
    reset_maze_worlds(environment,pending_worlds)


def build_border_color_table() -> np.ndarray:
    # Build the dimmed RGB table for the target-colored screen border overlay.
    border = np.zeros((MAX_MEMORY_MAZE_TARGETS, 3), dtype=np.uint8)
    for idx, (r, g, b) in enumerate(TARGET_BORDER_RGB):
        border[idx, 0] = int(r * MEMORY_MAZE_BORDER_SCALE)
        border[idx, 1] = int(g * MEMORY_MAZE_BORDER_SCALE)
        border[idx, 2] = int(b * MEMORY_MAZE_BORDER_SCALE)
    return border


MEMORY_MAZE_MOVEMENT = MovementConfig(
    player_half_width=MEMORY_MAZE_PLAYER_HALF_WIDTH,
    player_height=MEMORY_MAZE_PLAYER_HEIGHT,
    eye_height=MEMORY_MAZE_EYE_HEIGHT,
    move_speed=MEMORY_MAZE_PLAYER_SPEED,
    look_delta_deg=MEMORY_MAZE_LOOK_DELTA_DEG,
    pitch_max_deg=abs(MEMORY_MAZE_FIXED_PITCH_DEG),
    allow_pitch=False,
    fixed_pitch_deg=MEMORY_MAZE_FIXED_PITCH_DEG,
    allow_backward=False,
    allow_strafe=False,
    allow_jump=False,
    camera_fov_deg=MEMORY_MAZE_CAMERA_FOV_DEG,
    camera_forward_offset=MEMORY_MAZE_CAMERA_FORWARD_OFFSET,
)


BLOCK_COLOR_MAP = {
    BLOCK_MEMORY_FLOOR: COLOR_MEMORY_FLOOR,
    BLOCK_MEMORY_WALL_BLUE: COLOR_MEMORY_WALL_BLUE,
    BLOCK_MEMORY_WALL_CERISE: COLOR_MEMORY_WALL_CERISE,
    BLOCK_MEMORY_WALL_GREEN_BRIGHT: COLOR_MEMORY_WALL_GREEN_BRIGHT,
    BLOCK_MEMORY_WALL_GREEN: COLOR_MEMORY_WALL_GREEN,
    BLOCK_MEMORY_WALL_PURPLE: COLOR_MEMORY_WALL_PURPLE,
    BLOCK_MEMORY_WALL_RED_BRIGHT: COLOR_MEMORY_WALL_RED_BRIGHT,
    BLOCK_MEMORY_WALL_RED: COLOR_MEMORY_WALL_RED,
    BLOCK_MEMORY_WALL_YELLOW: COLOR_MEMORY_WALL_YELLOW,
    BLOCK_MEMORY_TARGET_RED: COLOR_MEMORY_TARGET_RED,
    BLOCK_MEMORY_TARGET_GREEN: COLOR_MEMORY_TARGET_GREEN,
    BLOCK_MEMORY_TARGET_BLUE: COLOR_MEMORY_TARGET_BLUE,
    BLOCK_MEMORY_TARGET_PURPLE: COLOR_MEMORY_TARGET_PURPLE,
    BLOCK_MEMORY_TARGET_YELLOW: COLOR_MEMORY_TARGET_YELLOW,
    BLOCK_MEMORY_TARGET_SALMON: COLOR_MEMORY_TARGET_SALMON,
}


def _memory_maze_face_color_table() -> np.ndarray:
    face_colors = build_default_face_color_table()
    for block_id, color in BLOCK_COLOR_MAP.items():
        face_colors[block_id, :] = color
    return face_colors


def _memory_maze_collision_solid_table() -> np.ndarray:
    solids = build_default_collision_solid_table()
    solids[BLOCK_MEMORY_FLOOR] = 1
    for texture_index in range(len(WALL_TEXTURE_BLOCKS)):
        solids[choose_maze_wall_block(texture_index)] = 1
    for target_index in range(MAX_MEMORY_MAZE_TARGETS):
        solids[choose_maze_target_block(target_index)] = 0
    return solids


__all__ = [
    "BLOCK_MEMORY_FLOOR",
    "BLOCK_MEMORY_TARGET_BLUE",
    "BLOCK_MEMORY_TARGET_GREEN",
    "BLOCK_MEMORY_TARGET_PURPLE",
    "BLOCK_MEMORY_TARGET_RED",
    "BLOCK_MEMORY_TARGET_SALMON",
    "BLOCK_MEMORY_TARGET_YELLOW",
    "BLOCK_MEMORY_WALL_BLUE",
    "BLOCK_MEMORY_WALL_CERISE",
    "BLOCK_MEMORY_WALL_GREEN",
    "BLOCK_MEMORY_WALL_GREEN_BRIGHT",
    "BLOCK_MEMORY_WALL_PURPLE",
    "BLOCK_MEMORY_WALL_RED",
    "BLOCK_MEMORY_WALL_RED_BRIGHT",
    "BLOCK_MEMORY_WALL_YELLOW",
    "MEMORY_MAZE_CELL_SCALE",
    "MEMORY_MAZE_FIXED_PITCH_DEG",
    "MEMORY_MAZE_FLOOR_Z",
    "MEMORY_MAZE_TARGET_Z",
    "MEMORY_MAZE_WALL_Z_MAX",
    "MEMORY_MAZE_WALL_Z_MIN",
    "MAX_MEMORY_MAZE_TARGETS",
    "MemoryMazeEpisode",
    "MemoryMazeState",
    "MemoryMazeVariant",
    "TARGET_BORDER_RGB",
    "VALID_MEMORY_MAZE_SIZES",
    "VARIANTS",
    "WALL_TEXTURE_BLOCKS",
    "build_memory_maze_episode",
    "create_memory_maze",
    "compute_maze_border_width",
    "compute_maze_episode_seed",
    "choose_maze_target_block",
    "choose_maze_wall_block",
]
