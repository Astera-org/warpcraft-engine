from __future__ import annotations

# Publish selected runtime fields through the stable PlayerDebugField layout.
# Step and reset paths build snapshots from their actual state, then write the
# same public tensor columns for tests, diagnostics and viewer tools.

import warp as wp

from .contracts import PlayerDebugField
from .kernel_components import (
    PlayerDebugSnapshot,
    PlayerState,
    SlidingWindowState,
)
from .runtime_packets import StepState


@wp.struct
class EnvDebugValues:
    debug_0: float
    debug_1: float
    debug_2: float
    debug_3: float


@wp.func
def build_step_debug_snapshot(
    state: StepState,
    player: PlayerState,
    sliding: SlidingWindowState,
    world: int,
) -> PlayerDebugSnapshot:
    debug = PlayerDebugSnapshot()
    debug.pos_x = state.pos_x
    debug.pos_y = state.pos_y
    debug.pos_z = state.pos_z
    debug.vel_x = state.vel_x
    debug.vel_y = state.vel_y
    debug.vel_z = state.vel_z
    debug.yaw = state.yaw
    debug.pitch = state.pitch
    debug.health = player.health[world]
    debug.hunger = player.hunger[world]
    debug.thirst = player.thirst[world]
    debug.energy = player.energy[world]
    debug.air = player.air[world]
    debug.score = player.score[world]
    debug.on_ground = state.on_ground
    debug.step_count = state.step_count
    debug.window_origin_x = sliding.window_origin_x[world]
    debug.window_origin_y = sliding.window_origin_y[world]
    return debug


@wp.func
def build_reset_debug_snapshot(
    spawn: wp.vec3,
    spawn_yaw: float,
    window_origin_x: int,
    window_origin_y: int,
) -> PlayerDebugSnapshot:
    debug = PlayerDebugSnapshot()
    debug.pos_x = spawn[0]
    debug.pos_y = spawn[1]
    debug.pos_z = spawn[2]
    debug.vel_x = 0.0
    debug.vel_y = 0.0
    debug.vel_z = 0.0
    debug.yaw = spawn_yaw
    debug.pitch = 0.0
    debug.health = 1.0
    debug.hunger = 1.0
    debug.thirst = 1.0
    debug.energy = 1.0
    debug.air = 1.0
    debug.score = 0.0
    debug.on_ground = 0
    debug.step_count = 0
    debug.window_origin_x = window_origin_x
    debug.window_origin_y = window_origin_y
    return debug


@wp.func
def make_env_debug_values(
    debug_0: float,
    debug_1: float,
    debug_2: float,
    debug_3: float,
) -> EnvDebugValues:
    values = EnvDebugValues()
    values.debug_0 = debug_0
    values.debug_1 = debug_1
    values.debug_2 = debug_2
    values.debug_3 = debug_3
    return values


@wp.func
def default_env_debug_values() -> EnvDebugValues:
    return make_env_debug_values(0.0, -1.0, 0.0, -1.0)


@wp.func
def write_player_debug(
    player_debug: wp.array2d(dtype=wp.float32),
    world: int,
    debug: PlayerDebugSnapshot,
    env_debug: EnvDebugValues,
) -> None:
    player_debug[world, int(PlayerDebugField.POS_X)] = debug.pos_x
    player_debug[world, int(PlayerDebugField.POS_Y)] = debug.pos_y
    player_debug[world, int(PlayerDebugField.POS_Z)] = debug.pos_z
    player_debug[world, int(PlayerDebugField.VEL_X)] = debug.vel_x
    player_debug[world, int(PlayerDebugField.VEL_Y)] = debug.vel_y
    player_debug[world, int(PlayerDebugField.VEL_Z)] = debug.vel_z
    player_debug[world, int(PlayerDebugField.YAW)] = debug.yaw
    player_debug[world, int(PlayerDebugField.PITCH)] = debug.pitch
    player_debug[world, int(PlayerDebugField.HEALTH)] = debug.health
    player_debug[world, int(PlayerDebugField.HUNGER)] = debug.hunger
    player_debug[world, int(PlayerDebugField.THIRST)] = debug.thirst
    player_debug[world, int(PlayerDebugField.SCORE)] = debug.score
    player_debug[world, int(PlayerDebugField.ON_GROUND)] = wp.float(debug.on_ground)
    player_debug[world, int(PlayerDebugField.STEP_COUNT)] = wp.float(debug.step_count)
    player_debug[world, int(PlayerDebugField.WORLD_ORIGIN_X)] = wp.float(debug.window_origin_x)
    player_debug[world, int(PlayerDebugField.WORLD_ORIGIN_Y)] = wp.float(debug.window_origin_y)
    player_debug[world, int(PlayerDebugField.TOTAL_FACES)] = 0.0
    player_debug[world, int(PlayerDebugField.TOTAL_FACE_ENTITIES)] = 0.0
    player_debug[world, int(PlayerDebugField.TASK_DEBUG_0)] = env_debug.debug_0
    player_debug[world, int(PlayerDebugField.TASK_DEBUG_1)] = env_debug.debug_1
    player_debug[world, int(PlayerDebugField.TASK_DEBUG_2)] = env_debug.debug_2
    player_debug[world, int(PlayerDebugField.TASK_DEBUG_3)] = env_debug.debug_3
    player_debug[world, int(PlayerDebugField.ENERGY)] = debug.energy
    player_debug[world, int(PlayerDebugField.AIR)] = debug.air


@wp.func
def write_standard_player_debug(
    player_debug: wp.array2d(dtype=wp.float32),
    world: int,
    debug: PlayerDebugSnapshot,
) -> None:
    write_player_debug(
        player_debug,
        world,
        debug,
        default_env_debug_values(),
    )


@wp.func
def write_reset_player_debug(
    player_debug: wp.array2d(dtype=wp.float32),
    world: int,
    spawn: wp.vec3,
    spawn_yaw: float,
    window_origin_x: int,
    window_origin_y: int,
) -> None:
    write_standard_player_debug(
        player_debug,
        world,
        build_reset_debug_snapshot(spawn, spawn_yaw, window_origin_x, window_origin_y),
    )
