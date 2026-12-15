from __future__ import annotations

# Device realization, pose snapshots and clocks for the body-command protocol.
#
# The normal movement kernel consumes the realized intent; these kernels wrap
# each command so stepping does not fall back to multi-kernel PyTorch pose
# reads or host-device syncs:
#
#   begin_command     snapshot pre-turn global pose -> guard non-finite inputs
#                     -> apply turn, noise and inertia -> write command_yaw
#   world.step()      normal movement, collision, topology and systems
#   end_command_tick  accumulate contact/remaining -> snapshot global pose ->
#                     on the final tick, clear active and write result arrays
#   cancel_command    exception-only cleanup if world.step() raises mid-command
import warp as wp

from .body_command_state import CommandPacket
from .constants import SIMULATION_DT
from .contracts import RenderDirtyState
from .kernel_components import EpisodeState, MovementParams, PlayerState, SlidingWindowState
from .movement_kernels import control_noise_factor, NOISE_CHANNEL_CAMERA, NOISE_CHANNEL_MOVE, DEG_TO_RAD


@wp.struct
class CommandInputs:
    forward: wp.array(dtype=wp.float32)
    strafe: wp.array(dtype=wp.float32)
    yaw: wp.array(dtype=wp.float32)
    pitch: wp.array(dtype=wp.float32)


# Shared per-world command realization used by both live stepping and read-only
# probes. Non-finite channels are zeroed on device so the per-step path never
# needs a host synchronization to keep simulation state finite.
@wp.func
def apply_begin_command(
    player: PlayerState,
    episode: EpisodeState,
    movement: MovementParams,
    inputs: CommandInputs,
    ticks: int,
    world: int,
):
    command = player.command
    counter = command.counter[world] + 1
    command.counter[world] = counter
    command.remaining[world] = ticks
    command.active[world] = 1
    command.contact[world] = 0
    forward = inputs.forward[world]
    strafe = inputs.strafe[world]
    yaw_input = inputs.yaw[world]
    pitch_input = inputs.pitch[world]
    if not (wp.isfinite(forward) and wp.isfinite(strafe) and wp.isfinite(yaw_input) and wp.isfinite(pitch_input)):
        forward = float(0.0)
        strafe = float(0.0)
        yaw_input = float(0.0)
        pitch_input = float(0.0)
    scale = float(ticks) * SIMULATION_DT * movement.move_speed
    intent_forward = forward / scale
    intent_strafe = strafe / scale
    if not (wp.isfinite(intent_forward) and wp.isfinite(intent_strafe)):
        intent_forward = float(0.0)
        intent_strafe = float(0.0)
    command.intent[world] = wp.vec2(intent_forward, intent_strafe)
    factor = float(1.0)
    if movement.move_noise_enabled != 0:
        factor = control_noise_factor(player.noise_identity[world], counter, NOISE_CHANNEL_MOVE,
                                      movement.noise_seed, movement.move_noise_min, movement.move_noise_max)
    command.move_factor[world] = factor
    angular_factor = float(1.0)
    if movement.camera_noise_enabled != 0:
        angular_factor = control_noise_factor(player.noise_identity[world], counter, NOISE_CHANNEL_CAMERA,
                                               movement.noise_seed, movement.camera_noise_min, movement.camera_noise_max)
    yaw_delta = yaw_input * angular_factor
    pitch_delta = pitch_input * angular_factor
    if movement.camera_inertia_enabled != 0:
        retain = movement.camera_inertia_retain
        yaw_delta = player.yaw_vel[world] * retain + yaw_delta * (1.0 - retain)
        pitch_delta = player.pitch_vel[world] * retain + pitch_delta * (1.0 - retain)
        player.yaw_vel[world] = yaw_delta
        player.pitch_vel[world] = pitch_delta
    player.yaw[world] = player.yaw[world] + yaw_delta
    if movement.allow_pitch != 0:
        pitch_limit = movement.pitch_max_deg * DEG_TO_RAD
        pitch = player.pitch[world] + pitch_delta
        if pitch < -pitch_limit or pitch > pitch_limit:
            player.pitch_vel[world] = 0.0
        player.pitch[world] = wp.clamp(pitch, -pitch_limit, pitch_limit)
    else:
        player.pitch[world] = movement.fixed_pitch_deg * DEG_TO_RAD
    command.odometry[world] = wp.vec4(0.0, 0.0, yaw_delta, 0.0)
    player.move_intent[world] = wp.vec2(0.0, 0.0)
    for channel in range(episode.action.shape[1]):
        episode.action[world, channel] = 0
    episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)


@wp.kernel(enable_backward=False)
def begin_command(
    player: PlayerState,
    episode: EpisodeState,
    sliding: SlidingWindowState,
    movement: MovementParams,
    inputs: CommandInputs,
    positions: wp.array3d(dtype=wp.float32),
    yaws: wp.array2d(dtype=wp.float32),
    command_yaw: wp.array(dtype=wp.float32),
    window_origin_z: int,
    ticks: int,
):
    world = wp.tid()
    positions[0, world, 0] = player.pos[world, 0] + float(sliding.window_origin_x[world])
    positions[0, world, 1] = player.pos[world, 1] + float(sliding.window_origin_y[world])
    positions[0, world, 2] = player.pos[world, 2] + float(window_origin_z)
    yaws[0, world] = player.yaw[world]
    apply_begin_command(player, episode, movement, inputs, ticks, world)
    command_yaw[world] = player.yaw[world]


@wp.kernel(enable_backward=False)
def end_command_tick(
    player: PlayerState,
    sliding: SlidingWindowState,
    positions: wp.array3d(dtype=wp.float32),
    yaws: wp.array2d(dtype=wp.float32),
    contact_out: wp.array(dtype=wp.int32),
    counter_out: wp.array(dtype=wp.int32),
    native_ticks_out: wp.array(dtype=wp.int32),
    odometry_out: wp.array(dtype=wp.vec4),
    window_origin_z: int,
    row: int,
    finalize: int,
):
    world = wp.tid()
    command = player.command
    contact = command.contact[world] | player.contact[world]
    command.contact[world] = contact
    command.remaining[world] = wp.max(command.remaining[world] - 1, 0)
    positions[row, world, 0] = player.pos[world, 0] + float(sliding.window_origin_x[world])
    positions[row, world, 1] = player.pos[world, 1] + float(sliding.window_origin_y[world])
    positions[row, world, 2] = player.pos[world, 2] + float(window_origin_z)
    yaws[row, world] = player.yaw[world]
    if finalize != 0:
        command.active[world] = 0
        command.remaining[world] = 0
        contact_out[world] = contact
        counter_out[world] = command.counter[world]
        native_ticks_out[world] = command.native_ticks[world]
        odometry_out[world] = command.odometry[world]


@wp.kernel(enable_backward=False)
def cancel_command(command: CommandPacket):
    world = wp.tid()
    command.active[world] = 0
    command.remaining[world] = 0
