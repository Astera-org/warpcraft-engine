from __future__ import annotations

# A body command turns once, then integrates translation over native ticks.
# Noise is keyed by stable identity and the device command counter, never by
# the number of integration pieces. step_count advances only on the final
# piece; native_ticks records physical integration work separately. No counter
# is rolled back. Captured movement packets keep the same device arrays.
#
# Per-step dispatch caches pre-packed Warp launch commands on the world so
# fixed player/episode/sliding structs are not rebuilt every step, and avoids
# host-device syncs: non-finite channels are clamped to zero on device.
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .execution_stream import on_execution_stream

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class BodyCommand:
    forward: torch.Tensor  # [N] float32, nominal dry-land displacement
    strafe: torch.Tensor   # [N] float32, positive to the right
    yaw: torch.Tensor      # [N] float32 radians, applied before translation
    pitch: torch.Tensor    # [N] float32 radians


@dataclass(frozen=True)
class BodyCommandResult:
    contact: torch.Tensor          # [N] ContactFlag union over native ticks
    command_counter: torch.Tensor  # [N] commands this episode
    native_ticks: torch.Tensor     # [N] all physical ticks this episode
    positions: torch.Tensor        # [ticks+1,N,3] global feet positions, row zero pre-turn
    yaws: torch.Tensor             # [ticks+1,N] headings at native boundaries
    command_yaw: torch.Tensor      # [N] post-turn, pre-movement heading
    odometry: torch.Tensor         # [N,4] intrinsic forward, strafe, turn, planar path length


@dataclass
class _CommandStepRuntime:
    begin_launch: object
    end_launch: object
    cancel_launch: object
    movement_config: object
    begin_inputs: object
    begin_positions: object
    begin_yaws: object
    begin_command_yaw: object
    begin_ticks: object
    end_positions: object
    end_yaws: object
    end_contact: object
    end_counter: object
    end_native_ticks: object
    end_odometry: object
    end_row: object
    end_finalize: object


@on_execution_stream
def step_command(world, command: BodyCommand, *, ticks: int = 1) -> BodyCommandResult:
    """Execute one command per world without rendering or automatic resets.

    Commands require swept collision and auto_reset=False. A caller owns
    episode boundaries; max_episode_steps counts logical commands/steps.
    Linear inertia integrates on every native tick. Angular inertia and
    control noise apply once to the command, preserving turn-then-move order.
    Validation checks metadata on the host without synchronizing the device;
    non-finite command channels are zeroed on device (existing inertia or
    gravity still advances over the step).
    """
    import torch
    from .kernel_components import make_movement_params

    _validate_body_command(world, command, ticks)
    runtime = _command_step_runtime(world)
    if runtime.movement_config is not world.movement and runtime.movement_config != world.movement:
        runtime.begin_launch.set_param_by_name("movement", make_movement_params(world.movement))
        runtime.movement_config = world.movement

    device = world.torch_device
    num_worlds = world.num_worlds
    rows = ticks + 1
    positions = torch.empty((rows, num_worlds, 3), dtype=torch.float32, device=device)
    yaws = torch.empty((rows, num_worlds), dtype=torch.float32, device=device)
    command_yaw = torch.empty(num_worlds, dtype=torch.float32, device=device)
    contact = torch.empty(num_worlds, dtype=torch.int32, device=device)
    counter = torch.empty(num_worlds, dtype=torch.int32, device=device)
    native_ticks = torch.empty(num_worlds, dtype=torch.int32, device=device)
    odometry = torch.empty((num_worlds, 4), dtype=torch.float32, device=device)

    # Update data pointers, strides and leading trace length directly inside
    # the pre-packed Warp parameter descriptors before activating the command.
    # Input and output tensors stay referenced as locals across every launch
    # in this call, and cuLaunchKernel copies parameter values on submission.
    _bind_command_inputs(runtime.begin_inputs, command)
    positions_ptr = positions.data_ptr()
    yaws_ptr = yaws.data_ptr()
    runtime.begin_positions.data = positions_ptr
    runtime.begin_positions.shape[0] = rows
    runtime.begin_yaws.data = yaws_ptr
    runtime.begin_yaws.shape[0] = rows
    runtime.begin_command_yaw.data = command_yaw.data_ptr()
    runtime.begin_ticks.value = ticks

    runtime.end_positions.data = positions_ptr
    runtime.end_positions.shape[0] = rows
    runtime.end_yaws.data = yaws_ptr
    runtime.end_yaws.shape[0] = rows
    runtime.end_contact.data = contact.data_ptr()
    runtime.end_counter.data = counter.data_ptr()
    runtime.end_native_ticks.data = native_ticks.data_ptr()
    runtime.end_odometry.data = odometry.data_ptr()

    end_launch = runtime.end_launch
    end_row = runtime.end_row
    end_finalize = runtime.end_finalize
    runtime.begin_launch.launch()
    try:
        for tick in range(ticks):
            world.step()
            end_row.value = tick + 1
            end_finalize.value = int(tick + 1 == ticks)
            end_launch.launch()
    except BaseException:
        runtime.cancel_launch.launch()
        raise
    return BodyCommandResult(contact, counter, native_ticks, positions, yaws, command_yaw, odometry)


def _bind_command_inputs(dst, command: BodyCommand) -> None:
    dst.forward.data = command.forward.data_ptr()
    dst.forward.strides[0] = command.forward.stride(0) * 4
    dst.strafe.data = command.strafe.data_ptr()
    dst.strafe.strides[0] = command.strafe.stride(0) * 4
    dst.yaw.data = command.yaw.data_ptr()
    dst.yaw.strides[0] = command.yaw.stride(0) * 4
    dst.pitch.data = command.pitch.data_ptr()
    dst.pitch.strides[0] = command.pitch.stride(0) * 4


def _launch_param(launch, name: str):
    # Launch.params[0] holds launch bounds; kernel arguments start at index 1.
    for index, arg in enumerate(launch.kernel.adj.args):
        if arg.label == name:
            return launch.params[index + 1]
    raise KeyError(f"kernel {launch.kernel.key!r} has no parameter {name!r}")


# Build and cache the pre-packed Warp launch commands for this world once.
# Lifetime device bindings stay at fixed addresses; per-step calls only update
# transient command pointers, strides, trace rows and tick indices in place.
def _command_step_runtime(world) -> _CommandStepRuntime:
    key = "engine.body_command_step"
    runtime = world.components.get(key)
    if runtime is not None:
        return runtime
    import warp as wp
    from .body_command_kernels import CommandInputs, begin_command, end_command_tick, cancel_command
    from .kernel_components import (
        make_episode_state, make_movement_params, make_player_state, make_sliding_window_state,
    )

    player = make_player_state(world.bindings.player)
    episode = make_episode_state(world.bindings.episode)
    sliding = make_sliding_window_state(world.bindings.sliding)
    movement = make_movement_params(world.movement)
    num_worlds = int(world.num_worlds)
    device = world.device

    def null_array(dtype, shape):
        return wp.array(ptr=0, dtype=dtype, shape=shape, device=device)

    placeholder_inputs = CommandInputs()
    placeholder_inputs.forward = null_array(wp.float32, (num_worlds,))
    placeholder_inputs.strafe = null_array(wp.float32, (num_worlds,))
    placeholder_inputs.yaw = null_array(wp.float32, (num_worlds,))
    placeholder_inputs.pitch = null_array(wp.float32, (num_worlds,))

    begin_launch = wp.launch(
        begin_command,
        dim=num_worlds,
        inputs=[
            player, episode, sliding, movement, placeholder_inputs,
            null_array(wp.float32, (1, num_worlds, 3)),
            null_array(wp.float32, (1, num_worlds)),
            null_array(wp.float32, (num_worlds,)),
            int(world.window_origin_z), 1,
        ],
        device=device,
        record_cmd=True,
    )
    end_launch = wp.launch(
        end_command_tick,
        dim=num_worlds,
        inputs=[
            player, sliding,
            null_array(wp.float32, (1, num_worlds, 3)),
            null_array(wp.float32, (1, num_worlds)),
            null_array(wp.int32, (num_worlds,)),
            null_array(wp.int32, (num_worlds,)),
            null_array(wp.int32, (num_worlds,)),
            null_array(wp.vec4, (num_worlds,)),
            int(world.window_origin_z), 1, 1,
        ],
        device=device,
        record_cmd=True,
    )
    cancel_launch = wp.launch(
        cancel_command,
        dim=num_worlds,
        inputs=[player.command],
        device=device,
        record_cmd=True,
    )
    runtime = _CommandStepRuntime(
        begin_launch=begin_launch,
        end_launch=end_launch,
        cancel_launch=cancel_launch,
        movement_config=world.movement,
        begin_inputs=_launch_param(begin_launch, "inputs"),
        begin_positions=_launch_param(begin_launch, "positions"),
        begin_yaws=_launch_param(begin_launch, "yaws"),
        begin_command_yaw=_launch_param(begin_launch, "command_yaw"),
        begin_ticks=_launch_param(begin_launch, "ticks"),
        end_positions=_launch_param(end_launch, "positions"),
        end_yaws=_launch_param(end_launch, "yaws"),
        end_contact=_launch_param(end_launch, "contact_out"),
        end_counter=_launch_param(end_launch, "counter_out"),
        end_native_ticks=_launch_param(end_launch, "native_ticks_out"),
        end_odometry=_launch_param(end_launch, "odometry_out"),
        end_row=_launch_param(end_launch, "row"),
        end_finalize=_launch_param(end_launch, "finalize"),
    )
    world.components[key] = runtime
    return runtime


def _validate_body_command(world, command: BodyCommand, ticks: int) -> None:
    import torch

    if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks <= 0:
        raise ValueError("command ticks must be a positive integer")
    if world.auto_reset or not world.movement.swept_collision:
        raise ValueError("body commands require auto_reset=False and swept_collision=True")
    if world.movement.move_speed <= 0:
        raise ValueError("body commands require a positive move_speed")
    values = (command.forward, command.strafe, command.yaw, command.pitch)
    for value in values:
        if (value.device != world.torch_device or value.dtype != torch.float32
                or tuple(value.shape) != (world.num_worlds,)):
            raise ValueError("body command channels must be float32 [num_worlds] on the simulation device")
