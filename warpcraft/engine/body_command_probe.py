from __future__ import annotations

# A controller can reject a command before executing it. Probe the engine's
# actual body step against frozen live geometry in owned device scratch, with
# the next command's noise draw and native tick schedule. Episode rules and
# systems are not advanced. Scratch copies keep poses, clocks and noise state
# in the live simulation untouched.
#
# Everything for one probe runs in one pre-packed Warp launch (copy live state
# -> realize command -> loop native ticks -> emit global pose/clipped/contact)
# so probing stays asynchronous and avoids per-tick host dispatch overhead.
from dataclasses import dataclass
from types import SimpleNamespace
import torch
import warp as wp

from .body_commands import BodyCommand, _bind_command_inputs, _launch_param, _validate_body_command
from .body_command_kernels import CommandInputs, apply_begin_command
from .execution_stream import on_execution_stream
from .kernel_components import (
    BlockRules, EpisodeState, MovementParams, PlayerState, SlidingWindowState,
    WorldLayout, WorldStorage, make_block_rules, make_episode_state, make_movement_params,
    make_player_state, make_sliding_window_state, make_world_layout, make_world_storage,
)
from .movement_kernels import advance_standard_state, persist_step_state
from .player_position import PlayerPose


@dataclass(frozen=True)
class CommandProbeResult:
    pose: PlayerPose        # predicted global pose after all native ticks
    clipped: torch.Tensor   # [N] bool; any native horizontal motion was clipped
    contact: torch.Tensor   # [N] ContactFlag union (auto-step contacts included)


@dataclass
class CommandProbeState:
    player_storage: object
    episode_storage: object
    sliding_storage: object
    probe_launch: object
    movement_config: object
    inputs: object
    ticks: object
    out_pos: object
    out_yaw: object
    out_pitch: object
    out_clipped: object
    out_contact: object


@wp.kernel(enable_backward=False)
def run_command_probe(
    source_player: PlayerState,
    source_sliding: SlidingWindowState,
    storage: WorldStorage,
    rules: BlockRules,
    scratch_episode: EpisodeState,
    scratch_player: PlayerState,
    scratch_sliding: SlidingWindowState,
    layout: WorldLayout,
    movement: MovementParams,
    inputs: CommandInputs,
    window_origin_z: int,
    ticks: int,
    out_pos: wp.array2d(dtype=wp.float32),
    out_yaw: wp.array(dtype=wp.float32),
    out_pitch: wp.array(dtype=wp.float32),
    out_clipped: wp.array(dtype=wp.bool),
    out_contact: wp.array(dtype=wp.int32),
):
    world = wp.tid()
    for axis in range(3):
        scratch_player.pos[world, axis] = source_player.pos[world, axis]
        scratch_player.vel[world, axis] = source_player.vel[world, axis]
    scratch_player.yaw[world] = source_player.yaw[world]
    scratch_player.pitch[world] = source_player.pitch[world]
    scratch_player.yaw_vel[world] = source_player.yaw_vel[world]
    scratch_player.pitch_vel[world] = source_player.pitch_vel[world]
    scratch_player.on_ground[world] = source_player.on_ground[world]
    scratch_player.jump_buffer_timer[world] = source_player.jump_buffer_timer[world]
    scratch_player.coyote_timer[world] = source_player.coyote_timer[world]
    scratch_player.step_count[world] = source_player.step_count[world]
    scratch_player.noise_identity[world] = source_player.noise_identity[world]
    scratch_player.command.counter[world] = source_player.command.counter[world]
    scratch_player.command.native_ticks[world] = 0

    apply_begin_command(scratch_player, scratch_episode, movement, inputs, ticks, world)
    clipped = int(0)
    for _ in range(ticks):
        state = advance_standard_state(
            storage, rules, scratch_episode, scratch_player, scratch_sliding, layout, movement, world,
        )
        clipped = clipped | state.planar_clipped
        persist_step_state(scratch_player, world, state)
        command = scratch_player.command
        command.contact[world] = command.contact[world] | state.contact
        command.remaining[world] = wp.max(command.remaining[world] - 1, 0)

    scratch_player.command.active[world] = 0
    scratch_player.command.remaining[world] = 0
    out_pos[world, 0] = scratch_player.pos[world, 0] + float(source_sliding.window_origin_x[world])
    out_pos[world, 1] = scratch_player.pos[world, 1] + float(source_sliding.window_origin_y[world])
    out_pos[world, 2] = scratch_player.pos[world, 2] + float(window_origin_z)
    out_yaw[world] = scratch_player.yaw[world]
    out_pitch[world] = scratch_player.pitch[world]
    out_clipped[world] = clipped != 0
    out_contact[world] = scratch_player.command.contact[world]


@on_execution_stream
def probe_command(world, command: BodyCommand, *, ticks: int = 1) -> CommandProbeResult:
    """Predict body collision and pose without executing the command.

    Uses the same command realization and body step as step_command. Requires
    a fixed window; terrain edits, environment rules and custom systems remain
    frozen during the probe. A successful auto-step is not horizontal clipping.
    Validation checks metadata on the host without synchronizing the device;
    non-finite command channels are zeroed on device.
    """
    _validate_body_command(world, command, ticks)
    if world.sliding_enabled_default:
        raise ValueError("command probes require a fixed, non-sliding window")
    scratch = _probe_state(world)
    if scratch.movement_config is not world.movement and scratch.movement_config != world.movement:
        scratch.probe_launch.set_param_by_name("movement", make_movement_params(world.movement))
        scratch.movement_config = world.movement

    device = world.torch_device
    num_worlds = world.num_worlds
    out_pos = torch.empty((num_worlds, 3), dtype=torch.float32, device=device)
    out_yaw = torch.empty(num_worlds, dtype=torch.float32, device=device)
    out_pitch = torch.empty(num_worlds, dtype=torch.float32, device=device)
    out_clipped = torch.empty(num_worlds, dtype=torch.bool, device=device)
    out_contact = torch.empty(num_worlds, dtype=torch.int32, device=device)

    _bind_command_inputs(scratch.inputs, command)
    scratch.ticks.value = ticks
    scratch.out_pos.data = out_pos.data_ptr()
    scratch.out_yaw.data = out_yaw.data_ptr()
    scratch.out_pitch.data = out_pitch.data_ptr()
    scratch.out_clipped.data = out_clipped.data_ptr()
    scratch.out_contact.data = out_contact.data_ptr()
    scratch.probe_launch.launch()
    return CommandProbeResult(PlayerPose(out_pos, out_yaw, out_pitch), out_clipped, out_contact)


def _probe_state(world) -> CommandProbeState:
    key = "engine.body_command_probe"
    scratch = world.components.get(key)
    if scratch is not None:
        return scratch
    from .runtime_state import (
        EpisodeState as EpisodeStorage,
        PlayerState as PlayerStorage,
        SlidingWindowState as SlidingStorage,
    )

    device = world.torch_device
    num_worlds = int(world.num_worlds)
    player = PlayerStorage.allocate(num_worlds=num_worlds, device=device)
    episode = EpisodeStorage.allocate(num_worlds=num_worlds, device=device, render_dirty_value=1)
    sliding = SlidingStorage.allocate(
        num_worlds=num_worlds,
        device=device,
        sliding_enabled=0,
        window_origin_x=world.initial_window_origin_x,
        window_origin_y=world.initial_window_origin_y,
    )
    wp_device = world.device

    def null_array(dtype, shape):
        return wp.array(ptr=0, dtype=dtype, shape=shape, device=wp_device)

    placeholder_inputs = CommandInputs()
    placeholder_inputs.forward = null_array(wp.float32, (num_worlds,))
    placeholder_inputs.strafe = null_array(wp.float32, (num_worlds,))
    placeholder_inputs.yaw = null_array(wp.float32, (num_worlds,))
    placeholder_inputs.pitch = null_array(wp.float32, (num_worlds,))

    probe_launch = wp.launch(
        run_command_probe,
        dim=num_worlds,
        inputs=[
            make_player_state(world.bindings.player),
            make_sliding_window_state(world.bindings.sliding),
            make_world_storage(
                world.bindings.world,
                edit_capacity=world.edit_capacity,
                edit_hash_capacity=world.edit_hash_capacity,
            ),
            make_block_rules(world.bindings.materials),
            make_episode_state(SimpleNamespace(**episode.to_warp())),
            make_player_state(SimpleNamespace(**player.to_warp())),
            make_sliding_window_state(SimpleNamespace(**sliding.to_warp())),
            make_world_layout(world),
            make_movement_params(world.movement),
            placeholder_inputs,
            int(world.window_origin_z),
            1,
            null_array(wp.float32, (num_worlds, 3)),
            null_array(wp.float32, (num_worlds,)),
            null_array(wp.float32, (num_worlds,)),
            null_array(wp.bool, (num_worlds,)),
            null_array(wp.int32, (num_worlds,)),
        ],
        device=wp_device,
        record_cmd=True,
    )
    scratch = CommandProbeState(
        player_storage=player,
        episode_storage=episode,
        sliding_storage=sliding,
        probe_launch=probe_launch,
        movement_config=world.movement,
        inputs=_launch_param(probe_launch, "inputs"),
        ticks=_launch_param(probe_launch, "ticks"),
        out_pos=_launch_param(probe_launch, "out_pos"),
        out_yaw=_launch_param(probe_launch, "out_yaw"),
        out_pitch=_launch_param(probe_launch, "out_pitch"),
        out_clipped=_launch_param(probe_launch, "out_clipped"),
        out_contact=_launch_param(probe_launch, "out_contact"),
    )
    world.components[key] = scratch
    return scratch
