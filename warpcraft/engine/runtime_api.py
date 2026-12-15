# Engine package surface.
from __future__ import annotations

import os
from dataclasses import dataclass
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypedDict, Unpack

from .contracts import ActionChannel, ActionStep, RayMask, RenderDirtyState
from .camera_views import player_camera_poses, render_camera_frames, render_views
from .body_commands import step_command
from .runtime_policy import LightingMode
from .source_world import DEFAULT_RUNTIME_SPAWN_Z
from .world_content import edit_source_voxels, edit_voxels, update_materials
from .system_list import add_system, remove_system
from .execution_stream import create_on_execution_stream, on_execution_stream

if TYPE_CHECKING:
    import torch
    from .body_commands import BodyCommand
    from .body_command_probe import CommandProbeResult
    from .kernel_components import CameraInput

    from .material_tables import MaterialTables
    from .player_position import ResetState, WorldIndices
    from .render_state import FrameState
    from .runtime_policy import MovementConfig, StartingInventory
    from .runtime_state import EpisodeState, PlayerState, SlidingWindowState, WorldState
    from .source_world import SourceWorld
    from .system_list import System


class WorldOptions(TypedDict, total=False):
    """Keyword options of `create_world` (defaults live in `_initialize_world`)."""

    gpu_id: int
    num_worlds: int
    rand_seed: int
    auto_reset: bool
    render_width: int
    render_height: int
    exec_mode: int                      # 0 = CPU, 1 = CUDA
    world_shape: tuple[int, int, int]   # runtime window extent
    name: str
    movement: MovementConfig
    starting_inventory: StartingInventory
    max_episode_steps: int
    allows_interaction: bool
    material_tables: MaterialTables
    edit_capacity: int
    lighting_mode: LightingMode


def _configure_warp_runtime() -> None:
    try:
        import warp as wp  # noqa: WPS433
    except Exception:
        return
    if hasattr(wp.config, "load_module_max_workers"):
        override = os.environ.get("WARP_LOAD_MODULE_WORKERS")
        if override is not None:
            try:
                workers = int(override)
            except ValueError:
                workers = 1
        else:
            # Warp 1.13 parallel builders can truncate shared helper bodies
            # while generating dependent modules. A failed Globo build then
            # leaves step launches doing no work. Serialize loading by default;
            # this affects startup compilation, not simulation parallelism.
            workers = 1
        wp.config.load_module_max_workers = int(workers)
    cache_override = os.environ.get("WARP_KERNEL_CACHE_DIR")
    if cache_override:
        wp.config.kernel_cache_dir = cache_override


_configure_warp_runtime()


@dataclass(frozen=True, slots=True)
class PlayerHandle:
    world: Any
    world_idx: int = 0

    @property
    def pos(self):
        return self.world.player.pos[self.world_idx]

    @property
    def vel(self):
        return self.world.player.vel[self.world_idx]

    @property
    def yaw(self):
        return self.world.player.yaw[self.world_idx]

    @property
    def pitch(self):
        return self.world.player.pitch[self.world_idx]


def create_player(world: object, *, world_idx: int = 0) -> PlayerHandle:
    world_idx = int(world_idx)
    if not 0 <= world_idx < world.num_worlds:
        raise IndexError(f"world_idx out of range: {world_idx}")
    return PlayerHandle(world=world, world_idx=world_idx)


def _validate_player(world: object, player: PlayerHandle | None) -> int:
    if player is None:
        return 0
    if player.world is not world:
        raise ValueError("player handle belongs to a different world")
    return int(player.world_idx)


def step(world: object, player: PlayerHandle | None = None, action: object | None = None) -> None:
    world_idx = _validate_player(world, player)
    step_world(world, action, world_idx=world_idx)


def render(world: object, player: PlayerHandle | None = None, *, force: bool = False) -> None:
    _validate_player(world, player)
    render_world(world, force=force)


def initialize_runtime(world, *, source_world, **world_kwargs) -> None:
    _initialize_world(world, source_world=source_world, **world_kwargs)
    world.components = {}
    world.systems = []
    world.use_graph_capture = False
    world.env_state = world.initialize_env_state()


# Start fresh episodes in exactly the chosen worlds, without advancing the
# simulation.
#
# This is the one reset entry point. The old idiom, "write episode.reset, then
# step()", ran one tick of every system in every world just to reach the reset
# path. This calls the env's own reset path directly: no world moves, no reward
# is produced and no step counter advances.
#
# Worlds already flagged in `episode.reset` are reset in the same pass.
#
# Reset paths also pick up worlds whose `done` flag is set under auto-reset.
# Those worlds were already reset at the end of the step that set `done` (the
# flag stays set as that step's output), so `done` is hidden for the length of
# the call and restored afterwards for the worlds that were not reset.
@on_execution_stream
def reset_worlds(world, world_indices: WorldIndices = None, *, state: ResetState | None = None) -> None:
    world._require_open()
    import torch

    from .player_position import _normalize_world_indices
    if state is not None or world_indices is not None:
        indices = _normalize_world_indices(world, world_indices)
    if state is not None:
        # Validate the complete authored reset before changing the episode.
        count = int(indices.numel())
        if int(torch.unique(indices).numel()) != count:
            raise ValueError("authored reset requires distinct world indices")
        fields = ((state.pose.pos, (count, 3)), (state.pose.yaw, (count,)),
                  (state.pose.pitch, (count,)), (state.noise_identity, (count,)))
        for value, shape in fields:
            if value.device != world.torch_device or tuple(value.shape) != shape:
                raise ValueError(f"reset state must have shape {shape} on {world.torch_device}")
            if not bool(torch.isfinite(value).all()):
                raise ValueError("reset state must contain finite values")
        if state.noise_identity.dtype != torch.int32:
            raise ValueError("reset noise_identity must have dtype int32")
        if any(value.dtype != torch.float32 for value in
               (state.pose.pos, state.pose.yaw, state.pose.pitch)):
            raise ValueError("reset pose must have dtype float32")

    # Resets the caller already requested through `episode.reset` are kept.
    requested = world.episode.reset != 0
    if world_indices is None:
        requested.fill_(True)
    else:
        requested[indices] = True
    done_before = world.episode.done.clone()
    world.episode.done.zero_()
    world.episode.reset.copy_(requested.to(world.episode.reset.dtype))
    reset_requested_worlds(world)
    world.episode.reset.zero_()
    world.episode.done.copy_(torch.where(requested, world.episode.done, done_before))
    if state is not None:
        from .player_position import set_player_position
        set_player_position(world, world_indices=indices, pos=state.pose.pos,
                            yaw=state.pose.yaw, pitch=state.pose.pitch)
        world.player.noise_identity.index_copy_(0, indices, state.noise_identity)


# Construction-time reset; kept as a name for existing callers.
def prime_initial_reset(world) -> None:
    reset_worlds(world)


def default_convert_action(world, action: object) -> ActionStep:
    del world
    if isinstance(action, ActionStep):
        return action
    raise TypeError(f"write_action requires ActionStep, got {type(action).__name__}")


def build_basic_step_inputs(world) -> list[object]:
    from .runtime_packets import build_standard_step_inputs

    return [
        *build_standard_step_inputs(world).kernel_prefix(),
        int(world.allows_interaction),
        world.max_episode_steps,
    ]


# Gate the standard reset kernels behind a device-side pending check so steps
# with no resetting worlds replay one conditional graph instead of launching
# four reset kernels and rebuilding reset packets every tick.
@on_execution_stream
def reset_pending_basic_worlds(world) -> None:
    world.reset_selection.launch_pending_resets(
        world.bindings.episode,
        world.auto_reset,
        lambda: reset_basic_worlds(world),
    )


# Reset worlds that use only the standard engine reset behavior.
#
# This path reuses the shared reset kernel and shared reset packet. Env-specific
# worlds override `reset_pending_worlds()` only when they genuinely need custom
# reset logic, and call `reset_basic_worlds()` inside their own reset selection.
@on_execution_stream
def reset_basic_worlds(world) -> None:
    # Split reset: launch four kernels in sequence so the heavy
    # hash-table clear (hash capacity × resetting worlds) and window refill
    # (window_x × window_y × window_z × resetting worlds)
    # run as parallel kernels instead of sequential per-thread loops inside
    # the single-kernel reset.  See `engine/runtime_kernels.py:
    # maybe_reset_prep_kernel / maybe_reset_finalize_kernel` and
    # `engine/reset_kernels.py: parallel_reset_hash_clear_kernel /
    # parallel_reset_refill_kernel`.
    import warp as wp

    from .reset_kernels import (
        RESET_REFILL_LANES_PER_WORLD,
        parallel_reset_hash_clear_kernel,
        parallel_reset_refill_kernel,
    )
    from .runtime_kernels import (
        maybe_reset_finalize_kernel,
        maybe_reset_prep_kernel,
    )
    from .runtime_packets import build_standard_reset_inputs

    context = build_standard_reset_inputs(world)
    num_worlds = int(world.num_worlds)
    hash_capacity = int(world.edit_hash_capacity)

    advance_spawn_jitter_seed(world)

    # Phase A — per-world: new origin + sliding state + edit scalars.
    wp.launch(
        maybe_reset_prep_kernel,
        dim=num_worlds,
        inputs=[
            context.world_storage,
            context.episode_state,
            context.sliding_window,
            context.world_layout,
            context.reset_policy,
        ],
        device=world.device,
    )

    # Phase B — parallel hash-table clear across (world, slot).
    if hash_capacity > 0:
        wp.launch(
            parallel_reset_hash_clear_kernel,
            dim=(num_worlds, hash_capacity),
            inputs=[
                context.world_storage.edits,
                context.episode_state,
                context.reset_policy,
            ],
            device=world.device,
        )

    # Phase C — bounded per-world groups refill columns only when resetting.
    wp.launch(
        parallel_reset_refill_kernel,
        dim=(num_worlds, int(RESET_REFILL_LANES_PER_WORLD)),
        inputs=[
            context.world_storage,
            context.sliding_window,
            context.world_layout,
            context.episode_state,
            context.reset_policy,
        ],
        device=world.device,
    )

    # Phase D — per-world: spawn-spiral search + player/inventory/episode
    # state reset over the freshly-refilled window.
    wp.launch(
        maybe_reset_finalize_kernel,
        dim=num_worlds,
        inputs=[
            context.world_storage,
            context.block_rules,
            context.episode_state,
            context.player_state,
            context.sliding_window,
            context.world_layout,
            context.reset_policy,
        ],
        device=world.device,
    )


# Spawn jitter draws from a seed that moves on with every reset pass, so each
# episode of a world gets a fresh offset rather than its first one. Every
# reset path calls this right before `maybe_reset_prep_kernel` reads the seed:
# this module's basic reset (gated by `reset_pending_basic_worlds` or an env's
# own reset selection), Diamond's streaming reset and Globo's reset. Because
# every path is selection-gated, the seed advances only on steps where at least
# one world actually resets.
def advance_spawn_jitter_seed(world) -> None:
    if world.spawn_jitter_radius <= 0:
        return
    import warp as wp

    from .world_selection import advance_spawn_reset_seed_kernel

    wp.launch(advance_spawn_reset_seed_kernel, dim=1,
              inputs=[wp.from_torch(world._reset_call_counter), wp.from_torch(world.spawn_rand_seed),
                      world.rand_seed], device=world.device)


def _get_maybe_reset_basic_world_kernel():
    """Return the stock reset kernel for envs that cache their reset context."""
    from .runtime_kernels import maybe_reset_basic_world_kernel
    return maybe_reset_basic_world_kernel


def after_window_refill_noop(world, request) -> None:
    del world, request


# Called once a step's refills are done, while the pending shifts still say
# which way each slid window moved: the place for env state that has to see a
# slid-in page as refilled (Globo lists its blocks there).
def after_slid_pages_refilled_noop(world) -> None:
    del world


def render_overlay_noop(world, world_indices=None) -> None:
    del world, world_indices


# A scene overlay draws on top of finished frames: every player render and
# camera view calls `overlay(world_indices)` after the world and the sky are
# drawn. `world_indices` is an int32 tensor of the drawn worlds; a player
# render passes one slot per world with -1 for worlds it skipped. Environments
# such as Diamond, Globo and the memory mazes draw their own overlay; a world
# built with `create_world` has none, and this gives it one. Replacing an
# environment's own overlay, or setting a second one, raises.
def set_render_overlay(world: Environment, overlay: Callable[[torch.Tensor], None]) -> None:
    if type(world).render_overlay is not render_overlay_noop:
        raise ValueError(f"{type(world).__name__} already draws its own render overlay")
    if "render_overlay" in vars(world):
        raise ValueError("this world already has a render overlay")
    world.render_overlay = overlay


# The player render builds its camera from each world's player pose.
def player_camera_input(world, world_indices) -> CameraInput:
    del world_indices
    from .kernel_components import make_camera_input
    return make_camera_input(world.bindings.player)


# A world built with `create_world` can render the player's view from other
# positions while physics, reported poses and camera views keep the real one.
# Before each player render, `position(world_indices)` returns an [N, 3]
# float32 tensor on the world's device, in the same window coordinates as
# `player.pos`; the camera is built there with the usual eye height, forward
# offset, yaw and pitch, and the render's camera basis (`camera`) holds that
# camera until the next render. `world_indices` is the render's int32
# selection, with -1 for the worlds it skips. Environments' own render passes
# may read the player position directly, so only `create_world` worlds take
# this, once.
def set_player_render_position(world: Environment, position: Callable[[torch.Tensor], torch.Tensor]) -> None:
    if type(world) is not PlainEnvironment:
        raise ValueError(f"{type(world).__name__} renders with its own passes; only create_world worlds "
                         "take a player render position")
    if "player_camera_input" in vars(world):
        raise ValueError("this world already has a player render position")

    def camera_input(world_indices) -> CameraInput:
        import torch
        import warp as wp
        from .kernel_components import make_camera_input
        positions = position(world_indices)
        expected = world.player.pos
        if (positions.shape != expected.shape or positions.dtype != torch.float32
                or positions.device != expected.device):
            raise ValueError(f"player render position must be a float32 tensor of shape {tuple(expected.shape)} "
                             f"on {expected.device}")
        camera = make_camera_input(world.bindings.player)
        camera.pos = wp.from_torch(positions.contiguous(), dtype=wp.float32)
        return camera

    world.player_camera_input = camera_input


FAR_RENDER_DRAW_DISTANCE_PIXEL_FACTOR = 2.0


def default_source_render_policy(world):
    from .runtime_policy import SourceRenderContinuationPolicy

    if world.source_shape == world.window_shape:
        return None
    draw_distance = world.far_render_draw_distance
    if draw_distance is None:
        draw_distance = FAR_RENDER_DRAW_DISTANCE_PIXEL_FACTOR * world.render_height / (2.0 * world.camera_plane_h)
    return SourceRenderContinuationPolicy(
        enabled=True,
        continue_on_xy_boundary_exit_only=True,
        far_render_max_distance=int(draw_distance),
    )


def fill_worlds_from_source(world, world_indices):
    from .reset_pipeline import fill_worlds_from_source as _impl

    return _impl(world, world_indices)


def invalidate_render(world, world_indices=None):
    import torch

    if world_indices is None:
        world.episode.render_dirty.fill_(int(RenderDirtyState.VISUALS_INVALIDATED))
        return
    if isinstance(world_indices, torch.Tensor):
        indices = world_indices.to(device=world.torch_device, dtype=torch.long)
    else:
        indices = torch.tensor(world_indices, dtype=torch.long, device=world.torch_device)
    if indices.numel() == 0:
        return
    world.episode.render_dirty.index_fill_(0, indices, int(RenderDirtyState.VISUALS_INVALIDATED))


def collect_pending_reset_world_indices(world):

    pending_mask = world.episode.reset != 0
    if world.auto_reset:
        pending_mask = pending_mask | (world.episode.done != 0)
    world.reset_selection.select(pending_mask)
    return world.reset_selection.indices


def prepare_source_backed_worlds_for_reset(world, world_indices):
    from .reset_pipeline import prepare_source_backed_worlds_for_reset as _impl

    return _impl(world, world_indices)


def render_world(world: Any, *, force: bool = False) -> None:
    return world.render(force=force)


# Run the env's reset path, then replay the permanent voxel edits into the
# worlds it rebuilt (whatever the env rebuilt them from: the dense source, a
# maze bank). Without permanent edits this is just the env's reset path.
def reset_requested_worlds(world):
    # A recorded reset graph replays the policy it was recorded with. After
    # any change (automatic resets, spawn jitter, the starting inventory, the
    # spawn search) the next reset records it again; replaying the old one
    # reset only half of a world.
    from .kernel_components import reset_policy_scalars

    policy = reset_policy_scalars(world)
    if policy != world._recorded_reset_policy:
        world._recorded_reset_policy = policy
        world.reset_selection.graph = None
    if world.permanent_voxel_edits.count == 0:
        return world.reset_pending_worlds()
    reset_mask = world.episode.reset != 0
    if world.auto_reset:
        reset_mask = reset_mask | (world.episode.done != 0)
    world.reset_pending_worlds()
    from .world_content import replay_permanent_edits

    replay_permanent_edits(world, reset_mask)


@on_execution_stream
def step_world(world, action=None, *, world_idx: int = 0):
    world._require_open()
    if action is not None:
        write_action(world, action, world_idx=world_idx)
    world.before_step_systems()
    from .system_list import launch_systems

    launch_systems(world)
    # Post-movement gameplay reads the newly exposed cells and can kill the
    # player. Resolve those effects before the single terminal/reset phase.
    apply_pending_window_refills(world)
    world.after_step_systems()
    reset_requested_worlds(world)
    world.episode.reset.zero_()


@on_execution_stream
def read_window_origin_for(world, world_idx: int):
    origin_x, origin_y = read_window_origin_xy_for(world, world_idx)
    return (origin_x, origin_y, int(world.window_origin_z))


@on_execution_stream
def read_window_origin_xy_for(world, world_idx: int):
    return (
        int(world.sliding.window_origin_x[world_idx].item()),
        int(world.sliding.window_origin_y[world_idx].item()),
    )


# Write one action into the world's action tensor.
#
# This is the bridge between the free-function API and the tensor-based engine
# runtime. All roads eventually lead through this action row.
def write_action(world, action, *, world_idx: int = 0):
    action_step = world.convert_action(action)
    locomotion, look, interact = action_step.as_tensor_row()
    action_view = world.episode.action
    action_view[world_idx, int(ActionChannel.LOCOMOTION)] = locomotion
    action_view[world_idx, int(ActionChannel.LOOK)] = look
    action_view[world_idx, int(ActionChannel.INTERACT)] = interact


def apply_pending_window_refills(world):
    from .window_refill import apply_pending_window_refills as _impl

    return _impl(world)


def build_runtime_sliding_component(world):
    from .kernel_components import make_sliding_window_state

    return make_sliding_window_state(world.bindings.sliding)


def build_runtime_world_geometry_component(world):
    from .kernel_components import make_world_layout

    return make_world_layout(world)


def build_runtime_world_storage_component(world):
    from .kernel_components import make_world_storage

    return make_world_storage(
        world.bindings.world,
        edit_capacity=world.edit_capacity,
        edit_hash_capacity=world.edit_hash_capacity,
    )


class Environment:
    """Public base class for all live WarpCraft environment objects.

    The annotations below declare the state every environment carries after
    `_initialize_world`. They are the typed public view of a live world: Torch
    tensors with a leading `[num_worlds]` axis, on `torch_device`. Positions in
    `player.pos` are window-local; `set_player_position` takes global block
    coordinates.
    """

    _closed = False

    # Execution
    num_worlds: int
    device: str
    torch_device: torch.device
    render_width: int
    render_height: int
    camera_plane_w: float
    camera_plane_h: float
    sliding_enabled_default: int
    # Policy
    movement: MovementConfig
    material_tables: MaterialTables
    lighting_mode: LightingMode
    max_episode_steps: int
    # Live state
    world: WorldState
    sliding: SlidingWindowState
    episode: EpisodeState
    player: PlayerState
    frame: FrameState
    # Extension
    systems: list[System]
    components: dict[str, object]

    # Optional features. An environment that uses one assigns it in its own
    # constructor -- before Environment.__init__ for the ones read while the
    # runtime is allocated (window_halo, enable_cave_lighting,
    # spawn_search_from_top, spawn_z_offset, spawn_source_xy). Every reset
    # reads spawn_search_from_top again, and spawn_jitter_radius only there.
    # Every other environment gets the defaults below. The engine reads
    # exactly these names; there is no other way to switch these features on.
    window_halo: int = 0                                # prepared ring storage per side, in cells
    _enable_cave_lighting: bool = False                 # see the enable_cave_lighting property
    include_front_transparent: bool = False             # allocate & record FrameState.front_transparent_block
    max_light_emission: int = 10                        # flood-fill light propagation passes
    render_gamma: float = 1.0                           # whole-frame gamma applied after shading
    far_render_draw_distance: int | None = None         # far continuation reach; None derives it from the image
    spawn_search_from_top: int = 0                      # 1: authored spawns drop onto the top surface
    spawn_jitter_radius: int = 0                        # reset spawn XY jitter, in cells
    spawn_z_offset: int = DEFAULT_RUNTIME_SPAWN_Z       # cells the window's z range starts below the spawn
    spawn_source_xy: tuple[int, int] | None = None      # spawn column override in source coordinates
    time_of_day: torch.Tensor | None = None             # [N] day fraction; None keeps fixed default lighting
    submerged_overlay_window_wp: object | None = None   # submerged-flora overlay drawn by the window render

    _recorded_reset_policy: tuple | None = None         # reset policy scalars the reset graph was recorded with

    convert_action = default_convert_action
    step_kernel_inputs = build_basic_step_inputs
    reset_pending_worlds = reset_pending_basic_worlds
    render_overlay = render_overlay_noop
    after_window_refill = after_window_refill_noop
    after_slid_pages_refilled = after_slid_pages_refilled_noop
    source_render_policy = default_source_render_policy
    fill_worlds_from_source = fill_worlds_from_source
    invalidate_render = invalidate_render
    collect_pending_reset_world_indices = collect_pending_reset_world_indices
    prepare_source_backed_worlds_for_reset = prepare_source_backed_worlds_for_reset
    reset_requested_worlds = reset_requested_worlds
    read_window_origin_for = read_window_origin_for
    read_window_origin_xy_for = read_window_origin_xy_for
    write_action = write_action
    edit_voxels = edit_voxels
    edit_source_voxels = edit_source_voxels
    update_materials = update_materials
    render_views = render_views
    render_camera_frames = render_camera_frames
    player_camera_poses = player_camera_poses
    add_system = add_system
    remove_system = remove_system
    set_render_overlay = set_render_overlay
    player_camera_input = player_camera_input
    set_player_render_position = set_player_render_position
    step_command = step_command

    def probe_command(self, command: BodyCommand, *, ticks: int = 1) -> CommandProbeResult:
        from .body_command_probe import probe_command
        return probe_command(self, command, ticks=ticks)

    def raycast(self, origin, direction, max_distance, *, world_indices=None, mask: RayMask = RayMask.SOLID):
        from .spatial_queries import raycast
        return raycast(self, origin, direction, max_distance, world_indices=world_indices, mask=mask)

    def probe_body(self, start, direction, max_distance, *, world_indices=None):
        from .spatial_queries import probe_body
        return probe_body(self, start, direction, max_distance, world_indices=world_indices)

    def step(self, action: ActionStep | None = None, *, world_idx: int = 0) -> None:
        step_world(self, action, world_idx=world_idx)

    def before_step_systems(self) -> None:
        from .light_state import update_point_light
        update_point_light(self)

    # Cave lighting keeps hit faces, and render calls apply_cave_lighting. The
    # setting sizes buffers when the runtime is allocated (the frame's
    # hit-face sidecar, Diamond's sky light), so it is fixed from then on:
    # switching it on later made every render write a full frame of hit
    # faces into a one-element placeholder.
    @property
    def enable_cave_lighting(self) -> bool:
        return self._enable_cave_lighting

    @enable_cave_lighting.setter
    def enable_cave_lighting(self, enabled: bool) -> None:
        if getattr(self, "frame", None) is not None:
            raise AttributeError("enable_cave_lighting is fixed once the environment is built; "
                                 "pass it to the constructor")
        self._enable_cave_lighting = bool(enabled)

    # The settings a recorded step graph bakes in: the scalars the step
    # inputs pass by value that can change after construction. The web
    # viewer tunes movement live and lifts the episode limit; a recorded
    # graph kept replaying the old values. `launch_systems` records the graph
    # again whenever these differ from the recorded ones. An environment that
    # passes more such scalars extends the tuple.
    def step_graph_settings(self) -> tuple:
        return (self.movement, int(self.max_episode_steps))

    def after_window_recenter(self, world_indices) -> None:
        pass

    # Lifecycle and render hooks. The defaults do nothing; environments
    # override the ones they need.
    def initialize_env_state(self) -> object | None:
        return None

    def after_step_systems(self) -> None:
        pass

    def apply_cave_lighting(self, window, shape, frame, dirty_worlds, dirty_worlds_wp, update_light: bool) -> None:
        pass

    def apply_sky_render(self, camera, frame, time_of_day_wp, dirty_worlds, dirty_worlds_wp) -> None:
        pass

    def apply_weather_to_lighting(self, lighting, dirty_worlds, dirty_worlds_wp) -> None:
        pass

    # Voxel edits changed the selected worlds ([N] bool): drop any light
    # cache the environment keeps beyond the engine's point light.
    def invalidate_env_light(self, world_mask: torch.Tensor) -> None:
        pass

    def reset(self, world_indices: WorldIndices = None, *, state: ResetState | None = None) -> None:
        reset_worlds(self, world_indices, state=state)

    def render(self, *, force: bool = False) -> None:
        from .render_pipeline import render_worlds

        render_worlds(self, force=force)

    def render_view_overlay(self, world_indices) -> None:
        # Camera views reuse scene overlays. Environments whose player-render
        # hook maintains a presentation cache override this camera-only hook.
        self.render_overlay(world_indices)

    def sweep_body(self, start, direction, max_distance, *, world_indices=None):
        """Free distance [K] for a player-sized box from GLOBAL feet positions.

        See `engine/collision_queries.py` for the frame, agreement with
        motion and cost.
        """
        from .collision_queries import sweep_body

        return sweep_body(self, start, direction, max_distance, world_indices=world_indices)

    def close(self) -> None:
        # Bindings, captured graphs and task packets can all own device arrays.
        # Drop the instance's entire ownership graph, without retaining storage
        # in global render caches. External tensor references remain caller owned.
        if self._closed:
            return
        if self.exec_mode == 1:
            import torch
            import warp as wp

            caller = torch.cuda.current_stream(self.torch_device)
            # The local Warp stream keeps a caller-created execution stream
            # alive until the caller has ordered its later work after the
            # frees; the torch view below holds only a raw handle.
            execution_stream = self.execution_stream
            execution = self.execution_torch_stream
            execution.wait_stream(caller)
            # In-flight kernels may still sample the texture atlases and run
            # captured graphs that the clear releases, and texture arrays are
            # not freed in stream order. Closing is not a hot path.
            wp.synchronize_stream(execution_stream)
            with torch.cuda.stream(execution), wp.ScopedStream(execution_stream):
                self.__dict__.clear()
            caller.wait_stream(execution)
            del execution_stream
        else:
            self.__dict__.clear()
        self._closed = True
        self.env_state = None

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("environment is closed")

    def __init__(self, *, source_world, **world_kwargs) -> None:
        initialize_runtime(self, source_world=source_world, **world_kwargs)

    def __del__(self) -> None:
        try:
            self.env_state = None
        except Exception:
            pass


class PlainEnvironment(Environment):
    """Generic environment returned by `engine.create_world()`."""

    def __init__(self, *, source_world, **world_kwargs) -> None:
        super().__init__(source_world=source_world, **world_kwargs)
        from .system_list import System

        self._plain_step_launch: tuple[tuple, object] | None = None
        self.systems = [
            System(name="step", launch=_launch_plain_step_kernel),
        ]


# Pre-pack PlainEnvironment's standard step kernel launch once per settings
# tuple so non-captured worlds (including those with PyTorch extension systems)
# skip rebuilding Warp packets and re-packing kernel arguments on every tick.
def _launch_plain_step_kernel(world) -> None:
    if (
        type(world).step_kernel_inputs is not build_basic_step_inputs
        or "step_kernel_inputs" in vars(world)
    ):
        launch_step_kernel(world)
        return

    cached = getattr(world, "_plain_step_launch", None)
    if cached is not None:
        c_kernel, c_movement, c_interact, c_max_steps = cached[0]
        if (
            c_kernel is world.step_kernel
            and (c_movement is world.movement or c_movement == world.movement)
            and c_interact == int(world.allows_interaction)
            and c_max_steps == int(world.max_episode_steps)
        ):
            cached[1].launch()
            return

    import warp as wp

    key = (
        world.step_kernel,
        world.movement,
        int(world.allows_interaction),
        int(world.max_episode_steps),
    )
    cmd = wp.launch(
        world.step_kernel,
        dim=world.num_worlds,
        inputs=build_basic_step_inputs(world),
        device=world.device,
        record_cmd=True,
    )
    world._plain_step_launch = (key, cmd)
    cmd.launch()


# Launch an environment's single step kernel over every world.
#
# Envs whose step is one kernel register this as their "step" system and only
# provide `step_kernel` and `step_kernel_inputs()`.
def launch_step_kernel(world) -> None:
    import warp as wp

    wp.launch(
        world.step_kernel,
        dim=world.num_worlds,
        inputs=world.step_kernel_inputs(),
        device=world.device,
    )


# Create the simplest possible live world from a `SourceWorld`.
#
# This is the library-style constructor for callers that do not need an env
# class at all. It instantiates the internal plain-world type and runs the same
# runtime initialization path as the env-specific worlds.
@create_on_execution_stream
def create_world(*, source_world: SourceWorld, **world_kwargs: Unpack[WorldOptions]) -> PlainEnvironment:
    from .source_world import SourceWorld as _SourceWorld

    if not isinstance(source_world, _SourceWorld):
        raise TypeError(f"create_world requires SourceWorld, got {type(source_world).__name__}")
    environment = PlainEnvironment(source_world=source_world, **world_kwargs)
    environment.reset()
    return environment


# Allocate and populate the shared engine runtime state for one world object.
#
# This is the lowest-level constructor in the high-level engine surface. It
# converts the canonical `SourceWorld` into live tensors, bindings, policies,
# and render state. Env-specific worlds usually reach it through
# `initialize_runtime()`.
def _initialize_world(
    world,
    *,
    gpu_id: int = 0,
    num_worlds: int = 1,
    rand_seed: int = 42,
    auto_reset: bool = True,
    render_width: int = 32,
    render_height: int = 32,
    exec_mode: int = 0,
    source_world,
    world_shape=(64, 64, 64),
    name: str = "default",
    movement=None,
    starting_inventory=None,
    max_episode_steps: int = 500,
    allows_interaction: bool = True,
    material_tables=None,
    step_kernel=None,
    edit_capacity: int | None = None,
    lighting_mode: LightingMode = LightingMode.LIT,
) -> None:
    import math

    import numpy as np
    import torch
    import warp as wp

    from .constants import MAX_PERSISTENT_WINDOW_EDITS
    from .material_tables import build_default_material_tables
    from .render_state import RenderMaterialState
    from .runtime_kernels import step_basic_world_kernel
    from .runtime_policy import MovementConfig, StartingInventory
    from .source_world import SourceWorld, compute_runtime_window_layout
    from .state_allocation import allocate_runtime_state
    from .warp_bindings import build_environment_warp_bindings

    # Execution — CPU scalars stored on the environment object.
    world.num_worlds = int(num_worlds)              # CPU int
    world.rand_seed = int(rand_seed)                # CPU int
    world.render_width = int(render_width)           # CPU int
    world.render_height = int(render_height)         # CPU int
    if world.num_worlds <= 0 or world.render_width <= 0 or world.render_height <= 0:
        raise ValueError("num_worlds and render dimensions must be positive")
    if int(max_episode_steps) < 0:
        raise ValueError("max_episode_steps must be nonnegative (zero disables the limit)")
    if len(world_shape) != 3 or any(int(size) <= 0 for size in world_shape):
        raise ValueError("world_shape must contain three positive dimensions")
    if edit_capacity is not None and int(edit_capacity) < 0:
        raise ValueError("edit_capacity must be nonnegative")
    world.auto_reset = bool(auto_reset)              # CPU bool
    world.exec_mode = int(exec_mode)                 # CPU int
    world.profile_host_dispatch = False              # explicit diagnostic mode only
    if world.exec_mode not in (0, 1):
        raise ValueError(f"unsupported exec_mode={world.exec_mode}; expected 0=CPU or 1=CUDA")
    if world.exec_mode == 1 and not wp.is_cuda_available():
        raise RuntimeError("exec_mode=1 requires CUDA Warp support on this machine")
    world.device = f"cuda:{int(gpu_id)}" if world.exec_mode == 1 else "cpu"  # CPU str
    world.torch_device = torch.device(world.device)                          # CPU torch.device
    if world.exec_mode == 1:
        world.execution_stream = wp.get_stream(world.device)
        world.execution_torch_stream = wp.stream_to_torch(world.execution_stream)
        world.caller_work_ready = torch.cuda.Event()
        world.simulation_work_ready = torch.cuda.Event()
    world.all_worlds_mask = torch.ones(world.num_worlds, dtype=torch.bool, device=world.torch_device)
    world.all_world_indices = torch.arange(world.num_worlds, dtype=torch.int32, device=world.torch_device)
    world.spawn_rand_seed = torch.zeros(1, dtype=torch.int32, device=world.torch_device)
    world._reset_call_counter = torch.zeros_like(world.spawn_rand_seed)
    from .render_pipeline import initialize_render_lighting
    initialize_render_lighting(world)

    # Policy — CPU scalars and CPU config objects.
    world.env_name = str(name)                                                              # CPU str
    world.movement = movement if movement is not None else MovementConfig()                 # CPU frozen dataclass
    world.starting_inventory = starting_inventory if starting_inventory is not None else StartingInventory()  # CPU
    world.max_episode_steps = int(max_episode_steps)                                        # CPU int
    world.allows_interaction = bool(allows_interaction)                                      # CPU bool
    world.lighting_mode = LightingMode(lighting_mode)
    world.material_tables = material_tables if material_tables is not None else build_default_material_tables()  # CPU numpy
    world.step_kernel = step_basic_world_kernel if step_kernel is None else step_kernel     # CPU callable

    # Source world layout
    if not isinstance(source_world, SourceWorld):
        raise TypeError(f"initialize_world requires SourceWorld, got {type(source_world).__name__}")
    source_world = SourceWorld(
        voxels=np.asarray(source_world.voxels, dtype=np.uint8, order="C"),
        origin_x=int(source_world.origin_x),
        origin_y=int(source_world.origin_y),
        origin_z=int(source_world.origin_z),
        metadata=dict(source_world.metadata),
        spawn=source_world.spawn,
    )
    # An authored spawn also decides where the initial window sits (see
    # compute_runtime_window_layout).
    world.authored_spawn = source_world.spawn                                    # CPU SpawnPose | None
    (
        active_window_shape,
        initial_window_origin_x,
        initial_window_origin_y,
        source_window_z_start,
        sliding_enabled_default,
    ) = compute_runtime_window_layout(
        source_world,
        requested_window_shape=world_shape,
        spawn_from_top=bool(world.spawn_search_from_top),
        spawn_z_offset=world.spawn_z_offset,
        spawn_source_xy=world.spawn_source_xy,
        collision_solid=world.material_tables.collision_solid,
    )

    # Source layout — CPU scalars derived from the SourceWorld and window negotiation.
    world.source_origin_x = int(source_world.origin_x)                          # CPU int
    world.source_origin_y = int(source_world.origin_y)                          # CPU int
    world.source_origin_z = int(source_world.origin_z)                          # CPU int
    world.source_window_z_start = int(source_window_z_start)                    # CPU int
    world.initial_window_origin_x = int(initial_window_origin_x)                # CPU int
    world.initial_window_origin_y = int(initial_window_origin_y)                # CPU int
    world.initial_window_origin_z = int(world.source_origin_z + world.source_window_z_start)  # CPU int
    world.window_origin_z = int(world.initial_window_origin_z)                  # CPU int
    world.sliding_enabled_default = int(sliding_enabled_default)                # CPU int
    if world.authored_spawn is not None:
        _require_spawn_inside_initial_window(world, active_window_shape)
    default_edit_capacity = int(MAX_PERSISTENT_WINDOW_EDITS if world.sliding_enabled_default != 0 else 0)
    world.edit_capacity = int(default_edit_capacity if edit_capacity is None else edit_capacity)  # CPU int
    world._active_window_shape = tuple(int(v) for v in active_window_shape)     # CPU tuple
    metadata = dict(source_world.metadata)
    metadata.setdefault("env", world.env_name)
    metadata.setdefault("source_shape", list(source_world.voxels.shape))
    metadata.setdefault("runtime_window_shape", list(world._active_window_shape))
    metadata.setdefault("source_window_z_start", int(world.source_window_z_start))
    metadata.setdefault("sliding_enabled_default", int(world.sliding_enabled_default))
    metadata.setdefault("edit_capacity", int(world.edit_capacity))
    world.world_metadata = metadata

    # Allocate state
    allocate_runtime_state(world, source_world.voxels, active_window_shape=world._active_window_shape)
    from .world_selection import DeviceWorldSelection
    world.render_selection = DeviceWorldSelection.allocate(world.num_worlds, world.torch_device)
    world.reset_selection = DeviceWorldSelection.allocate(world.num_worlds, world.torch_device)
    world.light_selection = DeviceWorldSelection.allocate(world.num_worlds, world.torch_device)
    from .selected_cells import SelectedWorldCells
    world.light_cells = SelectedWorldCells.allocate(world.num_worlds, world.device)
    world.refill_selections = (DeviceWorldSelection.allocate(world.num_worlds, world.torch_device), DeviceWorldSelection.allocate(world.num_worlds, world.torch_device))
    from .world_content import empty_permanent_edits

    world.permanent_voxel_edits = empty_permanent_edits(world.torch_device)  # replay inputs built on first edit
    world.edit_hash_capacity = int(world.world.edit_hash_slot.shape[1]) if world.edit_capacity > 0 else 0
    world.world_metadata.setdefault("edit_hash_capacity", world.edit_hash_capacity)

    # Source backend
    #
    # DenseSource reads the backing tensor in WorldState. GeneratedTerrain
    # instead delegates reset/refill to the environment; its initial tensor
    # can be a bootstrap volume rather than the full logical world.
    # Materials + Warp bindings
    from .texture_atlas import TEXTURE_SIZE, complete_atlas_with_solid_colors
    from .material_overrides import apply_material_overrides

    world.material_tables = apply_material_overrides(world.material_tables, world.env_name)
    world.env_state = None
    world.point_light = None
    from .terrain_source import DenseSourceTerrain
    world.terrain = DenseSourceTerrain.allocate(world)
    collision_solid = torch.from_numpy(world.material_tables.collision_solid.copy()).to(world.torch_device)
    pushable = torch.from_numpy(world.material_tables.pushable.copy()).to(world.torch_device)
    gravity_affected = torch.from_numpy(world.material_tables.gravity_affected.copy()).to(world.torch_device)
    atlas_rgba_np, face_texture_index_np = complete_atlas_with_solid_colors(
        world.material_tables.face_colors,
        world.material_tables.texture_atlas_rgba,
        world.material_tables.face_texture_index,
    )
    num_textures = atlas_rgba_np.shape[0] // TEXTURE_SIZE
    texture_atlas = wp.Texture2D(
        data=np.ascontiguousarray(atlas_rgba_np, dtype=np.uint8),
        filter_mode=0,       # CLOSEST (point sampling)
        address_mode=1,      # CLAMP
        normalized_coords=True,
        device=world.device,
    )
    xcross_atlas_rgba_np = np.ascontiguousarray(world.material_tables.xcross_texture_atlas_rgba, dtype=np.uint8)
    num_xcross_textures = xcross_atlas_rgba_np.shape[0] // TEXTURE_SIZE
    xcross_texture = wp.Texture2D(
        data=xcross_atlas_rgba_np,
        filter_mode=0,
        address_mode=1,
        normalized_coords=True,
        device=world.device,
    )
    face_texture_index = torch.from_numpy(face_texture_index_np.copy()).to(world.torch_device)
    drawtype = torch.from_numpy(world.material_tables.drawtype.copy()).to(world.torch_device)
    aabb_min = torch.from_numpy(world.material_tables.aabb_min.copy()).to(world.torch_device)
    aabb_max = torch.from_numpy(world.material_tables.aabb_max.copy()).to(world.torch_device)
    xcross_texture_index = torch.from_numpy(world.material_tables.xcross_texture_index.copy()).to(world.torch_device)
    light_emission = torch.from_numpy(world.material_tables.light_emission.copy()).to(world.torch_device)
    block_alpha = torch.from_numpy(world.material_tables.block_alpha.copy()).to(world.torch_device)
    is_drownable = torch.from_numpy(world.material_tables.is_drownable.copy()).to(world.torch_device)
    liquid_drag = torch.from_numpy(world.material_tables.liquid_drag.copy()).to(world.torch_device)
    replaceable = torch.from_numpy(world.material_tables.replaceable.copy()).to(world.torch_device)
    damage_per_second = torch.from_numpy(world.material_tables.damage_per_second.copy()).to(world.torch_device)
    climbable = torch.from_numpy(world.material_tables.climbable.copy()).to(world.torch_device)
    food_for_grazing = torch.from_numpy(world.material_tables.food_for_grazing.copy()).to(world.torch_device)
    floor_attached = torch.from_numpy(world.material_tables.floor_attached.copy()).to(world.torch_device)
    flammable_level = torch.from_numpy(world.material_tables.flammable_level.copy()).to(world.torch_device)
    drop_item_id = torch.from_numpy(world.material_tables.drop_item_id.copy()).to(world.torch_device)
    mine_level = torch.from_numpy(world.material_tables.mine_level.copy()).to(world.torch_device)
    loot_stack_max = torch.from_numpy(world.material_tables.loot_stack_max.copy()).to(world.torch_device)
    break_ticks_needed = torch.from_numpy(world.material_tables.break_ticks_needed.copy()).to(world.torch_device)
    spawn_passable = torch.from_numpy(world.material_tables.spawn_passable.copy()).to(world.torch_device)
    world.materials = RenderMaterialState(
        collision_solid=collision_solid,
        pushable=pushable, gravity_affected=gravity_affected,
        texture_atlas=texture_atlas, face_texture_index=face_texture_index,
        num_textures=num_textures,
        drawtype=drawtype,
        xcross_texture_atlas=xcross_texture,
        xcross_texture_index=xcross_texture_index,
        num_xcross_textures=num_xcross_textures,
        aabb_min=aabb_min,
        aabb_max=aabb_max,
        light_emission=light_emission,
        block_alpha=block_alpha,
        is_drownable=is_drownable,
        liquid_drag=liquid_drag,
        replaceable=replaceable,
        damage_per_second=damage_per_second,
        climbable=climbable,
        food_for_grazing=food_for_grazing,
        floor_attached=floor_attached,
        flammable_level=flammable_level,
        drop_item_id=drop_item_id,
        mine_level=mine_level,
        loot_stack_max=loot_stack_max,
        break_ticks_needed=break_ticks_needed,
        spawn_passable=spawn_passable,
    )
    world.bindings = build_environment_warp_bindings(world)

    # Render contract
    half_fov = math.radians(world.movement.camera_fov_deg * 0.5)
    world.camera_plane_h = math.tan(half_fov)
    world.camera_plane_w = world.camera_plane_h * (world.render_width / world.render_height)


def _require_spawn_inside_initial_window(world, active_window_shape) -> None:
    spawn = world.authored_spawn
    lower = (world.initial_window_origin_x, world.initial_window_origin_y, world.initial_window_origin_z)
    for axis, value in enumerate((spawn.x, spawn.y, spawn.z)):
        if not lower[axis] <= value < lower[axis] + int(active_window_shape[axis]):
            raise ValueError(
                f"authored spawn {spawn} lies outside the initial runtime window "
                f"origin={lower} shape={tuple(active_window_shape)}"
            )


__all__ = [
    "Environment",
    "PlainEnvironment",
    "PlayerHandle",
    "create_player",
    "create_world",
    "initialize_runtime",
    "prime_initial_reset",
    "render",
    "step",
]
