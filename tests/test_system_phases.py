from __future__ import annotations

# Phased extension systems and the kernel pose helper.
#
# The pattern under test is the one research worlds use for topology: a
# BEFORE_STEP system snapshots the pose, the env step moves the player, and an
# AFTER_STEP system wraps it across a periodic boundary. The wrap is written
# only in global coordinates through `write_player_global_pose`; the engine
# keeps the window-local position, the debug mirror and the frame in sync.
# CPU and CUDA run the same contracts. A CUDA-only case changes systems
# after capture and checks both graph lifecycle and the resulting motion.
import math

import numpy as np
import pytest
import torch
import warp as wp

from warpcraft.engine.constants import BLOCK_STONE
from warpcraft.engine.contracts import LocomotionAction, PlayerDebugField, RenderDirtyState
from warpcraft.ext import (
    EpisodeState,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    make_episode_state,
    make_player_state,
    make_sliding_window_state,
    make_world_layout,
)
from warpcraft.ext import read_player_global_pos, write_player_global_pose
from warpcraft.engine.player_position import set_player_position
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.source_world import SourceWorld
from warpcraft.api import System, SystemPhase
from warpcraft.utils.action_tensor_contract import ActionStep, clear_actions, write_action


X_MIN, X_MAX = 4.0, 28.0


@pytest.fixture(
    params=[0, pytest.param(1, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
    ids=["cpu", "cuda"],
)
def exec_mode(request) -> int:
    return request.param


@wp.kernel
def _snapshot_pose_kernel(
    player: PlayerState,
    sliding: SlidingWindowState,
    layout: WorldLayout,
    snapshot: wp.array(dtype=wp.vec3),
):
    world = wp.tid()
    snapshot[world] = read_player_global_pos(player, sliding, layout, world)


@wp.kernel
def _wrap_x_kernel(
    player: PlayerState,
    episode: EpisodeState,
    sliding: SlidingWindowState,
    layout: WorldLayout,
    x_min: float,
    x_max: float,
):
    world = wp.tid()
    if episode.reset[world] != 0:
        return  # the reset that follows rewrites this pose
    pos = read_player_global_pos(player, sliding, layout, world)
    if pos[0] < x_max:
        return
    vel = wp.vec3(player.vel[world, 0], player.vel[world, 1], player.vel[world, 2])
    wrapped = wp.vec3(x_min + (pos[0] - x_max), pos[1], pos[2])
    write_player_global_pose(player, episode, sliding, layout, world, wrapped, vel, player.yaw[world])


@wp.kernel
def _place_kernel(
    player: PlayerState,
    episode: EpisodeState,
    sliding: SlidingWindowState,
    layout: WorldLayout,
    target: wp.vec3,
    vel: wp.vec3,
    yaw: float,
):
    write_player_global_pose(player, episode, sliding, layout, wp.tid(), target, vel, yaw)


class _Packets:
    # Built once per installed system: the binding arrays are stable, and
    # rebuilding four structs on every launch is pure Python overhead per step.
    def __init__(self, environment) -> None:
        bindings = environment.bindings
        self.player = make_player_state(bindings.player)
        self.episode = make_episode_state(bindings.episode)
        self.sliding = make_sliding_window_state(bindings.sliding)
        self.layout = make_world_layout(environment)


def _global_pos(environment) -> torch.Tensor:
    origin = torch.stack(
        (
            environment.sliding.window_origin_x.float(),
            environment.sliding.window_origin_y.float(),
            torch.full_like(environment.sliding.window_origin_x, environment.window_origin_z).float(),
        ),
        dim=1,
    )
    return environment.player.pos + origin


def _snapshot_system(environment, name: str = "pose_snapshot") -> tuple[System, wp.array]:
    snapshot = wp.zeros(environment.num_worlds, dtype=wp.vec3, device=environment.device)
    p = _Packets(environment)

    def launch(world) -> None:
        wp.launch(_snapshot_pose_kernel, dim=world.num_worlds, inputs=[p.player, p.sliding, p.layout, snapshot], device=world.device)

    return System(name=name, launch=launch, phase=SystemPhase.BEFORE_STEP), snapshot


def _wrap_system(environment) -> System:
    p = _Packets(environment)

    def launch(world) -> None:
        wp.launch(_wrap_x_kernel, dim=world.num_worlds, inputs=[p.player, p.episode, p.sliding, p.layout, X_MIN, X_MAX], device=world.device)

    return System(name="torus_x", launch=launch, phase=SystemPhase.AFTER_STEP)


def _place_system(environment, target, vel, yaw) -> System:
    p = _Packets(environment)

    def launch(world) -> None:
        wp.launch(
            _place_kernel, dim=world.num_worlds,
            inputs=[p.player, p.episode, p.sliding, p.layout, wp.vec3(*target), wp.vec3(*vel), float(yaw)],
            device=world.device,
        )

    return System(name="place", launch=launch, phase=SystemPhase.AFTER_STEP)


def _floor_world(size_xy: int, num_worlds: int = 1, world_shape=None, *, exec_mode: int):
    voxels = np.zeros((size_xy, size_xy, 16), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    return create_world(
        source_world=SourceWorld(voxels=voxels),
        world_shape=voxels.shape if world_shape is None else world_shape,
        num_worlds=num_worlds,
        exec_mode=exec_mode,
        auto_reset=False,
        render_width=8,
        render_height=8,
    )


def test_phased_systems_wrap_the_player_across_a_periodic_boundary(exec_mode) -> None:
    environment = _floor_world(32, exec_mode=exec_mode)
    try:
        # Install out of order; phases decide the launch order, and systems in
        # one band keep their install order.
        environment.add_system(_wrap_system(environment))
        first, snapshot = _snapshot_system(environment, "pose_snapshot")
        second, _ = _snapshot_system(environment, "pose_snapshot_2")
        environment.add_system(first)
        environment.add_system(second)
        assert [system.name for system in environment.systems] == ["pose_snapshot", "pose_snapshot_2", "step", "torus_x"]

        set_player_position(environment, pos=(26.5, 16.5, 1.0), yaw=math.pi / 2)  # facing +X
        clear_actions(environment.episode.action)
        write_action(environment.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))

        wrapped = False
        for _ in range(40):
            before = _global_pos(environment)[0].clone()
            environment.step()
            assert torch.allclose(wp.to_torch(snapshot)[0], before, atol=1e-5)
            if float(_global_pos(environment)[0, 0]) < before[0]:
                wrapped = True
                break
        assert wrapped, "player never crossed the periodic boundary"
        assert X_MIN <= float(_global_pos(environment)[0, 0]) < X_MIN + 0.5

        environment.remove_system("pose_snapshot")
        environment.remove_system("pose_snapshot_2")
        environment.remove_system("torus_x")
        assert [system.name for system in environment.systems] == ["step"]
        set_player_position(environment, pos=(27.5, 16.5, 1.0), yaw=math.pi / 2)
        for _ in range(20):
            environment.step()
        assert float(_global_pos(environment)[0, 0]) > X_MAX
    finally:
        environment.close()


def test_pose_helper_alone_writes_pose_debug_mirror_and_frame_state(exec_mode) -> None:
    # Launch the helper directly, with render_dirty cleared, so nothing else
    # (the env step marks moved players dirty) can do its work for it.
    environment = _floor_world(256, world_shape=(64, 64, 16), exec_mode=exec_mode)
    try:
        set_player_position(environment, pos=(150.5, 90.5, 1.0), yaw=0.0)
        origin = (int(environment.sliding.window_origin_x[0]), int(environment.sliding.window_origin_y[0]))
        assert origin != (0, 0)
        target = (origin[0] + 10.25, origin[1] + 20.75, 1.0)
        system = _place_system(environment, target, vel=(0.5, -0.25, 0.0), yaw=1.25)
        environment.episode.render_dirty.zero_()
        system.launch(environment)

        assert torch.allclose(_global_pos(environment)[0], environment.player.pos.new_tensor(target))
        assert torch.allclose(environment.player.vel[0], environment.player.vel.new_tensor([0.5, -0.25, 0.0]))
        assert float(environment.player.yaw[0]) == pytest.approx(1.25)
        debug = environment.player.debug[0]
        local = environment.player.pos[0]
        for field, value in (
            (PlayerDebugField.POS_X, local[0]), (PlayerDebugField.POS_Y, local[1]), (PlayerDebugField.POS_Z, local[2]),
            (PlayerDebugField.VEL_X, 0.5), (PlayerDebugField.VEL_Y, -0.25), (PlayerDebugField.VEL_Z, 0.0),
            (PlayerDebugField.YAW, 1.25),
        ):
            assert float(debug[int(field)]) == pytest.approx(float(value)), field.name
        assert int(environment.episode.render_dirty[0]) == int(RenderDirtyState.VISUALS_INVALIDATED)

        # A target outside the current window is clamped to its edge (documented precondition).
        outside = _place_system(environment, (origin[0] + 100.0, origin[1] + 20.0, 1.0), vel=(0.0, 0.0, 0.0), yaw=0.0)
        outside.launch(environment)
        assert float(environment.player.pos[0, 0]) == pytest.approx(environment.window_x - 1.0e-3, abs=1e-5)
    finally:
        environment.close()


def test_duplicate_or_missing_system_names_raise(exec_mode) -> None:
    environment = _floor_world(8, exec_mode=exec_mode)
    try:
        environment.add_system(_wrap_system(environment))
        with pytest.raises(ValueError, match="already installed"):
            environment.add_system(_wrap_system(environment))
        with pytest.raises(KeyError, match="not installed"):
            environment.remove_system("not_installed")
    finally:
        environment.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_system_changes_rebuild_the_captured_step_and_change_real_motion() -> None:
    environment = _floor_world(32, num_worlds=2, exec_mode=1)
    try:
        environment.use_graph_capture = True
        clear_actions(environment.episode.action)
        environment.step()
        assert environment._systems_capture_state["graph"] is None
        environment.step()
        original_graph = environment._systems_capture_state["graph"]
        assert original_graph is not None

        snapshot_system, snapshot = _snapshot_system(environment)
        snapshot_rows = wp.to_torch(snapshot)
        environment.add_system(snapshot_system)
        environment.add_system(_wrap_system(environment))
        assert environment._systems_capture_state is None
        for world_idx in range(environment.num_worlds):
            write_action(environment.episode.action, world_idx, ActionStep(locomotion=LocomotionAction.FORWARD))

        # Force a boundary crossing in the eager warmup, the capture step and
        # a graph replay. A stale graph cannot write the snapshot or wrap.
        for step_index in range(3):
            set_player_position(environment, pos=(X_MAX - 0.02, 16.5, 1.0), yaw=math.pi / 2)
            before = _global_pos(environment).clone()
            snapshot_rows.fill_(-100.0)
            environment.step()
            assert torch.equal(snapshot_rows, before)
            x = _global_pos(environment)[:, 0]
            assert bool(((x >= X_MIN) & (x < X_MIN + 0.5)).all())
            if step_index == 0:
                assert environment._systems_capture_state["graph"] is None
            else:
                assert environment._systems_capture_state["graph"] is not None
                assert environment._systems_capture_state["graph"] is not original_graph

        extended_graph = environment._systems_capture_state["graph"]
        environment.remove_system("torus_x")
        assert environment._systems_capture_state is None
        for step_index in range(3):
            set_player_position(environment, pos=(X_MAX - 0.02, 16.5, 1.0), yaw=math.pi / 2)
            before = _global_pos(environment).clone()
            snapshot_rows.fill_(-100.0)
            environment.step()
            assert torch.equal(snapshot_rows, before)
            assert bool((_global_pos(environment)[:, 0] > X_MAX).all())
            if step_index == 0:
                assert environment._systems_capture_state["graph"] is None
            else:
                assert environment._systems_capture_state["graph"] is not None
                assert environment._systems_capture_state["graph"] is not extended_graph

        environment.remove_system("pose_snapshot")
        assert environment._systems_capture_state is None
        snapshot_rows.fill_(-100.0)
        for _ in range(3):
            environment.step()
            assert bool((snapshot_rows == -100.0).all())
    finally:
        environment.close()
