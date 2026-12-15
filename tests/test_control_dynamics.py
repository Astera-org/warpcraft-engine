from __future__ import annotations
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import pytest

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE
from warpcraft.engine.contracts import LocomotionAction, LookAction
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.utils.action_tensor_contract import ActionStep, clear_actions, write_action

FOOT_Z = 80


@pytest.mark.slow
def test_cold_globo_startup_advances_the_player(tmp_path) -> None:
    # Warm binaries hide failures in concurrent code generation. A fresh
    # process and cache must still run the full control-dynamics scenario.
    environment = os.environ.copy()
    environment["WARP_KERNEL_CACHE_DIR"] = str(tmp_path / "warp-cache")
    environment.pop("WARP_LOAD_MODULE_WORKERS", None)
    test_path = Path(__file__).resolve()
    result = subprocess.run(
        [sys.executable, "-m", "pytest", f"{test_path}::test_default_off_is_instantaneous_and_constant", "-v"],
        cwd=test_path.parents[1],
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _make_env(*, num_worlds=1, **movement_overrides):
    env = create_globo(
        GloboConfig(world_seed=0, world_size=(64, 64, 256), world_shape=(64, 64, 256)),
        num_worlds=num_worlds,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )
    if movement_overrides:
        env.movement = replace(env.movement, **movement_overrides)
    env.world.voxels[:, 10:30, 10:30, FOOT_Z - 1] = BLOCK_STONE
    env.world.voxels[:, 10:30, 10:30, FOOT_Z : FOOT_Z + 12] = BLOCK_AIR
    return env


def _place(env):
    clear_actions(env.episode.action)
    env.player.pos[0, 0] = 20.5
    env.player.pos[0, 1] = 20.5
    env.player.pos[0, 2] = float(FOOT_Z)
    env.player.vel[0].zero_()
    env.player.yaw[0] = 0.0
    env.player.pitch[0] = 0.0
    env.player.yaw_vel[0] = 0.0
    env.player.pitch_vel[0] = 0.0
    env.player.on_ground[0] = 1


def _run(env, *, locomotion=None, look=None, steps=1):
    vel_y = []
    yaw = []
    for _ in range(steps):
        clear_actions(env.episode.action)
        kwargs = {}
        if locomotion is not None:
            kwargs["locomotion"] = locomotion
        if look is not None:
            kwargs["look"] = look
        write_action(env.episode.action, 0, ActionStep(**kwargs))
        env.step()
        vel_y.append(float(env.player.vel[0, 1]))
        yaw.append(float(env.player.yaw[0]))
    return vel_y, yaw


def test_default_off_is_instantaneous_and_constant():
    env = _make_env()
    try:
        _place(env)
        vel_y, _ = _run(env, locomotion=LocomotionAction.FORWARD, steps=8)
        base_speed = vel_y[0]
        assert base_speed > 1.0
        assert all(abs(v - base_speed) < 1e-4 for v in vel_y)
        off_release, _ = _run(env, steps=1)
        assert abs(off_release[0]) < 1e-6
    finally:
        env.close()


def test_move_inertia_coasts_after_release():
    env = _make_env(move_inertia_enabled=True, move_inertia_retain=0.8)
    try:
        _place(env)
        _run(env, locomotion=LocomotionAction.FORWARD, steps=8)
        v_before = float(env.player.vel[0, 1])
        assert v_before > 1.0
        release, _ = _run(env, steps=1)
        assert release[0] > 0.5 * v_before
    finally:
        env.close()


def test_camera_inertia_coasts_after_release():
    env = _make_env(camera_inertia_enabled=True, camera_inertia_retain=0.8)
    try:
        _place(env)
        _run(env, look=LookAction.LOOK_LEFT, steps=8)
        yaw_before = float(env.player.yaw[0])
        assert abs(float(env.player.yaw_vel[0])) > 1e-4
        _run(env, steps=1)
        assert abs(float(env.player.yaw[0]) - yaw_before) > 1e-5

        off = _make_env()
        try:
            _place(off)
            _run(off, look=LookAction.LOOK_LEFT, steps=8)
            yb = float(off.player.yaw[0])
            _run(off, steps=1)
            assert abs(float(off.player.yaw[0]) - yb) < 1e-9
            assert abs(float(off.player.yaw_vel[0])) < 1e-9
        finally:
            off.close()
    finally:
        env.close()


def _forward_speeds(**overrides):
    env = _make_env(**overrides)
    try:
        _place(env)
        vel_y, _ = _run(env, locomotion=LocomotionAction.FORWARD, steps=12)
        return vel_y
    finally:
        env.close()


def test_move_noise_scales_within_band_and_varies():
    base = _forward_speeds()
    speed = base[0]
    noisy = _forward_speeds(
        move_noise_enabled=True, move_noise_min=0.5, move_noise_max=1.5
    )
    assert all(0.5 * speed - 1e-3 <= v <= 1.5 * speed + 1e-3 for v in noisy)
    assert len({round(v, 6) for v in noisy}) > 1


def test_move_noise_is_deterministic_across_runs():
    runs = [
        _forward_speeds(
            move_noise_enabled=True, move_noise_min=0.5, move_noise_max=1.5
        )
        for _ in range(10)
    ]
    for run in runs[1:]:
        assert run == runs[0]


def test_move_noise_seed_changes_stream_but_stays_reproducible():
    band = dict(move_noise_enabled=True, move_noise_min=0.5, move_noise_max=1.5)
    seed_a = _forward_speeds(noise_seed=0, **band)
    seed_b = _forward_speeds(noise_seed=1, **band)
    seed_a_again = _forward_speeds(noise_seed=0, **band)
    assert seed_a == seed_a_again
    assert seed_a != seed_b


def _look_yaws(**overrides):
    env = _make_env(**overrides)
    try:
        _place(env)
        _, yaw = _run(env, look=LookAction.LOOK_LEFT, steps=12)
        return yaw
    finally:
        env.close()


def test_camera_noise_varies_and_is_deterministic():
    runs = [
        _look_yaws(camera_noise_enabled=True, camera_noise_min=0.5, camera_noise_max=1.5)
        for _ in range(10)
    ]
    deltas = [runs[0][0]] + [runs[0][i] - runs[0][i - 1] for i in range(1, len(runs[0]))]
    assert len({round(d, 6) for d in deltas}) > 1
    for run in runs[1:]:
        assert run == runs[0]


def test_noise_identity_keys_stream_not_world_slot():
    def run_pair(second_identity: int):
        env = _make_env(
            num_worlds=2,
            move_noise_enabled=True,
            move_noise_min=0.5,
            move_noise_max=1.5,
            camera_noise_enabled=True,
            camera_noise_min=0.5,
            camera_noise_max=1.5,
        )
        try:
            _place(env)
            env.player.pos[1] = env.player.pos[0]
            env.player.vel[1] = env.player.vel[0]
            env.player.yaw[1] = env.player.yaw[0]
            env.player.pitch[1] = env.player.pitch[0]
            env.player.on_ground[1] = env.player.on_ground[0]
            env.player.noise_identity[0] = 37
            env.player.noise_identity[1] = second_identity

            for _ in range(12):
                clear_actions(env.episode.action)
                for world in range(2):
                    write_action(
                        env.episode.action,
                        world,
                        ActionStep(
                            locomotion=LocomotionAction.FORWARD,
                            look=LookAction.LOOK_LEFT,
                        ),
                    )
                env.step()

            return (
                env.player.pos.tolist(),
                env.player.yaw.tolist(),
                env.player.vel[:, :2].norm(dim=1).tolist(),
            )
        finally:
            env.close()

    same_pos, same_yaw, same_speed = run_pair(37)
    assert same_pos[0] == same_pos[1]
    assert same_yaw[0] == same_yaw[1]
    assert same_speed[0] == same_speed[1]
    assert same_pos[0][1] > 20.5
    assert same_yaw[0] < 0.0

    different_pos, different_yaw, different_speed = run_pair(38)
    assert different_pos[0] != different_pos[1]
    assert different_yaw[0] != different_yaw[1]
    assert different_speed[0] != different_speed[1]


def test_move_inertia_survives_auto_step():
    env = _make_env(
        move_inertia_enabled=True, move_inertia_retain=0.8, auto_step_height=1.1
    )
    try:
        env.world.voxels[0, 10:30, 22, FOOT_Z] = BLOCK_STONE
        _place(env)
        stepped = False
        min_vel_after_rampup = 1.0e9
        for i in range(34):
            clear_actions(env.episode.action)
            write_action(env.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
            env.step()
            if float(env.player.pos[0, 2]) > FOOT_Z + 0.5:
                stepped = True
            if i >= 10:
                min_vel_after_rampup = min(min_vel_after_rampup, float(env.player.vel[0, 1]))
        assert stepped, "auto-step did not trigger; test setup invalid"
        assert min_vel_after_rampup > 2.0
    finally:
        env.close()
