from __future__ import annotations

import pytest

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE, SIMULATION_DT
from warpcraft.engine.contracts import LocomotionAction
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.utils.action_tensor_contract import ActionStep, clear_actions, write_action


def _build_flat_jump_pad(env, *, foot_z: int) -> None:
    floor_z = foot_z - 1
    env.world.voxels[0, 18:23, 18:23, floor_z] = BLOCK_STONE
    env.world.voxels[0, 18:23, 18:23, foot_z : foot_z + 10] = BLOCK_AIR


def _run_single_jump(env, locomotion: LocomotionAction) -> tuple[float, float, float]:
    clear_actions(env.episode.action)
    env.player.pos[0, 0] = 20.5
    env.player.pos[0, 1] = 20.5
    env.player.pos[0, 2] = 80.0
    env.player.vel[0].zero_()
    env.player.yaw[0] = 0.0
    env.player.pitch[0] = 0.0
    env.player.on_ground[0] = 1
    env.player.coyote[0] = 0.1
    env.player.jump_buffer[0] = 0.0
    write_action(env.episode.action, 0, ActionStep(locomotion=locomotion))
    before = env.player.pos[0].clone()
    env.step()
    after = env.player.pos[0].clone()
    return (
        float(after[0] - before[0]),
        float(after[1] - before[1]),
        float(after[2] - before[2]),
    )


def test_globo_jump_stays_in_place_unless_direction_is_held() -> None:
    env = create_globo(
        GloboConfig(world_seed=0, world_size=(64, 64, 256), world_shape=(64, 64, 256)),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )
    try:
        _build_flat_jump_pad(env, foot_z=80)

        dx_jump, dy_jump, dz_jump = _run_single_jump(env, LocomotionAction.JUMP)
        dx_forward, dy_forward, dz_forward = _run_single_jump(env, LocomotionAction.JUMP_FORWARD)
        dx_backward, dy_backward, dz_backward = _run_single_jump(env, LocomotionAction.JUMP_BACKWARD)

        expected_jump_delta = float(env.movement.jump_speed) * SIMULATION_DT

        assert abs(dy_jump) < 1.0e-4
        assert dz_jump == pytest.approx(expected_jump_delta, abs=0.02)

        assert dy_forward > 0.0
        assert dz_forward == pytest.approx(expected_jump_delta, abs=0.02)

        assert dy_backward < 0.0
        assert dz_backward == pytest.approx(expected_jump_delta, abs=0.02)
    finally:
        env.close()
