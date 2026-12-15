from __future__ import annotations

# Globo climb-motion integration regression.
#
# Reproduces the viewer-facing edge case where the player presses Space while
# walking into a climbable cane from just outside the overlap threshold. Globo
# maps that Space press to the symbolic JUMP locomotion 
# The bug: ladder detection used only the start-of-tick AABB. When the player
# was 1-2 cm short of overlap, the kernel saw "not on ladder" and fired the
# normal jump impulse, even though the forward portion of that same JUMP tick
# moved the body into the cane column.
#
# The regression test builds that exact geometry in a live Globo sim and checks
# that the first Space tick produces climb-speed vertical motion, not jump-speed
# motion.
from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE, SIMULATION_DT
from warpcraft.engine.contracts import LocomotionAction
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.flora import BLOCK_TIKEN
from warpcraft.utils.action_tensor_contract import ActionStep, clear_actions, write_action
import pytest


def test_globo_space_into_tiken_cane_climbs_instead_of_dry_jump() -> None:
    env = create_globo(
        GloboConfig(world_seed=0, world_size=(128, 128, 256), world_shape=(64, 64, 256)),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )
    try:
        clear_actions(env.episode.action)

        # Build a deterministic flat pad plus a 7-block climbable cane in the
        # active window so terrain generation does not affect the motion check.
        foot_z = 80
        floor_z = foot_z - 1
        env.world.voxels[0, 18:23, 9:14, floor_z] = BLOCK_STONE
        env.world.voxels[0, 18:23, 9:14, foot_z : foot_z + 10] = BLOCK_AIR
        env.world.voxels[0, 20, 11, foot_z : foot_z + 8] = BLOCK_TIKEN

        # Start just shy of overlap on Y. The same JUMP tick also carries
        # forward motion in Globo, so after one step the body enters the cane
        # column and should climb immediately instead of firing a dry jump.
        env.player.pos[0, 0] = 20.5
        env.player.pos[0, 1] = 10.68
        env.player.pos[0, 2] = float(foot_z)
        env.player.vel[0].zero_()
        env.player.yaw[0] = 0.0
        env.player.pitch[0] = 0.0
        env.player.on_ground[0] = 1
        env.player.coyote[0] = 0.1
        env.player.jump_buffer[0] = 0.0

        write_action(env.episode.action, 0, ActionStep(locomotion=LocomotionAction.JUMP))
        before_y = float(env.player.pos[0, 1].item())
        before_z = float(env.player.pos[0, 2].item())

        env.step()

        after_y = float(env.player.pos[0, 1].item())
        after_z = float(env.player.pos[0, 2].item())
        delta_y = after_y - before_y
        delta_z = after_z - before_z
        expected_climb_delta = float(env.movement.climb_speed) * SIMULATION_DT
        expected_jump_delta = float(env.movement.jump_speed) * SIMULATION_DT

        assert delta_y > 0.0
        assert delta_z == pytest.approx(expected_climb_delta, abs=0.02)
        assert delta_z < expected_jump_delta - 0.01
    finally:
        env.close()
