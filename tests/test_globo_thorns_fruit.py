from __future__ import annotations

import pytest
import warp as wp

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE
from warpcraft.engine.contracts import ActionChannel, InteractAction
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.flora import BLOCK_THORNS, BLOCK_THORNS_FRUIT
from warpcraft.utils.action_tensor_contract import clear_actions

# Each test spins up a full Globo env; cold Warp compile is minutes.
# See test_globo_body_temp_climate.py for the same convention.
pytestmark = pytest.mark.slow


def _small_globo():
    return create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(64, 64, 64),
            world_shape=(64, 64, 64),
            weather_dynamic=False,
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )


def _place_flat_platform(env, cx: int, cy: int, pz: int, radius: int = 3) -> None:
    lo, hi = cx - radius, cx + radius + 1
    env.world.voxels[0, lo:hi, lo:hi, pz - 1] = BLOCK_STONE
    env.world.voxels[0, lo:hi, lo:hi, pz : pz + 4] = BLOCK_AIR


def _put_player_at(env, x: float, y: float, z: float) -> None:
    env.player.pos[0, 0] = x
    env.player.pos[0, 1] = y
    env.player.pos[0, 2] = z
    env.player.vel[0].zero_()
    env.player.on_ground[0] = 1


def test_thorns_swaps_to_thorns_fruit_when_lucky() -> None:
    # Use the lowest-level kernel directly with `chance_per_step = 1.0`
    # so the swap is deterministic.
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        _place_flat_platform(env, cx, cy, pz)
        env._inject_globo_thorns(world=0, local_x=cx, local_y=cy, local_z=pz)
        from warpcraft.env.globo.flora_kernels import tick_globo_thorns_fruit_kernel
        from warpcraft.engine.runtime_api import build_runtime_sliding_component
        from warpcraft.engine.kernel_components import make_world_layout
        sliding_packet = build_runtime_sliding_component(env)
        world_layout_packet = make_world_layout(env)
        wp.launch(
            tick_globo_thorns_fruit_kernel,
            dim=(env.num_worlds,),
            inputs=[
                env._cached_world_storage,
                sliding_packet,
                world_layout_packet,
                env._thorns_local_x_wp,
                env._thorns_local_y_wp,
                env._thorns_local_z_wp,
                env._thorns_count_wp,
                1.0,  # force-swap
                env._cached_step_count_wp,
                env._cached_light_edits,
            ],
            device=env.device,
        )
        wp.synchronize()
        assert int(env.world.voxels[0, cx, cy, pz].item()) == int(BLOCK_THORNS_FRUIT)
    finally:
        env.close()


def test_breaking_thorns_fruit_gives_hunger_and_restores_thorns() -> None:
    # Match the proven fixture from test_globo_food_pickup.py: clear a
    # 6×6 air column, place the food block at eye height two cells ahead
    # in +Y, then send BREAK_BLOCK.  The food pickup path writes the
    # replacement_block (BLOCK_THORNS for thorns_fruit) instead of air.
    env = _small_globo()
    try:
        foot_z = 40
        env.world.voxels[0, 18:24, 18:24, foot_z - 1] = BLOCK_STONE
        env.world.voxels[0, 18:24, 18:24, foot_z : foot_z + 6] = BLOCK_AIR
        eye_z = foot_z + 1
        env.world.voxels[0, 20, 22, eye_z] = int(BLOCK_THORNS_FRUIT)
        env.player.pos[0, 0] = 20.5
        env.player.pos[0, 1] = 20.5
        env.player.pos[0, 2] = float(foot_z)
        env.player.vel[0].zero_()
        env.player.on_ground[0] = 1
        env.player.yaw[0] = 0.0
        env.player.pitch[0] = 0.0
        env.player.step_count[0] = 1
        env.player.hunger[0] = 200.0

        clear_actions(env.episode.action)
        env.episode.action[0, int(ActionChannel.INTERACT)] = int(InteractAction.BREAK_BLOCK)
        hunger_before = float(env.player.hunger[0].item())
        env.step()
        hunger_after = float(env.player.hunger[0].item())
        assert hunger_after - hunger_before >= 90.0, (
            f"expected ~+100 hunger from thorns_fruit, got delta={hunger_after - hunger_before}"
        )
        # Replacement block: thorns_fruit → thorns.
        assert int(env.world.voxels[0, 20, 22, eye_z].item()) == int(BLOCK_THORNS)
    finally:
        env.close()
