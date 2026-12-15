from __future__ import annotations

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.flora import BLOCK_BRAMBLES
from warpcraft.utils.action_tensor_contract import clear_actions


def test_globo_brambles_damage_lands_in_one_second_chunks() -> None:
    env = create_globo(
        GloboConfig(world_seed=0, world_size=(64, 64, 256), world_shape=(64, 64, 256)),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )
    try:
        clear_actions(env.episode.action)

        foot_z = 80
        floor_z = foot_z - 1
        env.world.voxels[0, 18:23, 18:23, floor_z] = BLOCK_STONE
        env.world.voxels[0, 18:23, 18:23, foot_z : foot_z + 10] = BLOCK_AIR
        env.world.voxels[0, 20, 21, foot_z] = BLOCK_BRAMBLES

        env.player.pos[0, 0] = 20.5
        env.player.pos[0, 1] = 20.68
        env.player.pos[0, 2] = float(foot_z)
        env.player.vel[0].zero_()
        env.player.on_ground[0] = 1
        env.player.health[0] = 1000.0

        env.player.step_count[0] = 58
        hp_before = float(env.player.health[0].item())
        env.step()
        hp_after_non_tick = float(env.player.health[0].item())
        env.step()
        hp_after_tick = float(env.player.health[0].item())

        assert hp_after_non_tick == hp_before
        assert hp_after_tick < hp_after_non_tick
    finally:
        env.close()
