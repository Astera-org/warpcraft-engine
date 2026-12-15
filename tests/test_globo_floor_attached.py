from __future__ import annotations

import pytest

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.blocks import BLOCK_GLOW_FLOWER, BLOCK_GLOW_STONE, BLOCK_GRASSLAND_SOIL, BLOCK_SARI
from warpcraft.env.globo.flora import BLOCK_GEMEDI
from warpcraft.utils.action_tensor_contract import ActionStep, InteractAction, clear_actions, write_action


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


def _aim_at_block_in_front(env, local_x: int, local_y: int, eye_z: int) -> None:
    """Set player looking forward along +Y at block (local_x, local_y+2, eye_z)."""
    env.player.yaw[0] = 0.0
    env.player.pitch[0] = 0.0
    env.world.voxels[0, local_x, local_y + 1, eye_z] = BLOCK_AIR
    # Anchor the player on solid ground so they don't drift during multi-tick
    # break sequences and shift the raycast off the intended target.
    floor_z = int(env.player.pos[0][2].item()) - 1
    env.world.voxels[0, local_x, local_y, floor_z] = BLOCK_STONE


def _break_block_at(env, block_id: int) -> None:
    """Break the block in front of the player, looping for break_ticks_needed ticks."""
    ticks = max(1, int(env.material_tables.break_ticks_needed[block_id]))
    for _ in range(ticks):
        clear_actions(env.episode.action)
        write_action(env.episode.action, 0, ActionStep(interact=InteractAction.BREAK_BLOCK))
        env.step()


# ---------------------------------------------------------------------------
# Cascade removal
# ---------------------------------------------------------------------------

def test_glow_flower_removed_when_soil_beneath_broken() -> None:
    # BLOCK_GLOW_FLOWER has floor_attached=1 set in _wire_globo_blocks.
    # Breaking the soil it stands on must cascade-remove the flower.
    env = _small_globo()
    try:
        pos = env.player.pos[0]
        lx = int(pos[0].item())
        ly = int(pos[1].item())
        ez = int((pos[2] + env.movement.eye_height).item())

        _aim_at_block_in_front(env, lx, ly, ez)
        env.world.voxels[0, lx, ly + 2, ez]     = BLOCK_GRASSLAND_SOIL
        env.world.voxels[0, lx, ly + 2, ez + 1] = BLOCK_GLOW_FLOWER

        _break_block_at(env, BLOCK_GRASSLAND_SOIL)

        assert int(env.world.voxels[0, lx, ly + 2, ez].item())     == BLOCK_AIR
        assert int(env.world.voxels[0, lx, ly + 2, ez + 1].item()) == BLOCK_AIR
    finally:
        env.close()


def test_flora_block_removed_when_soil_beneath_broken() -> None:
    # BLOCK_SARI has floor_attached=1 set via register_flora (GLOBO_FLORA path).
    env = _small_globo()
    try:
        pos = env.player.pos[0]
        lx = int(pos[0].item())
        ly = int(pos[1].item())
        ez = int((pos[2] + env.movement.eye_height).item())

        _aim_at_block_in_front(env, lx, ly, ez)
        env.world.voxels[0, lx, ly + 2, ez]     = BLOCK_GRASSLAND_SOIL
        env.world.voxels[0, lx, ly + 2, ez + 1] = BLOCK_SARI

        _break_block_at(env, BLOCK_GRASSLAND_SOIL)

        assert int(env.world.voxels[0, lx, ly + 2, ez].item())     == BLOCK_AIR
        assert int(env.world.voxels[0, lx, ly + 2, ez + 1].item()) == BLOCK_AIR
    finally:
        env.close()


def test_cane_column_collapses_entirely_when_base_broken() -> None:
    # Canes (BLOCK_GEMEDI and family) are multi-block tall floor_attached
    # columns.  Breaking the soil at the base must remove the full column,
    # not just the first block above.
    CANE_HEIGHT = 5
    env = _small_globo()
    try:
        pos = env.player.pos[0]
        lx = int(pos[0].item())
        ly = int(pos[1].item())
        ez = int((pos[2] + env.movement.eye_height).item())

        _aim_at_block_in_front(env, lx, ly, ez)
        env.world.voxels[0, lx, ly + 2, ez] = BLOCK_GRASSLAND_SOIL
        for dz in range(1, CANE_HEIGHT + 1):
            env.world.voxels[0, lx, ly + 2, ez + dz] = BLOCK_GEMEDI

        _break_block_at(env, BLOCK_GRASSLAND_SOIL)

        assert int(env.world.voxels[0, lx, ly + 2, ez].item()) == BLOCK_AIR
        for dz in range(1, CANE_HEIGHT + 1):
            assert int(env.world.voxels[0, lx, ly + 2, ez + dz].item()) == BLOCK_AIR, (
                f"cane block at dz={dz} still present after base was broken"
            )
    finally:
        env.close()


@pytest.mark.parametrize("block", [BLOCK_STONE, BLOCK_GLOW_STONE], ids=["stone", "glow_stone"])
def test_non_floor_attached_block_not_removed_when_floor_broken(block) -> None:
    # Solid cubes, including glow stone, have floor_attached=0 and must
    # survive when the soil below them is broken. Glow stone used to be
    # registered like a plant and fell with its support.
    env = _small_globo()
    try:
        pos = env.player.pos[0]
        lx = int(pos[0].item())
        ly = int(pos[1].item())
        ez = int((pos[2] + env.movement.eye_height).item())

        _aim_at_block_in_front(env, lx, ly, ez)
        env.world.voxels[0, lx, ly + 2, ez]     = BLOCK_GRASSLAND_SOIL
        env.world.voxels[0, lx, ly + 2, ez + 1] = block

        _break_block_at(env, BLOCK_GRASSLAND_SOIL)

        assert int(env.world.voxels[0, lx, ly + 2, ez].item())     == BLOCK_AIR
        assert int(env.world.voxels[0, lx, ly + 2, ez + 1].item()) == block
        assert int(env.material_tables.replaceable[block]) == 0
    finally:
        env.close()
