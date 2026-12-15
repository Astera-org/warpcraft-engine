from __future__ import annotations

# Integration tests for the diamond environment crafting chain.
#
# Validates that kernel-side crafting recipes, milestone rewards, tool equipping,
# and tool-gated breaking work correctly by directly manipulating inventory and
# executing crafting actions through the step kernel.
import math

import pytest
import torch

from warpcraft.env.diamond import create_diamond_env
from warpcraft.engine.contracts import ActionChannel, InteractAction
from warpcraft.env.diamond.actions import CraftAction
from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_COBBLESTONE,
    BLOCK_COAL_ORE,
    BLOCK_CRAFTING_TABLE,
    BLOCK_DIAMOND_ORE,
    BLOCK_DIRT,
    BLOCK_FURNACE,
    BLOCK_IRON_ORE,
    BLOCK_LAVA,
    BLOCK_PLANKS,
    BLOCK_SAND,
    BLOCK_STONE,
    BLOCK_WATER,
    BLOCK_WOOD,
    ITEM_DIAMOND,
    ITEM_IRON_INGOT,
    ITEM_IRON_PICKAXE,
    ITEM_STICK,
    ITEM_STONE_PICKAXE,
    ITEM_WOODEN_PICKAXE,
)
from warpcraft.env.diamond.kernels import (
    MILESTONE_COBBLESTONE,
    MILESTONE_CRAFTING_TABLE,
    MILESTONE_DIAMOND,
    MILESTONE_FURNACE,
    MILESTONE_IRON_INGOT,
    MILESTONE_IRON_PICKAXE,
    MILESTONE_IRON_ORE,
    MILESTONE_LOG,
    MILESTONE_PLANKS,
    MILESTONE_STICK,
    MILESTONE_STONE_PICKAXE,
    MILESTONE_WOODEN_PICKAXE,
)


@pytest.fixture
def diamond_env():
    env = create_diamond_env(
        world_seed=42,
        world_size=(128, 128, 256),
        world_shape=(64, 64, 256),
        num_worlds=1,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )
    yield env
    env.close()


def _do_step(env, craft: int = 0, interact: int = 0):
    env.episode.action[0, int(ActionChannel.CRAFT)] = craft
    env.episode.action[0, int(ActionChannel.INTERACT)] = interact
    env.step()
    env.render()


def _place_block_near_player(env, block_id: int, dx: int = 1):
    pos_x = int(env.player.pos[0, 0].item())
    pos_y = int(env.player.pos[0, 1].item())
    pos_z = int(env.player.pos[0, 2].item())
    bx = (pos_x + dx) % 64
    by = pos_y % 64
    bz = pos_z
    env.world.voxels[0, bx, by, bz] = block_id
    # Update workstation ring buffer in source-world coords for proximity crafting.
    if block_id in (BLOCK_CRAFTING_TABLE, BLOCK_FURNACE):
        idx = int(env.workstations_count[0].item())
        from warpcraft.env.diamond.kernels import MAX_WORKSTATIONS
        slot = idx % MAX_WORKSTATIONS
        origin_x = int(env.sliding.window_origin_x[0].item())
        origin_y = int(env.sliding.window_origin_y[0].item())
        env.workstations[0, slot, 0] = bx + origin_x
        env.workstations[0, slot, 1] = by + origin_y
        env.workstations[0, slot, 2] = bz
        env.workstations[0, slot, 3] = block_id
        env.workstations_count[0] = idx + 1


def test_craft_planks_from_logs(diamond_env):
    env = diamond_env
    env.player.inventory[0, BLOCK_WOOD] = 1
    _do_step(env, craft=int(CraftAction.CRAFT_PLANKS))

    assert env.player.inventory[0, BLOCK_PLANKS].item() == 4
    assert env.player.inventory[0, BLOCK_WOOD].item() == 0
    assert env.milestones[0, MILESTONE_PLANKS].item() == 1
    assert abs(env.episode.reward[0].item() - 1.0) < 0.02


def test_craft_sticks_from_planks(diamond_env):
    env = diamond_env
    env.player.inventory[0, BLOCK_PLANKS] = 2
    _do_step(env, craft=int(CraftAction.CRAFT_STICK))

    assert env.player.inventory[0, ITEM_STICK].item() == 4
    assert env.player.inventory[0, BLOCK_PLANKS].item() == 0
    assert env.milestones[0, MILESTONE_STICK].item() == 1


def test_craft_crafting_table(diamond_env):
    env = diamond_env
    env.player.inventory[0, BLOCK_PLANKS] = 4
    _do_step(env, craft=int(CraftAction.CRAFT_CRAFTING_TABLE))

    assert env.player.inventory[0, BLOCK_CRAFTING_TABLE].item() == 1
    assert env.player.inventory[0, BLOCK_PLANKS].item() == 0
    assert env.milestones[0, MILESTONE_CRAFTING_TABLE].item() == 1


def test_place_crafting_table_selects_block(diamond_env):
    env = diamond_env
    env.player.inventory[0, BLOCK_CRAFTING_TABLE] = 1
    _do_step(env, craft=int(CraftAction.PLACE_CRAFTING_TABLE))

    assert env.player.selected_block[0].item() == BLOCK_CRAFTING_TABLE


def test_craft_wooden_pickaxe_requires_nearby_table(diamond_env):
    env = diamond_env
    env.player.inventory[0, BLOCK_PLANKS] = 3
    env.player.inventory[0, ITEM_STICK] = 2

    # Without a crafting table nearby, crafting should fail.
    _do_step(env, craft=int(CraftAction.CRAFT_WOODEN_PICKAXE))
    assert env.player.inventory[0, ITEM_WOODEN_PICKAXE].item() == 0
    assert env.milestones[0, MILESTONE_WOODEN_PICKAXE].item() == 0

    # Place a crafting table nearby and retry.
    _place_block_near_player(env, BLOCK_CRAFTING_TABLE)
    _do_step(env, craft=int(CraftAction.CRAFT_WOODEN_PICKAXE))
    assert env.player.inventory[0, ITEM_WOODEN_PICKAXE].item() == 1
    assert env.milestones[0, MILESTONE_WOODEN_PICKAXE].item() == 1


def test_craft_stone_pickaxe(diamond_env):
    env = diamond_env
    _place_block_near_player(env, BLOCK_CRAFTING_TABLE)
    env.player.inventory[0, BLOCK_COBBLESTONE] = 3
    env.player.inventory[0, ITEM_STICK] = 2
    _do_step(env, craft=int(CraftAction.CRAFT_STONE_PICKAXE))

    assert env.player.inventory[0, ITEM_STONE_PICKAXE].item() == 1
    assert env.milestones[0, MILESTONE_STONE_PICKAXE].item() == 1


def test_craft_furnace(diamond_env):
    env = diamond_env
    _place_block_near_player(env, BLOCK_CRAFTING_TABLE)
    env.player.inventory[0, BLOCK_COBBLESTONE] = 8
    _do_step(env, craft=int(CraftAction.CRAFT_FURNACE))

    assert env.player.inventory[0, BLOCK_FURNACE].item() == 1
    assert env.milestones[0, MILESTONE_FURNACE].item() == 1


def test_smelt_iron_ingot_requires_nearby_furnace(diamond_env):
    env = diamond_env
    env.player.inventory[0, BLOCK_IRON_ORE] = 1
    env.player.inventory[0, BLOCK_COAL_ORE] = 1

    # Without a furnace nearby, smelting should fail.
    _do_step(env, craft=int(CraftAction.SMELT_IRON_INGOT))
    assert env.player.inventory[0, ITEM_IRON_INGOT].item() == 0

    # Place a furnace nearby and retry.
    _place_block_near_player(env, BLOCK_FURNACE)
    _do_step(env, craft=int(CraftAction.SMELT_IRON_INGOT))
    assert env.player.inventory[0, ITEM_IRON_INGOT].item() == 1
    assert env.milestones[0, MILESTONE_IRON_INGOT].item() == 1


def test_smelt_iron_ingot_requires_coal_fuel(diamond_env):
    # SMELT_IRON_INGOT consumes one iron ore AND one coal ore (the fuel). Iron
    # ore is a milestone, so milestone-reward training reinforces mining it —
    # but coal ore is NOT a milestone, so a pure-reward agent gets zero signal
    # to ever mine coal. This test isolates that hidden precondition: a nearby
    # furnace + iron ore is not enough; without coal the smelt is a no-op (and
    # the iron ore is not consumed). Adding coal makes it succeed. This is the
    # gap that strands training at iron_ore (milestone depth 9) — every run we
    # tried reached iron_ore but never produced a single iron_ingot.
    env = diamond_env
    _place_block_near_player(env, BLOCK_FURNACE)
    env.player.inventory[0, BLOCK_IRON_ORE] = 1

    # No coal: smelt must be a no-op even with iron ore + furnace present.
    _do_step(env, craft=int(CraftAction.SMELT_IRON_INGOT))
    assert env.player.inventory[0, ITEM_IRON_INGOT].item() == 0
    assert env.milestones[0, MILESTONE_IRON_INGOT].item() == 0
    assert env.player.inventory[0, BLOCK_IRON_ORE].item() == 1  # iron not consumed

    # Add the coal fuel and retry — now it smelts and the milestone fires.
    env.player.inventory[0, BLOCK_COAL_ORE] = 1
    _do_step(env, craft=int(CraftAction.SMELT_IRON_INGOT))
    assert env.player.inventory[0, ITEM_IRON_INGOT].item() == 1
    assert env.player.inventory[0, BLOCK_IRON_ORE].item() == 0   # iron consumed
    assert env.player.inventory[0, BLOCK_COAL_ORE].item() == 0   # coal consumed
    assert env.milestones[0, MILESTONE_IRON_INGOT].item() == 1


def test_craft_iron_pickaxe(diamond_env):
    env = diamond_env
    _place_block_near_player(env, BLOCK_CRAFTING_TABLE)
    env.player.inventory[0, ITEM_IRON_INGOT] = 3
    env.player.inventory[0, ITEM_STICK] = 2
    _do_step(env, craft=int(CraftAction.CRAFT_IRON_PICKAXE))

    assert env.player.inventory[0, ITEM_IRON_PICKAXE].item() == 1
    assert env.milestones[0, MILESTONE_IRON_PICKAXE].item() == 1


def test_equip_pickaxes(diamond_env):
    env = diamond_env
    env.player.inventory[0, ITEM_WOODEN_PICKAXE] = 1
    env.player.inventory[0, ITEM_STONE_PICKAXE] = 1
    env.player.inventory[0, ITEM_IRON_PICKAXE] = 1

    _do_step(env, craft=int(CraftAction.EQUIP_WOODEN_PICKAXE))
    assert env.player.selected_block[0].item() == ITEM_WOODEN_PICKAXE

    _do_step(env, craft=int(CraftAction.EQUIP_STONE_PICKAXE))
    assert env.player.selected_block[0].item() == ITEM_STONE_PICKAXE

    _do_step(env, craft=int(CraftAction.EQUIP_IRON_PICKAXE))
    assert env.player.selected_block[0].item() == ITEM_IRON_PICKAXE


def test_milestone_reward_fires_only_once(diamond_env):
    env = diamond_env
    env.player.inventory[0, BLOCK_WOOD] = 5

    _do_step(env, craft=int(CraftAction.CRAFT_PLANKS))
    first_reward = env.episode.reward[0].item()
    assert abs(first_reward - 1.0) < 0.02

    _do_step(env, craft=int(CraftAction.CRAFT_PLANKS))
    second_reward = env.episode.reward[0].item()
    # Milestone already achieved — no milestone reward on the second craft.
    assert second_reward < 0.5


def test_craft_fails_without_ingredients(diamond_env):
    env = diamond_env
    # No wood in inventory — crafting planks should be a no-op.
    _do_step(env, craft=int(CraftAction.CRAFT_PLANKS))
    assert env.player.inventory[0, BLOCK_PLANKS].item() == 0
    assert env.milestones[0, MILESTONE_PLANKS].item() == 0


def test_diamond_env_steps_on_noop(diamond_env):
    env = diamond_env
    for _ in range(10):
        _do_step(env)
    # Should not crash; no milestones from NOOP.
    assert env.milestones[0].sum().item() == 0


# -----------------------------------------------------------------------------
# Fluid flood-fill after a block break.
#
# Breaking a block adjacent to water or lava should let the fluid propagate
# into connected air cells the way vanilla Minecraft does — fall straight
# down through any air column, spread horizontally up to the fluid's reach
# (7 for water, 3 for lava). These integration tests paint a deterministic
# scenario into the runtime voxels, teleport the player to face the target
# block, and then assert the post-step voxel state through the full env.step
# pipeline (break raycast + flood relaxation).
# -----------------------------------------------------------------------------


def _paint_flood_scenario(
    env,
    *,
    target_xyz: tuple[int, int, int],
    fluid_id: int,
    corridor_len: int,
) -> tuple[int, int, int]:
    # Paints a horizontal "player ... air-corridor ... TARGET [fluid]" strip
    # centered at the chosen target voxel and returns the player voxel coords.
    #
    # Layout (along +x):
    #   floor beneath every column of the corridor
    #   player_x .. target_x-1  = AIR (corridor player will walk/shoot through)
    #   target_x                = STONE (to be broken)
    #   target_x+1              = fluid source
    #   +/- 1 in y: STONE walls so raycast cannot deflect sideways
    tx, ty, tz = target_xyz
    player_x = tx - (corridor_len + 1)

    # Clear a small slab of air around the scene so the player can stand and
    # the fluid can visibly spread into the corridor.
    for x in range(player_x - 1, tx + 3):
        for dy in (-1, 0, 1):
            y = ty + dy
            for dz in (-1, 0, 1, 2):
                z = tz + dz
                if 0 <= x < env.world.voxels.shape[1] and 0 <= y < env.world.voxels.shape[2] and 0 <= z < env.world.voxels.shape[3]:
                    env.world.voxels[0, x, y, z] = BLOCK_AIR

    # Floor under the corridor (two blocks down from target z because the
    # player's feet sit at world z = tz - 1, which is voxel index tz - 1;
    # the supporting voxel index is tz - 2).
    for x in range(player_x - 1, tx + 3):
        for dy in (-1, 0, 1):
            env.world.voxels[0, x, ty + dy, tz - 2] = BLOCK_STONE

    # Side walls at y = ty +/- 1 for z = tz so stray raycasts cannot wander
    # and so the flood's +/-y horizontal spread hits a solid boundary.
    for x in range(player_x, tx + 2):
        env.world.voxels[0, x, ty - 1, tz] = BLOCK_STONE
        env.world.voxels[0, x, ty + 1, tz] = BLOCK_STONE

    # The target block itself, and the fluid source behind it.
    env.world.voxels[0, tx, ty, tz] = BLOCK_DIRT
    env.world.voxels[0, tx + 1, ty, tz] = fluid_id

    return player_x, ty, tz


def _teleport_player_facing_plus_x(env, px: int, py: int, pz: int) -> None:
    # Places the player at (px, py, pz) with feet one voxel above the floor
    # (pz - 1 is the floor) and yaw facing +x so a BREAK_BLOCK raycast hits
    # the target column.
    env.player.pos[0, 0] = float(px) + 0.5
    env.player.pos[0, 1] = float(py) + 0.5
    env.player.pos[0, 2] = float(pz) - 1.0
    env.player.vel[0].zero_()
    env.player.yaw[0] = math.pi / 2.0
    env.player.pitch[0] = 0.0
    env.player.on_ground[0] = 1
    env.player.fall_distance[0] = 0.0


def test_break_adjacent_to_water_floods_air_corridor(diamond_env):
    env = diamond_env
    target_x, target_y, target_z = 30, 30, 40
    corridor_len = 3  # player is 4 voxels from target (within max_interact_distance=4.5)
    player_coord = _paint_flood_scenario(
        env,
        target_xyz=(target_x, target_y, target_z),
        fluid_id=BLOCK_WATER,
        corridor_len=corridor_len,
    )
    _teleport_player_facing_plus_x(env, *player_coord)

    _do_step(env, interact=int(InteractAction.BREAK_BLOCK))

    # The broken target cell is seeded with water.
    assert int(env.world.voxels[0, target_x, target_y, target_z].item()) == BLOCK_WATER
    # Water propagates horizontally through the air corridor toward the
    # player — every corridor cell at the target's z should now be water.
    for dx in range(1, corridor_len + 1):
        assert int(env.world.voxels[0, target_x - dx, target_y, target_z].item()) == BLOCK_WATER, (
            f"corridor cell at dx={dx} should have flooded"
        )


def test_sand_that_falls_into_a_broken_cell_next_to_water_stays_sand(diamond_env):
    # The break settles the sand above into the broken cell before the
    # flood is seeded there; the seed used to overwrite it with water.
    env = diamond_env
    target_x, target_y, target_z = 30, 30, 40
    player_coord = _paint_flood_scenario(
        env,
        target_xyz=(target_x, target_y, target_z),
        fluid_id=BLOCK_WATER,
        corridor_len=3,
    )
    env.world.voxels[0, target_x, target_y, target_z - 1] = BLOCK_STONE
    env.world.voxels[0, target_x, target_y, target_z + 1] = BLOCK_SAND
    _teleport_player_facing_plus_x(env, *player_coord)

    _do_step(env, interact=int(InteractAction.BREAK_BLOCK))

    assert int(env.world.voxels[0, target_x, target_y, target_z].item()) == BLOCK_SAND
    assert int(env.world.voxels[0, target_x, target_y, target_z + 1].item()) == BLOCK_AIR
    assert int(env.world.voxels[0, target_x - 1, target_y, target_z].item()) == BLOCK_AIR


def test_water_beside_the_cell_sand_left_floods_it(diamond_env):
    # The sand above the broken cell settles into it, leaving its own cell
    # open beside water. The flood only looked at the broken cell, which the
    # sand now fills, so the open cell stayed dry.
    env = diamond_env
    target_x, target_y, target_z = 30, 30, 40
    player_coord = _paint_flood_scenario(
        env,
        target_xyz=(target_x, target_y, target_z),
        fluid_id=BLOCK_WATER,
        corridor_len=3,
    )
    env.world.voxels[0, target_x, target_y, target_z - 1] = BLOCK_STONE
    env.world.voxels[0, target_x, target_y, target_z + 1] = BLOCK_SAND
    env.world.voxels[0, target_x + 1, target_y, target_z] = BLOCK_STONE
    env.world.voxels[0, target_x + 1, target_y, target_z + 1] = BLOCK_WATER
    _teleport_player_facing_plus_x(env, *player_coord)

    _do_step(env, interact=int(InteractAction.BREAK_BLOCK))

    assert int(env.world.voxels[0, target_x, target_y, target_z].item()) == BLOCK_SAND
    assert int(env.world.voxels[0, target_x, target_y, target_z + 1].item()) == BLOCK_WATER


def test_break_adjacent_to_water_falls_into_hole(diamond_env):
    env = diamond_env
    # Same horizontal layout as above, but the corridor's floor drops out a
    # couple cells in front of the target so the inflow has somewhere to fall
    # — vanilla water cascades down any open column.
    target_x, target_y, target_z = 30, 30, 40
    corridor_len = 3
    player_coord = _paint_flood_scenario(
        env,
        target_xyz=(target_x, target_y, target_z),
        fluid_id=BLOCK_WATER,
        corridor_len=corridor_len,
    )
    # Carve a 3-block-deep pit directly between the player and target so
    # water entering the corridor cascades down instead of just spreading.
    pit_x = target_x - 1
    for dz in range(1, 4):
        env.world.voxels[0, pit_x, target_y, target_z - dz - 1] = BLOCK_AIR
    # Also remove the existing floor voxel beneath that column so the pit
    # is continuous with the corridor floor.
    env.world.voxels[0, pit_x, target_y, target_z - 2] = BLOCK_AIR

    _teleport_player_facing_plus_x(env, *player_coord)
    _do_step(env, interact=int(InteractAction.BREAK_BLOCK))

    # Water occupies the pit column all the way to the bottom.
    for dz in range(0, 5):
        z = target_z - dz
        assert int(env.world.voxels[0, pit_x, target_y, z].item()) == BLOCK_WATER, (
            f"pit cell at z={z} (dz={dz} below break) should have flooded"
        )


def test_break_adjacent_to_water_respects_radius(diamond_env):
    env = diamond_env
    # Carve a long corridor that extends beyond the 7-cell horizontal reach
    # of water and verify the flood stops inside that bound.
    target_x, target_y, target_z = 40, 30, 40
    long_corridor = 10
    player_coord = _paint_flood_scenario(
        env,
        target_xyz=(target_x, target_y, target_z),
        fluid_id=BLOCK_WATER,
        corridor_len=long_corridor,
    )
    # Break from just in front of the target (within raycast range) — the
    # player paint above put them `long_corridor + 1` away, outside the 4.5
    # interact distance, so move the player closer while leaving the long
    # corridor behind them as the air region to be tested for no-flood.
    px, py, pz = target_x - 2, target_y, target_z
    env.world.voxels[0, px, py - 1, pz] = BLOCK_STONE
    env.world.voxels[0, px, py + 1, pz] = BLOCK_STONE
    env.world.voxels[0, px, py, pz] = BLOCK_AIR
    env.world.voxels[0, px, py, pz - 1] = BLOCK_AIR
    env.world.voxels[0, px, py, pz - 2] = BLOCK_STONE
    _teleport_player_facing_plus_x(env, px, py, pz)

    _do_step(env, interact=int(InteractAction.BREAK_BLOCK))

    # Break happened: target is now water.
    assert int(env.world.voxels[0, target_x, target_y, target_z].item()) == BLOCK_WATER
    # Cells within radius-7 west of the break are water (at least a couple).
    assert int(env.world.voxels[0, target_x - 1, target_y, target_z].item()) == BLOCK_WATER
    # The corridor extends far enough that the cell 8 cells west of the
    # break is still inside the painted air region but outside the flood
    # radius; it must remain air.
    far_cell = int(env.world.voxels[0, target_x - 8, target_y, target_z].item())
    assert far_cell == BLOCK_AIR, (
        f"cell 8 west of break should stay air (got block id {far_cell})"
    )


def test_break_raycast_passes_through_water(diamond_env):
    env = diamond_env
    # A submerged player must still be able to break a block on the other
    # side of the water column. We put water between the player and a dirt
    # target and expect the break raycast to pass through water rather than
    # terminating at the first water voxel.
    target_x, target_y, target_z = 30, 30, 40
    # Clear a bigger box than usual so we can flood the path with water.
    for x in range(target_x - 4, target_x + 2):
        for dy in (-1, 0, 1):
            y = target_y + dy
            for dz in (-2, -1, 0, 1, 2):
                z = target_z + dz
                env.world.voxels[0, x, y, z] = BLOCK_AIR
    # Floor and side walls.
    for x in range(target_x - 4, target_x + 2):
        for dy in (-1, 0, 1):
            env.world.voxels[0, x, target_y + dy, target_z - 2] = BLOCK_STONE
    for x in range(target_x - 4, target_x + 2):
        env.world.voxels[0, x, target_y - 1, target_z] = BLOCK_STONE
        env.world.voxels[0, x, target_y + 1, target_z] = BLOCK_STONE
        env.world.voxels[0, x, target_y - 1, target_z - 1] = BLOCK_STONE
        env.world.voxels[0, x, target_y + 1, target_z - 1] = BLOCK_STONE
    # Fill the corridor between the player and the target with water so both
    # the player's eye and every voxel the ray passes through are fluid.
    px = target_x - 3
    for x in range(px, target_x):
        env.world.voxels[0, x, target_y, target_z] = BLOCK_WATER
        env.world.voxels[0, x, target_y, target_z - 1] = BLOCK_WATER
    # Target block.
    env.world.voxels[0, target_x, target_y, target_z] = BLOCK_DIRT

    _teleport_player_facing_plus_x(env, px, target_y, target_z)
    _do_step(env, interact=int(InteractAction.BREAK_BLOCK))

    final_block = int(env.world.voxels[0, target_x, target_y, target_z].item())
    assert final_block == BLOCK_WATER, (
        f"expected dirt target to be broken and flooded by surrounding water "
        f"(got block id {final_block}); the interaction ray failed to pass "
        f"through water"
    )


def test_break_on_top_of_water_does_not_pull_water_upward(diamond_env):
    env = diamond_env
    # Vanilla Minecraft water never flows upward. Breaking a block whose
    # only fluid neighbor is the cell directly below must leave the opening
    # as air, never seed it with water.
    target_x, target_y, target_z = 30, 30, 40
    # Clear working region.
    for x in range(target_x - 4, target_x + 2):
        for dy in (-1, 0, 1):
            y = target_y + dy
            for dz in (-2, -1, 0, 1, 2):
                z = target_z + dz
                env.world.voxels[0, x, y, z] = BLOCK_AIR
    # Floor (so the player can stand).
    for x in range(target_x - 4, target_x + 2):
        for dy in (-1, 0, 1):
            env.world.voxels[0, x, target_y + dy, target_z - 2] = BLOCK_STONE
    # Side walls so a stray raycast cannot wander off the test strip.
    for x in range(target_x - 4, target_x + 2):
        env.world.voxels[0, x, target_y - 1, target_z] = BLOCK_STONE
        env.world.voxels[0, x, target_y + 1, target_z] = BLOCK_STONE
    # Water directly beneath the target block. No horizontal water, no water
    # above — the only water neighbor of the target is the one below it.
    env.world.voxels[0, target_x, target_y, target_z - 1] = BLOCK_WATER
    env.world.voxels[0, target_x, target_y, target_z] = BLOCK_DIRT  # target

    _teleport_player_facing_plus_x(env, target_x - 3, target_y, target_z)
    _do_step(env, interact=int(InteractAction.BREAK_BLOCK))

    # The target cell should be plain air after the break, because the only
    # fluid neighbor was beneath it and fluid does not flow upward.
    assert int(env.world.voxels[0, target_x, target_y, target_z].item()) == BLOCK_AIR
    # The water source below is still intact.
    assert int(env.world.voxels[0, target_x, target_y, target_z - 1].item()) == BLOCK_WATER


def test_break_adjacent_to_lava_uses_smaller_radius(diamond_env):
    env = diamond_env
    # Lava flows three cells instead of seven. With a corridor longer than 3
    # but shorter than 7, water would flood the whole corridor while lava
    # must stop partway.
    target_x, target_y, target_z = 30, 30, 40
    corridor_len = 5
    player_coord = _paint_flood_scenario(
        env,
        target_xyz=(target_x, target_y, target_z),
        fluid_id=BLOCK_LAVA,
        corridor_len=corridor_len,
    )
    # Break just in front of the lava so the raycast fits within 4.5 voxels.
    px, py, pz = target_x - 2, target_y, target_z
    env.world.voxels[0, px, py - 1, pz] = BLOCK_STONE
    env.world.voxels[0, px, py + 1, pz] = BLOCK_STONE
    env.world.voxels[0, px, py, pz] = BLOCK_AIR
    env.world.voxels[0, px, py, pz - 1] = BLOCK_AIR
    env.world.voxels[0, px, py, pz - 2] = BLOCK_STONE
    _teleport_player_facing_plus_x(env, px, py, pz)

    _do_step(env, interact=int(InteractAction.BREAK_BLOCK))

    # Break seeded lava in the target cell and the adjacent corridor cell
    # one west of the break (well within radius 3).
    assert int(env.world.voxels[0, target_x, target_y, target_z].item()) == BLOCK_LAVA
    assert int(env.world.voxels[0, target_x - 1, target_y, target_z].item()) == BLOCK_LAVA
    # Four cells west of the break is outside the radius-3 reach and must
    # remain air even though a connecting corridor of air leads to it.
    far_cell = int(env.world.voxels[0, target_x - 4, target_y, target_z].item())
    assert far_cell == BLOCK_AIR, (
        f"cell 4 west of lava break should stay air (got block id {far_cell})"
    )


def _setup_break_target(env, target_xyz, block_id):
    # Paint `block_id` as a break target with a clear +x corridor, floor, and
    # side walls so a BREAK_BLOCK raycast from the player cleanly reaches it.
    tx, ty, tz = target_xyz
    for x in range(tx - 4, tx + 2):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                env.world.voxels[0, x, ty + dy, tz + dz] = BLOCK_AIR
    for x in range(tx - 4, tx + 2):                       # floor under the player's feet
        for dy in (-1, 0, 1):
            env.world.voxels[0, x, ty + dy, tz - 2] = BLOCK_STONE
    for x in range(tx - 4, tx + 2):                       # side walls keep the ray on-axis
        env.world.voxels[0, x, ty - 1, tz] = BLOCK_STONE
        env.world.voxels[0, x, ty + 1, tz] = BLOCK_STONE
    env.world.voxels[0, tx, ty, tz] = block_id            # the target block


def test_mine_diamond_requires_iron_pickaxe(diamond_env):
    # The final milestone: diamond ore is tool-gated to TOOL_IRON, drops
    # ITEM_DIAMOND, and fires MILESTONE_DIAMOND. This verifies the *mechanic*
    # at the top of the chain is reachable — so a failure to reach diamond in
    # training is an exploration/credit-assignment problem, not a broken env.
    #
    # The hand-painted scene must survive the breaks, so we disable auto-reset
    # and clear any pending reset each step (otherwise an episode reset would
    # rebuild the window from source and wipe the painted ore), and we never
    # teleport mid-sequence (a move would shift the sliding window and refill
    # the painted cells from source).
    env = diamond_env
    env.auto_reset = False
    tx, ty, tz = 30, 30, 40
    _setup_break_target(env, (tx, ty, tz), BLOCK_DIAMOND_ORE)
    _teleport_player_facing_plus_x(env, tx - 2, ty, tz)

    def _break(n):
        for _ in range(n):
            env.episode.reset[0] = 0
            env.episode.done[0] = 0
            _do_step(env, interact=int(InteractAction.BREAK_BLOCK))

    # Insufficient tier (stone pickaxe): diamond ore must NOT break or drop.
    env.player.inventory[0, ITEM_STONE_PICKAXE] = 1
    _do_step(env, craft=int(CraftAction.EQUIP_STONE_PICKAXE))
    _break(5)
    assert int(env.world.voxels[0, tx, ty, tz].item()) == BLOCK_DIAMOND_ORE, "tool-gated: stone pickaxe must not mine diamond ore"
    assert env.player.inventory[0, ITEM_DIAMOND].item() == 0
    assert env.milestones[0, MILESTONE_DIAMOND].item() == 0

    # Equip iron pickaxe → now it mines, drops diamond, fires the milestone.
    env.player.inventory[0, ITEM_IRON_PICKAXE] = 1
    _do_step(env, craft=int(CraftAction.EQUIP_IRON_PICKAXE))
    _break(5)
    assert int(env.world.voxels[0, tx, ty, tz].item()) != BLOCK_DIAMOND_ORE, "iron pickaxe should mine diamond ore"
    assert env.player.inventory[0, ITEM_DIAMOND].item() >= 1
    assert env.milestones[0, MILESTONE_DIAMOND].item() == 1
