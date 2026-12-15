from __future__ import annotations

import torch

from warpcraft.engine.constants import BLOCK_CLAY, BLOCK_STONE
from warpcraft.env.globo.blocks import BLOCK_EGG, BLOCK_GRASSLAND_SOIL
from warpcraft.engine.contracts import ActionChannel
from warpcraft.env.globo import GloboConfig, GloboInventoryAction, create_globo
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


def test_globo_reset_clears_inventory_and_restores_egg_selection() -> None:
    env = _small_globo()
    try:
        assert int(env.player.selected_block[0].item()) == BLOCK_EGG
        env._loot_block_id[0, 0] = BLOCK_GRASSLAND_SOIL
        env._loot_count[0, 0] = 2
        env.player.selected_block[0] = BLOCK_GRASSLAND_SOIL
        env.is_sleeping[0] = 1
        env._egg_timer[0, 0] = 99
        env.episode.reset[0] = 1

        env.reset_pending_worlds()

        assert int(env._loot_count[0].sum().item()) == 0
        assert int(env._loot_block_id[0].sum().item()) == 0
        assert int(env.player.selected_block[0].item()) == BLOCK_EGG
        assert int(env.is_sleeping[0].item()) == 0
        assert int(env._egg_timer[0].sum().item()) == 0
    finally:
        env.close()


def test_partial_reset_preserves_unrequested_world_at_step_zero() -> None:
    env = create_globo(GloboConfig(world_seed=0, world_size=(64, 64, 64),
                                  world_shape=(32, 32, 64), weather_dynamic=False),
                       num_worlds=2, auto_reset=False, exec_mode=0,
                       render_width=8, render_height=8)
    try:
        for _ in range(10):
            env.reset()
            env.player.health[1] = 123.0
            env.player.inventory[1, BLOCK_STONE] = 7
            env._loot_block_id[1, 0] = BLOCK_GRASSLAND_SOIL
            env._loot_count[1, 0] = 9
            env._egg_timer[1, 0] = 99
            tensors = (env.player.health, env.player.inventory, env._loot_block_id,
                       env._loot_count, env._egg_timer, env.world.voxels, env.player.pos,
                       env.sliding.window_origin_x, env.sliding.window_origin_y)
            sibling = [value[1].clone() for value in tensors]
            env.reset([0])
            for value, expected in zip(tensors, sibling):
                assert torch.equal(value[1], expected)
            assert float(env.player.health[0]) == env.config.health_max
            env.episode.action.zero_()
            env.step()
            env.render(force=True)
            assert float(env.player.health[1]) <= 123.0
    finally:
        env.close()


def test_globo_idle_step_render_loop_stays_alive_for_multiple_ticks() -> None:
    env = _small_globo()
    try:
        for _ in range(5):
            clear_actions(env.episode.action)
            env.step()
            env.render()
    finally:
        env.close()


def test_globo_breaks_soft_earth_only_and_drop_action_throws_the_dirt() -> None:
    env = _small_globo()
    try:
        player_pos = env.player.pos[0].clone()
        local_x = int(player_pos[0].item())
        local_y = int(player_pos[1].item())
        eye_z = int((player_pos[2] + env.movement.eye_height).item())

        env.player.yaw[0] = 0.0
        env.player.pitch[0] = 0.0

        # Anchor the player on solid ground so they don't fall during the
        # multi-tick break sequence and shift the raycast target.
        floor_z = int(player_pos[2].item()) - 1
        env.world.voxels[0, local_x, local_y, floor_z] = BLOCK_STONE

        env.world.voxels[0, local_x, local_y + 1, eye_z] = 0
        env.world.voxels[0, local_x, local_y + 2, eye_z] = BLOCK_GRASSLAND_SOIL

        ticks_needed = int(env.material_tables.break_ticks_needed[BLOCK_GRASSLAND_SOIL])
        for _ in range(ticks_needed):
            clear_actions(env.episode.action)
            write_action(
                env.episode.action,
                0,
                ActionStep(interact=InteractAction.BREAK_BLOCK),
            )
            env.step()

        assert int(env.world.voxels[0, local_x, local_y + 2, eye_z].item()) == 0
        # grassland_soil drops its underlying clay sediment.
        assert int(env._loot_block_id[0, 0].item()) == BLOCK_CLAY
        assert int(env._loot_count[0, 0].item()) == 1

        env.world.voxels[0, local_x, local_y + 2, eye_z] = BLOCK_STONE
        clear_actions(env.episode.action)
        write_action(
            env.episode.action,
            0,
            ActionStep(interact=InteractAction.BREAK_BLOCK),
        )
        env.step()

        assert int(env.world.voxels[0, local_x, local_y + 2, eye_z].item()) == BLOCK_STONE
        assert int(env._loot_count[0, 0].item()) == 1

        clear_actions(env.episode.action)
        env.episode.action[0, int(ActionChannel.CRAFT)] = int(GloboInventoryAction.SELECT_LOOT_SLOT_0)
        env.step()
        assert int(env.player.selected_block[0].item()) == BLOCK_CLAY

        clear_actions(env.episode.action)
        env.episode.action[0, int(ActionChannel.CRAFT)] = int(GloboInventoryAction.DROP_LOOT_SLOT_0)
        env.step()

        assert int(env._loot_count[0, 0].item()) == 0
        assert int(env._loot_block_id[0, 0].item()) == 0
        # The clay lands in the world as a dropped item instead of vanishing.
        assert int((env._dropped_items._block_id[0] == BLOCK_CLAY).sum().item()) == 1
    finally:
        env.close()


def test_globo_pickup_adds_item_to_loot_slot() -> None:
    env = _small_globo()
    try:
        # Place a dropped item right at the player's feet (window-local coords).
        player_pos = env.player.pos[0]
        env._dropped_items._block_id[0, 0] = BLOCK_GRASSLAND_SOIL
        env._dropped_items._pos_x[0, 0] = float(player_pos[0].item()) + float(env.sliding.window_origin_x[0].item())
        env._dropped_items._pos_y[0, 0] = float(player_pos[1].item()) + float(env.sliding.window_origin_y[0].item())
        env._dropped_items._pos_z[0, 0] = float(player_pos[2].item()) + float(env.window_origin_z)
        env._dropped_items._stack_count[0, 0] = 1
        env._dropped_items._count[0] = 1

        clear_actions(env.episode.action)
        env.step()

        assert int(env._loot_block_id[0, 0].item()) == BLOCK_GRASSLAND_SOIL
        assert int(env._loot_count[0, 0].item()) == 1
        assert int(env._dropped_items._block_id[0, 0].item()) == 0
    finally:
        env.close()


def test_globo_throw_last_item_clears_slot() -> None:
    env = _small_globo()
    try:
        env._loot_block_id[0, 0] = BLOCK_GRASSLAND_SOIL
        env._loot_count[0, 0] = 1
        env._selected_hotbar_slot[0] = 0

        clear_actions(env.episode.action)
        env.episode.action[0, int(ActionChannel.INTERACT)] = int(InteractAction.DROP_ITEM)
        env.step()

        assert int(env._loot_count[0, 0].item()) == 0
        assert int(env._loot_block_id[0, 0].item()) == 0
    finally:
        env.close()


def test_globo_pickup_stops_at_the_stack_limit_and_leaves_the_rest() -> None:
    # A picked-up stack fills its slot only up to the block's stack limit;
    # the rest stays on the ground. Adding the whole stack used to overflow.
    env = _small_globo()
    try:
        cap = int(env.material_tables.loot_stack_max[BLOCK_GRASSLAND_SOIL])
        env._loot_block_id[0, 0] = BLOCK_GRASSLAND_SOIL
        env._loot_count[0, 0] = cap - 1
        env._loot_block_id[0, 1] = BLOCK_EGG
        env._loot_count[0, 1] = 1
        player_pos = env.player.pos[0]
        env._dropped_items._block_id[0, 0] = BLOCK_GRASSLAND_SOIL
        env._dropped_items._pos_x[0, 0] = float(player_pos[0].item()) + float(env.sliding.window_origin_x[0].item())
        env._dropped_items._pos_y[0, 0] = float(player_pos[1].item()) + float(env.sliding.window_origin_y[0].item())
        env._dropped_items._pos_z[0, 0] = float(player_pos[2].item()) + float(env.window_origin_z)
        env._dropped_items._stack_count[0, 0] = 5
        env._dropped_items._count[0] = 1

        clear_actions(env.episode.action)
        env.step()

        assert int(env._loot_count[0, 0].item()) == cap
        assert int(env._loot_count[0, 1].item()) == 1
        assert int(env._dropped_items._block_id[0, 0].item()) == BLOCK_GRASSLAND_SOIL
        assert int(env._dropped_items._stack_count[0, 0].item()) == 5 - 1
    finally:
        env.close()


def test_globo_reset_ends_hit_and_lightning_effects() -> None:
    # A reset starts a new episode: the damage vignette, the punch cooldown
    # and a lightning burst in progress must not carry over into it.
    env = _small_globo()
    try:
        env._damage_flash[0] = 0.5
        env._punch_timer[0] = 0.3
        env._lightning_burst_counter[0] = 5
        env._lightning_flash_active[0] = 1
        env.episode.reset[0] = 1
        env.reset_pending_worlds()
        assert float(env._damage_flash[0]) == 0.0
        assert float(env._punch_timer[0]) == 0.0
        assert int(env._lightning_burst_counter[0]) == 0
        assert int(env._lightning_flash_active[0]) == 0
    finally:
        env.close()


def test_globo_eggs_cannot_be_stacked_into_one_cell() -> None:
    # Laying an egg on an existing egg must not overwrite it: both hatch
    # timers used to run for the same cell and pay its reward twice.
    from warpcraft.env.globo.blocks import BLOCK_LOAM
    from warpcraft.env.globo.hud_kernels import HOTBAR_SLOT_EGG

    env = _small_globo()
    try:
        floor = 30
        env.world.voxels[0, 26:39, 26:39, floor] = BLOCK_LOAM
        env.world.voxels[0, 26:39, 26:39, floor + 1:] = 0
        env.player.pos[0] = env.player.pos.new_tensor([32.5, 32.5, floor + 1.0])
        env.player.vel.zero_()
        env.player.yaw.zero_()
        env.player.pitch.fill_(-0.6)
        env._selected_hotbar_slot.fill_(HOTBAR_SLOT_EGG)
        for _ in range(2):
            env.player.hunger.fill_(1000.0)
            env.player.energy.fill_(1000.0)
            clear_actions(env.episode.action)
            write_action(env.episode.action, 0, ActionStep(interact=InteractAction.PLACE_BLOCK))
            env.step()
        live = env._egg_timer[0] > 0
        cells = {(int(x), int(y), int(z)) for x, y, z in zip(env._egg_x[0][live], env._egg_y[0][live], env._egg_z[0][live])}
        assert int(live.sum()) == len(cells), cells
        assert int((env.world.voxels[0] == BLOCK_EGG).sum()) == int(live.sum())
    finally:
        env.close()


def test_dropped_items_merge_after_the_item_ring_wraps() -> None:
    # A new item merges same-block items nearby. Once the ring had wrapped,
    # the new item could land in slot 0, and the merge scan stopped at its own
    # slot before looking at any other.
    env = _small_globo()
    try:
        items = env._dropped_items
        capacity = int(items._block_id.shape[1])
        items._block_id.zero_()
        items._count[0] = capacity - 1
        env._loot_block_id[0, 0] = BLOCK_GRASSLAND_SOIL
        env._loot_count[0, 0] = 2
        clear_actions(env.episode.action)
        env.episode.action[0, int(ActionChannel.CRAFT)] = int(GloboInventoryAction.SELECT_LOOT_SLOT_0)
        env.step()
        for _ in range(2):
            clear_actions(env.episode.action)
            env.episode.action[0, int(ActionChannel.CRAFT)] = int(GloboInventoryAction.DROP_LOOT_SLOT_0)
            env.step()
        assert int(items._count[0]) == capacity + 1, "the ring did not wrap"
        live = items._block_id[0] == BLOCK_GRASSLAND_SOIL
        assert int(live.sum()) == 1, f"{int(live.sum())} separate items; the second drop did not merge"
        assert int(items._stack_count[0][live].sum()) == 2
    finally:
        env.close()


def test_a_dropped_item_outside_the_window_keeps_its_place() -> None:
    # Reads outside the sliding window return air, so an item the window had
    # left fell through the floor and was deleted.
    from warpcraft.engine.worldgen_noise import WorldGenMode
    env = create_globo(
        config=GloboConfig(world_seed=0, world_size=(256, 64, 64), world_shape=(64, 64, 64),
                           seed_mode=WorldGenMode.STABLE_PER_AGENT, weather_dynamic=False),
        num_worlds=1, auto_reset=False, exec_mode=0, render_width=16, render_height=16,
    )
    try:
        items = env._dropped_items
        ox, oy = float(env.sliding.window_origin_x[0]), float(env.sliding.window_origin_y[0])
        items._block_id.zero_()
        items._count[0] = 1
        items._block_id[0, 0] = BLOCK_GRASSLAND_SOIL
        items._stack_count[0, 0] = 1
        items._pos_x[0, 0] = ox - 6.5
        items._pos_y[0, 0] = oy + 32.5
        items._pos_z[0, 0] = float(env.window_origin_z) + 2.0
        for _ in range(30):
            clear_actions(env.episode.action)
            env.step()
        assert int(items._block_id[0, 0]) == BLOCK_GRASSLAND_SOIL, "the item outside the window was deleted"
        assert float(items._pos_z[0, 0]) == float(env.window_origin_z) + 2.0
    finally:
        env.close()
