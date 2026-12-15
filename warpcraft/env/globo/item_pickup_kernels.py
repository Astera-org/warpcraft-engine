from __future__ import annotations

# Dropped-item pickup pass.
#
# This post-step pass is independent from the large Globo survival kernel.  It
# stays in its own Warp module so cold compilation can schedule it separately.

import warp as wp

from warpcraft.engine.item_storage import DroppedItemWarpView
from warpcraft.engine.item_render_kernels import throw_and_land_item
from warpcraft.engine.contracts import ActionChannel, InteractAction
from warpcraft.engine.kernel_components import (
    WorldStorage, BlockRules, EpisodeState, PlayerState,
    SlidingWindowState, WorldLayout,
)

from .hud_kernels import HOTBAR_NUM_LOOT_SLOTS


_PICKUP_RADIUS_SQ: float = 1.0   # blocks² — matches engine default


@wp.struct
class LootInventoryView:
    selected_slot: wp.array(dtype=wp.int32)
    block_id: wp.array2d(dtype=wp.int32)
    count: wp.array2d(dtype=wp.int32)


# ActionStep and batched writes reach the same device action table before
# this pass. Every world handles its own slot without host reads or cameras.
@wp.kernel
def drop_selected_items_kernel(
    storage: WorldStorage, materials: BlockRules, episode: EpisodeState,
    player: PlayerState, sliding: SlidingWindowState, geometry: WorldLayout,
    inventory: LootInventoryView, items: DroppedItemWarpView,
) -> None:
    world = wp.tid()
    if episode.reset[world] != 0:
        return
    if episode.action[world, int(ActionChannel.INTERACT)] != int(InteractAction.DROP_ITEM):
        return
    episode.action[world, int(ActionChannel.INTERACT)] = int(InteractAction.NOOP)
    slot = inventory.selected_slot[world]
    if slot < 0 or slot >= HOTBAR_NUM_LOOT_SLOTS:
        return
    block_id = inventory.block_id[world, slot]
    if block_id <= 0 or inventory.count[world, slot] <= 0:
        return
    inventory.count[world, slot] -= 1
    if inventory.count[world, slot] == 0:
        inventory.block_id[world, slot] = 0
    throw_and_land_item(world, block_id, items, storage, materials, sliding, geometry, player)


@wp.kernel
def pickup_items_kernel(
    items:           DroppedItemWarpView,
    player_pos:      wp.array2d(dtype=wp.float32),
    loot_block_id:   wp.array2d(dtype=wp.int32),
    loot_count:      wp.array2d(dtype=wp.int32),
    loot_stack_max:  wp.array(dtype=wp.uint8),
    window_origin_x: wp.array(dtype=wp.int32),
    window_origin_y: wp.array(dtype=wp.int32),
    window_origin_z: int,
) -> None:
    # One thread per world. Each live item within pickup radius of the player
    # stacks into the two loot slots up to the block's stack limit; the rest
    # of the stack, or all of it when no slot can take it, stays on the ground.
    world = wp.tid()

    px = player_pos[world, 0] + wp.float(window_origin_x[world])
    py = player_pos[world, 1] + wp.float(window_origin_y[world])
    pz = player_pos[world, 2] + wp.float(window_origin_z)

    for i in range(items.max_count):
        bid = items.block_id[world, i]
        if bid == 0:
            continue
        dx = px - items.pos_x[world, i]
        dy = py - items.pos_y[world, i]
        dz = pz - items.pos_z[world, i]
        if dx * dx + dy * dy + dz * dz > _PICKUP_RADIUS_SQ:
            continue

        # Top up slots already holding this block, then fill empty slots, never
        # past the block's stack limit; whatever does not fit stays on the
        # ground. Adding the whole stack used to overflow the limit.
        cap = int(loot_stack_max[bid])
        remaining = items.stack_count[world, i]
        for s in range(HOTBAR_NUM_LOOT_SLOTS):
            if remaining > 0 and loot_block_id[world, s] == bid:
                take = wp.max(0, wp.min(remaining, cap - loot_count[world, s]))
                loot_count[world, s] = loot_count[world, s] + take
                remaining = remaining - take
        for s in range(HOTBAR_NUM_LOOT_SLOTS):
            if remaining > 0 and cap > 0 and loot_block_id[world, s] == 0:
                take = wp.min(remaining, cap)
                loot_block_id[world, s] = bid
                loot_count[world, s] = take
                remaining = remaining - take
        if remaining == 0:
            items.block_id[world, i] = 0
        else:
            items.stack_count[world, i] = remaining


def apply_item_pickups(env) -> None:
    # Pickup pass: collect any dropped items the player is standing on.
    # Call once per step, after the step kernel.
    import warp as wp
    wp.launch(
        pickup_items_kernel,
        dim=env.num_worlds,
        inputs=[
            env._dropped_items.wp,
            wp.from_torch(env.player.pos, dtype=wp.float32),
            env._loot_block_id_wp,
            env._loot_count_wp,
            env._cached_materials.loot_stack_max,
            env.bindings.sliding.window_origin_x,
            env.bindings.sliding.window_origin_y,
            int(env.window_origin_z),
        ],
        device=env.device,
    )


__all__ = ["apply_item_pickups", "pickup_items_kernel"]
