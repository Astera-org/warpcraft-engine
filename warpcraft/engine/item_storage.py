from __future__ import annotations

import torch
import warp as wp

MAX_DROPPED_ITEMS:   int = 16
ITEM_DESPAWN_STEPS:  int = 900   # default lifetime: ~15s at 60 TPS


@wp.struct
class DroppedItemWarpView:
    # Kernel-facing view of DroppedItemState.  Holds warp-typed pointers into
    # the torch tensors owned by DroppedItemState.  Passed as a single arg to
    # all item kernels.
    count:       wp.array(dtype=wp.int32)     # [num_worlds]
    block_id:    wp.array2d(dtype=wp.int32)   # [num_worlds, max_count]
    pos_x:       wp.array2d(dtype=wp.float32) # [num_worlds, max_count]
    pos_y:       wp.array2d(dtype=wp.float32)
    pos_z:       wp.array2d(dtype=wp.float32)
    stack_count: wp.array2d(dtype=wp.int32)   # [num_worlds, max_count]
    spawn_step:  wp.array2d(dtype=wp.int32)   # [num_worlds, max_count]
    vel_z:       wp.array2d(dtype=wp.float32) # [num_worlds, max_count] — downward velocity for gravity
    max_count:   int                          # capacity; replaces the compile-time MAX_DROPPED_ITEMS constant


class DroppedItemState:
    # Per-world fixed-capacity store for dropped items.
    #
    # Owns the GPU tensors and builds a DroppedItemWarpView (.wp) for kernel
    # access.  All tensors live on `device` so the render kernel can read them
    # without a copy.
    def __init__(
        self,
        num_worlds:    int,
        device:        object,
        despawn_steps: int = ITEM_DESPAWN_STEPS,
        max_count:     int = MAX_DROPPED_ITEMS,
    ) -> None:
        self.num_worlds    = num_worlds
        self.despawn_steps = despawn_steps
        self.max_count     = max_count
        self._count = torch.zeros(num_worlds, dtype=torch.int32, device=device)
        self._block_id    = torch.zeros((num_worlds, max_count), dtype=torch.int32,   device=device)
        self._pos_x       = torch.zeros((num_worlds, max_count), dtype=torch.float32, device=device)
        self._pos_y       = torch.zeros((num_worlds, max_count), dtype=torch.float32, device=device)
        self._pos_z       = torch.zeros((num_worlds, max_count), dtype=torch.float32, device=device)
        self._stack_count = torch.zeros((num_worlds, max_count), dtype=torch.int32,   device=device)
        self._spawn_step  = torch.zeros((num_worlds, max_count), dtype=torch.int32,   device=device)
        self._vel_z       = torch.zeros((num_worlds, max_count), dtype=torch.float32, device=device)
        v = DroppedItemWarpView()
        v.count       = wp.from_torch(self._count,       dtype=wp.int32)
        v.block_id    = wp.from_torch(self._block_id,    dtype=wp.int32)
        v.pos_x       = wp.from_torch(self._pos_x,       dtype=wp.float32)
        v.pos_y       = wp.from_torch(self._pos_y,       dtype=wp.float32)
        v.pos_z       = wp.from_torch(self._pos_z,       dtype=wp.float32)
        v.stack_count = wp.from_torch(self._stack_count, dtype=wp.int32)
        v.spawn_step  = wp.from_torch(self._spawn_step,  dtype=wp.int32)
        v.vel_z       = wp.from_torch(self._vel_z,       dtype=wp.float32)
        v.max_count   = max_count
        self.wp = v


def clear_dropped_items_for_worlds(environment, world_selector) -> None:
    # Zero the item count for the selected worlds.  world_selector may be a
    # boolean mask or a long-index tensor.  No-op if the env has no item state.
    if hasattr(environment, '_dropped_items'):
        environment._dropped_items._count[world_selector] = 0
        environment._dropped_items._block_id[world_selector] = 0
        environment._dropped_items._stack_count[world_selector] = 0
        environment._dropped_items._vel_z[world_selector] = 0.0


@wp.kernel
def despawn_items_kernel(
    items:         DroppedItemWarpView,
    step_count:    wp.array(dtype=wp.int32),  # [num_worlds]
    despawn_steps: int,
) -> None:
    # One thread per (world, slot).  Zeroes block_id for slots whose lifetime
    # has expired; block_id == 0 is the dead-slot sentinel used by render and
    # spawn kernels to skip empty slots.
    world, i = wp.tid()
    if i >= wp.min(items.count[world], items.max_count):
        return
    if items.block_id[world, i] == 0:
        return
    if step_count[world] - items.spawn_step[world, i] >= despawn_steps:
        items.block_id[world, i] = 0


def init_dropped_item_storage(
    env,
    *,
    despawn_steps:  int  = ITEM_DESPAWN_STEPS,
    max_count:      int  = MAX_DROPPED_ITEMS,
    visual_effects: bool = True,
) -> None:
    # Attach a DroppedItemState + icon atlas to any env that opts into the
    # dropped-items system.  After this call the env satisfies the contract
    # expected by apply_dropped_items_overlay and clear_dropped_items_for_worlds.
    #
    # visual_effects=False disables shadows and the bobbing animation — useful
    # for headless training runs where render fidelity is not required.
    import numpy as np
    import warp as wp
    from .item_icon import compute_item_icon_atlas

    state = DroppedItemState(env.num_worlds, env.device, despawn_steps, max_count)
    state.visual_effects = visual_effects

    icon_atlas_np = compute_item_icon_atlas(
        env.material_tables.face_texture_index,
        env.material_tables.texture_atlas_rgba,
        env.material_tables.drawtype,
    )
    state.icon_atlas = wp.Texture2D(
        data=np.ascontiguousarray(icon_atlas_np),
        filter_mode=0,
        address_mode=1,
        normalized_coords=True,
        device=env.device,
    )
    state.icon_num_entries = icon_atlas_np.shape[0] // 64

    env._dropped_items = state


__all__ = [
    "DroppedItemState",
    "DroppedItemWarpView",
    "clear_dropped_items_for_worlds",
    "init_dropped_item_storage",
    "ITEM_DESPAWN_STEPS",
    "MAX_DROPPED_ITEMS",
]
