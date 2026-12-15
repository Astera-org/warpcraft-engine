from __future__ import annotations

# Persistent memory for source-backed world edits.
#
# Gameplay leaves the authored source unchanged. The live window is a cache;
# explicit permanent authoring edits update its backing truth separately.
# Without this layer, refill would overwrite gameplay edits with the original
# authored blocks. This file keeps two truths in sync:
#
#   1. Sparse overlay in source coords  → "what should this cell be from now on?"
#   2. Live window cache                → "what does the player see right now?"
#
# Every gameplay edit goes through apply_window_edit so refills, rendering,
# and interaction all agree on one persistent world state.
import warp as wp

from .kernel_components import (
    PendingEditQueue,
    PersistentEditOverlay,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from .grid_types import (
    GridCoord,
    grid_coord,
    grid_shape,
    window_placed_view,
    window_voxel_view,
)
from .grid_access import is_coord_in_world_bounds, set_block_by_window_coords, set_placed_by_window_coords
from .window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_xy_to_physical_xy_wp


@wp.struct
class PersistentEditSample:
    # Resolved truth for a source coordinate: authored block merged with overlay.
    found: int
    block: int
    placed: int


@wp.struct
class PersistentEditLookup:
    # Hash probe result: existing entry, or the first empty slot for insertion.
    found: int
    index: int
    slot: int


@wp.func
def positive_mod(value: int, modulus: int) -> int:
    # Warp's % can stay negative; this wraps into [0, modulus) for table indexing.
    if modulus <= 0:
        return 0
    result = value % modulus
    if result < 0:
        result = result + modulus
    return result


@wp.func
def persistent_edit_hash_slot(
    source_local_x: int,
    source_local_y: int,
    source_local_z: int,
    edit_hash_capacity: int,
) -> int:
    # Spatial hash → starting slot for linear probing.
    mixed = source_local_x * 73856093
    mixed = mixed ^ (source_local_y * 19349663)
    mixed = mixed ^ (source_local_z * 83492791)
    return positive_mod(mixed, edit_hash_capacity)


@wp.func
def lookup_persistent_edit(
    edits: PersistentEditOverlay,
    world: int,
    source_local_x: int,
    source_local_y: int,
    source_local_z: int,
) -> PersistentEditLookup:
    # Linear-probe the hash table for a source coordinate.
    # Returns the matching entry or the first empty slot for insertion.
    lookup = PersistentEditLookup()
    lookup.found = 0
    lookup.index = -1
    lookup.slot = -1
    if edits.hash_capacity <= 0:
        return lookup

    slot = persistent_edit_hash_slot(
        source_local_x, source_local_y, source_local_z, edits.hash_capacity,
    )
    for _ in range(edits.hash_capacity):
        edit_idx = edits.hash_slot[world, slot]
        if edit_idx < 0:
            lookup.slot = slot
            return lookup
        if (
            edits.source_x[world, edit_idx] == source_local_x
            and edits.source_y[world, edit_idx] == source_local_y
            and edits.source_z[world, edit_idx] == source_local_z
        ):
            lookup.found = 1
            lookup.index = edit_idx
            lookup.slot = slot
            return lookup
        slot = positive_mod(slot + 1, edits.hash_capacity)
    return lookup


@wp.func
def resolve_source_block_with_overlay(
    storage: WorldStorage,
    world: int,
    source_coord: GridCoord,
    sampled_block: int,
) -> PersistentEditSample:
    # Merge authored source block with any persistent gameplay override.
    # Callers get the "true" block without caring where it came from.
    resolved = PersistentEditSample()
    resolved.found = 0
    resolved.block = sampled_block
    resolved.placed = 0

    edits = storage.edits
    if edits.capacity <= 0 or edits.count[world] <= 0:
        return resolved

    lookup = lookup_persistent_edit(
        edits, world, source_coord.x, source_coord.y, source_coord.z,
    )
    if lookup.found != 0:
        resolved.found = 1
        resolved.block = int(edits.value[world, lookup.index])
        resolved.placed = int(edits.placed[world, lookup.index])
    return resolved


@wp.func
def write_resolved_window_sample(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    local_coord: GridCoord,
    resolved: PersistentEditSample,
) -> None:
    # Write one resolved cell into the live window, handling page-ring rotation.
    physical_x = local_coord.x
    physical_y = local_coord.y
    if sliding.sliding_enabled[world] != 0:
        physical_xy = page_ring_local_xy_to_physical_xy_wp(
            local_coord.x, local_coord.y,
            sliding.ring_base_px[world], sliding.ring_base_py[world],
            storage.voxels.shape[1], storage.voxels.shape[2], WINDOW_PAGE_SIZE_XY,
        )
        physical_x = physical_xy[0]
        physical_y = physical_xy[1]

    storage.voxels[world, physical_x, physical_y, local_coord.z] = wp.uint8(resolved.block)
    storage.placed_mask[world, physical_x, physical_y, local_coord.z] = wp.uint8(resolved.placed)


@wp.func
def _evict_hash_entry_for_array_index(
    edits: PersistentEditOverlay,
    world: int,
    array_index: int,
) -> int:
    # Free one hash entry so a full overlay can reuse its array slot.
    #
    # The first walk follows the probe chain from the evicted coordinate's
    # natural slot to the entry that points at `array_index`. The second walk
    # is backward-shift deletion: entries after the hole move back when the
    # hole lies on their probe path, so later lookups never stop early at it.
    # Both walks end at the first empty slot. The table bound only guards
    # against a table with no empty slot; it is not the normal amount of work.
    # Running it to the bound turns one eviction into two full-table scans,
    # which a single flood-commit thread repeats for every cell it writes.
    if edits.hash_capacity > 0:
        old_x = edits.source_x[world, array_index]
        old_y = edits.source_y[world, array_index]
        old_z = edits.source_z[world, array_index]
        slot = persistent_edit_hash_slot(old_x, old_y, old_z, edits.hash_capacity)
        found_slot = int(-1)
        for _ in range(edits.hash_capacity):
            entry = edits.hash_slot[world, slot]
            if entry == array_index:
                found_slot = int(slot)
                break
            if entry < 0:
                break
            slot = positive_mod(slot + 1, edits.hash_capacity)
        if found_slot >= 0:
            cur = int(found_slot)
            edits.hash_slot[world, cur] = -1
            scan = positive_mod(cur + 1, edits.hash_capacity)
            for _ in range(edits.hash_capacity):
                nxt_idx = edits.hash_slot[world, scan]
                if nxt_idx < 0:
                    break
                nxt_x = edits.source_x[world, nxt_idx]
                nxt_y = edits.source_y[world, nxt_idx]
                nxt_z = edits.source_z[world, nxt_idx]
                natural = persistent_edit_hash_slot(
                    nxt_x, nxt_y, nxt_z, edits.hash_capacity,
                )
                # Keep scanning past an entry in its natural slot:
                # later collisions may still depend on this hole.
                if positive_mod(scan - natural, edits.hash_capacity) >= positive_mod(scan - cur, edits.hash_capacity):
                    edits.hash_slot[world, cur] = nxt_idx
                    edits.hash_slot[world, scan] = -1
                    cur = scan
                scan = positive_mod(scan + 1, edits.hash_capacity)
    return 1


@wp.func
def record_persistent_edit(
    edits: PersistentEditOverlay,
    world: int,
    source_local_x: int,
    source_local_y: int,
    source_local_z: int,
    block: int,
    placed: int,
) -> int:
    if edits.capacity <= 0:
        return 1

    lookup = lookup_persistent_edit(
        edits, world, source_local_x, source_local_y, source_local_z,
    )
    if lookup.found != 0:
        edits.value[world, lookup.index] = wp.uint8(block)
        edits.placed[world, lookup.index] = wp.uint8(placed)
        return 1

    count = edits.count[world]
    cap = edits.capacity
    if count < cap:
        if lookup.slot < 0:
            return 0
        slot = count
        edits.count[world] = count + 1
        edits.source_x[world, slot] = source_local_x
        edits.source_y[world, slot] = source_local_y
        edits.source_z[world, slot] = source_local_z
        edits.value[world, slot] = wp.uint8(block)
        edits.placed[world, slot] = wp.uint8(placed)
        edits.hash_slot[world, lookup.slot] = slot
        return 1

    # Overlay is full: evict the oldest edit (FIFO via the monotonic cursor) so
    # the newest gameplay edit always lands. The displaced source voxel simply
    # reverts to its authored block on the next refill.
    evict_slot = positive_mod(count, cap)
    _evict_hash_entry_for_array_index(edits, world, evict_slot)
    lookup = lookup_persistent_edit(
        edits, world, source_local_x, source_local_y, source_local_z,
    )
    if lookup.slot < 0:
        return 0
    # Preserve FIFO phase across the signed-int cursor limit. Wrapping into
    # [capacity, 2*capacity) keeps the table full and never creates a negative
    # array index on a long-lived world.
    next_count = int(0)
    if count == 2147483647:
        next_count = cap + positive_mod(positive_mod(count, cap) + 1, cap)
    else:
        next_count = count + 1
    edits.count[world] = next_count
    edits.source_x[world, evict_slot] = source_local_x
    edits.source_y[world, evict_slot] = source_local_y
    edits.source_z[world, evict_slot] = source_local_z
    edits.value[world, evict_slot] = wp.uint8(block)
    edits.placed[world, evict_slot] = wp.uint8(placed)
    edits.hash_slot[world, lookup.slot] = evict_slot
    return 1


@wp.func
def apply_window_edit(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    local_coord: GridCoord,
    block: int,
    placed: int,
) -> None:
    # Commit a gameplay edit to both the live window and persistent overlay.
    window = window_voxel_view(
        storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py,
    )
    placed_view = window_placed_view(
        storage.placed_mask, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    if is_coord_in_world_bounds(local_coord, shape) == 0:
        return
    source_local_x = sliding.window_origin_x[world] + local_coord.x - geometry.source_origin_x
    source_local_y = sliding.window_origin_y[world] + local_coord.y - geometry.source_origin_y
    source_local_z = geometry.source_window_z_start + local_coord.z
    if record_persistent_edit(
        storage.edits, world, source_local_x, source_local_y, source_local_z, block, placed,
    ) == 0:
        return
    set_block_by_window_coords(window, world, local_coord, shape, block)
    set_placed_by_window_coords(placed_view, world, local_coord, shape, placed)


@wp.func
def enqueue_window_edit(
    queue: PendingEditQueue,
    world: int,
    local_coord: GridCoord,
    block: int,
    placed: int,
) -> None:
    if queue.capacity <= 0:
        return
    slot = wp.atomic_add(queue.count, world, 1)
    if slot >= queue.capacity:
        return
    queue.local_x[world, slot] = local_coord.x
    queue.local_y[world, slot] = local_coord.y
    queue.local_z[world, slot] = local_coord.z
    queue.block[world, slot] = wp.uint8(block)
    queue.placed[world, slot] = wp.uint8(placed)


@wp.kernel
def reset_pending_edits_kernel(queue: PendingEditQueue) -> None:
    world = wp.tid()
    queue.count[world] = 0


# Commit one world's queued edits. Launch with one thread per world.
#
# Producers enqueue in parallel, but the persistent overlay's count and hash
# slots are plain per-world writes, so exactly one thread may insert into a
# world's overlay. Entries commit in queue order: a later producer launch
# overrides an earlier one for the same cell, and entries from one launch
# keep the arrival order of their atomic slot claims.
@wp.kernel
def drain_window_edits_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    queue: PendingEditQueue,
) -> None:
    world = wp.tid()
    n = queue.count[world]
    if n > queue.capacity:
        n = queue.capacity
    for slot in range(n):
        coord = grid_coord(
            queue.local_x[world, slot],
            queue.local_y[world, slot],
            queue.local_z[world, slot],
        )
        apply_window_edit(
            storage, sliding, geometry, world, coord,
            int(queue.block[world, slot]),
            int(queue.placed[world, slot]),
        )
