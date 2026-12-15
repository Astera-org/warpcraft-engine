from __future__ import annotations

import warp as wp

from warpcraft.engine.grid_types import GridShape, WindowVoxelView
from warpcraft.engine.kernel_components import SlidingWindowState
from warpcraft.engine.selected_cells import SelectedCellWork, selected_cell, selected_cell_count
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_xy_to_physical_xy_wp
from .window_list_kernels import BLOCK_LIST_COUNT, GloboWindowCellLists, block_list_at

# Globo's block lists (heat sources, the flora lists, lava, undersea flora)
# name the window cells whose block each list is about. Flora, fire and heat
# systems walk them instead of the window, so a list has to follow the window:
# a reset or recenter lists the whole window, and a slide, which moves the
# window one page along x, y or both, drops the entries it carried out and
# lists the page it brought in. All of it is one scan:
#
#     count matches per column  ->  prefix-sum per world and list  ->
#     write each column's matches at its offset, keeping the first `cap`
#
# One pass over a cell serves every list (a lookup table maps a block to the
# lists that hold it), and every match's place in its list is fixed before
# anything is written, so repeated runs list the same cells in the same order
# (the per-plant random rolls are keyed by list position; an atomic append
# made repeated runs of one seed grow different worlds).
#
# A full scan walks every window column, a slide only the columns of the page
# it brought in. A full scan lists cells column by column (x, then y), bottom
# to top. A slide keeps the entries still in the window in their order and
# appends the new page's cells after them.
#
# The count and write passes give each column one thread, which reads it
# sixteen cells per load (the window and the submerged-flora overlay viewed
# as 16-byte words, z innermost), so a 256-cell column is 32 loads. Byte-sized
# loads made a column 512 dependent misses, a block of threads per column
# spent its time in block-wide sums, and a thread per run of eight columns
# made a full scan eight columns slow.
#
# The prefix and compaction passes are tiled launches: a block of threads
# shares one world's list and steps through it a block of entries at a
# time, with block-wide exclusive scans placing each one (on CPU a block is
# one thread and the same loops walk the list serially). One thread walking
# a whole list made the update cost Globo 7% of its throughput.
#
# A list holds at most `cap` cells, the first ones found. One that left cells
# out since its last full scan is marked overflowed: appending pages cannot
# bring back the cells it cut, so once slides carry its listed cells away and
# leave it under half its cap, the next slide lists that world's whole window
# again (walking away from listed lava used to empty the list while the lava
# it had cut stayed unlisted).

BlockListCounts = wp.types.vector(length=BLOCK_LIST_COUNT, dtype=wp.int32)

# Threads per block on CUDA, and blocks in each tiled grid; a grid walks its
# work items block by block, so the launch shape is fixed whatever the
# selection.
SCAN_BLOCK_DIM = 256
SCAN_GRID_BLOCKS = 4096
# Cells per column word: a 16-byte load of z-contiguous storage.
CELLS_PER_WORD = 16

# What a selected world's scan visits.
SCAN_SLID_PAGE = wp.constant(1)
SCAN_WHOLE_WINDOW = wp.constant(2)


# Which lists a block belongs to, as bits by BLOCK_LIST_* index, and what an
# entry carries besides its cell.
@wp.struct
class BlockListMatchTables:
    voxel_lists: wp.array(dtype=wp.int32)     # [256] lists that hold this voxel block
    overlay_lists: wp.array(dtype=wp.int32)   # [256] lists that hold this submerged-flora block
    overlay_mask: int                         # lists read from the overlay, not the voxels
    air_above_mask: int                       # lists that only match cells with air at z + 1
    substrate: wp.array(dtype=wp.int32)       # [256] undersea plant -> the block it grows on
    heat_effect: wp.array(dtype=wp.float32)   # [256] a heat source's temperature effect
    heat_maximum: wp.array(dtype=wp.float32)  # [256] and the temperature it can raise to


# The window's voxels and submerged-flora overlay as 16-byte words (same
# storage shape, so one page-ring remap serves both).
@wp.struct
class WindowColumnWords:
    voxels: wp.array4d(dtype=wp.vec4i)    # [N, storage_x, storage_y, z / 16]
    overlay: wp.array4d(dtype=wp.vec4i)


@wp.struct
class BlockListScanState:
    mode: wp.array(dtype=wp.int32)            # [N] SCAN_* for a selected world
    column_entries: wp.array3d(dtype=wp.int16)  # [N, lists, window columns] matches per column, then its
                                                # first entry, capped at the list's cap (so 16 bits hold it)
    overflowed: wp.array2d(dtype=wp.int32)    # [N, lists] cells left out for the cap since the last full scan
    page_slots: int                           # page columns a slide can bring in: page * (window_x + window_y)


# A selected world's scan walks slots 0 .. block_list_slot_count: every
# window column for a full scan, the page columns for a slide.
@wp.func
def block_list_slot_count(scan: BlockListScanState, world: int, shape: GridShape) -> int:
    if scan.mode[world] == SCAN_WHOLE_WINDOW:
        return shape.x * shape.y
    return scan.page_slots


# The window column (x * window_y + y) a slot names, or -1. A slide brings in
# a strip of WINDOW_PAGE_SIZE_XY columns along each axis it moved: slots
# [0, page * window_y) are the x strip's columns, the rest the y strip's,
# whose corner the x strip already holds when the world moved on both axes.
@wp.func
def block_list_slot_column(
    scan: BlockListScanState,
    sliding: SlidingWindowState,
    world: int,
    slot: int,
    shape: GridShape,
) -> int:
    if slot >= block_list_slot_count(scan, world, shape):
        return -1
    if scan.mode[world] == SCAN_WHOLE_WINDOW:
        return slot
    dx = sliding.pending_shift_dx_page[world]
    dy = sliding.pending_shift_dy_page[world]
    strip_x0 = 0
    if dx > 0:
        strip_x0 = shape.x - WINDOW_PAGE_SIZE_XY
    x_strip_slots = WINDOW_PAGE_SIZE_XY * shape.y
    if slot < x_strip_slots:
        if dx == 0:
            return -1
        return (strip_x0 + slot // shape.y) * shape.y + slot % shape.y
    k = slot - x_strip_slots
    x = k // WINDOW_PAGE_SIZE_XY
    if dy == 0 or x >= shape.x or (dx != 0 and x >= strip_x0 and x < strip_x0 + WINDOW_PAGE_SIZE_XY):
        return -1
    strip_y0 = 0
    if dy > 0:
        strip_y0 = shape.y - WINDOW_PAGE_SIZE_XY
    return x * shape.y + strip_y0 + k % WINDOW_PAGE_SIZE_XY


# Where a window column lives in storage: through the page ring once the
# window slides, as get_block_by_window_coords reads it, so a column is read
# with one remap instead of one per cell.
@wp.func
def window_column_storage_xy(view: WindowVoxelView, world: int, x: int, y: int) -> wp.vec2i:
    if view.sliding_enabled[world] == 0:
        return wp.vec2i(x, y)
    return page_ring_local_xy_to_physical_xy_wp(x, y, view.ring_base_px[world], view.ring_base_py[world],
                                                view.voxels.shape[1], view.voxels.shape[2], WINDOW_PAGE_SIZE_XY)


# Cell `byte` (0 at the bottom) of a 16-byte column word.
@wp.func
def word_byte(word: wp.vec4i, byte: int) -> int:
    return (word[byte // 4] >> (8 * (byte % 4))) & 255


@wp.kernel
def count_block_list_matches_kernel(
    work: SelectedCellWork,                   # (window columns, 1, 1) per selected world
    sliding: SlidingWindowState,
    window: WindowVoxelView,                  # for the page ring
    words: WindowColumnWords,
    shape: GridShape,
    tables: BlockListMatchTables,
    scan: BlockListScanState,
):
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        index += wp.int64(work.stride)
        world = cell[0]
        column = block_list_slot_column(scan, sliding, world, cell[1], shape)
        if column < 0:
            continue
        storage = window_column_storage_xy(window, world, column // shape.y, column % shape.y)
        counts = BlockListCounts()
        num_chunks = shape.z // CELLS_PER_WORD
        for chunk in range(num_chunks):
            voxels = words.voxels[world, storage[0], storage[1], chunk]
            submerged = words.overlay[world, storage[0], storage[1], chunk]
            for byte in range(CELLS_PER_WORD):
                matches = (tables.voxel_lists[word_byte(voxels, byte)]
                           | tables.overlay_lists[word_byte(submerged, byte)])
                if (matches & tables.air_above_mask) != 0:
                    above_voxel = int(0)
                    if byte + 1 < CELLS_PER_WORD:
                        above_voxel = word_byte(voxels, byte + 1)
                    elif chunk + 1 < num_chunks:
                        above_voxel = word_byte(words.voxels[world, storage[0], storage[1], chunk + 1], 0)
                    if above_voxel != 0:
                        matches = matches - (matches & tables.air_above_mask)
                if matches != 0:
                    for i in range(BLOCK_LIST_COUNT):
                        counts[i] += (matches >> i) & 1
        for i in range(BLOCK_LIST_COUNT):
            scan.column_entries[world, i, column] = wp.int16(counts[i])


# One block per selected world and list turns the columns' match counts into
# each column's first entry. A slide appends after the entries the window
# kept; a full scan starts the list over.
@wp.kernel
def prefix_block_list_slots_kernel(
    selected_worlds: wp.array(dtype=wp.int32),
    selected_count: wp.array(dtype=wp.int32),
    sliding: SlidingWindowState,
    shape: GridShape,
    lists: GloboWindowCellLists,
    scan: BlockListScanState,
):
    block, lane = wp.tid()
    width = wp.block_dim()
    item = block
    while item < selected_count[0] * BLOCK_LIST_COUNT:
        world = selected_worlds[item // BLOCK_LIST_COUNT]
        i = item % BLOCK_LIST_COUNT
        item += SCAN_GRID_BLOCKS
        blocks = block_list_at(lists, i)
        appends = scan.mode[world] != SCAN_WHOLE_WINDOW
        total = int(0)
        if appends:
            total = blocks.count[world]
        cap = blocks.local_x.shape[1]
        for first in range(0, block_list_slot_count(scan, world, shape), width):
            column = block_list_slot_column(scan, sliding, world, first + lane, shape)
            n = int(0)
            if column >= 0:
                n = int(scan.column_entries[world, i, column])
            counts = wp.tile(n)
            before = wp.untile(wp.tile_scan_exclusive(counts))
            if column >= 0:
                scan.column_entries[world, i, column] = wp.int16(wp.min(total + before, cap))
            total += wp.tile_sum(counts)[0]
        if lane == 0:
            blocks.count[world] = wp.min(total, cap)
            overflowed = int(0)
            if total > cap:
                overflowed = 1
            if appends:
                overflowed = wp.max(overflowed, scan.overflowed[world, i])
            scan.overflowed[world, i] = overflowed


@wp.kernel
def write_block_list_matches_kernel(
    work: SelectedCellWork,
    sliding: SlidingWindowState,
    window: WindowVoxelView,
    words: WindowColumnWords,
    shape: GridShape,
    tables: BlockListMatchTables,
    scan: BlockListScanState,
    lists: GloboWindowCellLists,
):
    index = wp.int64(wp.tid())
    while index < selected_cell_count(work):
        cell = selected_cell(work, index)
        index += wp.int64(work.stride)
        world = cell[0]
        column = block_list_slot_column(scan, sliding, world, cell[1], shape)
        if column < 0:
            continue
        entry = BlockListCounts()
        for i in range(BLOCK_LIST_COUNT):
            entry[i] = int(scan.column_entries[world, i, column])
        x = column // shape.y
        y = column % shape.y
        storage = window_column_storage_xy(window, world, x, y)
        num_chunks = shape.z // CELLS_PER_WORD
        for chunk in range(num_chunks):
            voxels = words.voxels[world, storage[0], storage[1], chunk]
            submerged = words.overlay[world, storage[0], storage[1], chunk]
            for byte in range(CELLS_PER_WORD):
                voxel = word_byte(voxels, byte)
                plant = word_byte(submerged, byte)
                matches = tables.voxel_lists[voxel] | tables.overlay_lists[plant]
                if (matches & tables.air_above_mask) != 0:
                    above_voxel = int(0)
                    if byte + 1 < CELLS_PER_WORD:
                        above_voxel = word_byte(voxels, byte + 1)
                    elif chunk + 1 < num_chunks:
                        above_voxel = word_byte(words.voxels[world, storage[0], storage[1], chunk + 1], 0)
                    if above_voxel != 0:
                        matches = matches - (matches & tables.air_above_mask)
                if matches == 0:
                    continue
                for i in range(BLOCK_LIST_COUNT):
                    if (matches >> i) & 1 == 0:
                        continue
                    blocks = block_list_at(lists, i)
                    slot_entry = entry[i]
                    entry[i] = slot_entry + 1
                    if slot_entry >= blocks.local_x.shape[1]:
                        continue
                    block_id = voxel
                    if (tables.overlay_mask >> i) & 1 != 0:
                        block_id = plant
                    blocks.local_x[world, slot_entry] = x
                    blocks.local_y[world, slot_entry] = y
                    blocks.local_z[world, slot_entry] = chunk * CELLS_PER_WORD + byte
                    if blocks.carries_block != 0:
                        blocks.block[world, slot_entry] = block_id
                    if blocks.carries_substrate != 0:
                        blocks.substrate[world, slot_entry] = tables.substrate[block_id]
                    if blocks.carries_heat != 0:
                        blocks.effect[world, slot_entry] = tables.heat_effect[block_id]
                        blocks.maximum[world, slot_entry] = tables.heat_maximum[block_id]


# The worlds whose window slid this step, each scanning its new page.
@wp.kernel
def select_slid_worlds_kernel(
    sliding: SlidingWindowState,
    selected_worlds: wp.array(dtype=wp.int32),
    selected_count: wp.array(dtype=wp.int32),
    scan: BlockListScanState,
):
    world = wp.tid()
    if sliding.pending_shift_dx_page[world] == 0 and sliding.pending_shift_dy_page[world] == 0:
        return
    selected_worlds[wp.atomic_add(selected_count, 0, 1)] = world
    scan.mode[world] = SCAN_SLID_PAGE


# Worlds a reset or recenter lists from scratch; -1 pads a device selection.
# The selected worlds must be distinct: each one's slots are prefix-summed
# once per selection entry.
@wp.kernel
def select_whole_window_worlds_kernel(
    indices: wp.array(dtype=wp.int32),
    selected_worlds: wp.array(dtype=wp.int32),
    selected_count: wp.array(dtype=wp.int32),
    scan: BlockListScanState,
):
    world = indices[wp.tid()]
    if world < 0:
        return
    selected_worlds[wp.atomic_add(selected_count, 0, 1)] = world
    scan.mode[world] = SCAN_WHOLE_WINDOW


# Before a slid world appends its page: keep, in order, the entries the shift
# left inside the window (every per-entry array moves with its entry), and
# send the world to a full scan if an overflowed list fell under half its cap.
# A block compacts a list in place a block of entries at a time: an entry only
# moves down, every thread reads its entry before the block-wide scan, and a
# block writes below the next block's entries.
@wp.kernel
def drop_departed_block_list_entries_kernel(
    selected_worlds: wp.array(dtype=wp.int32),
    selected_count: wp.array(dtype=wp.int32),
    shape: GridShape,
    lists: GloboWindowCellLists,
    scan: BlockListScanState,
):
    block, lane = wp.tid()
    width = wp.block_dim()
    item = block
    while item < selected_count[0] * BLOCK_LIST_COUNT:
        world = selected_worlds[item // BLOCK_LIST_COUNT]
        i = item % BLOCK_LIST_COUNT
        item += SCAN_GRID_BLOCKS
        blocks = block_list_at(lists, i)
        cap = blocks.local_x.shape[1]
        listed = wp.min(blocks.count[world], cap)
        kept_total = int(0)
        for first in range(0, listed, width):
            entry = first + lane
            keep = int(0)
            x = int(0)
            y = int(0)
            z = int(0)
            block_id = int(0)
            substrate = int(0)
            effect = float(0.0)
            maximum = float(0.0)
            if entry < listed:
                x = blocks.local_x[world, entry]
                y = blocks.local_y[world, entry]
                if x >= 0 and x < shape.x and y >= 0 and y < shape.y:
                    keep = 1
                    z = blocks.local_z[world, entry]
                    if blocks.carries_block != 0:
                        block_id = blocks.block[world, entry]
                    if blocks.carries_substrate != 0:
                        substrate = blocks.substrate[world, entry]
                    if blocks.carries_heat != 0:
                        effect = blocks.effect[world, entry]
                        maximum = blocks.maximum[world, entry]
            kept = wp.tile(keep)
            before = wp.untile(wp.tile_scan_exclusive(kept))
            if keep != 0:
                target = kept_total + before
                if target != entry:
                    blocks.local_x[world, target] = x
                    blocks.local_y[world, target] = y
                    blocks.local_z[world, target] = z
                    if blocks.carries_block != 0:
                        blocks.block[world, target] = block_id
                    if blocks.carries_substrate != 0:
                        blocks.substrate[world, target] = substrate
                    if blocks.carries_heat != 0:
                        blocks.effect[world, target] = effect
                        blocks.maximum[world, target] = maximum
            kept_total += wp.tile_sum(kept)[0]
        if lane == 0:
            blocks.count[world] = kept_total
            if scan.overflowed[world, i] != 0 and kept_total < cap // 2:
                scan.mode[world] = SCAN_WHOLE_WINDOW
