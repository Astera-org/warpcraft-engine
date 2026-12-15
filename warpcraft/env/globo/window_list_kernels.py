from __future__ import annotations

# Keep Globo's per-world cell lists in step with the window.
#
# Heat sources, flames, embers, lava and the flora lists (thorns, barren and
# grassland soil, spreading flora, mushrooms, canes, undersea flora) store
# window-local cells. A slide moves the window origin by whole pages, so a
# stored cell must move the other way by the same amount or it names a
# different block:
#
#     window origin x += pending_dx_page * page      (movement, in the step)
#     stored local  x -= pending_dx_page * page      (this module, right after)
#
# The shift runs as the system right after the step kernel, before any flora
# or fire system reads the lists on the step the window slid; the pending
# shift is cleared only after the systems, when the new pages are refilled.
#
# Entries the slide carried out of the window stay listed for the rest of the
# step: flora ticks skip them and a heat source outside the window is farther
# from the centred player than any heat radius. Once the refill has written
# the page the slide exposed, the block lists (heat sources, lava, the flora
# lists, undersea flora) drop them and list that page (special_scan_kernels).
# Flames and embers carry timers a scan cannot recover: they keep their
# shifted cells, and the fire ticks burn them out where they stand if they
# left the window.
import torch
import warp as wp

from warpcraft.engine.kernel_components import SlidingWindowState
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY


@wp.struct
class WindowCellList:
    local_x: wp.array2d(dtype=wp.int32)
    local_y: wp.array2d(dtype=wp.int32)
    count: wp.array(dtype=wp.int32)


# A list of blocks found in the window: cells plus what each entry carries
# besides (its block, an undersea plant's substrate, a heat source's effect
# and cap). Arrays an entry does not carry are [N, 1] placeholders and the
# `carries_*` flags are 0.
@wp.struct
class WindowBlockList:
    local_x: wp.array2d(dtype=wp.int32)
    local_y: wp.array2d(dtype=wp.int32)
    local_z: wp.array2d(dtype=wp.int32)
    block: wp.array2d(dtype=wp.int32)
    substrate: wp.array2d(dtype=wp.int32)
    effect: wp.array2d(dtype=wp.float32)
    maximum: wp.array2d(dtype=wp.float32)
    count: wp.array(dtype=wp.int32)
    carries_block: int
    carries_substrate: int
    carries_heat: int


# Every Globo list of window-local cells. Flames carry two cells each, the
# flame and the block it burns, so they appear twice with the same count.
@wp.struct
class GloboWindowCellLists:
    heat_sources: WindowBlockList
    flames: WindowCellList
    flame_sources: WindowCellList
    embers: WindowCellList
    lava: WindowBlockList
    thorns: WindowBlockList
    barren: WindowBlockList
    grass: WindowBlockList
    flora_spread: WindowBlockList
    mushrooms: WindowBlockList
    canes: WindowBlockList
    undersea: WindowBlockList


def _cell_list(local_x, local_y, count) -> WindowCellList:
    cells = WindowCellList()
    cells.local_x = wp.from_torch(local_x, dtype=wp.int32)
    cells.local_y = wp.from_torch(local_y, dtype=wp.int32)
    cells.count = wp.from_torch(count, dtype=wp.int32)
    return cells


def _block_list(env, name: str, *, block=None, substrate=None, effect=None, maximum=None) -> WindowBlockList:
    blocks = WindowBlockList()
    blocks.local_x = wp.from_torch(getattr(env, f"_{name}_local_x"), dtype=wp.int32)
    blocks.local_y = wp.from_torch(getattr(env, f"_{name}_local_y"), dtype=wp.int32)
    blocks.local_z = wp.from_torch(getattr(env, f"_{name}_local_z"), dtype=wp.int32)
    blocks.count = wp.from_torch(getattr(env, f"_{name}_count"), dtype=wp.int32)
    placeholder_int, placeholder_float = env._block_list_placeholder_int, env._block_list_placeholder_float
    blocks.block = wp.from_torch(placeholder_int if block is None else block, dtype=wp.int32)
    blocks.substrate = wp.from_torch(placeholder_int if substrate is None else substrate, dtype=wp.int32)
    blocks.effect = wp.from_torch(placeholder_float if effect is None else effect, dtype=wp.float32)
    blocks.maximum = wp.from_torch(placeholder_float if maximum is None else maximum, dtype=wp.float32)
    blocks.carries_block = int(block is not None)
    blocks.carries_substrate = int(substrate is not None)
    blocks.carries_heat = int(effect is not None)
    return blocks


# The block lists by index, the order their per-list scan state and the
# block-to-list table use (special_scan_kernels); flames, flame sources and
# embers follow them in the slide's shift.
BLOCK_LIST_HEAT_SOURCES = wp.constant(0)
BLOCK_LIST_THORNS = wp.constant(1)
BLOCK_LIST_BARREN = wp.constant(2)
BLOCK_LIST_GRASS = wp.constant(3)
BLOCK_LIST_FLORA_SPREAD = wp.constant(4)
BLOCK_LIST_MUSHROOMS = wp.constant(5)
BLOCK_LIST_CANES = wp.constant(6)
BLOCK_LIST_LAVA = wp.constant(7)
BLOCK_LIST_UNDERSEA = wp.constant(8)
BLOCK_LIST_COUNT = 9
WINDOW_LIST_COUNT = BLOCK_LIST_COUNT + 3


@wp.func
def block_list_at(lists: GloboWindowCellLists, index: int) -> WindowBlockList:
    if index == BLOCK_LIST_HEAT_SOURCES:
        return lists.heat_sources
    if index == BLOCK_LIST_THORNS:
        return lists.thorns
    if index == BLOCK_LIST_BARREN:
        return lists.barren
    if index == BLOCK_LIST_GRASS:
        return lists.grass
    if index == BLOCK_LIST_FLORA_SPREAD:
        return lists.flora_spread
    if index == BLOCK_LIST_MUSHROOMS:
        return lists.mushrooms
    if index == BLOCK_LIST_CANES:
        return lists.canes
    if index == BLOCK_LIST_LAVA:
        return lists.lava
    return lists.undersea


@wp.func
def fire_list_at(lists: GloboWindowCellLists, index: int) -> WindowCellList:
    if index == 0:
        return lists.flames
    if index == 1:
        return lists.flame_sources
    return lists.embers


# Built once, after the lists are allocated; the list tensors are never
# reallocated, so the views stay valid for the environment's lifetime.
def make_globo_window_cell_lists(env) -> GloboWindowCellLists:
    env._block_list_placeholder_int = torch.zeros((env.num_worlds, 1), dtype=torch.int32, device=env.torch_device)
    env._block_list_placeholder_float = torch.zeros((env.num_worlds, 1), dtype=torch.float32, device=env.torch_device)
    lists = GloboWindowCellLists()
    lists.heat_sources = _block_list(env, "heat_source", effect=env._heat_source_temp_effect,
                                     maximum=env._heat_source_temp_max)
    lists.flames = _cell_list(env._flame_local_x, env._flame_local_y, env._flame_count)
    lists.flame_sources = _cell_list(env._flame_source_x, env._flame_source_y, env._flame_count)
    lists.embers = _cell_list(env._ember_local_x, env._ember_local_y, env._ember_count)
    lists.lava = _block_list(env, "lava")
    lists.thorns = _block_list(env, "thorns")
    lists.barren = _block_list(env, "barren")
    lists.grass = _block_list(env, "grass")
    lists.flora_spread = _block_list(env, "flora_spread", block=env._flora_spread_block)
    lists.mushrooms = _block_list(env, "mushroom", block=env._mushroom_block)
    lists.canes = _block_list(env, "cane", block=env._cane_block)
    lists.undersea = _block_list(env, "undersea", block=env._undersea_block, substrate=env._undersea_substrate)
    return lists


# Threads per block on CUDA and blocks in the shift's grid; the grid walks the
# sliding worlds' lists block by block, so the launch shape is fixed.
LIST_SHIFT_BLOCK_DIM = 256
LIST_SHIFT_GRID_BLOCKS = 1024


@wp.kernel
def select_sliding_worlds_kernel(
    sliding: SlidingWindowState,
    selected_worlds: wp.array(dtype=wp.int32),
    selected_count: wp.array(dtype=wp.int32),
):
    world = wp.tid()
    if sliding.pending_shift_dx_page[world] != 0 or sliding.pending_shift_dy_page[world] != 0:
        selected_worlds[wp.atomic_add(selected_count, 0, 1)] = world


@wp.func
def shift_list_entries(local_x: wp.array2d(dtype=wp.int32), local_y: wp.array2d(dtype=wp.int32), listed: int,
                       world: int, dx: int, dy: int, lane: int, width: int) -> None:
    for entry in range(lane, listed, width):
        local_x[world, entry] = local_x[world, entry] - dx
        local_y[world, entry] = local_y[world, entry] - dy


# A block of threads per sliding world and list moves its entries side by
# side (on CPU a block is one thread). One thread per world walking all
# twelve lists, about 7,000 entries in a grassland window, took 0.39 ms a
# step at 4,096 worlds.
@wp.kernel
def shift_window_lists_for_slide_kernel(
    selected_worlds: wp.array(dtype=wp.int32),
    selected_count: wp.array(dtype=wp.int32),
    sliding: SlidingWindowState,
    lists: GloboWindowCellLists,
) -> None:
    block, lane = wp.tid()
    width = wp.block_dim()
    item = block
    while item < selected_count[0] * WINDOW_LIST_COUNT:
        world = selected_worlds[item // WINDOW_LIST_COUNT]
        index = item % WINDOW_LIST_COUNT
        item += LIST_SHIFT_GRID_BLOCKS
        dx = sliding.pending_shift_dx_page[world] * WINDOW_PAGE_SIZE_XY
        dy = sliding.pending_shift_dy_page[world] * WINDOW_PAGE_SIZE_XY
        if index < BLOCK_LIST_COUNT:
            blocks = block_list_at(lists, index)
            shift_list_entries(blocks.local_x, blocks.local_y, wp.min(blocks.count[world], blocks.local_x.shape[1]),
                               world, dx, dy, lane, width)
        else:
            cells = fire_list_at(lists, index - BLOCK_LIST_COUNT)
            shift_list_entries(cells.local_x, cells.local_y, wp.min(cells.count[world], cells.local_x.shape[1]),
                               world, dx, dy, lane, width)


@wp.func
def _shift_cell_list(cells: WindowCellList, world: int, dx: int, dy: int) -> None:
    for slot in range(wp.min(cells.count[world], cells.local_x.shape[1])):
        cells.local_x[world, slot] = cells.local_x[world, slot] - dx
        cells.local_y[world, slot] = cells.local_y[world, slot] - dy


# A recenter moves the origin by any amount and rescans the block lists from
# the new window, but flames and embers carry timers a scan cannot recover:
# they move by the origin change instead, measured against the origin the mob
# shift last recorded.
@wp.kernel
def shift_fire_lists_for_recenter_kernel(
    world_indices: wp.array(dtype=wp.int32),
    sliding: SlidingWindowState,
    previous_origin_x: wp.array(dtype=wp.int32),
    previous_origin_y: wp.array(dtype=wp.int32),
    lists: GloboWindowCellLists,
) -> None:
    world = world_indices[wp.tid()]
    if world < 0:
        return
    dx = sliding.window_origin_x[world] - previous_origin_x[world]
    dy = sliding.window_origin_y[world] - previous_origin_y[world]
    _shift_cell_list(lists.flames, world, dx, dy)
    _shift_cell_list(lists.flame_sources, world, dx, dy)
    _shift_cell_list(lists.embers, world, dx, dy)


__all__ = [
    "BLOCK_LIST_COUNT",
    "GloboWindowCellLists",
    "WindowBlockList",
    "WindowCellList",
    "block_list_at",
    "make_globo_window_cell_lists",
    "select_sliding_worlds_kernel",
    "shift_fire_lists_for_recenter_kernel",
    "shift_window_lists_for_slide_kernel",
]
