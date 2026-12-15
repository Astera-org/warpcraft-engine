from __future__ import annotations

# Reset-time layout randomization for many_rooms.
#
# Big picture:
#   The authored many-rooms source world contains only the fixed room shell:
#   floors, walls, and doors. Episode-specific objects are rebuilt here at
#   reset time so each world gets a fresh layout without regenerating the source
#   on CPU.
#
# Reset flow:
#   static source reset
#         |
#         v
#   choose a per-room permutation of authored floor candidates
#         |
#         v
#   place colored push blocks, then roses, into the persistent overlay
#         |
#         v
#   mirror visible cells into the live window cache
import warp as wp

from warpcraft.engine.constants import BLOCK_ROSE

from .blocks import BLOCK_COLOR_0, BLOCK_COLOR_COUNT
from warpcraft.engine.grid_access import is_in_world_bounds
from warpcraft.engine.grid_types import grid_coord, grid_shape
from warpcraft.engine.kernel_components import SlidingWindowState, WorldLayout, WorldStorage
from warpcraft.engine.persistent_edit_kernels import (
    PersistentEditSample,
    positive_mod,
    record_persistent_edit,
    write_resolved_window_sample,
)


_ROOM_HASH_SALT_BLOCK_COUNT = 404
_ROOM_HASH_SALT_ROSE_COUNT = 505
_ROOM_HASH_SALT_RESET_START = 606
_ROOM_HASH_SALT_RESET_ADVANCE = 707
_ROOM_HASH_SALT_RESET_STRIDE = 808
_ROOM_HASH_X = 73856093
_ROOM_HASH_Y = 19349663
_ROOM_HASH_S = 83492791
_ROOM_HASH_MUL = 0x45D9F3B
_RESET_WORLD_X = 12582917
_RESET_WORLD_Y = 4256249


@wp.struct
class ManyRoomsResetComponent:
    random_seed: int
    room_tile_width: int
    room_tile_height: int
    room_grid_width: int
    room_grid_height: int
    push_block_z: int
    floor_candidate_count: int
    spawn_room_x: int
    spawn_room_y: int
    # Room-local cells the player's body covers at the spawn (inclusive).
    spawn_min_local_x: int
    spawn_max_local_x: int
    spawn_min_local_y: int
    spawn_max_local_y: int
    # How many of the room's floor candidates lie in that footprint.
    spawn_reserved_candidates: int


def make_many_rooms_reset_component(
    *,
    random_seed: int,
    room_tile_width: int,
    room_tile_height: int,
    room_grid_width: int,
    room_grid_height: int,
    push_block_z: int,
    floor_candidate_count: int,
    spawn_room: tuple[int, int],
    spawn_footprint: tuple[tuple[int, int], tuple[int, int]],
    spawn_reserved_candidates: int,
) -> ManyRoomsResetComponent:
    component = ManyRoomsResetComponent()
    component.random_seed = int(random_seed)
    component.room_tile_width = int(room_tile_width)
    component.room_tile_height = int(room_tile_height)
    component.room_grid_width = int(room_grid_width)
    component.room_grid_height = int(room_grid_height)
    component.push_block_z = int(push_block_z)
    component.floor_candidate_count = int(floor_candidate_count)
    component.spawn_room_x = int(spawn_room[0])
    component.spawn_room_y = int(spawn_room[1])
    (component.spawn_min_local_x, component.spawn_max_local_x), (
        component.spawn_min_local_y, component.spawn_max_local_y) = spawn_footprint
    component.spawn_reserved_candidates = int(spawn_reserved_candidates)
    return component


# int32 product that wraps like two's complement. Signed overflow is
# undefined in the generated C++, so the multiply runs in uint32, where
# wrapping is defined, and the bits come back as int32.
@wp.func
def _wrapping_mul(a: int, b: int) -> int:
    return wp.int32(wp.uint32(a) * wp.uint32(b))


# The kernel hashes keep the int32 bits they have always produced (they set
# every many_rooms layout); they no longer rely on signed overflow, and the
# 0xFFFFFFFF masks, which were no-ops on int32 that the compiler warned
# about, are gone.
@wp.func
def _room_hash(room_ix: int, room_iy: int, salt: int) -> int:
    value = (_wrapping_mul(room_ix, _ROOM_HASH_X) ^ _wrapping_mul(room_iy, _ROOM_HASH_Y)
             ^ _wrapping_mul(salt, _ROOM_HASH_S))
    value ^= value >> 16
    value = _wrapping_mul(value, _ROOM_HASH_MUL)
    value ^= value >> 16
    return value


@wp.func
def _reset_room_seed(many_rooms: ManyRoomsResetComponent, world: int, room_ix: int, room_iy: int, salt: int) -> int:
    seed = many_rooms.random_seed
    seed ^= _wrapping_mul(world, _RESET_WORLD_X)
    seed ^= _room_hash(room_ix, room_iy, salt)
    seed ^= _room_hash(world, room_ix + room_iy, salt ^ _RESET_WORLD_Y)
    seed ^= seed >> 16
    seed = _wrapping_mul(seed, _ROOM_HASH_MUL)
    seed ^= seed >> 16
    return seed


@wp.func
def _room_push_block_count(candidate_count: int, room_ix: int, room_iy: int) -> int:
    seed = _room_hash(room_ix, room_iy, _ROOM_HASH_SALT_BLOCK_COUNT)
    return wp.min(5 + ((seed >> 4) % 6), candidate_count)


@wp.func
def _room_rose_count(candidate_count: int, room_ix: int, room_iy: int) -> int:
    if candidate_count <= 0:
        return 0
    seed = _room_hash(room_ix, room_iy, _ROOM_HASH_SALT_ROSE_COUNT)
    return wp.min(3 + ((seed >> 6) % 3), candidate_count)


@wp.func
def _gcd(a: int, b: int) -> int:
    x = a
    y = b
    for _ in range(32):
        if y == 0:
            break
        remainder = x % y
        x = y
        y = remainder
    return x


@wp.func
def _coprime_stride(candidate_count: int, seed: int) -> int:
    if candidate_count <= 1:
        return 1
    stride = 1 + positive_mod(seed, candidate_count - 1)
    for _ in range(64):
        if _gcd(stride, candidate_count) == 1:
            return stride
        stride = stride + 1
        if stride >= candidate_count:
            stride = 1
    return 1


@wp.func
def _color_block_for_candidate(room_ix: int, room_iy: int, local_x: int, local_y: int) -> int:
    # Salt 0x85EBCA77 as the int32 it always was.
    marker_idx = _room_hash(room_ix * 1000 + local_x, room_iy * 1000 + local_y, -2048144777) % BLOCK_COLOR_COUNT
    return BLOCK_COLOR_0 + marker_idx


@wp.func
def _write_reset_object(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    source_local_x: int,
    source_local_y: int,
    source_local_z: int,
    block: int,
) -> None:
    if record_persistent_edit(
        storage.edits,
        world,
        source_local_x,
        source_local_y,
        source_local_z,
        block,
        0,
    ) == 0:
        return

    local_x = source_local_x + geometry.source_origin_x - sliding.window_origin_x[world]
    local_y = source_local_y + geometry.source_origin_y - sliding.window_origin_y[world]
    local_z = source_local_z - geometry.source_window_z_start
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    if is_in_world_bounds(local_x, local_y, local_z, shape) == 0:
        return

    resolved = PersistentEditSample()
    resolved.found = 1
    resolved.block = block
    resolved.placed = 0
    write_resolved_window_sample(
        storage,
        sliding,
        geometry,
        world,
        grid_coord(local_x, local_y, local_z),
        resolved,
    )


# Push blocks and roses stay off every cell the player's body covers at the
# spawn: the spawn is on a cell corner, so the body spans four cells, and a
# block in any of them buried the player.
@wp.func
def _is_spawn_candidate(
    many_rooms: ManyRoomsResetComponent,
    floor_candidate_local_x: wp.array(dtype=wp.int32),
    floor_candidate_local_y: wp.array(dtype=wp.int32),
    candidate_idx: int,
) -> bool:
    local_x = int(floor_candidate_local_x[candidate_idx])
    local_y = int(floor_candidate_local_y[candidate_idx])
    return (local_x >= many_rooms.spawn_min_local_x and local_x <= many_rooms.spawn_max_local_x
            and local_y >= many_rooms.spawn_min_local_y and local_y <= many_rooms.spawn_max_local_y)


@wp.kernel
def randomize_many_rooms_reset_layout_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    many_rooms: ManyRoomsResetComponent,
    world_indices: wp.array(dtype=wp.int32),
    layout_reset_counter: wp.array(dtype=wp.int32),
    floor_candidate_local_x: wp.array(dtype=wp.int32),
    floor_candidate_local_y: wp.array(dtype=wp.int32),
) -> None:
    world_slot = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    reset_count = int(layout_reset_counter[world])
    layout_reset_counter[world] = reset_count+1
    candidate_count = many_rooms.floor_candidate_count
    if candidate_count <= 0:
        return

    for room_ix in range(many_rooms.room_grid_width):
        for room_iy in range(many_rooms.room_grid_height):
            # The spawn room's centre is where every episode starts; a block or
            # rose placed under the spawning body buried the player. That
            # room's candidate sequence skips the body's cells (a stride
            # coprime with the count visits each at most once per cycle), and
            # its counts leave room for every skip, so the skips end even
            # when no other cell is free.
            spawn_room = room_ix == many_rooms.spawn_room_x and room_iy == many_rooms.spawn_room_y
            placeable = candidate_count
            if spawn_room:
                placeable = candidate_count - many_rooms.spawn_reserved_candidates
            push_count = _room_push_block_count(placeable, room_ix, room_iy)
            rose_count = _room_rose_count(placeable - push_count, room_ix, room_iy)
            room_seed = _reset_room_seed(many_rooms, world, room_ix, room_iy, _ROOM_HASH_SALT_RESET_START)
            reset_advance = _coprime_stride(
                candidate_count,
                _reset_room_seed(many_rooms, world, room_ix, room_iy, _ROOM_HASH_SALT_RESET_ADVANCE),
            )
            candidate_stride = _coprime_stride(
                candidate_count,
                _reset_room_seed(many_rooms, world, room_ix, room_iy, _ROOM_HASH_SALT_RESET_STRIDE),
            )
            candidate_start = positive_mod(room_seed + (reset_count * reset_advance), candidate_count)
            room_base_x = room_ix * many_rooms.room_tile_width
            room_base_y = room_iy * many_rooms.room_tile_height

            rank = int(0)
            for push_rank in range(push_count):
                candidate_idx = positive_mod(candidate_start + (rank * candidate_stride), candidate_count)
                while spawn_room and _is_spawn_candidate(many_rooms, floor_candidate_local_x, floor_candidate_local_y, candidate_idx):
                    rank += 1
                    candidate_idx = positive_mod(candidate_start + (rank * candidate_stride), candidate_count)
                rank += 1
                local_x = int(floor_candidate_local_x[candidate_idx])
                local_y = int(floor_candidate_local_y[candidate_idx])
                _write_reset_object(
                    storage,
                    sliding,
                    geometry,
                    world,
                    room_base_x + local_x,
                    room_base_y + local_y,
                    many_rooms.push_block_z,
                    _color_block_for_candidate(room_ix, room_iy, local_x, local_y),
                )

            for rose_rank in range(rose_count):
                candidate_idx = positive_mod(candidate_start + (rank * candidate_stride), candidate_count)
                while spawn_room and _is_spawn_candidate(many_rooms, floor_candidate_local_x, floor_candidate_local_y, candidate_idx):
                    rank += 1
                    candidate_idx = positive_mod(candidate_start + (rank * candidate_stride), candidate_count)
                rank += 1
                _write_reset_object(
                    storage,
                    sliding,
                    geometry,
                    world,
                    room_base_x + int(floor_candidate_local_x[candidate_idx]),
                    room_base_y + int(floor_candidate_local_y[candidate_idx]),
                    many_rooms.push_block_z,
                    BLOCK_ROSE,
                )


__all__ = [
    "ManyRoomsResetComponent",
    "make_many_rooms_reset_component",
    "randomize_many_rooms_reset_layout_kernel",
]
