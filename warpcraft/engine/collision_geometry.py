from __future__ import annotations

# Shared geometry rules for movement and spawn logic.
#
# Big picture:
#   Movement, spawn placement, and block interaction all need the same answer
#   to two questions:
#
#   1. does this body volume overlap solid terrain?
#   2. where can a player stand with enough headroom?
#
#   This file keeps those geometry rules in one place.
#
# Lecture outline:
#   player body / probe volume
#         |
#         v
#   AABB bounds
#         |
#         +-- overlap test against solid voxels
#         |
#         '-- downward scan for standable spawn floor
import warp as wp

from .constants import BLOCK_AIR, BLOCK_ID_TABLE_SIZE, PLAYER_HEIGHT
from .grid_access import get_block_by_source_coords, get_block_by_window_coords
from .grid_types import AabbBounds, GridShape, WindowVoxelView, grid_coord

wp.init()

AABB_UPPER_FACE_EPS = 1.0e-4


# Pack six scalar extents into one AABB packet.
#
# Collision helpers can then pass one bounds object around instead of juggling
# parallel min/max scalars.
@wp.func
def pack_aabb_bounds(
    min_x: float,
    min_y: float,
    min_z: float,
    max_x: float,
    max_y: float,
    max_z: float,
) -> AabbBounds:
    bounds = AabbBounds()
    bounds.min_x = min_x
    bounds.min_y = min_y
    bounds.min_z = min_z
    bounds.max_x = max_x
    bounds.max_y = max_y
    bounds.max_z = max_z
    return bounds


# Pack the player's axis-aligned bounding box from center, half-width, and height.
@wp.func
def pack_player_bounds(
    center_x: float,
    center_y: float,
    base_z: float,
    half_width: float,
    height: float,
) -> AabbBounds:
    return pack_aabb_bounds(
        center_x - half_width,
        center_y - half_width,
        base_z,
        center_x + half_width,
        center_y + half_width,
        base_z + height,
    )


# Ask the material law-book whether one block id should block movement.
#
# Solidity is data-driven rather than hard-coded by block id so env semantics
# can evolve without rewriting collision code.
@wp.func
def collision_block_is_solid(collision_solid: wp.array(dtype=wp.uint8), block: int) -> int:
    return 0 if block < 0 or block >= BLOCK_ID_TABLE_SIZE else int(collision_solid[block])


# Test whether one AABB overlaps any solid voxel in the window view.
#
# Continuous bounds are first converted into the inclusive voxel cells the box
# covers. The small upper-face epsilon prevents a box that merely touches a cell
# boundary from counting as embedded in the next block up.
@wp.func
def is_aabb_overlapping_solid_voxels(
    window: WindowVoxelView,
    collision_solid: wp.array(dtype=wp.uint8),
    world: int,
    shape: GridShape,
    bounds: AabbBounds,
) -> int:
    min_x = wp.int32(wp.floor(bounds.min_x + 1.0e-4))
    min_y = wp.int32(wp.floor(bounds.min_y + 1.0e-4))
    min_z = wp.int32(wp.floor(bounds.min_z + 1.0e-4))
    max_x = wp.int32(wp.floor(bounds.max_x - AABB_UPPER_FACE_EPS))
    max_y = wp.int32(wp.floor(bounds.max_y - AABB_UPPER_FACE_EPS))
    max_z = wp.int32(wp.floor(bounds.max_z - AABB_UPPER_FACE_EPS))

    for bz in range(min_z, max_z + 1):
        for by in range(min_y, max_y + 1):
            for bx in range(min_x, max_x + 1):
                if collision_block_is_solid(
                    collision_solid,
                    get_block_by_window_coords(window, world, grid_coord(bx, by, bz), shape),
                ) != 0:
                    return 1
    return 0


@wp.func
def is_aabb_overlapping_solid_nodebox_voxels(
    window: WindowVoxelView,
    collision_solid: wp.array(dtype=wp.uint8),
    block_aabb_min: wp.array2d(dtype=wp.float32),
    block_aabb_max: wp.array2d(dtype=wp.float32),
    world: int,
    shape: GridShape,
    bounds: AabbBounds,
) -> int:
    min_x = wp.int32(wp.floor(bounds.min_x + 1.0e-4))
    min_y = wp.int32(wp.floor(bounds.min_y + 1.0e-4))
    min_z = wp.int32(wp.floor(bounds.min_z + 1.0e-4))
    max_x = wp.int32(wp.floor(bounds.max_x - AABB_UPPER_FACE_EPS))
    max_y = wp.int32(wp.floor(bounds.max_y - AABB_UPPER_FACE_EPS))
    max_z = wp.int32(wp.floor(bounds.max_z - AABB_UPPER_FACE_EPS))

    for bz in range(min_z, max_z + 1):
        for by in range(min_y, max_y + 1):
            for bx in range(min_x, max_x + 1):
                block = get_block_by_window_coords(window, world, grid_coord(bx, by, bz), shape)
                if collision_block_is_solid(collision_solid, block) != 0:
                    cell_min_x = float(bx) + block_aabb_min[block, 0]
                    cell_max_x = float(bx) + block_aabb_max[block, 0]
                    cell_min_y = float(by) + block_aabb_min[block, 1]
                    cell_max_y = float(by) + block_aabb_max[block, 1]
                    cell_min_z = float(bz) + block_aabb_min[block, 2]
                    cell_max_z = float(bz) + block_aabb_max[block, 2]
                    if (bounds.max_x > cell_min_x + 1.0e-4
                            and bounds.min_x < cell_max_x - 1.0e-4
                            and bounds.max_y > cell_min_y + 1.0e-4
                            and bounds.min_y < cell_max_y - 1.0e-4
                            and bounds.max_z > cell_min_z + 1.0e-4
                            and bounds.min_z < cell_max_z - 1.0e-4):
                        return 1
    return 0


# Whether a cell's nodebox reaches into the body's horizontal footprint. A
# narrow post fills only part of its cell; a body beside it must not stand on
# it.
@wp.func
def nodebox_overlaps_footprint(
    block_aabb_min: wp.array2d(dtype=wp.float32),
    block_aabb_max: wp.array2d(dtype=wp.float32),
    block: int,
    bx: int,
    by: int,
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
) -> int:
    if (max_x > float(bx) + block_aabb_min[block, 0] + 1.0e-4
            and min_x < float(bx) + block_aabb_max[block, 0] - 1.0e-4
            and max_y > float(by) + block_aabb_min[block, 1] + 1.0e-4
            and min_y < float(by) + block_aabb_max[block, 1] - 1.0e-4):
        return 1
    return 0


# The highest solid top in the foot layer under the body's footprint. A
# nodebox supports the body only where its own xy extent reaches the
# footprint, unless the movement asks for support by cell
# (MovementConfig.nodebox_support_by_cell): then any solid cell the footprint
# meets supports it, as before warpcraft 0.2.0's audit fix.
@wp.func
def find_landing_surface_z(
    window: WindowVoxelView,
    collision_solid: wp.array(dtype=wp.uint8),
    block_aabb_min: wp.array2d(dtype=wp.float32),
    block_aabb_max: wp.array2d(dtype=wp.float32),
    world: int,
    shape: GridShape,
    bounds: AabbBounds,
    new_z: float,
    support_by_cell: int,
) -> float:
    min_x = wp.int32(wp.floor(bounds.min_x + 1.0e-4))
    max_x = wp.int32(wp.floor(bounds.max_x - AABB_UPPER_FACE_EPS))
    min_y = wp.int32(wp.floor(bounds.min_y + 1.0e-4))
    max_y = wp.int32(wp.floor(bounds.max_y - AABB_UPPER_FACE_EPS))
    foot_z = wp.int32(wp.floor(new_z + 1.0e-4))

    best_top = new_z
    for by in range(min_y, max_y + 1):
        for bx in range(min_x, max_x + 1):
            block = get_block_by_window_coords(window, world, grid_coord(bx, by, foot_z), shape)
            if collision_block_is_solid(collision_solid, block) == 0:
                continue
            if support_by_cell == 0 and nodebox_overlaps_footprint(
                block_aabb_min, block_aabb_max, block, bx, by,
                bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y,
            ) == 0:
                continue
            top = float(foot_z) + block_aabb_max[block, 2]
            if top > best_top:
                best_top = top
    return best_top


# Are the feet of a body at `feet_z` sunk into a solid block they overlap:
# above its bottom and below its top, with no surface level with the feet
# under the body? A body standing on the floor, or on slabs, beside a taller
# block overlaps that block only if it clips its side; it stands on a top at
# its feet's height and is not sunk.
@wp.func
def feet_sunk_into_footprint(
    window: WindowVoxelView,
    collision_solid: wp.array(dtype=wp.uint8),
    block_aabb_min: wp.array2d(dtype=wp.float32),
    block_aabb_max: wp.array2d(dtype=wp.float32),
    world: int,
    shape: GridShape,
    bounds: AabbBounds,
    feet_z: float,
) -> int:
    min_x = wp.int32(wp.floor(bounds.min_x + 1.0e-4))
    max_x = wp.int32(wp.floor(bounds.max_x - AABB_UPPER_FACE_EPS))
    min_y = wp.int32(wp.floor(bounds.min_y + 1.0e-4))
    max_y = wp.int32(wp.floor(bounds.max_y - AABB_UPPER_FACE_EPS))
    foot_z = wp.int32(wp.floor(feet_z + 1.0e-4))
    inside = int(0)
    standing = int(0)
    for level in range(foot_z - 1, foot_z + 1):
        for by in range(min_y, max_y + 1):
            for bx in range(min_x, max_x + 1):
                block = get_block_by_window_coords(window, world, grid_coord(bx, by, level), shape)
                if collision_block_is_solid(collision_solid, block) != 0 and nodebox_overlaps_footprint(
                    block_aabb_min, block_aabb_max, block, bx, by,
                    bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y,
                ) != 0:
                    bottom = float(level) + block_aabb_min[block, 2]
                    top = float(level) + block_aabb_max[block, 2]
                    if wp.abs(top - feet_z) <= 1.0e-4:
                        standing = 1
                    if level == foot_z and feet_z > bottom + 1.0e-4 and feet_z < top:
                        inside = 1
    if standing != 0:
        return 0
    return inside


# Faces of the moving box and of a block that differ by less than this are
# level: about two float32 ulps at their coordinates (2e-6 near 4, 6.5e-5
# near 256), the rounding of a face computed as position +/- half width. A
# wider tie lets a box creep that far into a face unnoticed.
@wp.func
def sweep_face_tie(a: float, b: float) -> float:
    return 1.0e-6 + 2.5e-7 * wp.max(wp.abs(a), wp.abs(b))


# Which cells sweep_aabb_free_distance judges. Inside the swept volume less the
# 1e-4 margin: all of them, fully. Outside it, on an axis where the box
# overlaps the cell by less than the margin (a legal pose for the whole move),
# only a cell the box overlaps at the start and leaves along that axis, and
# only as a trade partner: the overlap it gives up along the axis it is left
# by pays for growth along that same axis, as a neighbour across the seam
# grows. Along one axis the box travels less than that shallow overlap before
# the cell is left and the credit ends, so the cells it pays for go less than
# 1e-4 deeper. It neither blocks as a cell ahead nor counts its own growth;
# judged fully, a nodebox lip in a floor cell the body sat 5e-5 into pinned
# it, and so did a post whose top edge the body clipped. Credit paying for
# growth along another axis let a body 9e-5 into a wall sink 3.6e-4 into the
# floor as it left the wall, and 1.3e-3 into a thin curb. Every other cell
# outside the margin stays skipped; judging those cut short the moves of a
# body 1e-5 to 5e-5 into a floor at every seam ahead, or stopped them
# outright.
SWEEP_CELL_SKIPPED = wp.constant(0)
SWEEP_CELL_JUDGED = wp.constant(1)
SWEEP_CELL_SHRINK_ONLY = wp.constant(2)


# Whether a cell lies outside the margin range on this axis (`index` below
# `low` or above `high`) on the side the move leaves.
@wp.func
def sweep_leaves_past_margin(index: int, low: int, high: int, d: float) -> int:
    if index < low and d > 1.0e-9:
        return 1
    if index > high and d < -1.0e-9:
        return 1
    return 0


@wp.func
def sweep_visits_cell(
    cell: wp.vec3i,
    margin_lo: wp.vec3i,
    margin_hi: wp.vec3i,
    start_lo: wp.vec3i,
    start_hi: wp.vec3i,
    direction: wp.vec3,
) -> int:
    inside_margin = int(1)
    starts_in = int(1)
    leaves = int(1)
    for axis in range(3):
        if cell[axis] < start_lo[axis] or cell[axis] > start_hi[axis]:
            starts_in = 0
        if cell[axis] < margin_lo[axis] or cell[axis] > margin_hi[axis]:
            inside_margin = 0
            if sweep_leaves_past_margin(cell[axis], margin_lo[axis], margin_hi[axis], direction[axis]) == 0:
                leaves = 0
    if inside_margin != 0:
        return SWEEP_CELL_JUDGED
    if starts_in != 0 and leaves != 0:
        return SWEEP_CELL_SHRINK_ONLY
    return SWEEP_CELL_SKIPPED


# How far can a box travel along a direction before it touches solid terrain?
#
# The overlap test above answers "is this pose legal?". Movement and sensing
# also need "how far is free?", without stepping through thin walls when the
# move is long. This is an exact swept-AABB test against the voxel grid:
#
#   1. take every cell the swept volume could touch (box at start ∪ box at end)
#   2. grow each solid cell's (nodebox) extent by the moving box's half size,
#      which turns "box hits box" into "centre ray hits grown box"
#   3. slab-test the centre ray against each grown box; the smallest entry
#      distance is the free distance
#
# Faces that only touch do not block, matching the 1e-4 margins of the overlap
# test, so a body slides along a wall it is flush against, and a path that only
# grazes a corner is free. A cell the box already touches or overlaps at the
# start (an embedded body: restored snapshots, placed blocks, edits) blocks at
# once if the move heads deeper in, and is ignored otherwise, allowing motion
# out of an existing overlap while rejecting deeper entry. "Deeper" means the
# move grows the box's total overlap volume with the cells it starts in:
# sliding along a face keeps it, leaving through any face shrinks it, and
# sliding along a wall across the seam between two of its blocks trades one
# block's overlap for the other's. A cell the box touches on one face counts
# too, its overlap growing from zero; one it touches only along an edge or at
# a corner grows at second order, so a move into it there blocks on its own.
# A trade holds only while every one of those cells' overlaps keeps the rate
# it had at the start; once the box leaves the shrinking block, the growing
# one would carry it straight through. So a move that relies on one stops at
# the first face crossing of those cells, and the next sweep judges again.
# Until then each overlap changes linearly, so the total's rate of growth is
# a quadratic in the distance moved; off an axis the move also stops where
# that quadratic turns positive. Along an axis it is constant.
# "Already overlaps" is whatever the slab test finds entered at distance 0: a
# separate test with 1e-4 margins used to miss overlaps up to 1e-4 deep, and
# the slab test then pinned those bodies even when they moved away.
@wp.func
def sweep_aabb_free_distance(
    window: WindowVoxelView,
    collision_solid: wp.array(dtype=wp.uint8),
    block_aabb_min: wp.array2d(dtype=wp.float32),
    block_aabb_max: wp.array2d(dtype=wp.float32),
    world: int,
    shape: GridShape,
    box_min: wp.vec3,
    box_max: wp.vec3,
    direction: wp.vec3,
    max_distance: float,
) -> float:
    end_min = box_min + direction * max_distance
    end_max = box_max + direction * max_distance
    swept_min = wp.min(box_min, end_min)
    swept_max = wp.max(box_max, end_max)
    half = (box_max - box_min) * 0.5
    center = (box_min + box_max) * 0.5

    best = max_distance
    embedded_growth = float(0.0)  # d/ds of the overlap volume with the cells the box starts in
    growth_scale = float(0.0)     # sum of the magnitudes of embedded_growth's terms
    judged_growth = wp.vec3(0.0, 0.0, 0.0)  # the judged cells' part of it, by the axis whose motion causes it
    shrink_credit = wp.vec3(0.0, 0.0, 0.0)  # what shrink-only cells give up along the axes they are left by (<= 0)
    margin_reach = wp.vec3(1.0e30, 1.0e30, 1.0e30)  # per axis: where a judged cell under the margin there reaches it
    touched_entered = int(0)      # a cell touched along an edge or at a corner is entered
    trades = int(0)               # some starting cell's own overlap grows
    trade_reach = float(1.0e30)   # first face crossing of the starting cells along the move
    growth_linear = float(0.0)    # d2/ds2 of the overlap volume, over 1
    growth_square = float(0.0)    # d3/ds3 of the overlap volume, over 2
    # The cells visited are the swept volume less the overlap tests' 1e-4
    # margin (a body may sit or move up to that deep in a face), plus the
    # cells the box overlaps at the start that the move leaves through such a
    # shallow overlap (sweep_visits_cell). The margin alone skipped a cell the
    # box was leaving while its partner across the seam still counted as
    # entered, which pinned a body sliding along a wall a few micrometres past
    # a seam.
    margin_lo = wp.vec3i(0, 0, 0)
    margin_hi = wp.vec3i(0, 0, 0)
    start_lo = wp.vec3i(0, 0, 0)
    start_hi = wp.vec3i(0, 0, 0)
    for axis in range(3):
        margin_lo[axis] = wp.int32(wp.floor(swept_min[axis] + 1.0e-4))
        margin_hi[axis] = wp.int32(wp.floor(swept_max[axis] - AABB_UPPER_FACE_EPS))
        start_lo[axis] = wp.int32(wp.floor(box_min[axis] + sweep_face_tie(box_min[axis], box_min[axis])))
        start_hi[axis] = wp.int32(wp.floor(box_max[axis] - sweep_face_tie(box_max[axis], box_max[axis])))
    for bz in range(wp.min(margin_lo[2], start_lo[2]), wp.max(margin_hi[2], start_hi[2]) + 1):
        for by in range(wp.min(margin_lo[1], start_lo[1]), wp.max(margin_hi[1], start_hi[1]) + 1):
            for bx in range(wp.min(margin_lo[0], start_lo[0]), wp.max(margin_hi[0], start_hi[0]) + 1):
                cell_index = wp.vec3i(bx, by, bz)
                visit = sweep_visits_cell(cell_index, margin_lo, margin_hi, start_lo, start_hi, direction)
                if visit == SWEEP_CELL_SKIPPED:
                    continue
                block = get_block_by_window_coords(window, world, grid_coord(bx, by, bz), shape)
                if collision_block_is_solid(collision_solid, block) == 0:
                    continue
                cell = wp.vec3(float(bx), float(by), float(bz))
                block_min = cell + wp.vec3(block_aabb_min[block, 0], block_aabb_min[block, 1], block_aabb_min[block, 2])
                block_max = cell + wp.vec3(block_aabb_max[block, 0], block_aabb_max[block, 1], block_aabb_max[block, 2])
                grown_min = block_min - half
                grown_max = block_max + half
                # t_exit is not capped by `best`, so a tiny move toward a face
                # still registers; only a path that enters a cell ahead and
                # leaves it at once (a grazed edge) is free. A cell the box
                # starts in is judged below, by the same face tie as its
                # neighbours.
                t_enter = float(0.0)
                t_exit = float(1.0e30)
                hit = int(1)
                for axis in range(3):
                    d = direction[axis]
                    if wp.abs(d) < 1.0e-9:
                        if center[axis] <= grown_min[axis] + 1.0e-4 or center[axis] >= grown_max[axis] - 1.0e-4:
                            hit = 0
                    else:
                        t_a = (grown_min[axis] - center[axis]) / d
                        t_b = (grown_max[axis] - center[axis]) / d
                        t_enter = wp.max(t_enter, wp.min(t_a, t_b))
                        t_exit = wp.min(t_exit, wp.max(t_a, t_b))
                if hit == 0 or t_exit <= 0.0 or (t_enter > 0.0 and t_exit <= t_enter + 1.0e-5):
                    continue
                if t_enter <= 0.0:
                    # Touching or overlapping at the start. Per axis: the
                    # overlap, and its rate along the move, from d/ds of
                    # min(box_max, block_max) and of max(box_min, block_min).
                    # Faces within float32 rounding of each other
                    # (sweep_face_tie) count as level, and a cell the box
                    # leaves within that distance counts as already left:
                    # float32 leaves a body at 4.2 - 0.2 a hair inside the
                    # column it is leaving, and judging that column left while
                    # its neighbour was still being entered pinned the body.
                    # The tie is the one of the two faces that bound the
                    # overlap, the faces the neighbour's level test compares;
                    # the cell's far face gave a wider tie below 4, and a body
                    # whose face fell between the two was pinned.
                    overlap = wp.vec3(0.0, 0.0, 0.0)
                    rate = wp.vec3(0.0, 0.0, 0.0)
                    already_left = int(0)
                    for axis in range(3):
                        overlap[axis] = wp.max(
                            0.0, wp.min(box_max[axis], block_max[axis]) - wp.max(box_min[axis], block_min[axis]))
                        u = direction[axis]
                        if wp.abs(u) >= 1.0e-9:
                            upper_tie = sweep_face_tie(box_max[axis], block_max[axis])
                            upper_rate = float(0.0)
                            if box_max[axis] < block_max[axis] - upper_tie:
                                upper_rate = u
                            elif box_max[axis] <= block_max[axis] + upper_tie:
                                upper_rate = wp.min(u, 0.0)
                            lower_tie = sweep_face_tie(box_min[axis], block_min[axis])
                            lower_rate = float(0.0)
                            if box_min[axis] > block_min[axis] + lower_tie:
                                lower_rate = u
                            elif box_min[axis] >= block_min[axis] - lower_tie:
                                lower_rate = wp.max(u, 0.0)
                            rate[axis] = upper_rate - lower_rate
                            # A zero overlap cannot shrink; leaving a cell the
                            # box only touches must not pay for growth elsewhere.
                            if overlap[axis] <= 0.0:
                                rate[axis] = wp.max(rate[axis], 0.0)
                            elif rate[axis] < 0.0 and overlap[axis] <= sweep_face_tie(
                                    wp.min(box_max[axis], block_max[axis]), wp.max(box_min[axis], block_min[axis])):
                                already_left = 1
                    if already_left != 0:
                        continue
                    # The volume is the product of the overlaps; its rate is
                    # one term per axis, the growth that moving along it causes.
                    cell_terms = wp.vec3(rate[0] * overlap[1] * overlap[2],
                                         overlap[0] * rate[1] * overlap[2],
                                         overlap[0] * overlap[1] * rate[2])
                    if visit == SWEEP_CELL_SHRINK_ONLY:
                        credited = int(0)
                        for axis in range(3):
                            if cell_terms[axis] < 0.0 and sweep_leaves_past_margin(
                                    cell_index[axis], margin_lo[axis], margin_hi[axis], direction[axis]) != 0:
                                shrink_credit[axis] += cell_terms[axis]
                                growth_scale -= cell_terms[axis]
                                credited = 1
                        if credited == 0:
                            continue
                    else:
                        cell_growth = cell_terms[0] + cell_terms[1] + cell_terms[2]
                        embedded_growth += cell_growth
                        judged_growth += cell_terms
                        growth_scale += wp.abs(cell_terms[0]) + wp.abs(cell_terms[1]) + wp.abs(cell_terms[2])
                        growth_linear += 2.0 * (rate[0] * rate[1] * overlap[2]
                                                + rate[0] * overlap[1] * rate[2]
                                                + overlap[0] * rate[1] * rate[2])
                        growth_square += 3.0 * rate[0] * rate[1] * rate[2]
                        if cell_growth > 0.0:
                            trades = 1
                        # Within 2e-4: credit carries at most 1e-4, and a cell a
                        # sweep already brought to the margin (float32 leaves it
                        # a hair past) must stop the next sweep's credit at once.
                        for axis in range(3):
                            if rate[axis] > 0.0 and overlap[axis] < 2.0e-4:
                                margin_reach[axis] = wp.min(
                                    margin_reach[axis], wp.max(0.0, (1.0e-4 - overlap[axis]) / rate[axis]))
                    for axis in range(3):
                        u = direction[axis]
                        if wp.abs(u) >= 1.0e-9:
                            for face in range(4):
                                box_face = box_max[axis]
                                if face >= 2:
                                    box_face = box_min[axis]
                                block_face = block_max[axis]
                                if face % 2 == 1:
                                    block_face = block_min[axis]
                                # A face within the tie distance is level, so
                                # it is already crossed, not a crossing ahead.
                                crossing = (block_face - box_face) / u
                                if crossing > 0.0 and wp.abs(block_face - box_face) > sweep_face_tie(block_face, box_face):
                                    trade_reach = wp.min(trade_reach, crossing)
                    zero_axes = int(0)
                    entering_axes = int(0)
                    for axis in range(3):
                        if overlap[axis] <= 0.0:
                            zero_axes += 1
                            if rate[axis] > 0.0:
                                entering_axes += 1
                    if visit == SWEEP_CELL_JUDGED and zero_axes >= 2 and entering_axes == zero_axes:
                        touched_entered = 1
                elif visit == SWEEP_CELL_JUDGED and t_enter < best:
                    best = t_enter
    # A shrink-only cell's credit pays only for judged growth along its axis.
    # The judged total keeps its own summation order: wall trades cancel to a
    # float32 remainder, and summing them by axis instead turned flat slides
    # whose remainder used to round negative into stops.
    # Credit spent on an axis stops the move where a judged cell it lets in
    # there reaches the margin: a body squeezed into a gap a little narrower
    # than itself (9e-5 into a wall, 9e-5 into a block opposite) otherwise
    # moved the wall's share across and ended 1.8e-4 into the block.
    credit_reach = float(1.0e30)
    for axis in range(3):
        embedded_growth += wp.max(shrink_credit[axis], -wp.max(judged_growth[axis], 0.0))
        if shrink_credit[axis] < 0.0 and judged_growth[axis] > 0.0:
            credit_reach = wp.min(credit_reach, margin_reach[axis])
    # Sliding along a wall trades rows whose rates cancel exactly; their
    # float32 sum leaves a remainder of either sign, so a positive total
    # within rounding of its terms is zero (it used to pin the body). A
    # negative one is kept: zeroing it stopped moves whose linear term would
    # have carried them on.
    if embedded_growth > 0.0 and embedded_growth <= 1.0e-5 * growth_scale:
        embedded_growth = 0.0
    if touched_entered != 0 or embedded_growth > 0.0:
        best = 0.0
    elif trades != 0:
        # The total's rate of growth until the first crossing is
        # growth_square * s^2 + growth_linear * s + embedded_growth (<= 0 at
        # s = 0); find where it first turns positive.
        a = growth_square
        b = growth_linear
        c = embedded_growth
        grows_at = float(1.0e30)
        if c == 0.0 and (b > 0.0 or (b == 0.0 and a > 0.0)):
            grows_at = 0.0
        elif a == 0.0:
            if b > 0.0:
                grows_at = -c / b
        else:
            discriminant = b * b - 4.0 * a * c
            if discriminant >= 0.0:
                # Roots as q / a and c / q, where (-b + root) / 2a would
                # cancel: the cell rates often cancel a almost to zero, and
                # that root's float32 error then swamped it (the move ran on
                # to the next face crossing, or stopped at once).
                q = -0.5 * (b + wp.sign(b) * wp.sqrt(discriminant))
                if q != 0.0:
                    low = wp.min(q / a, c / q)
                    high = wp.max(q / a, c / q)
                    if a > 0.0:
                        grows_at = high
                    elif low > 0.0:
                        grows_at = low
        if grows_at <= 1.0e-6:
            best = 0.0
        else:
            best = wp.min(best, wp.min(trade_reach, grows_at))
    return wp.min(best, credit_reach)


# Check whether a player standing on `base_z - 1` would have enough headroom.
#
# Returns 0 when a non-air source cell lies within one player height above the
# floor, so a caller can reject floors with a ceiling too close above them.
@wp.func
def source_spawn_has_headroom(
    source_world: wp.array3d(dtype=wp.uint8),
    spawn_x: int,
    spawn_y: int,
    base_z: int,
    shape: GridShape,
) -> int:
    max_clear_z = wp.int32(wp.ceil(wp.float(base_z) + PLAYER_HEIGHT - 1.0e-4)) - 1
    if max_clear_z >= shape.z:
        return 0
    for z in range(base_z, max_clear_z + 1):
        if get_block_by_source_coords(source_world, grid_coord(spawn_x, spawn_y, z), shape) != BLOCK_AIR:
            return 0
    return 1




__all__ = [
    "AABB_UPPER_FACE_EPS",
    "pack_aabb_bounds",
    "is_aabb_overlapping_solid_voxels",
    "is_aabb_overlapping_solid_nodebox_voxels",
    "feet_sunk_into_footprint",
    "find_landing_surface_z",
    "nodebox_overlaps_footprint",
    "source_spawn_has_headroom",
    "collision_block_is_solid",
    "pack_player_bounds",
]
