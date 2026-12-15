from __future__ import annotations

# Swept collision protocol and collision queries.
#
# The legacy resolve tests only the end pose of each axis move, so a long
# enough step passes through a thin wall, and a blocked step stops short of
# the wall. The swept protocol must stop every move at first contact, flush
# against the wall, while still sliding along walls it is not moving into.
# `sweep_body` must agree with that motion. Each scenario runs through the
# real CPU and CUDA step pipelines, including nodeboxes and sliding windows.
import math

import numpy as np
import pytest
import torch

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE
from warpcraft.engine.contracts import ActionChannel, ContactFlag, LocomotionAction
from warpcraft.engine.player_position import read_player_pose, set_player_position
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.runtime_policy import MovementConfig
from warpcraft.engine.source_world import SourceWorld
from warpcraft.utils.action_tensor_contract import ActionStep, clear_actions, write_action

HALF_WIDTH = 0.2
WALL_Y = 10  # wall occupies y in [10, 11)


@pytest.fixture(params=[0, 1], ids=["cpu", "cuda"])
def exec_mode(request) -> int:
    if request.param == 1 and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def _make(*, exec_mode: int, swept: bool, move_speed: float = 5.0, num_worlds: int = 1):
    voxels = np.zeros((24, 24, 12), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[2:20, WALL_Y, 1:4] = BLOCK_STONE
    movement = MovementConfig(player_half_width=HALF_WIDTH, player_height=1.8, eye_height=1.6, move_speed=move_speed, swept_collision=swept)
    return create_world(
        source_world=SourceWorld(voxels=voxels),
        world_shape=voxels.shape,
        num_worlds=num_worlds,
        exec_mode=exec_mode,
        auto_reset=False,
        render_width=8,
        render_height=8,
        movement=movement,
    )


def _walk(environment, *, start_y: float, yaw: float = 0.0, steps: int = 1, x: float = 8.5) -> None:
    set_player_position(environment, pos=(x, start_y, 1.0), yaw=yaw)
    environment.player.on_ground.fill_(1)
    clear_actions(environment.episode.action)
    write_action(environment.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
    for _ in range(steps):
        environment.step()


def test_legacy_long_step_tunnels_through_a_thin_wall_and_swept_does_not(exec_mode) -> None:
    # 120 blocks/s at 60 Hz is a 2-block step: from y=9.7 the legacy end pose
    # lies entirely past the 1-block wall.
    legacy = _make(exec_mode=exec_mode, swept=False, move_speed=120.0)
    swept = _make(exec_mode=exec_mode, swept=True, move_speed=120.0)
    try:
        _walk(legacy, start_y=9.7)
        _walk(swept, start_y=9.7)
        assert float(legacy.player.pos[0, 1]) > WALL_Y + 1.0
        assert float(swept.player.pos[0, 1]) == pytest.approx(WALL_Y - HALF_WIDTH, abs=1e-4)
        assert int(swept.player.contact[0]) & ContactFlag.Y_BLOCKED
    finally:
        legacy.close()
        swept.close()


def test_swept_motion_ends_flush_against_the_wall_where_legacy_stops_short(exec_mode) -> None:
    legacy = _make(exec_mode=exec_mode, swept=False)
    swept = _make(exec_mode=exec_mode, swept=True)
    try:
        for environment in (legacy, swept):
            _walk(environment, start_y=4.5, steps=120)
        flush = WALL_Y - HALF_WIDTH
        assert float(swept.player.pos[0, 1]) == pytest.approx(flush, abs=1e-4)
        assert float(legacy.player.pos[0, 1]) < flush - 1e-3
        for environment in (legacy, swept):
            assert int(environment.player.contact[0]) & ContactFlag.Y_BLOCKED
            assert int(environment.player.contact[0]) & ContactFlag.BELOW
            assert not int(environment.player.contact[0]) & ContactFlag.X_BLOCKED
    finally:
        legacy.close()
        swept.close()


def test_swept_motion_slides_along_a_wall_it_moves_diagonally_into(exec_mode) -> None:
    environment = _make(exec_mode=exec_mode, swept=True)
    try:
        _walk(environment, start_y=WALL_Y - HALF_WIDTH, yaw=math.pi / 4, steps=30)
        assert float(environment.player.pos[0, 1]) == pytest.approx(WALL_Y - HALF_WIDTH, abs=1e-4)
        assert float(environment.player.pos[0, 0]) > 8.5 + 1.0
        assert int(environment.player.contact[0]) & ContactFlag.Y_BLOCKED
    finally:
        environment.close()


def test_sweep_body_free_distance_matches_the_geometry(exec_mode) -> None:
    environment = _make(exec_mode=exec_mode, swept=True)
    try:
        start = torch.tensor([[8.5, 4.5, 1.0]] * 4)
        direction = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
        max_distance = torch.tensor([20.0, 20.0, 3.0, 2.0])
        free = environment.sweep_body(start, direction, max_distance, world_indices=[0, 0, 0, 0])
        to_wall = WALL_Y - HALF_WIDTH - 4.5
        assert float(free[0]) == pytest.approx(to_wall, abs=1e-4)
        assert float(free[1]) == pytest.approx(to_wall * math.sqrt(2.0), abs=1e-4)
        assert float(free[2]) == pytest.approx(3.0)      # open floor: capped, the floor itself never blocks
        assert float(free[3]) == pytest.approx(2.0)

        # The sensor agrees with motion: walking stops exactly where the sweep said.
        _walk(environment, start_y=4.5, steps=120)
        assert float(environment.player.pos[0, 1]) == pytest.approx(4.5 + float(free[0]), abs=1e-4)
    finally:
        environment.close()


SLAB = 120  # a free block id turned into a solid half-height nodebox
PLATE = 121  # a thin upright plate along the cell's low-x edge, 0.6 tall
POST = 122  # a 0.4-wide post in the middle of its cell, full height
LIP = 123  # a 0.1-thick full-height slab along the cell's high-x edge
CURB = 124  # a 0.1-tall slab on the cell's floor
NARROW_GAP_WALL = 125  # a block whose -x face sits 0.4 - 1.8e-4 into its cell


def _make_with_nodeboxes(voxels: np.ndarray, *, exec_mode: int, swept: bool, world_shape=None, **movement):
    from warpcraft.engine.material_tables import build_default_material_tables, set_block_nodebox

    tables = build_default_material_tables()
    tables.collision_solid[SLAB] = 1
    set_block_nodebox(tables, SLAB, (0.0, 0.0, 0.0), (1.0, 1.0, 0.5))
    tables.collision_solid[PLATE] = 1
    set_block_nodebox(tables, PLATE, (0.0, 0.0, 0.0), (0.1, 1.0, 0.6))
    tables.collision_solid[POST] = 1
    set_block_nodebox(tables, POST, (0.3, 0.3, 0.0), (0.7, 0.7, 1.0))
    tables.collision_solid[LIP] = 1
    set_block_nodebox(tables, LIP, (0.9, 0.0, 0.0), (1.0, 1.0, 1.0))
    tables.collision_solid[CURB] = 1
    set_block_nodebox(tables, CURB, (0.0, 0.0, 0.0), (1.0, 1.0, 0.1))
    tables.collision_solid[NARROW_GAP_WALL] = 1
    set_block_nodebox(tables, NARROW_GAP_WALL, (0.4 - 1.8e-4, 0.0, 0.0), (1.0, 1.0, 1.0))
    return create_world(
        source_world=SourceWorld(voxels=voxels),
        world_shape=voxels.shape if world_shape is None else world_shape,
        num_worlds=1,
        exec_mode=exec_mode,
        auto_reset=False,
        render_width=8,
        render_height=8,
        material_tables=tables,
        movement=MovementConfig(player_half_width=HALF_WIDTH, player_height=1.8, eye_height=1.6, swept_collision=swept, **movement),
    )


def _overlaps_solid(environment) -> bool:
    # Host-side copy of the engine's 1e-4-margin overlap test (window == source here).
    pos = environment.player.pos[0].tolist()
    lo = (pos[0] - HALF_WIDTH, pos[1] - HALF_WIDTH, pos[2])
    hi = (pos[0] + HALF_WIDTH, pos[1] + HALF_WIDTH, pos[2] + 1.8)
    voxels = environment.world.voxels[0].cpu().numpy()
    tables = environment.material_tables
    for bx in range(math.floor(lo[0] + 1e-4), math.floor(hi[0] - 1e-4) + 1):
        for by in range(math.floor(lo[1] + 1e-4), math.floor(hi[1] - 1e-4) + 1):
            for bz in range(math.floor(lo[2] + 1e-4), math.floor(hi[2] - 1e-4) + 1):
                block = int(voxels[bx, by, bz])
                if not tables.collision_solid[block]:
                    continue
                cmin = (bx + tables.aabb_min[block][0], by + tables.aabb_min[block][1], bz + tables.aabb_min[block][2])
                cmax = (bx + tables.aabb_max[block][0], by + tables.aabb_max[block][1], bz + tables.aabb_max[block][2])
                if all(hi[a] > cmin[a] + 1e-4 and lo[a] < cmax[a] - 1e-4 for a in range(3)):
                    return True
    return False


def test_swept_auto_step_never_lifts_the_body_into_a_ceiling(exec_mode) -> None:
    # A lintel over the start cell leaves 2.0 of headroom; the slab step ahead
    # would leave 1.5 for a 1.8-tall body. The step must be refused.
    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[:, 4, 3] = BLOCK_STONE
    voxels[:, 5:, 1] = SLAB
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True, auto_step_height=0.6)
    try:
        _walk(environment, start_y=4.6, steps=40)
        assert float(environment.player.pos[0, 1]) == pytest.approx(5.0 - HALF_WIDTH, abs=1e-4)
        assert not _overlaps_solid(environment)
        assert int(environment.player.contact[0]) & ContactFlag.Y_BLOCKED
        assert not int(environment.player.contact[0]) & ContactFlag.STEPPED
    finally:
        environment.close()


def test_swept_auto_step_climbs_slab_stairs(exec_mode) -> None:
    voxels = np.zeros((16, 24, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[:, 6, 1] = SLAB
    voxels[:, 7:, 1] = BLOCK_STONE
    voxels[:, 8, 2] = SLAB
    voxels[:, 9:, 2] = BLOCK_STONE
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True, auto_step_height=0.6)
    try:
        set_player_position(environment, pos=(8.5, 3.5, 1.0), yaw=0.0)
        environment.player.on_ground.fill_(1)
        clear_actions(environment.episode.action)
        write_action(environment.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
        stepped = 0
        for _ in range(150):
            environment.step()
            stepped |= int(environment.player.contact[0]) & ContactFlag.STEPPED
            assert not _overlaps_solid(environment)
        assert stepped
        assert float(environment.player.pos[0, 2]) == pytest.approx(3.0, abs=1e-4)
        assert float(environment.player.pos[0, 1]) > 12.0
    finally:
        environment.close()


def test_an_embedded_body_can_back_out_but_not_push_through(exec_mode) -> None:
    environment = _make(exec_mode=exec_mode, swept=True)
    try:
        embedded_y = WALL_Y - HALF_WIDTH + 0.05
        _walk(environment, start_y=embedded_y, steps=60)
        assert float(environment.player.pos[0, 1]) == pytest.approx(embedded_y, abs=1e-4)
        assert int(environment.player.contact[0]) & ContactFlag.Y_BLOCKED

        _walk(environment, start_y=embedded_y, yaw=math.pi, steps=30)   # facing -y, out of the wall
        assert float(environment.player.pos[0, 1]) < embedded_y - 1.0
    finally:
        environment.close()


def test_a_body_a_hair_into_a_nodebox_moves_out_freely(exec_mode) -> None:
    # A nodebox face inside its cell (a slab top, a plate side) can hold a
    # body up to 1e-4 deep that the embedded-start test's margins miss; the
    # slab test then blocked every move, even straight out.
    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[3:6, 4:8, 1] = SLAB
    voxels[8, 4:8, 1] = PLATE
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True)
    try:
        hair = 5.0e-5
        beside_plate = 8.1 + HALF_WIDTH
        start = torch.tensor([[4.5, 5.5, 1.5 - hair], [beside_plate - hair, 5.5, 1.0],
                              [beside_plate - hair, 5.5, 1.0], [beside_plate, 5.5, 1.0]])
        direction = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-1.0, 1.0, 0.0]])
        free = environment.sweep_body(start, direction, torch.tensor([0.5, 3.0, 3.0, 3.0]), world_indices=[0] * 4)
        assert float(free[0]) == pytest.approx(0.5)   # up off the slab
        assert float(free[1]) == pytest.approx(3.0)   # away from the plate
        assert float(free[2]) == 0.0                  # deeper into it
        assert float(free[3]) == 0.0                  # flush, heading diagonally into it

        _walk(environment, start_y=5.5, x=beside_plate - hair, yaw=math.pi / 2, steps=30)
        assert float(environment.player.pos[0, 0]) > beside_plate + 1.0
    finally:
        environment.close()


def test_an_embedded_body_may_take_any_move_that_does_not_grow_its_overlap(exec_mode) -> None:
    # A body that starts inside a block may slide along it or leave it by any
    # move that does not grow the overlap, and nothing else. Earlier rules
    # pinned a diagonal exit through a side face, a move +x from a block's
    # centre, and a slide along a pillar the body was barely inside.
    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[8, 8, 1:4] = BLOCK_STONE
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True)
    try:
        side = [7.9, 8.1, 1.0]      # 0.1 into the low-x face, 0.3 into the low-y face
        centre = [8.5, 8.5, 1.0]
        flush = [8.0 - HALF_WIDTH, 8.5, 1.0]
        skin = [8.3, 8.0 - HALF_WIDTH + 0.05, 1.0]   # 0.05 into the low-y face, x within the block
        cases = [
            (side, [0.1, -1.0, 0.0], 2.0),     # out through the low-y face
            (side, [1.0, 0.1, 0.0], 0.0),      # deeper in
            (centre, [1.0, 0.0, 0.0], 2.0),    # any way out of the centre
            (centre, [-1.0, 0.0, 0.0], 2.0),
            (centre, [0.0, 1.0, 0.0], 2.0),
            (centre, [0.0, -1.0, 0.0], 2.0),
            (flush, [1.0, 0.3, 0.0], 0.0),     # flush, heading in at an angle
            (skin, [1.0, 0.0, 0.0], 2.0),      # along the face and off the end
            (skin, [1.0, -0.05, 0.0], 2.0),    # along it, drifting out
            (skin, [1.0, 0.05, 0.0], 0.0),     # along it, drifting in
        ]
        start = torch.tensor([case[0] for case in cases])
        direction = torch.tensor([case[1] for case in cases])
        free = environment.sweep_body(start, direction, torch.full((len(cases),), 2.0), world_indices=[0] * len(cases))
        assert free.tolist() == pytest.approx([case[2] for case in cases])

        _walk(environment, start_y=skin[1], x=skin[0], yaw=math.pi / 2, steps=20)
        assert float(environment.player.pos[0, 0]) > 9.0 + HALF_WIDTH
    finally:
        environment.close()


def test_an_embedded_body_slides_along_a_wall_across_its_block_seams(exec_mode) -> None:
    # A body 0.05 into a wall, spanning the seam between two of its blocks.
    # Judged block by block, a slide along the wall grew the next block's
    # overlap and so counted as deeper; the total overlap with the wall does
    # not change.
    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[4:12, 8, 1:4] = BLOCK_STONE
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True)
    try:
        seam = [8.0, 8.0 - HALF_WIDTH + 0.05, 1.0]
        start = torch.tensor([seam] * 5)
        direction = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, -0.05, 0.0],
                                  [1.0, 0.05, 0.0], [0.0, 1.0, 0.0]])
        free = environment.sweep_body(start, direction, torch.full((5,), 2.0), world_indices=[0] * 5)
        # Along the wall a sweep trades one block's overlap for the next only
        # until the body's first face crossing, 0.2 on in x, where the next
        # sweep judges again.
        drifting = 0.2 * math.hypot(1.0, 0.05)
        assert free.tolist() == pytest.approx([0.2, 0.2, drifting, 0.0, 0.0], abs=1e-4)

        for yaw, beyond in ((math.pi / 2, lambda x: x > 9.5), (-math.pi / 2, lambda x: x < 6.5)):
            _walk(environment, start_y=seam[1], x=seam[0], yaw=yaw, steps=24)
            assert beyond(float(environment.player.pos[0, 0])), float(environment.player.pos[0, 0])
            assert float(environment.player.pos[0, 1]) == pytest.approx(seam[1], abs=1e-4)
    finally:
        environment.close()


def test_a_trade_between_blocks_never_carries_a_body_deeper(exec_mode) -> None:
    # Block A at (8, 8) and block B at (9, 7) meet at an edge. A body inside
    # A and flush against B may trade A's overlap for B's along an axis, but
    # only up to its first face crossing: judged once at the start, leaving
    # A paid for any amount of entering B. Off the axes the trade also ends
    # where the total overlap would start to grow.
    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[8, 8, 1:4] = BLOCK_STONE
    voxels[9, 7, 1:4] = BLOCK_STONE
    voxels[4, 4, 1:4] = BLOCK_STONE
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True)
    try:
        in_a = [8.8, 8.1, 1.0]           # 0.3 into A, flush against B's -x face
        left_a = [9.2, 8.1, 1.0]         # left A; 0.1 into B's +y face
        lone = [4.0 - HALF_WIDTH, 4.5, 1.0]   # flush against a lone block, nothing to trade
        cases = [
            (in_a, [1.0, 0.0, 0.0], 0.4),    # trades up to leaving A
            (in_a, [1.0, -1.0, 0.0], 0.3 / math.sqrt(2.0)),  # off the axes: until the total would grow
            (left_a, [0.0, -1.0, 0.0], 0.0), # deeper into B
            (left_a, [0.0, 1.0, 0.0], 2.0),  # out of B
            (lone, [1.0, 0.0, 0.0], 0.0),    # into the lone block
            (lone, [-1.0, 0.0, 0.0], 2.0),   # away from it
        ]
        start = torch.tensor([case[0] for case in cases])
        direction = torch.tensor([case[1] for case in cases])
        free = environment.sweep_body(start, direction, torch.full((len(cases),), 2.0), world_indices=[0] * len(cases))
        assert free.tolist() == pytest.approx([case[2] for case in cases], abs=1e-4)
    finally:
        environment.close()


def test_a_body_in_a_wall_slides_along_it_anywhere_across_its_columns(exec_mode) -> None:
    # 0.2 into a wall and moving straight down or up, the body trades its
    # bottom row's overlap for its top row's: the total stays constant, so
    # the move runs to the first face crossing (0.7 down, 0.1 up). The
    # cells' rates cancel exactly, but their float32 sum left a remainder
    # that pinned the body at some positions along the wall.
    voxels = np.zeros((16, 16, 10), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[4:12, 8, 1:5] = BLOCK_STONE
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True)
    try:
        xs = np.linspace(5.25, 6.75, 301)
        start = torch.tensor([[x, 9.0, 2.9] for x in xs], dtype=torch.float32)
        for direction, free_distance in (([0.0, 0.0, -1.0], 0.7), ([0.0, 0.0, 1.0], 0.1)):
            free = environment.sweep_body(start, torch.tensor([direction] * len(xs)),
                                          torch.full((len(xs),), 2.0), world_indices=[0] * len(xs))
            assert free.tolist() == pytest.approx([free_distance] * len(xs), abs=1e-4)
    finally:
        environment.close()


def test_a_body_in_a_wall_slides_past_its_column_seams_from_any_position(exec_mode) -> None:
    # Feet at 4.2 put the box's -x face at 4.2 - 0.2, which float32 leaves a
    # hair short of the seam at 4: the box still overlaps column 3 by 2e-7.
    # That column was judged left while column 4 was judged still being
    # entered, so the body could not move along the wall at all, and a chain
    # of sweeps from 3.5 stopped there for good.
    voxels = np.zeros((16, 16, 12), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[2:14, 8, 1:11] = BLOCK_STONE
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True)
    try:
        xs = [4.2, 5.2, 6.2, 7.2, 8.2, 9.2]
        start = torch.tensor([[x, y, 2.9] for x in xs for y in (8.5, 8.85, 9.0)], dtype=torch.float32)
        for direction, free_distance in (([1.0, 0.0, 0.0], 0.6), ([-1.0, 0.0, 0.0], 0.4)):
            free = environment.sweep_body(start, torch.tensor([direction] * len(start)),
                                          torch.full((len(start),), 2.0), world_indices=[0] * len(start))
            assert free.tolist() == pytest.approx([free_distance] * len(start), abs=1e-4)
        feet = torch.tensor([[3.5, 9.0, 2.9]], dtype=torch.float32)
        for _ in range(40):
            free = environment.sweep_body(feet, torch.tensor([[1.0, 0.0, 0.0]]), torch.full((1,), 0.25),
                                          world_indices=[0])
            feet[0, 0] += float(free[0])
        assert float(feet[0, 0]) > 10.0
        # The box top a few float32 steps above the row seam at z = 5 inside
        # the wall: past the face tie but inside the cell range's old 1e-4
        # margin, which skipped the row being left and pinned the body
        # moving down.
        z = [np.float32(3.2)]
        for _ in range(59):
            z.append(np.nextafter(z[-1], np.float32(4.0)))
        start = torch.tensor([[6.0, 9.0, float(value)] for value in z], dtype=torch.float32)
        free = environment.sweep_body(start, torch.tensor([[0.0, 0.0, -1.0]] * len(z)),
                                      torch.full((len(z),), 0.5), world_indices=[0] * len(z))
        assert bool((free > 0.0).all()), f"{int((free <= 0.0).sum())} of {len(z)} starts stopped dead"
        # The same at the seams x = 3 and z = 3, the trailing face 1.3e-6 to
        # 1.9e-6 past them. The cell being left took its "already left" tie
        # from its far face, wider below 4 than the tie its neighbour used to
        # judge that face level, and a face between the two pinned the body.
        for column, axis, feet_at_seam in ((0, [-1.0, 0.0, 0.0], 2.8), (2, [0.0, 0.0, -1.0], 1.2)):
            values = [np.float32(feet_at_seam)]
            for _ in range(59):
                values.append(np.nextafter(values[-1], np.float32(10.0)))
            start = torch.tensor([[2.8, 9.0, 4.9] if column == 0 else [6.0, 9.0, 1.2]] * len(values),
                                 dtype=torch.float32)
            start[:, column] = torch.tensor(np.array(values))
            free = environment.sweep_body(start, torch.tensor([axis] * len(values)),
                                          torch.full((len(values),), 0.15), world_indices=[0] * len(values))
            assert bool((free > 0.0).all()), f"{int((free <= 0.0).sum())} of {len(values)} starts stopped dead"
    finally:
        environment.close()


def test_a_body_a_hair_into_a_floor_or_wall_slides_along_it_past_block_seams(exec_mode) -> None:
    # A body 5e-5 into the floor, or into a wall's side, is a legal pose (the
    # overlap test's margin is 1e-4). Moving along that surface while drifting
    # out of it, the move stopped at the next block seam ahead: the floor or
    # wall cell beyond the seam was judged entered.
    voxels = np.zeros((16, 16, 12), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[2:14, 8, 1:11] = BLOCK_STONE
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True)
    try:
        hair = 5.0e-5
        start = torch.tensor([[8.79, 5.5, 1.0 - hair], [8.79, 8.0 - HALF_WIDTH + hair, 1.0]])
        direction = torch.tensor([[1.0, 0.0, 1.0e-3], [1.0, -1.0e-3, 0.0]])
        free = environment.sweep_body(start, direction, torch.full((2,), 1.0), world_indices=[0, 0])
        assert free.tolist() == pytest.approx([1.0, 1.0])
    finally:
        environment.close()


def test_a_shallow_overlap_lets_a_body_past_a_lip_and_over_a_post_it_clips(exec_mode) -> None:
    # A floor cell the body sits 5e-5 into, holding a lip at its far side, and a
    # post whose top edge the body clips by 2e-6 and 1e-4. Both cells were
    # judged like any other because the move rises out of them: the lip
    # blocked as a cell ahead and then, flush, as growth (sweeps of 0.7, 0,
    # 0, ...), and pushing into the post's side counted as growth though the
    # body stays within 1e-4 of its top.
    voxels = np.zeros((16, 16, 10), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[9, :, 0] = LIP
    voxels[10, :, 0] = BLOCK_AIR
    voxels[6, 10, 1:6] = POST
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True)
    try:
        feet = torch.tensor([[9.0, 8.5, 1.0 - 5.0e-5]])
        for _ in range(4):
            free = environment.sweep_body(feet, torch.tensor([[1.0, 0.0, 1.0e-6]]), torch.full((1,), 1.0),
                                          world_indices=[0])
            feet[0, 0] += float(free[0])
        assert float(feet[0, 0]) == pytest.approx(13.0, abs=1e-3)
        free = environment.sweep_body(torch.tensor([[6.100002, 10.5, 5.999901]]), torch.tensor([[1.0, 0.0, 1.0]]),
                                      torch.full((1,), 0.3), world_indices=[0])
        assert float(free[0]) == pytest.approx(0.3)
    finally:
        environment.close()


def test_leaving_a_shallow_overlap_never_carries_a_body_into_another_face(exec_mode) -> None:
    # A body 9e-5 into a wall's side (a legal pose) moves away from the wall
    # while heading down into the floor or sideways into a 0.1-tall curb. The
    # wall overlap it gives up along x paid for growth along z or y, so the
    # body ended 3.6e-4 into the floor, or up to 1.3e-3 into the curb.
    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[7, 4:13, 1:4] = BLOCK_STONE
    voxels[8:12, 9, 1] = CURB
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True)
    try:
        feet_x = 8.2 - 9.0e-5
        start = torch.tensor([[feet_x, 8.5, 1.0], [feet_x, 8.8, 1.0], [feet_x, 8.8, 1.0]])
        direction = torch.tensor([[1.0, 0.0, -4.0], [1.0, 3.0, 0.0], [1.0, 15.0, 0.0]])
        free = environment.sweep_body(start, direction, torch.full((3,), 0.5), world_indices=[0, 0, 0])
        end = start + free[:, None].cpu() * (direction / direction.norm(dim=1, keepdim=True))
        into_floor = 1.0 - float(end[0, 2])
        into_curb = [float(end[row, 1]) + HALF_WIDTH - 9.0 for row in (1, 2)]
        assert max([into_floor] + into_curb) <= 1.0e-4, (into_floor, into_curb)
    finally:
        environment.close()


def test_a_body_squeezed_in_a_narrow_gap_never_ends_past_the_margin(exec_mode) -> None:
    # The gap between two walls is 1.8e-4 narrower than the body, which sits
    # 9e-5 into each (legal: the margin is 1e-4). Moving towards one wall
    # handed it the other wall's share, so the body ended 1.8e-4 into it.
    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[7, 2:14, 1:4] = BLOCK_STONE
    voxels[8, 2:14, 1:4] = NARROW_GAP_WALL
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True)
    try:
        feet_x = 8.2 - 9.0e-5
        start = torch.tensor([[feet_x, 8.5, 1.0], [feet_x, 8.5, 1.0]])
        direction = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.3, 0.0]])
        free = environment.sweep_body(start, direction, torch.full((2,), 0.5), world_indices=[0, 0])
        end_x = start[:, 0] + free.cpu() * (direction[:, 0] / direction.norm(dim=1))
        into_wall = end_x + HALF_WIDTH - (8.4 - 1.8e-4)
        assert float(into_wall.max()) <= 1.0e-4 + 1.0e-6, into_wall.tolist()
        # Sweep after sweep: the first stops at the margin, and float32 leaves
        # the block a hair past it, which the next sweep's credit ignored.
        feet = torch.tensor([[feet_x, 8.5, 1.0]])
        for _ in range(5):
            free = environment.sweep_body(feet, torch.tensor([[1.0, 0.0, 0.0]]), torch.full((1,), 0.1),
                                          world_indices=[0])
            feet[0, 0] += float(free[0])
        assert float(feet[0, 0]) + HALF_WIDTH - (8.4 - 1.8e-4) <= 1.0e-4 + 1.0e-6, float(feet[0, 0])
    finally:
        environment.close()


def test_a_trade_stops_where_the_overlap_stops_shrinking_for_any_small_tilt(exec_mode) -> None:
    # A body in the corner of two walls slides out along the diagonal,
    # trading one wall's overlap for the other's. The total overlap shrinks
    # and then grows, so the move stops at that turning point. Tilting the
    # move a hair up or down hardly moves the turning point, but leaves the
    # growth quadratic's leading coefficient tiny and nonzero (the vertical
    # rates of the top and bottom rows no longer cancel). Its float32 root
    # then cancelled: the move stopped at once, or ran past the point.
    voxels = np.zeros((16, 16, 12), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[4:12, 8, 1:5] = BLOCK_STONE
    voxels[8, 4:9, 1:5] = BLOCK_STONE
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True)
    try:
        tilts = [0.0, -1e-3, -1e-4, -1e-5, -1e-6, -3e-7, 1e-6, 1e-5, 1e-4]
        directions = torch.tensor([[0.67, -0.62, tilt] for tilt in tilts])
        directions = directions / directions.norm(dim=1, keepdim=True)
        start = torch.tensor([[8.074288, 8.151044, 3.5]] * len(tilts))
        for _ in range(10):
            free = environment.sweep_body(start, directions, torch.full((len(tilts),), 0.5),
                                          world_indices=[0] * len(tilts))
            # Level, the total overlap is smallest 0.0496 along the move.
            assert free.tolist() == pytest.approx([0.0496] * len(tilts), abs=2e-4)
    finally:
        environment.close()


@pytest.mark.parametrize("swept", [False, True], ids=["legacy", "swept"])
def test_a_body_lands_on_the_slab_under_it_not_on_a_plate_beside_it(exec_mode, swept) -> None:
    # The body spans cells y=5 and y=6; y=6 holds a slab (top 1.5) and y=5 a
    # plate along x in [8.0, 8.1] (top 1.6) that the body, at x in
    # [8.3, 8.7], is not over. Landing used to take the plate's top.
    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[8, 5, 1] = PLATE
    voxels[8, 6, 1] = SLAB
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=swept)
    try:
        if swept:
            # Sunk into the slab: the resolve snaps the body up onto it.
            set_player_position(environment, pos=(8.5, 5.9, 1.2), yaw=0.0)
            environment.step()
            assert float(environment.player.pos[0, 2]) == pytest.approx(1.5, abs=1e-4)
        set_player_position(environment, pos=(8.5, 5.9, 3.0), yaw=0.0)
        heights = []
        for _ in range(90):
            environment.step()
            heights.append(float(environment.player.pos[0, 2]))
        assert heights[-30:] == pytest.approx([1.5] * 30, abs=1e-4)
        assert not _overlaps_solid(environment)
    finally:
        environment.close()


@pytest.mark.parametrize("swept", [False, True], ids=["legacy", "swept"])
def test_auto_step_climbs_onto_the_step_ahead_not_a_plate_beside_the_path(exec_mode, swept) -> None:
    # Walking +y at x=8.5 past a plate in cell (8, 6) that the body never
    # touches, onto a slab road at y >= 7. The step search counted the
    # plate's top (1.6) as a step and lifted the body above the slab.
    voxels = np.zeros((16, 24, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[8, 6, 1] = PLATE
    voxels[:, 7:, 1] = SLAB
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=swept, auto_step_height=0.6)
    try:
        set_player_position(environment, pos=(8.5, 4.5, 1.0), yaw=0.0)
        environment.player.on_ground.fill_(1)
        clear_actions(environment.episode.action)
        write_action(environment.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
        highest = 0.0
        for _ in range(90):
            environment.step()
            highest = max(highest, float(environment.player.pos[0, 2]))
        assert highest == pytest.approx(1.5, abs=1e-4)
        assert float(environment.player.pos[0, 1]) > 9.0
        assert float(environment.player.pos[0, 2]) == pytest.approx(1.5, abs=1e-4)
    finally:
        environment.close()


@pytest.mark.parametrize("swept", [False, True], ids=["legacy", "swept"])
def test_auto_step_finds_a_step_whose_top_is_in_the_next_cell_up(exec_mode, swept) -> None:
    # Standing on a slab (z=1.5) with a one-block step height, the next step
    # is a slab on a block: its top, 2.5, lies in cell z=2. Only the foot
    # cell (z=1) was searched, so the body stopped at the block's edge.
    voxels = np.zeros((16, 24, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[:, 3:7, 1] = SLAB
    voxels[:, 7:, 1] = BLOCK_STONE
    voxels[:, 7:, 2] = SLAB
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=swept, auto_step_height=1.0)
    try:
        set_player_position(environment, pos=(8.5, 4.5, 1.5), yaw=0.0)
        environment.player.on_ground.fill_(1)
        clear_actions(environment.episode.action)
        write_action(environment.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
        for _ in range(90):
            environment.step()
            assert not _overlaps_solid(environment)
        assert float(environment.player.pos[0, 2]) == pytest.approx(2.5, abs=1e-4)
        assert float(environment.player.pos[0, 1]) > 9.0
    finally:
        environment.close()


def _walk_forward(environment, pos: tuple[float, float, float], steps: int = 90) -> tuple[list[float], list[float]]:
    set_player_position(environment, pos=pos, yaw=0.0)
    environment.player.on_ground.fill_(1)
    clear_actions(environment.episode.action)
    write_action(environment.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
    heights, ys = [], []
    for _ in range(steps):
        environment.step()
        heights.append(float(environment.player.pos[0, 2]))
        ys.append(float(environment.player.pos[0, 1]))
    return heights, ys


@pytest.mark.parametrize("swept", [False, True], ids=["legacy", "swept"])
def test_support_by_cell_keeps_the_rule_recorded_benchmarks_used(exec_mode, swept) -> None:
    # MovementConfig.nodebox_support_by_cell brings back the rule the three
    # tests above replaced, for benchmarks whose trajectories were recorded
    # with it: any solid cell in the foot layer supports the body at its
    # nodebox's top, and the step search reads the foot level only.

    # Walking past the plate beside the path lifts the body onto its top.
    voxels = np.zeros((16, 24, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[8, 6, 1] = PLATE
    voxels[:, 7:, 1] = SLAB
    environment = _make_with_nodeboxes(
        voxels, exec_mode=exec_mode, swept=swept, auto_step_height=0.6, nodebox_support_by_cell=True,
    )
    try:
        heights, ys = _walk_forward(environment, (8.5, 4.5, 1.0))
        assert max(heights) == pytest.approx(1.6, abs=1e-4)
        assert ys[-1] > 9.0 and heights[-1] == pytest.approx(1.5, abs=1e-4)
    finally:
        environment.close()

    # A slab on a block, one block up from a slab, is not found as a step: the
    # body stops at the block's edge.
    voxels = np.zeros((16, 24, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[:, 3:7, 1] = SLAB
    voxels[:, 7:, 1] = BLOCK_STONE
    voxels[:, 7:, 2] = SLAB
    environment = _make_with_nodeboxes(
        voxels, exec_mode=exec_mode, swept=swept, auto_step_height=1.0, nodebox_support_by_cell=True,
    )
    try:
        heights, ys = _walk_forward(environment, (8.5, 4.5, 1.5))
        assert heights[-1] == pytest.approx(1.5, abs=1e-4)
        assert ys[-1] == pytest.approx(7.0 - HALF_WIDTH, abs=0.06)
    finally:
        environment.close()

    # Landing on the slab beside the plate: the legacy resolve takes the
    # plate's top, so the body never settles (snapped to 1.6, it falls back
    # into the slab and is snapped up again). The swept resolve lands by its
    # sweep and settles on the slab.
    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[8, 5, 1] = PLATE
    voxels[8, 6, 1] = SLAB
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=swept, nodebox_support_by_cell=True)
    try:
        set_player_position(environment, pos=(8.5, 5.9, 3.0), yaw=0.0)
        heights = []
        for _ in range(90):
            environment.step()
            heights.append(float(environment.player.pos[0, 2]))
        if swept:
            assert heights[-30:] == pytest.approx([1.5] * 30, abs=1e-4)
        else:
            assert max(heights[-30:]) == pytest.approx(1.6, abs=1e-4)
            assert min(heights[-30:]) < 1.51
    finally:
        environment.close()


def test_contact_flags_start_clear_after_reset(exec_mode) -> None:
    environment = _make(exec_mode=exec_mode, swept=True)
    try:
        _walk(environment, start_y=4.5, steps=120)
        assert int(environment.player.contact[0]) & ContactFlag.Y_BLOCKED
        environment.episode.reset[0] = 1
        environment.reset_requested_worlds()
        environment.episode.reset.zero_()
        assert int(environment.player.contact[0]) == 0
    finally:
        environment.close()


def test_sweep_body_takes_global_coordinates_on_a_sliding_world(exec_mode) -> None:
    voxels = np.zeros((256, 256, 12), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[140:160, 100, 1:4] = BLOCK_STONE
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True, world_shape=(64, 64, 12))
    try:
        set_player_position(environment, pos=(150.5, 95.5, 1.0), yaw=0.0)
        assert int(environment.sliding.window_origin_x[0]) != 0
        free = environment.sweep_body(
            torch.tensor([[150.5, 95.5, 1.0], [150.5, 95.5, 1.0]]),
            torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]),
            torch.tensor([10.0, 3.0]),
            world_indices=[0, 0],
        )
        assert float(free[0]) == pytest.approx(100 - HALF_WIDTH - 95.5, abs=1e-4)
        assert float(free[1]) == pytest.approx(3.0)
        with pytest.raises(ValueError, match="non-zero"):
            environment.sweep_body(torch.tensor([[150.5, 95.5, 1.0]]), torch.zeros(1, 3), 2.0, world_indices=[0])
    finally:
        environment.close()


def test_a_body_sunk_into_the_floor_is_snapped_up_and_walks_on(exec_mode) -> None:
    environment = _make(exec_mode=exec_mode, swept=True)
    try:
        set_player_position(environment, pos=(8.5, 4.5, 0.9), yaw=0.0)
        clear_actions(environment.episode.action)
        write_action(environment.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
        for _ in range(20):
            environment.step()
        assert float(environment.player.pos[0, 2]) == pytest.approx(1.0, abs=1e-4)
        assert float(environment.player.pos[0, 1]) > 5.5
    finally:
        environment.close()


@pytest.mark.parametrize(("offset", "lifted"), [(-HALF_WIDTH + 0.02, False), (0.3, True)],
                         ids=["clipping_its_side", "standing_in_it"])
def test_only_a_body_standing_in_a_step_is_snapped_onto_it(exec_mode, offset, lifted) -> None:
    # The floor-sink snap lifts a body sunk into the ground onto the top
    # of what it is sunk into. A body standing on the floor that clips the
    # side of a one-block step is beside the step, not in it: it used to be
    # lifted a full block onto the step. With the block under its centre
    # (one placed at its feet) it is still lifted.
    voxels = np.zeros((24, 24, 12), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[2:20, 12, 1] = BLOCK_STONE
    movement = MovementConfig(player_half_width=HALF_WIDTH, player_height=1.8, eye_height=1.6, move_speed=5.0,
                              swept_collision=True)
    environment = create_world(source_world=SourceWorld(voxels=voxels), world_shape=voxels.shape, num_worlds=1,
                               exec_mode=exec_mode, auto_reset=False, render_width=8, render_height=8,
                               movement=movement)
    try:
        set_player_position(environment, pos=(8.5, 12.0 + offset, 1.0), yaw=0.0)
        environment.player.on_ground.fill_(1)
        clear_actions(environment.episode.action)
        environment.step()
        assert float(environment.player.pos[0, 2]) == pytest.approx(2.0 if lifted else 1.0, abs=1e-4)
        if not lifted:
            # It walks away from the step under the wall rules.
            write_action(environment.episode.action, 0, ActionStep(locomotion=LocomotionAction.BACKWARD))
            for _ in range(5):
                environment.step()
            assert float(environment.player.pos[0, 1]) < 12.0 - HALF_WIDTH - 0.1
            assert float(environment.player.pos[0, 2]) == pytest.approx(1.0, abs=1e-4)
    finally:
        environment.close()


def test_a_body_on_slabs_clipping_a_full_block_stays_on_the_slabs(exec_mode) -> None:
    # On a floor of bottom slabs the feet are at the middle of the layer a
    # full block beside them fills, so a body clipping that block's side had
    # its feet "inside" it and was lifted half a block onto it.
    voxels = np.zeros((24, 24, 12), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[:, :12, 1] = SLAB
    voxels[2:20, 12, 1] = BLOCK_STONE
    environment = _make_with_nodeboxes(voxels, exec_mode=exec_mode, swept=True)
    try:
        set_player_position(environment, pos=(8.5, 12.0 - HALF_WIDTH + 0.02, 1.5), yaw=0.0)
        environment.player.on_ground.fill_(1)
        clear_actions(environment.episode.action)
        environment.step()
        assert float(environment.player.pos[0, 2]) == pytest.approx(1.5, abs=1e-4)
    finally:
        environment.close()


@pytest.mark.parametrize("swept", [False, True], ids=["legacy", "swept"])
def test_batched_queries_and_contact_flags_follow_selected_worlds(exec_mode, swept) -> None:
    environment = _make(exec_mode=exec_mode, swept=swept, num_worlds=3)
    try:
        set_player_position(
            environment,
            pos=[[8.5, 9.8, 1.0], [8.5, 4.5, 1.0], [8.5, 7.5, 1.0]],
            yaw=[0.0, 0.0, math.pi],
        )
        environment.player.on_ground.fill_(1)
        environment.episode.action[:, int(ActionChannel.LOCOMOTION)] = int(LocomotionAction.FORWARD)
        environment.step()
        contacts = environment.player.contact.cpu().tolist()
        assert contacts[0] & ContactFlag.Y_BLOCKED
        assert not contacts[1] & ContactFlag.Y_BLOCKED
        assert not contacts[2] & ContactFlag.Y_BLOCKED

        # Repeated, out-of-order slots exercise the query's world addressing,
        # rather than assuming query i always belongs to world i.
        slots = [2, 0, 1, 2]
        starts = read_player_pose(environment, world_indices=slots).pos
        free = environment.sweep_body(starts, [[0.0, 1.0, 0.0]] * 4, 20.0, world_indices=slots)
        torch.testing.assert_close(free, WALL_Y - HALF_WIDTH - starts[:, 1], atol=1e-4, rtol=0)
        empty = environment.sweep_body([], [], [], world_indices=[])
        assert empty.shape == (0,)
        assert empty.device == environment.player.pos.device

        # Contact state is rewritten each tick: backing away drops the bump.
        environment.episode.action.zero_()
        write_action(environment.episode.action, 0, ActionStep(locomotion=LocomotionAction.BACKWARD))
        environment.step()
        assert not int(environment.player.contact[0]) & ContactFlag.Y_BLOCKED
        environment.render()
        assert torch.count_nonzero(environment.frame.rgba) > 0

        # Public selective reset clears the chosen slot without touching peers.
        write_action(environment.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
        for _ in range(4):
            environment.step()
        assert int(environment.player.contact[0]) & ContactFlag.Y_BLOCKED
        peer_contacts = environment.player.contact[1:].clone()
        peer_positions = environment.player.pos[1:].clone()
        environment.reset([0])
        assert int(environment.player.contact[0]) == 0
        assert torch.equal(environment.player.contact[1:], peer_contacts)
        assert torch.equal(environment.player.pos[1:], peer_positions)
    finally:
        environment.close()


def test_sweep_body_rejects_invalid_ranges_before_launching_a_query(exec_mode) -> None:
    environment = _make(exec_mode=exec_mode, swept=True)
    try:
        _walk(environment, start_y=4.5)
        start = read_player_pose(environment).pos
        for distance in (-1.0, math.nan, math.inf):
            with pytest.raises(ValueError, match="finite and non-negative"):
                environment.sweep_body(start, [[0.0, 1.0, 0.0]], distance)
        for direction in ([math.nan, 1.0, 0.0], [math.inf, 1.0, 0.0]):
            with pytest.raises(ValueError, match="finite and non-zero"):
                environment.sweep_body(start, [direction], 2.0)
        for bad in (math.nan, math.inf):
            with pytest.raises(ValueError, match="start must be finite"):
                environment.sweep_body([[8.5, bad, 1.0]], [[0.0, 1.0, 0.0]], 2.0)
        free = environment.sweep_body(start, [[0.0, 1.0, 0.0]], 0.0)
        assert torch.equal(free, torch.zeros_like(free))
    finally:
        environment.close()
