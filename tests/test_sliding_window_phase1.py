#!/usr/bin/env python3
from __future__ import annotations

# Sliding-window integration tests.
#
# This is the core engine regression lane for shift planning, refill, page-ring
# mapping, and persistent-edit behavior.
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

wp = pytest.importorskip("warp")

import warpcraft.engine.runtime_api as engine
from warpcraft.engine.kernel_components import PersistentEditOverlay
from warpcraft.engine.persistent_edit_kernels import lookup_persistent_edit, record_persistent_edit
import warpcraft.engine.window_refill as window_refill_module
from warpcraft.engine.constants import BLOCK_AIR, BLOCK_DOOR, BLOCK_PUSH_BLOCK, WORLD_X, WORLD_Y, WORLD_Z
from warpcraft.engine.source_world import SourceWorld
from warpcraft.engine.grid_access import get_block_by_window_coords, set_block_by_window_coords
from warpcraft.engine.grid_types import (
    grid_coord,
    grid_shape,
    window_voxel_view,
)
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_xy_to_physical_xy
from warpcraft.env.escape_room import build_escape_room_spec, create_escape_room
from warpcraft.utils.action_tensor_contract import ActionStep, LocomotionAction, clear_actions, clear_resets, write_action


class TestWorld(engine.Environment):
    __test__ = False

    convert_action = engine.default_convert_action
    fill_worlds_from_source = engine.fill_worlds_from_source
    invalidate_render = engine.invalidate_render
    collect_pending_reset_world_indices = engine.collect_pending_reset_world_indices
    prepare_source_backed_worlds_for_reset = engine.prepare_source_backed_worlds_for_reset
    render_overlay = engine.render_overlay_noop
    reset_requested_worlds = engine.reset_requested_worlds
    source_render_policy = engine.default_source_render_policy
    read_window_origin_for = engine.read_window_origin_for
    read_window_origin_xy_for = engine.read_window_origin_xy_for
    write_action = engine.write_action

    def __init__(self, **world_kwargs) -> None:
        # Normalize source_world into a SourceWorld if given as a bare array,
        # or synthesize a default empty source world when none is provided.
        source_world = world_kwargs.get("source_world")
        origin_x = int(world_kwargs.pop("source_origin_x", 0))
        origin_y = int(world_kwargs.pop("source_origin_y", 0))
        origin_z = int(world_kwargs.pop("source_origin_z", 0))
        if source_world is None:
            shape = world_kwargs.get("world_shape", (WORLD_X, WORLD_Y, WORLD_Z))
            world_kwargs["source_world"] = SourceWorld(
                voxels=np.zeros(shape, dtype=np.uint8),
                origin_x=origin_x,
                origin_y=origin_y,
                origin_z=origin_z,
            )
        elif not isinstance(source_world, SourceWorld):
            world_kwargs["source_world"] = SourceWorld(
                voxels=np.asarray(source_world, dtype=np.uint8, order="C"),
                origin_x=origin_x,
                origin_y=origin_y,
                origin_z=origin_z,
            )
        engine.initialize_runtime(self, **world_kwargs)
        from warpcraft.engine.system_list import System

        self.systems = [
            System(name="step", launch=_test_world_launch_step),
        ]
        engine.prime_initial_reset(self)

    step_kernel_inputs = engine.build_basic_step_inputs
    reset_pending_worlds = engine.reset_basic_worlds
    after_window_refill = engine.after_window_refill_noop


def _test_world_launch_step(world) -> None:
    wp.launch(
        world.step_kernel,
        dim=world.num_worlds,
        inputs=world.step_kernel_inputs(),
        device=world.device,
    )


@wp.kernel
def copy_window_view_kernel(
    voxels: wp.array4d(dtype=wp.uint8),
    sliding_enabled: wp.array(dtype=wp.int32),
    ring_base_px: wp.array(dtype=wp.int32),
    ring_base_py: wp.array(dtype=wp.int32),
    out: wp.array3d(dtype=wp.uint8),
    world_x: int,
    world_y: int,
    world_z: int,
    page_size_xy: int,
) -> None:
    x, y, z = wp.tid()
    window = window_voxel_view(voxels, sliding_enabled, ring_base_px, ring_base_py)
    shape = grid_shape(world_x, world_y, world_z)
    out[x, y, z] = wp.uint8(
        get_block_by_window_coords(
            window,
            0,
            grid_coord(x, y, z),
            shape,
        )
    )


@wp.kernel
def write_window_value_kernel(
    voxels: wp.array4d(dtype=wp.uint8),
    sliding_enabled: wp.array(dtype=wp.int32),
    ring_base_px: wp.array(dtype=wp.int32),
    ring_base_py: wp.array(dtype=wp.int32),
    value: int,
    local_x: int,
    local_y: int,
    local_z: int,
    world_x: int,
    world_y: int,
    world_z: int,
    page_size_xy: int,
) -> None:
    window = window_voxel_view(voxels, sliding_enabled, ring_base_px, ring_base_py)
    shape = grid_shape(world_x, world_y, world_z)
    set_block_by_window_coords(
        window,
        0,
        grid_coord(local_x, local_y, local_z),
        shape,
        value,
    )


@wp.kernel
def append_persistent_edit_kernel(
    edits: PersistentEditOverlay,
    source_local_x: int,
    source_local_y: int,
    source_local_z: int,
    block: int,
    placed: int,
) -> None:
    record_persistent_edit(
        edits,
        0,
        source_local_x,
        source_local_y,
        source_local_z,
        block,
        placed,
    )


@wp.kernel
def lookup_persistent_edit_kernel(
    edits: PersistentEditOverlay,
    source_local_x: int,
    source_local_y: int,
    source_local_z: int,
    out_found: wp.array(dtype=wp.int32),
    out_value: wp.array(dtype=wp.int32),
) -> None:
    lookup = lookup_persistent_edit(edits, 0, source_local_x, source_local_y, source_local_z)
    out_found[0] = lookup.found
    if lookup.found != 0:
        out_value[0] = int(edits.value[0, lookup.index])
    else:
        out_value[0] = -1


def copy_logical_window(environment) -> np.ndarray:
    world_shape = tuple(int(v) for v in environment.window_shape)
    out = torch.zeros(world_shape, dtype=torch.uint8, device=environment.torch_device)
    wp.launch(
        copy_window_view_kernel,
        dim=world_shape,
        inputs=[
            environment.bindings.world.voxels,
            environment.bindings.sliding.sliding_enabled,
            environment.bindings.sliding.ring_base_px,
            environment.bindings.sliding.ring_base_py,
            wp.from_torch(out, dtype=wp.uint8),
            world_shape[0],
            world_shape[1],
            world_shape[2],
            WINDOW_PAGE_SIZE_XY,
        ],
        device=environment.device,
    )
    return out.cpu().numpy()


def configure_idle_step(environment) -> None:
    clear_actions(environment.episode.action)
    clear_resets(environment.episode.reset)
    environment.player.vel[0].zero_()


def persistent_edit_hash_slot_py(source_local_x: int, source_local_y: int, source_local_z: int, hash_capacity: int) -> int:
    mixed = source_local_x * 73856093
    mixed ^= source_local_y * 19349663
    mixed ^= source_local_z * 83492791
    return mixed % hash_capacity if hash_capacity > 0 else 0


def seed_persistent_edit(
    environment,
    *,
    edit_index: int,
    source_local_x: int,
    source_local_y: int,
    source_local_z: int,
    block: int,
    placed: int,
) -> None:
    environment.world.edit_source_x[0, edit_index] = source_local_x
    environment.world.edit_source_y[0, edit_index] = source_local_y
    environment.world.edit_source_z[0, edit_index] = source_local_z
    environment.world.edit_value[0, edit_index] = block
    environment.world.edit_placed[0, edit_index] = placed

    hash_capacity = int(environment.edit_hash_capacity)
    slot = persistent_edit_hash_slot_py(source_local_x, source_local_y, source_local_z, hash_capacity)
    while int(environment.world.edit_hash_slot[0, slot].item()) >= 0:
        slot = (slot + 1) % hash_capacity
    environment.world.edit_hash_slot[0, slot] = edit_index


def shift_window_right_one_page(environment) -> None:
    configure_idle_step(environment)
    environment.player.pos[0] = environment.player.pos[0].new_tensor([34.25, 32.0, 8.0])
    environment.step()


def shift_window_left_one_page(environment) -> None:
    configure_idle_step(environment)
    environment.player.pos[0] = environment.player.pos[0].new_tensor([29.75, 32.0, 8.0])
    environment.step()


def build_centered_escape_room_source() -> tuple[SourceWorld, object]:
    spec = build_escape_room_spec()
    source_shape = (
        spec.world.voxels.shape[0] + WINDOW_PAGE_SIZE_XY * 2,
        spec.world.voxels.shape[1],
        spec.world.voxels.shape[2],
    )
    source_world = np.zeros(source_shape, dtype=np.uint8)
    x_offset = (source_shape[0] - spec.world.voxels.shape[0]) // 2
    source_world[x_offset : x_offset + spec.world.voxels.shape[0], :, :] = spec.world.voxels
    return SourceWorld(voxels=source_world), spec


def _escape_room_doors_state(environment):
    return None


def test_environment_runtime_allocates_sliding_window_metadata() -> None:
    environment = TestWorld(num_worlds=3, auto_reset=False, exec_mode=0, world_shape=(24, 20, 16))

    assert tuple(int(v) for v in environment.sliding.sliding_enabled.shape) == (3,)
    assert tuple(int(v) for v in environment.sliding.window_origin_x.shape) == (3,)
    assert tuple(int(v) for v in environment.sliding.window_origin_y.shape) == (3,)
    assert tuple(int(v) for v in environment.sliding.ring_base_px.shape) == (3,)
    assert tuple(int(v) for v in environment.sliding.ring_base_py.shape) == (3,)
    assert tuple(int(v) for v in environment.sliding.pending_shift_dx_page.shape) == (3,)
    assert tuple(int(v) for v in environment.sliding.pending_shift_dy_page.shape) == (3,)
    assert environment.sliding.sliding_enabled.tolist() == [0, 0, 0]
    assert environment.sliding.window_origin_x.tolist() == [0, 0, 0]
    assert environment.sliding.window_origin_y.tolist() == [0, 0, 0]
    assert environment.sliding.ring_base_px.tolist() == [0, 0, 0]
    assert environment.sliding.ring_base_py.tolist() == [0, 0, 0]
    assert environment.sliding.pending_shift_dx_page.tolist() == [0, 0, 0]
    assert environment.sliding.pending_shift_dy_page.tolist() == [0, 0, 0]


def test_source_world_origin_seeds_sliding_metadata() -> None:
    source_world = np.zeros((16, 12, 8), dtype=np.uint8)
    environment = TestWorld(
        num_worlds=2,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        source_origin_x=37,
        source_origin_y=-11,
        source_origin_z=9,
    )

    assert environment.window_origin_z == 9
    assert environment.read_window_origin_for(0) == (37, -11, 9)
    assert environment.read_window_origin_for(1) == (37, -11, 9)
    assert environment.sliding.window_origin_x.tolist() == [37, 37]
    assert environment.sliding.window_origin_y.tolist() == [-11, -11]
    assert environment.sliding.ring_base_px.tolist() == [0, 0]
    assert environment.sliding.ring_base_py.tolist() == [0, 0]

    with pytest.raises(AttributeError):
        _ = environment.window_origin_x

    with pytest.raises(AttributeError):
        _ = environment.window_origin_y


def test_pending_reset_world_indices_combines_explicit_and_done_worlds() -> None:
    environment = TestWorld(num_worlds=3, auto_reset=True, exec_mode=0)

    environment.episode.reset.zero_()
    environment.episode.done.zero_()
    environment.episode.reset[1] = 1
    environment.episode.done[2] = 1

    assert environment.collect_pending_reset_world_indices().tolist() == [-1, 1, 2]


def test_prepare_source_backed_worlds_for_reset_restores_window_and_clears_overlay() -> None:
    source_shape = (16, 8, 8)
    active_shape = (8, 8, 8)
    source_world = np.zeros(source_shape, dtype=np.uint8)
    source_world[:, :, 0] = 4
    for x in range(source_shape[0]):
        for y in range(source_shape[1]):
            source_world[x, y, 1:] = np.uint8((x * 9 + y * 5) % 200 + 1)

    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        world_shape=active_shape,
    )

    environment.sliding.window_origin_x[0] = 8
    environment.sliding.window_origin_y[0] = 0
    environment.sliding.ring_base_px[0] = 1
    environment.sliding.ring_base_py[0] = 0
    environment.sliding.pending_shift_dx_page[0] = 1
    environment.sliding.pending_shift_dy_page[0] = -1
    environment.world.voxels[0].fill_(99)
    environment.world.placed_mask[0].fill_(1)
    environment.world.edit_count[0] = 3
    environment.world.edit_hash_slot[0].fill_(7)

    environment.prepare_source_backed_worlds_for_reset([0])

    assert int(environment.sliding.window_origin_x[0].item()) == environment.initial_window_origin_x
    assert int(environment.sliding.window_origin_y[0].item()) == environment.initial_window_origin_y
    assert int(environment.sliding.ring_base_px[0].item()) == 0
    assert int(environment.sliding.ring_base_py[0].item()) == 0
    assert int(environment.sliding.pending_shift_dx_page[0].item()) == 0
    assert int(environment.sliding.pending_shift_dy_page[0].item()) == 0
    assert int(environment.world.edit_count[0].item()) == 0
    assert torch.all(environment.world.edit_hash_slot[0] == -1)
    assert int(environment.world.placed_mask[0].sum().item()) == 0

    expected = source_world[environment.initial_window_origin_x : environment.initial_window_origin_x + active_shape[0], 0:8, 0:8]
    np.testing.assert_array_equal(copy_logical_window(environment), expected)


def test_sliding_window_rejects_non_page_aligned_active_shape() -> None:
    source_world = np.zeros((18, 10, 16), dtype=np.uint8)
    with pytest.raises(ValueError, match="sliding windows require x/y extents divisible by 4"):
        TestWorld(
            num_worlds=1,
            auto_reset=False,
            exec_mode=0,
            source_world=source_world,
            world_shape=(10, 10, 16),
        )


def test_non_aligned_direct_world_without_sliding_is_allowed() -> None:
    source_world = np.zeros((10, 10, 16), dtype=np.uint8)
    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        world_shape=(10, 10, 16),
    )

    assert environment.window_shape == (10, 10, 16)
    assert int(environment.sliding.sliding_enabled[0].item()) == 0


def test_z_only_cropping_without_xy_sliding_allows_non_page_aligned_world_shape() -> None:
    source_world = np.zeros((10, 10, 32), dtype=np.uint8)
    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        world_shape=(10, 10, 16),
    )

    assert environment.window_shape == (10, 10, 16)
    assert int(environment.sliding.sliding_enabled[0].item()) == 0


def test_axis_aligned_sliding_only_requires_divisibility_on_sliding_axis() -> None:
    source_world = np.zeros((10, 20, 16), dtype=np.uint8)
    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        world_shape=(10, 8, 16),
    )

    assert environment.window_shape == (10, 8, 16)
    assert int(environment.sliding.sliding_enabled[0].item()) == 1


def test_window_block_helper_applies_xy_page_ring_mapping() -> None:
    world_shape = (8, 8, 4)
    source_world = np.zeros(world_shape, dtype=np.uint8)
    for x in range(world_shape[0]):
        for y in range(world_shape[1]):
            for z in range(world_shape[2]):
                source_world[x, y, z] = np.uint8(x * 32 + y * 4 + z)

    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        world_shape=world_shape,
    )
    environment.sliding.sliding_enabled.fill_(1)
    environment.sliding.ring_base_px.fill_(1)
    environment.sliding.ring_base_py.fill_(1)

    out = torch.zeros(world_shape, dtype=torch.uint8, device=environment.torch_device)
    wp.launch(
        copy_window_view_kernel,
        dim=world_shape,
        inputs=[
            environment.bindings.world.voxels,
            environment.bindings.sliding.sliding_enabled,
            environment.bindings.sliding.ring_base_px,
            environment.bindings.sliding.ring_base_py,
            wp.from_torch(out, dtype=wp.uint8),
            world_shape[0],
            world_shape[1],
            world_shape[2],
            WINDOW_PAGE_SIZE_XY,
        ],
        device=environment.device,
    )

    expected = np.zeros(world_shape, dtype=np.uint8)
    for x in range(world_shape[0]):
        for y in range(world_shape[1]):
            physical_x, physical_y = page_ring_local_xy_to_physical_xy(
                x,
                y,
                ring_base_px=1,
                ring_base_py=1,
                world_x=world_shape[0],
                world_y=world_shape[1],
                page_size_xy=WINDOW_PAGE_SIZE_XY,
            )
            expected[x, y, :] = source_world[physical_x, physical_y, :]

    np.testing.assert_array_equal(out.cpu().numpy(), expected)


def test_window_block_write_hits_expected_physical_storage() -> None:
    world_shape = (8, 8, 4)
    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=np.zeros(world_shape, dtype=np.uint8),
        world_shape=world_shape,
    )
    environment.sliding.sliding_enabled.fill_(1)
    environment.sliding.ring_base_px.fill_(1)
    environment.sliding.ring_base_py.fill_(0)

    local_x = 1
    local_y = 6
    local_z = 3
    value = 17
    physical_x, physical_y = page_ring_local_xy_to_physical_xy(
        local_x,
        local_y,
        ring_base_px=1,
        ring_base_py=0,
        world_x=world_shape[0],
        world_y=world_shape[1],
        page_size_xy=WINDOW_PAGE_SIZE_XY,
    )

    wp.launch(
        write_window_value_kernel,
        dim=1,
        inputs=[
            environment.bindings.world.voxels,
            environment.bindings.sliding.sliding_enabled,
            environment.bindings.sliding.ring_base_px,
            environment.bindings.sliding.ring_base_py,
            value,
            local_x,
            local_y,
            local_z,
            world_shape[0],
            world_shape[1],
            world_shape[2],
            WINDOW_PAGE_SIZE_XY,
        ],
        device=environment.device,
    )

    assert int(environment.world.voxels[0, physical_x, physical_y, local_z].item()) == value


def test_large_source_world_shifts_x_and_refills_logical_window() -> None:
    source_shape = (16, 8, 8)
    active_shape = (8, 8, 8)
    source_world = np.zeros(source_shape, dtype=np.uint8)
    source_world[:, :, 0] = 4
    for x in range(source_shape[0]):
        for y in range(source_shape[1]):
            source_world[x, y, 1] = np.uint8((x * 13 + y * 7) % 250 + 1)

    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        world_shape=active_shape,
    )

    assert environment.window_shape == active_shape
    assert tuple(int(v) for v in environment.world.source_world.shape) == source_shape
    assert environment.sliding.sliding_enabled.tolist() == [1]
    assert environment.sliding.window_origin_x.tolist() == [4]
    assert environment.sliding.ring_base_px.tolist() == [0]

    environment.episode.action.zero_()
    environment.episode.reset.zero_()
    environment.player.vel[0].zero_()
    environment.player.pos[0] = environment.player.pos[0].new_tensor([6.25, 4.0, 2.0])
    environment.step()

    assert environment.sliding.window_origin_x.tolist() == [8]
    assert environment.sliding.window_origin_y.tolist() == [0]
    assert environment.sliding.ring_base_px.tolist() == [1]
    assert environment.sliding.ring_base_py.tolist() == [0]
    assert float(environment.player.pos[0, 0].item()) == pytest.approx(2.25, abs=1.0e-5)

    expected = source_world[8:16, 0:8, 0:8]
    np.testing.assert_array_equal(copy_logical_window(environment), expected)


def test_shifted_step_clears_pending_refill_plan_after_parallel_refill() -> None:
    source_shape = (16, 8, 8)
    active_shape = (8, 8, 8)
    source_world = np.zeros(source_shape, dtype=np.uint8)
    source_world[:, :, 0] = 4
    for x in range(source_shape[0]):
        for y in range(source_shape[1]):
            source_world[x, y, 1] = np.uint8((x * 19 + y * 11) % 250 + 1)

    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        world_shape=active_shape,
    )

    environment.episode.action.zero_()
    environment.episode.reset.zero_()
    environment.player.vel[0].zero_()
    environment.player.pos[0] = environment.player.pos[0].new_tensor([6.25, 4.0, 2.0])
    environment.step()

    assert environment.sliding.window_origin_x.tolist() == [8]
    assert environment.sliding.ring_base_px.tolist() == [1]
    assert environment.sliding.pending_shift_dx_page.tolist() == [0]
    assert environment.sliding.pending_shift_dy_page.tolist() == [0]
    np.testing.assert_array_equal(copy_logical_window(environment), source_world[8:16, 0:8, 0:8])


@pytest.mark.parametrize('execution', ['cpu', 'cuda', 'captured'])
def test_sparse_world_refills_preserve_axis_slabs_overlays_and_siblings(execution):
    if execution != 'cpu' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    from warpcraft.engine.constants import BLOCK_STONE
    from warpcraft.engine.source_world import SpawnPose

    source = np.zeros((128,128,16), dtype=np.uint8)
    source[:,:,:2] = BLOCK_STONE
    x,y = np.indices((128,128))
    source[:,:,8] = np.where((17*x+3*y)%11 == 0, BLOCK_STONE, BLOCK_AIR)
    environment = engine.create_world(
        source_world=SourceWorld(source, origin_x=100, origin_y=-200, origin_z=20,
                                spawn=SpawnPose(164.5,-135.5,22.0)),
        world_shape=(64,64,16), num_worlds=65, auto_reset=False,
        exec_mode=int(execution != 'cpu'), render_width=8, render_height=8)
    environment.use_graph_capture = execution == 'captured'
    try:
        for _ in range(10):
            environment.reset()
            environment.episode.action.zero_()
            initial_x = environment.sliding.window_origin_x.clone()
            initial_y = environment.sliding.window_origin_y.clone()
            environment.edit_voxels([[133,-136,28]], BLOCK_DOOR, world_indices=[2])
            stationary = environment.world.voxels[[0,1,3,4,5,7]].clone()
            for all_worlds, returning in ((False,False),(False,True),(True,False),(True,True)):
                environment.player.pos[:,0:2] = 32.5
                environment.player.pos[:,2] = 2.0
                environment.player.vel.zero_()
                # Non-prefix world IDs exercise compaction independently of
                # the physical world rows, including both axes in one step.
                environment.player.pos[2,0] = 23.5 if returning else 40.5
                environment.player.pos[6,1] = 40.5 if returning else 23.5
                environment.player.pos[8,0] = 40.5 if returning else 23.5
                environment.player.pos[8,1] = 23.5 if returning else 40.5
                if all_worlds:
                    # A full batch exceeds the bounded CUDA grid, forcing
                    # threads to refill several cells across loop iterations.
                    environment.player.pos[:,0] = 23.5 if returning else 40.5
                    environment.player.pos[:,1] = 32.5
                environment.step()
                environment.render(force=True)
                if not all_worlds:
                    assert torch.equal(environment.world.voxels[[0,1,3,4,5,7]], stationary)
                # Sky misses have infinite depth; visible surfaces must still
                # render and neither path may produce NaNs.
                assert not torch.isnan(environment.frame.depth).any()
                assert torch.isfinite(environment.frame.depth).any()
                for world in range(environment.num_worlds):
                    origin_x = int(environment.sliding.window_origin_x[world])
                    origin_y = int(environment.sliding.window_origin_y[world])
                    expected = source[origin_x-100:origin_x-36,
                                      origin_y+200:origin_y+264,:].copy()
                    if world == 2 and origin_x <= 133 < origin_x+64:
                        expected[133-origin_x,-136-origin_y,8] = BLOCK_DOOR
                    physical = environment.world.voxels[world].cpu().numpy()
                    logical = np.roll(physical,
                        (-int(environment.sliding.ring_base_px[world])*WINDOW_PAGE_SIZE_XY,
                         -int(environment.sliding.ring_base_py[world])*WINDOW_PAGE_SIZE_XY),
                        axis=(0,1))
                    np.testing.assert_array_equal(logical, expected)
                if returning:
                    assert torch.equal(environment.sliding.window_origin_x, initial_x)
                    assert torch.equal(environment.sliding.window_origin_y, initial_y)
                elif not all_worlds:
                    assert int(environment.sliding.window_origin_x[2]-initial_x[2]) == WINDOW_PAGE_SIZE_XY
                    assert int(environment.sliding.window_origin_y[6]-initial_y[6]) == -WINDOW_PAGE_SIZE_XY
            if execution == 'captured':
                assert environment._systems_capture_state['graph'] is not None
    finally:
        environment.close()



def test_large_source_world_stops_shifting_at_source_edge() -> None:
    source_shape = (16, 8, 8)
    active_shape = (8, 8, 8)
    source_world = np.arange(np.prod(source_shape), dtype=np.uint8).reshape(source_shape)

    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        world_shape=active_shape,
    )

    environment.episode.action.zero_()
    environment.episode.reset.zero_()
    environment.player.vel[0].zero_()
    environment.player.pos[0] = environment.player.pos[0].new_tensor([6.25, 4.0, 2.0])
    environment.step()

    assert environment.sliding.window_origin_x.tolist() == [8]
    assert environment.sliding.ring_base_px.tolist() == [1]
    np.testing.assert_array_equal(copy_logical_window(environment), source_world[8:16, 0:8, 0:8])

    environment.player.vel[0].zero_()
    environment.player.pos[0] = environment.player.pos[0].new_tensor([6.25, 4.0, 2.0])
    environment.step()

    assert environment.sliding.window_origin_x.tolist() == [8]
    assert environment.sliding.ring_base_px.tolist() == [1]
    np.testing.assert_array_equal(copy_logical_window(environment), source_world[8:16, 0:8, 0:8])


def test_persistent_edit_overlay_restores_block_after_shift_out_and_back() -> None:
    source_shape = (16, 8, 8)
    active_shape = (8, 8, 8)
    source_world = np.zeros(source_shape, dtype=np.uint8)
    source_world[:, :, 0] = 4
    for x in range(source_shape[0]):
        for y in range(source_shape[1]):
            source_world[x, y, 1:] = np.uint8((x * 17 + y * 5) % 200 + 1)

    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        world_shape=active_shape,
    )

    local_x = 1
    local_y = 3
    local_z = 2
    placed_value = 199
    source_local_x, source_local_y = environment.read_window_origin_xy_for(0)
    source_local_x += local_x
    source_local_y += local_y
    source_local_z = environment.source_window_z_start + local_z

    environment.world.voxels[0, local_x, local_y, local_z] = placed_value
    environment.world.placed_mask[0, local_x, local_y, local_z] = 1
    environment.world.edit_count[0] = 1
    seed_persistent_edit(
        environment,
        edit_index=0,
        source_local_x=source_local_x,
        source_local_y=source_local_y,
        source_local_z=source_local_z,
        block=placed_value,
        placed=1,
    )

    environment.episode.action.zero_()
    environment.episode.reset.zero_()
    environment.player.vel[0].zero_()
    environment.player.pos[0] = environment.player.pos[0].new_tensor([6.25, 4.0, 2.0])
    environment.step()

    assert environment.sliding.window_origin_x.tolist() == [8]

    environment.player.vel[0].zero_()
    environment.player.pos[0] = environment.player.pos[0].new_tensor([1.75, 4.0, 2.0])
    environment.step()

    assert environment.sliding.window_origin_x.tolist() == [4]
    assert environment.sliding.ring_base_px.tolist() == [0]
    restored = copy_logical_window(environment)
    assert int(restored[local_x, local_y, local_z]) == placed_value
    assert int(environment.world.placed_mask[0, local_x, local_y, local_z].item()) == 1


def test_reset_clears_persistent_edit_overlay_and_rebuilds_from_source() -> None:
    source_shape = (16, 8, 8)
    active_shape = (8, 8, 8)
    source_world = np.zeros(source_shape, dtype=np.uint8)
    source_world[:, :, 0] = 4
    for x in range(source_shape[0]):
        for y in range(source_shape[1]):
            source_world[x, y, 1:] = np.uint8((x * 11 + y * 3) % 180 + 1)

    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        world_shape=active_shape,
    )

    local_x = 1
    local_y = 3
    local_z = 2
    placed_value = 177
    source_local_x, source_local_y = environment.read_window_origin_xy_for(0)
    source_local_x += local_x
    source_local_y += local_y
    source_local_z = environment.source_window_z_start + local_z

    environment.world.voxels[0, local_x, local_y, local_z] = placed_value
    environment.world.placed_mask[0, local_x, local_y, local_z] = 1
    environment.world.edit_count[0] = 1
    seed_persistent_edit(
        environment,
        edit_index=0,
        source_local_x=source_local_x,
        source_local_y=source_local_y,
        source_local_z=source_local_z,
        block=placed_value,
        placed=1,
    )

    environment.episode.action.zero_()
    environment.episode.reset.zero_()
    environment.episode.reset[0] = 1
    environment.step()

    assert int(environment.world.edit_count[0].item()) == 0
    assert environment.sliding.window_origin_x.tolist() == [4]
    assert environment.sliding.ring_base_px.tolist() == [0]
    rebuilt = copy_logical_window(environment)
    np.testing.assert_array_equal(rebuilt, source_world[4:12, 0:8, 0:8])


def _lookup_edit(environment, edits, source_local_x, source_local_y, source_local_z):
    # Resolve a source coordinate through the live hash table: returns (found, value).
    found = torch.zeros(1, dtype=torch.int32, device=environment.torch_device)
    value = torch.zeros(1, dtype=torch.int32, device=environment.torch_device)
    wp.launch(
        lookup_persistent_edit_kernel,
        dim=1,
        inputs=[
            edits,
            source_local_x,
            source_local_y,
            source_local_z,
            wp.from_torch(found, dtype=wp.int32),
            wp.from_torch(value, dtype=wp.int32),
        ],
        device=environment.device,
    )
    return int(found[0].item()), int(value[0].item())


def test_persistent_edit_overflow_evicts_oldest_and_records_newest() -> None:
    source_world = np.zeros((72, 64, 64), dtype=np.uint8)
    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        world_shape=(64, 64, 64),
    )

    capacity = int(environment.edit_capacity)
    environment.world.edit_count[0] = capacity
    environment.world.edit_hash_slot[0].fill_(-1)
    for edit_index in range(capacity):
        seed_persistent_edit(
            environment,
            edit_index=edit_index,
            source_local_x=edit_index,
            source_local_y=1,
            source_local_z=2,
            block=7,
            placed=1,
        )

    # The newest existing entry (slot capacity-1) must survive: FIFO eviction
    # starts at the oldest slot (0), not the most recent.
    sentinel = (
        int(environment.world.edit_source_x[0, capacity - 1].item()),
        int(environment.world.edit_source_y[0, capacity - 1].item()),
        int(environment.world.edit_source_z[0, capacity - 1].item()),
        int(environment.world.edit_value[0, capacity - 1].item()),
        int(environment.world.edit_placed[0, capacity - 1].item()),
    )

    edits = engine.build_runtime_world_storage_component(environment).edits
    new_source = (capacity + 10, 9, 3)
    wp.launch(
        append_persistent_edit_kernel,
        dim=1,
        inputs=[edits, new_source[0], new_source[1], new_source[2], 99, 1],
        device=environment.device,
    )

    # Cursor advances past capacity; the array still holds exactly `capacity`
    # live entries, with the oldest slot reused for the newest edit.
    assert int(environment.world.edit_count[0].item()) == capacity + 1
    assert (
        int(environment.world.edit_source_x[0, 0].item()),
        int(environment.world.edit_source_y[0, 0].item()),
        int(environment.world.edit_source_z[0, 0].item()),
        int(environment.world.edit_value[0, 0].item()),
        int(environment.world.edit_placed[0, 0].item()),
    ) == (new_source[0], new_source[1], new_source[2], 99, 1)
    assert (
        int(environment.world.edit_source_x[0, capacity - 1].item()),
        int(environment.world.edit_source_y[0, capacity - 1].item()),
        int(environment.world.edit_source_z[0, capacity - 1].item()),
        int(environment.world.edit_value[0, capacity - 1].item()),
        int(environment.world.edit_placed[0, capacity - 1].item()),
    ) == sentinel

    # The newest edit is resolvable through the hash; the evicted oldest coord
    # (0, 1, 2) is gone and now reverts to the authored source block.
    found_new, value_new = _lookup_edit(environment, edits, *new_source)
    assert found_new == 1
    assert value_new == 99
    found_evicted, _ = _lookup_edit(environment, edits, 0, 1, 2)
    assert found_evicted == 0

    # Overflow no longer terminates the episode: an idle step keeps it running.
    configure_idle_step(environment)
    environment.step()
    assert int(environment.episode.done[0].item()) == 0


def test_persistent_edit_update_overwrites_existing_slot_even_when_overlay_is_full() -> None:
    source_world = np.zeros((72, 64, 64), dtype=np.uint8)
    environment = TestWorld(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
        world_shape=(64, 64, 64),
    )

    capacity = int(environment.edit_capacity)
    environment.world.edit_count[0] = capacity
    environment.world.edit_hash_slot[0].fill_(-1)
    for edit_index in range(capacity):
        seed_persistent_edit(
            environment,
            edit_index=edit_index,
            source_local_x=edit_index,
            source_local_y=1,
            source_local_z=2,
            block=7,
            placed=1,
        )

    target_index = capacity // 2
    wp.launch(
        append_persistent_edit_kernel,
        dim=1,
        inputs=[
            engine.build_runtime_world_storage_component(environment).edits,
            target_index,
            1,
            2,
            99,
            0,
        ],
        device=environment.device,
    )

    assert int(environment.world.edit_count[0].item()) == capacity
    assert int(environment.world.edit_value[0, target_index].item()) == 99
    assert int(environment.world.edit_placed[0, target_index].item()) == 0


def test_escape_room_door_open_persists_after_shift_out_and_back() -> None:
    source_world, spec = build_centered_escape_room_source()
    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
    )

    configure_idle_step(environment)
    door = spec.doors[0]
    door_center_x = float((door.x_min + door.x_max + 1) / 2.0)
    environment.player.pos[0] = environment.player.pos[0].new_tensor([door_center_x, float(door.y_min) - 0.5, 8.0])
    environment.step()

    x0, x1 = door.x_min, door.x_max + 1
    y0, y1 = door.y_min, door.y_max + 1
    z0, z1 = door.z_min, door.z_max + 1
    # Proximity doors: verify door blocks are gone (no tracked state to check).
    assert int((environment.world.voxels[0, x0:x1, y0:y1, z0:z1] == BLOCK_DOOR).sum().item()) == 0

    shift_window_right_one_page(environment)
    shift_window_left_one_page(environment)

    reopened = environment.world.voxels[0, x0:x1, y0:y1, z0:z1]
    assert int((reopened == BLOCK_AIR).sum().item()) == reopened.numel()


def test_escape_room_push_block_persists_after_shift_out_and_back() -> None:
    source_world, spec = build_centered_escape_room_source()
    environment = create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        source_world=source_world,
    )

    push_positions = np.argwhere(spec.world.voxels == BLOCK_PUSH_BLOCK)
    push_x, push_y, push_z = next(
        (int(x), int(y), int(z))
        for x, y, z in push_positions
        if y + 1 < spec.world.voxels.shape[1] and int(spec.world.voxels[x, y + 1, z]) == BLOCK_AIR
    )

    configure_idle_step(environment)
    environment.player.yaw[0] = 0.0
    environment.player.pos[0] = environment.player.pos[0].new_tensor([float(push_x), float(push_y - 1), float(push_z)])
    write_action(environment.episode.action, 0, ActionStep(locomotion=LocomotionAction.FORWARD))
    environment.step()

    assert int(environment.world.voxels[0, push_x, push_y, push_z].item()) == BLOCK_AIR
    assert int(environment.world.voxels[0, push_x, push_y + 1, push_z].item()) == BLOCK_PUSH_BLOCK

    shift_window_right_one_page(environment)
    shift_window_left_one_page(environment)

    assert int(environment.world.voxels[0, push_x, push_y, push_z].item()) == BLOCK_AIR
    assert int(environment.world.voxels[0, push_x, push_y + 1, push_z].item()) == BLOCK_PUSH_BLOCK
