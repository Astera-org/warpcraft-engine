from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from warpcraft.engine.constants import BLOCK_AIR
from warpcraft.engine.grid_access import get_block_by_window_coords
from warpcraft.engine.grid_types import grid_coord, grid_shape, window_voxel_view
from warpcraft.engine.kernel_components import SlidingWindowState, WorldLayout, WorldStorage
from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.diamond.env import create_diamond_env

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="world gen runs on GPU")


@wp.kernel
def _dump_window_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    out: wp.array(dtype=wp.uint8, ndim=4),
) -> None:
    w, x, y, z = wp.tid()
    window = window_voxel_view(
        storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    out[w, x, y, z] = wp.uint8(get_block_by_window_coords(window, w, grid_coord(x, y, z), shape))


def _window(env) -> np.ndarray:
    ctx = env._cached_step_inputs
    with wp.ScopedDevice(env.device):
        out = wp.zeros((env.num_worlds, env.window_x, env.window_y, env.window_z), dtype=wp.uint8)
        wp.launch(
            _dump_window_kernel,
            dim=(env.num_worlds, env.window_x, env.window_y, env.window_z),
            inputs=[ctx.world_storage, ctx.sliding_window, ctx.world_layout, out],
        )
    return out.numpy()


def _live_passive_mobs(env) -> int:
    mr = env._mob_runtime
    pc = mr._passive_count
    if pc == 0:
        return 0
    return int((mr.mobs.hp[:, :pc].cpu().numpy() > 0.0).sum())


def _step_slides(env, n=8):
    for _ in range(n):
        env.player.pos[:, 0] = float(env.window_x // 2 + 4)
        env.step()


def _make_stream(mode, num_worlds=3):
    return create_diamond_env(
        world_seed=5, world_size=(256, 256, 128), world_shape=(64, 64, 256),
        num_worlds=num_worlds, world_gen_mode=mode, spawn_xy_jitter_radius=0)


def _make_pregen(mode, num_worlds=2):
    return create_diamond_env(
        world_seed=7, world_size=(160, 160, 128), world_shape=(64, 64, 128),
        num_worlds=num_worlds, world_gen_mode=mode, spawn_xy_jitter_radius=0)


def _assert_real_surface(win_world: np.ndarray):
    assert (win_world != BLOCK_AIR).sum() > 0, "no solid terrain generated"
    assert (win_world == BLOCK_AIR).sum() > 0, "no air above the surface"


@pytest.mark.parametrize("mode", [
    WorldGenMode.STABLE_COMMON, WorldGenMode.STABLE_PER_AGENT, WorldGenMode.RANDOM])
def test_streaming_modes_generate_step_and_seed_mobs(mode):
    env = _make_stream(mode)
    assert env._streaming_gen_enabled is True
    assert env.terrain.is_generated is True
    assert env._mob_runtime._passive_source == "gpu"
    _assert_real_surface(_window(env)[0])
    _step_slides(env)
    assert _live_passive_mobs(env) > 0


def test_stable_common_is_identical_across_worlds():
    env = _make_stream(WorldGenMode.STABLE_COMMON)
    win = _window(env)
    assert np.array_equal(win[0], win[1])
    assert np.array_equal(win[1], win[2])


def test_stable_per_agent_worlds_differ():
    env = _make_stream(WorldGenMode.STABLE_PER_AGENT)
    win = _window(env)
    assert not np.array_equal(win[0], win[1])


def test_pregen_cpu_shared_world_metadata_mobs():
    env = _make_pregen(WorldGenMode.PREGEN_CPU)
    assert getattr(env, "_streaming_gen_enabled", False) is False
    assert env._mob_runtime._passive_source == "metadata"
    assert int((env.world.source_world != BLOCK_AIR).sum()) > 0
    win = _window(env)
    _assert_real_surface(win[0])
    assert np.array_equal(win[0], win[1])
    _step_slides(env)
    assert _live_passive_mobs(env) > 0


def test_pregen_gpu_shared_world_gpu_mobs():
    env = _make_pregen(WorldGenMode.PREGEN_GPU)
    assert getattr(env, "_streaming_gen_enabled", False) is False
    assert env._gpu_mob_seeding_enabled is True
    assert env._mob_runtime._passive_source == "gpu"
    assert int((env.world.source_world != BLOCK_AIR).sum()) > 0
    win = _window(env)
    _assert_real_surface(win[0])
    assert np.array_equal(win[0], win[1])
    _step_slides(env)
    assert _live_passive_mobs(env) > 0
