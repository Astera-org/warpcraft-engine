from __future__ import annotations

import numpy as np
import pytest
import torch
import warp as wp

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_BEDROCK, BLOCK_GRASS
from warpcraft.engine.grid_access import get_block_by_window_coords
from warpcraft.engine.grid_types import grid_coord, grid_shape, window_voxel_view
from warpcraft.engine.kernel_components import SlidingWindowState, WorldLayout, WorldStorage
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
from warpcraft.env.diamond.env import create_diamond_env
from warpcraft.env.diamond.world_gen_batched import generate_terrain_skeleton_batched

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="streaming worldgen runs on GPU")

_LOGICAL_Z = 96


@wp.kernel
def _dump_logical_window_kernel(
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


def _make_env(seed: int):
    return create_diamond_env(
        world_seed=seed, world_size=(256, 256, _LOGICAL_Z), world_shape=(64, 64, 256),
        num_worlds=4, spawn_xy_jitter_radius=0,
    )


def _logical_window(env) -> np.ndarray:
    ctx = env._cached_step_inputs
    with wp.ScopedDevice(env.device):
        out = wp.zeros((env.num_worlds, env.window_x, env.window_y, env.window_z), dtype=wp.uint8)
        wp.launch(
            _dump_logical_window_kernel,
            dim=(env.num_worlds, env.window_x, env.window_y, env.window_z),
            inputs=[ctx.world_storage, ctx.sliding_window, ctx.world_layout, out],
        )
    return out.numpy()


def _expected_window(env) -> np.ndarray:
    ox = env.sliding.window_origin_x.detach().cpu().numpy()
    oy = env.sliding.window_origin_y.detach().cpu().numpy()
    sm = env._gen_seed_mix.detach().cpu().numpy()
    n = env.num_worlds
    with wp.ScopedDevice(env.device):
        region = wp.zeros((n, env.window_x, env.window_y, env.window_z), dtype=wp.uint8)
        oxw = wp.array(ox.astype(np.int32), dtype=int)
        oyw = wp.array(oy.astype(np.int32), dtype=int)
        smw = wp.array(sm.astype(np.int32), dtype=int)
        generate_terrain_skeleton_batched(
            region, origins_x_wp=oxw, origins_y_wp=oyw, seed_mix_wp=smw, size_z=_LOGICAL_Z)
        return region.numpy()


def _surface_blocks(col: np.ndarray) -> np.ndarray:
    z_top = (col.shape[2] - 1) - np.argmax((col != BLOCK_AIR)[:, :, ::-1], axis=2)
    return np.take_along_axis(col, z_top[:, :, None], axis=2)[:, :, 0]


def _assert_structural(win: np.ndarray) -> None:
    n = win.shape[0]
    for w in range(n):
        col = win[w]
        assert np.all(col[:, :, 0] == BLOCK_BEDROCK), f"world {w}: z0 not all bedrock"
        assert np.all(np.any(col != BLOCK_AIR, axis=2)), f"world {w}: void column present"


def test_streaming_reset_is_per_world_and_consistent():
    env = _make_env(seed=7)
    win = _logical_window(env)
    _assert_structural(win)
    assert not np.array_equal(win[0], win[1])
    assert not np.array_equal(win[0], win[2])
    assert np.array_equal(win, _expected_window(env))


def test_no_floating_terrain():
    from warpcraft.engine.constants import (
        BLOCK_DIRT, BLOCK_GRASS, BLOCK_SAND, BLOCK_TALLGRASS,
        BLOCK_RED_FLOWER, BLOCK_YELLOW_FLOWER, BLOCK_CACTUS,
    )
    ground = [BLOCK_GRASS, BLOCK_DIRT, BLOCK_SAND, BLOCK_TALLGRASS,
              BLOCK_RED_FLOWER, BLOCK_YELLOW_FLOWER, BLOCK_CACTUS]
    n = 4
    with wp.ScopedDevice(wp.get_preferred_device()):
        region = wp.zeros((n, 64, 64, 96), dtype=wp.uint8)
        oxw = wp.array((np.arange(n) * 4000 + 500).astype(np.int32), dtype=int)
        oyw = wp.array((np.arange(n) * 4000 + 7000).astype(np.int32), dtype=int)
        smw = wp.array((np.arange(n) * 7 + 1).astype(np.int32), dtype=int)
        generate_terrain_skeleton_batched(
            region, origins_x_wp=oxw, origins_y_wp=oyw, seed_mix_wp=smw, size_z=_LOGICAL_Z)
        vox = region.numpy()
    is_ground = np.isin(vox, ground)
    floating = int((is_ground[:, :, :, 1:] & (vox[:, :, :, :-1] == BLOCK_AIR)).sum())
    assert floating <= 8, f"{floating} floating ground blocks (air directly below)"


def test_streaming_is_deterministic_across_envs():
    win_a = _logical_window(_make_env(seed=7))
    win_b = _logical_window(_make_env(seed=7))
    assert np.array_equal(win_a, win_b)


def test_biomes_vary_across_world():
    n = 16
    with wp.ScopedDevice(wp.get_preferred_device()):
        region = wp.zeros((n, 32, 32, 64), dtype=wp.uint8)
        oxw = wp.array((np.arange(n) * 401).astype(np.int32), dtype=int)
        oyw = wp.array((np.arange(n) * 257 + 5000).astype(np.int32), dtype=int)
        smw = wp.array(np.full(n, 12345, np.int32), dtype=int)
        generate_terrain_skeleton_batched(
            region, origins_x_wp=oxw, origins_y_wp=oyw, seed_mix_wp=smw, size_z=_LOGICAL_Z)
        vox = region.numpy()
    surfaces: set[int] = set()
    for w in range(n):
        surfaces.update(np.unique(_surface_blocks(vox[w])).tolist())
    assert len(surfaces) >= 3, f"expected varied biome surfaces, got {sorted(surfaces)}"
    from warpcraft.engine.constants import BLOCK_BIRCH_LOG, BLOCK_TALLGRASS, BLOCK_WOOD
    logs = int(np.isin(vox, [BLOCK_WOOD, BLOCK_BIRCH_LOG]).sum())
    assert logs > 0, "expected tree logs in the generated regions"
    assert int((vox == BLOCK_TALLGRASS).sum()) > 0, "expected surface vegetation"

    from warpcraft.engine.constants import BLOCK_COAL_ORE, BLOCK_IRON_ORE
    ores = int(np.isin(vox, [BLOCK_COAL_ORE, BLOCK_IRON_ORE]).sum())
    assert ores > 0, "expected ore blocks in deep stone"

    air_below = 0
    for w in range(n):
        col = vox[w]
        z_top = (col.shape[2] - 1) - np.argmax((col != BLOCK_AIR)[:, :, ::-1], axis=2)
        for zz in range(1, col.shape[2]):
            air_below += int(((col[:, :, zz] == BLOCK_AIR) & (zz < z_top)).sum())
    assert air_below > 0, "expected underground air (caves)"
    from warpcraft.engine.constants import BLOCK_LAVA
    assert int((vox == BLOCK_LAVA).sum()) > 0, "expected deep lava"


def test_streaming_window_slide_regenerates_frontier():
    env = _make_env(seed=11)
    ox_before = env.sliding.window_origin_x.detach().cpu().numpy().copy()

    env.player.pos[:, 0] = float(env.window_x // 2 + WINDOW_PAGE_SIZE_XY)
    env.step()

    ox_after = env.sliding.window_origin_x.detach().cpu().numpy()
    assert np.all(ox_after == ox_before + WINDOW_PAGE_SIZE_XY), "window did not slide one page on +x"

    win = _logical_window(env)
    _assert_structural(win)

    assert np.array_equal(win, _expected_window(env))


@pytest.mark.parametrize(
    'system_capture_enabled',[False,True],ids=['system-eager','system-captured'])
def test_nonprefix_tree_records_match_fresh_generation_after_reset_refill_and_recenter(system_capture_enabled):
    from warpcraft.engine.player_position import set_player_position
    env = create_diamond_env(world_seed=42,world_size=(256,256,_LOGICAL_Z),
        world_shape=(64,64,256),num_worlds=4,exec_mode=1,auto_reset=False,
        spawn_xy_jitter_radius=0,render_width=8,render_height=8)
    # This flag controls movement-system capture. Tree reset/refill work warms
    # eagerly and uses its own conditional graphs; recenter work stays eager.
    env.use_graph_capture = system_capture_enabled
    try:
        for iteration in range(10):
            siblings = env.world.voxels[[0,2]].clone()
            env.reset([1,3])
            env.player.pos[:,0] = env.window_x//2
            env.player.pos[:,1] = env.window_y//2
            env.player.pos[:,2] = _LOGICAL_Z-3.
            env.player.pos[1,0] += WINDOW_PAGE_SIZE_XY
            env.player.pos[3,1] += WINDOW_PAGE_SIZE_XY
            env.episode.action.zero_()
            env.step()
            if iteration%2:
                # Recenter passes a compact [3] request; reset/refill passes
                # retain sentinel padding. Both must use world 3's record row.
                set_player_position(env,pos=[1000.5,1000.5,_LOGICAL_Z-3.],world_indices=[3])
                env.step()
            env.render(force=True)
            assert torch.equal(env.world.voxels[[0,2]],siblings)
            assert np.array_equal(_logical_window(env),_expected_window(env))
            assert not torch.isnan(env.frame.depth).any()
    finally:
        env.close()


def test_streaming_passive_mobs_seed_at_reset_and_while_exploring():
    env = _make_env(seed=11)
    mr = env._mob_runtime
    pc = mr._passive_count
    assert pc > 0

    def live_in_window(world: int) -> int:
        ox = int(env.sliding.window_origin_x[world].item())
        oy = int(env.sliding.window_origin_y[world].item())
        hp = mr.mobs.hp[world, :pc].cpu().numpy()
        sx = mr._home_sx[world, :pc].cpu().numpy()
        sy = mr._home_sy[world, :pc].cpu().numpy()
        live = hp > 0.0
        lx, ly = sx - ox, sy - oy
        return int((live & (lx >= 0) & (lx < env.window_x)
                    & (ly >= 0) & (ly < env.window_y)).sum())

    seeded = mr._passive_seed_count.cpu().numpy()
    assert (seeded > 0).all(), seeded
    hostile_end = mr._HOSTILE_SPECIES_ID_END
    for w in range(env.num_worlds):
        live = mr.mobs.hp[w, :pc].cpu().numpy() > 0.0
        sp = mr.mobs.species_id[w, :pc].cpu().numpy()[live]
        assert (sp >= hostile_end).all(), "passive pool must hold only passive species"

    appearances = 0
    for _ in range(140):
        env.player.pos[:, 0] = float(env.window_x // 2 + WINDOW_PAGE_SIZE_XY)
        env.step()
        appearances += live_in_window(0)
        assert (mr.mobs.hp[0, :pc].cpu().numpy() > 0.0).sum() > 0, "pool drained to empty"
    assert int(env.sliding.window_origin_x[0].item()) > 256, "should have left the reset region"
    assert appearances > 0, "no animals appeared while exploring past the spawn region"


def test_recentering_far_away_seeds_passive_mobs_in_the_new_window():
    # A recenter retires the passive mobs it leaves behind and seeds the
    # chunks it lands in. The seeder used to look for the old window through
    # the pending page shift, which a recenter zeroes, so it saw every chunk
    # as already seeded and the world stayed empty of animals.
    from warpcraft.engine.player_position import set_player_position

    env = _make_env(seed=11)
    mr = env._mob_runtime
    pc = mr._passive_count
    try:
        targets = [(2000.5, 0.5), (-3000.5, 1500.5), (0.5, 2500.5), (-1800.5, -2200.5)]
        for world, (x, y) in enumerate(targets):
            set_player_position(env, pos=[x, y, _LOGICAL_Z - 3.], world_indices=[world])
        ox = env.sliding.window_origin_x[:, None]
        oy = env.sliding.window_origin_y[:, None]
        lx = mr._home_sx[:, :pc] - ox
        ly = mr._home_sy[:, :pc] - oy
        live = mr.mobs.hp[:, :pc] > 0.0
        in_window = (lx >= 0) & (lx < env.window_x) & (ly >= 0) & (ly < env.window_y)
        near_window = (lx >= -96) & (lx < env.window_x + 96) & (ly >= -96) & (ly < env.window_y + 96)
        assert not bool((live & ~near_window).any()), "mobs left in the old window were not retired"
        seeded = (live & in_window).sum(dim=1)
        assert (seeded > 0).all(), f"live passive mobs in each new window: {seeded.tolist()}"
        active = (mr.mobs.alive[:, :pc] != 0).sum(dim=1)
        assert (active > 0).all(), f"passive mobs active after the recenter: {active.tolist()}"
        env.episode.action.zero_()
        env.step()
        assert ((mr.mobs.hp[:, :pc] > 0.0).sum(dim=1) > 0).all()
    finally:
        env.close()


def test_streaming_world_is_effectively_unbounded():
    env = _make_env(seed=5)
    assert env.source_x >= (1 << 17), "world bound should be effectively infinite"
    assert env.source_origin_x <= -(1 << 16), "source frame should extend far negative"
    ox0 = int(env.sliding.window_origin_x[0].item())
    assert ox0 == -(env.window_x // 2), "window should start centered on world (0, 0)"

    for _ in range(40):
        env.player.pos[:, 0] = float(env.window_x // 2 + WINDOW_PAGE_SIZE_XY)
        env.step()
    ox1 = int(env.sliding.window_origin_x[0].item())
    assert ox1 == ox0 + 40 * WINDOW_PAGE_SIZE_XY, (ox0, ox1)
    win = _logical_window(env)
    _assert_structural(win)
    assert np.array_equal(win, _expected_window(env))


