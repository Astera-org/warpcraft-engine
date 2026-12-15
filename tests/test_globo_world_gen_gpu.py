from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_BEDROCK, BLOCK_WATER
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.blocks import BLOCK_LIMESTONE

_GEN_SIZE = (128, 128, 96)


def _gen_env(seed: int):
    # world_size == world_shape -> the window is the whole world (no sliding);
    # PER_WORLD + num_worlds=1 means world 0 uses seed_mix 0, the canonical world.
    return create_globo(
        config=GloboConfig(world_seed=seed, world_size=_GEN_SIZE, world_shape=_GEN_SIZE,
                           weather_dynamic=False),
        num_worlds=1, auto_reset=False, exec_mode=0, render_width=16, render_height=16,
    )


def _gen_voxels(seed: int) -> np.ndarray:
    env = _gen_env(seed)
    try:
        # The physical voxel storage is window + 2*window_halo (streaming prepared
        # border); the logical window sits at [0, window) at ring_base 0 (reset).
        return env.world.voxels[0, :env.window_x, :env.window_y, :].cpu().numpy().copy()
    finally:
        env.close()


def test_world_gen_full_pipeline_is_structurally_valid():
    # The on-the-fly generator must produce a fully decorated world: a bedrock
    # floor, an air ceiling, bulk solid ground (limestone after biome paint),
    # some water, underground noise caves, and a hatched mob pool.
    env = _gen_env(7)
    try:
        voxels = env.world.voxels[0, :env.window_x, :env.window_y, :].cpu().numpy()
        assert voxels.shape == _GEN_SIZE

        # Bedrock floor and air ceiling — forced by the generator.
        assert bool((voxels[:, :, 0] == BLOCK_BEDROCK).all())
        assert float((voxels[:, :, -1] == BLOCK_AIR).mean()) == 1.0

        # Bulk solid ground: surface biomes convert leftover stone to limestone.
        assert int((voxels == BLOCK_LIMESTONE).sum()) > 100_000

        # Terrain dipped below the water line somewhere (sea/river puddles).
        assert int((voxels == BLOCK_WATER).sum()) > 0

        # Noise caves carved underground air below the topmost solid cell.
        occ = voxels != BLOCK_AIR
        zc = np.broadcast_to(np.arange(_GEN_SIZE[2]), _GEN_SIZE)
        surface_z = np.where(occ.any(2), (zc * occ).max(2), 0)
        underground_air = (voxels == BLOCK_AIR) & (zc < surface_z[:, :, None] - 1)
        assert int(underground_air.sum()) > 10_000

        # Water level recorded, and the device mob hatch filled the pool with
        # real (non-sentinel) mobs onto this world's terrain.
        assert env._sea_level_z == max(8, _GEN_SIZE[2] // 4)
        n = int(env._mob_home_count)
        real_mobs = int((env._mob_initial_sx[0, :n] > -1000).sum().item())
        assert real_mobs > 0
    finally:
        env.close()


def test_world_gen_is_deterministic():
    first = _gen_voxels(11)
    for _ in range(3):
        assert np.array_equal(first, _gen_voxels(11))


def test_world_gen_seed_changes_world():
    a = _gen_voxels(1)
    b = _gen_voxels(2)
    assert not np.array_equal(a, b)
    assert a.shape == b.shape == _GEN_SIZE


@pytest.mark.slow
def test_globo_env_steps_on_warp_terrain():
    import warp as wp

    env = create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(64, 64, 64),
            world_shape=(64, 64, 64),
            weather_dynamic=False,
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )

    for _ in range(4):
        env.step()
    env.render(force=True)
    wp.synchronize_device(env.device)

    frame = env.frame.rgba.cpu().numpy()
    assert frame.shape[0] == 1
    assert np.unique(frame.reshape(-1, frame.shape[-1]), axis=0).shape[0] > 1
