from __future__ import annotations

import pytest
import warp as wp

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_CLAY, BLOCK_STONE, BLOCK_WATER
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.blocks import (
    BLOCK_GRASSLAND_BARREN_SOIL,
    BLOCK_GRASSLAND_SOIL,
    BLOCK_GRAVEL,
    BLOCK_SAND,
)
from warpcraft.env.globo.flora import BLOCK_GEMEDI, BLOCK_KELP, BLOCK_MERKI, BLOCK_SARI, BLOCK_SEAGRASS
from warpcraft.utils.action_tensor_contract import clear_actions

# 10 tests × full Globo env each.  Cold Warp compile is minutes; skip
# by default to keep the CI job under its 15-min timeout.
pytestmark = pytest.mark.slow


def _small_globo():
    return create_globo(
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


_TICK_COUNTER = [0]


def _next_step_wp(env) -> object:
    """Bump a shared step counter and return a fresh `wp.array([n])` view
    of it.  The kernels read `step_count_arr[0]` to seed their per-cell
    RNG; bumping between ticks changes the random target so successive
    ticks don't all roll the same offset.
    """
    _TICK_COUNTER[0] += 1
    import numpy as np
    return wp.array([_TICK_COUNTER[0]], dtype=wp.int32, device=env.device)


def _force_flora_spread_tick(env, chance: float = 1.0, density_cap: int = 9999) -> None:
    """Launch the spread tick with chance=1 (every cell tries to spread)
    and a huge density cap (so the density gate never blocks us in the
    test).  Bypasses the per-second rate-limiting in `_tick_flora_spread`.
    The step_count argument is bumped each call so the per-cell RNG
    seed changes between ticks.
    """
    from warpcraft.env.globo.flora_kernels import tick_globo_flora_spread_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(env)
    world_layout_packet = make_world_layout(env)
    env.climate.temperature.fill_(20.0)
    wp.launch(
        tick_globo_flora_spread_kernel,
        dim=(env.num_worlds,),
        inputs=[
            env._cached_world_storage,
            env._cached_materials,
            sliding_packet,
            world_layout_packet,
            env.point_light.level_wp,
            env.climate.tick.weather.temperature,
            env._flora_spread_local_x_wp,
            env._flora_spread_local_y_wp,
            env._flora_spread_local_z_wp,
            env._flora_spread_block_wp,
            env._flora_spread_count_wp,
            float(chance),
            int(density_cap),
            _next_step_wp(env),
            env._cached_light_edits,
        ],
        device=env.device,
    )
    wp.synchronize()


def _seed_single_sari_in_world(env, *, cx: int, cy: int, pz: int) -> None:
    # Clear a 9×9 platform of grassland soil at pz-1, open sky above so noon
    # daylight meets the >= 13 flora-spread gate.
    lo, hi = cx - 4, cx + 5
    env.world.voxels[0, lo:hi, lo:hi, pz - 1] = BLOCK_GRASSLAND_SOIL
    env.world.voxels[0, lo:hi, lo:hi, pz:] = BLOCK_AIR
    # Drop one BLOCK_SARI at the centre.
    env.world.voxels[0, cx, cy, pz] = int(BLOCK_SARI)
    # Patch the per-world flora-spread list to contain exactly that cell.
    env._flora_spread_local_x[0, 0] = cx
    env._flora_spread_local_y[0, 0] = cy
    env._flora_spread_local_z[0, 0] = pz
    env._flora_spread_block[0, 0] = int(BLOCK_SARI)
    env._flora_spread_count[0] = 1


def test_flora_spread_writes_neighbor_cell_when_chance_is_one() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        _seed_single_sari_in_world(env, cx=cx, cy=cy, pz=pz)
        # Run the kernel multiple times so the RNG-picked target hits
        # at least one valid neighbour cell within the 9×9×5 search box.
        # With chance=1 every roll tries to spread, so a few iterations
        # are enough.
        for step in range(8):
            _force_flora_spread_tick(env)
        # Count Sari cells in the 9×9 plane at z=pz; should be ≥ 2
        # (original + at least one spread).
        import torch
        sari_mask = env.world.voxels[
            0, cx - 4 : cx + 5, cy - 4 : cy + 5, pz,
        ] == int(BLOCK_SARI)
        count = int(sari_mask.sum().item())
        assert count >= 2, f"expected at least 2 sari cells after spread, got {count}"
    finally:
        env.close()


def test_flora_spread_skips_when_no_soil_below() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        # Bare stone — flora_spread should not write because the soil
        # gate (materials.food_for_grazing) is false for stone.
        env.world.voxels[0, cx - 4 : cx + 5, cy - 4 : cy + 5, pz - 1] = BLOCK_STONE
        env.world.voxels[0, cx - 4 : cx + 5, cy - 4 : cy + 5, pz : pz + 4] = BLOCK_AIR
        env.world.voxels[0, cx, cy, pz] = int(BLOCK_SARI)
        env._flora_spread_local_x[0, 0] = cx
        env._flora_spread_local_y[0, 0] = cy
        env._flora_spread_local_z[0, 0] = pz
        env._flora_spread_block[0, 0] = int(BLOCK_SARI)
        env._flora_spread_count[0] = 1
        for step in range(8):
            _force_flora_spread_tick(env)
        sari_mask = env.world.voxels[
            0, cx - 4 : cx + 5, cy - 4 : cy + 5, pz,
        ] == int(BLOCK_SARI)
        count = int(sari_mask.sum().item())
        assert count == 1, (
            f"expected exactly 1 sari (the original) on bare stone, got {count}"
        )
    finally:
        env.close()


def _force_mushroom_spread_tick(env, chance: float = 1.0, light_max: int = 99) -> None:
    from warpcraft.env.globo.flora_kernels import tick_globo_mushroom_spread_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(env)
    world_layout_packet = make_world_layout(env)
    wp.launch(
        tick_globo_mushroom_spread_kernel,
        dim=(env.num_worlds,),
        inputs=[
            env._cached_world_storage, env._cached_materials,
            sliding_packet, world_layout_packet, env.point_light.level_wp,
            env._mushroom_local_x_wp, env._mushroom_local_y_wp, env._mushroom_local_z_wp,
            env._mushroom_block_wp, env._mushroom_count_wp,
            float(chance), int(light_max), _next_step_wp(env), env._cached_light_edits,
        ],
        device=env.device,
    )
    wp.synchronize()


def test_mushroom_spread_writes_neighbor_in_shade() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        # Flat 3×3 soil platform with air at pz.  Mushroom_spread's
        # random target lands within ±1 xy at oz=0; the only valid
        # landings are the 8 neighbour cells in the same xy plane.
        lo, hi = cx - 1, cx + 2
        env.world.voxels[0, lo:hi, lo:hi, pz - 1] = BLOCK_GRASSLAND_SOIL
        env.world.voxels[0, lo:hi, lo:hi, pz : pz + 3] = BLOCK_AIR
        env.world.voxels[0, cx, cy, pz] = int(BLOCK_MERKI)
        env.point_light.level[0].fill_(0)
        env._mushroom_local_x[0, 0] = cx
        env._mushroom_local_y[0, 0] = cy
        env._mushroom_local_z[0, 0] = pz
        env._mushroom_block[0, 0] = int(BLOCK_MERKI)
        env._mushroom_count[0] = 1
        # Each tick has ~22 % chance of landing on a valid cell
        # (oz=0 ∧ (ox,oy)≠(0,0) ∧ target is air with soil below).
        # 40 iterations puts P(no spread) at < 1e-4.
        for _ in range(40):
            _force_mushroom_spread_tick(env)
        merki_mask = env.world.voxels[0, lo:hi, lo:hi, pz] == int(BLOCK_MERKI)
        count = int(merki_mask.sum().item())
        assert count >= 2, f"expected ≥ 2 merki after spread in shade, got {count}"
    finally:
        env.close()


def test_mushroom_spread_skips_in_bright_light() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        lo, hi = cx - 1, cx + 2
        for k in range(-2, 4):
            env.world.voxels[0, lo:hi, lo:hi, pz + k - 1] = BLOCK_GRASSLAND_SOIL
            env.world.voxels[0, lo:hi, lo:hi, pz + k] = BLOCK_AIR
        env.world.voxels[0, cx, cy, pz] = int(BLOCK_MERKI)
        # Daylight at the source — mushroom_spread should bail.
        env.point_light.level[0].fill_(15)
        env._mushroom_local_x[0, 0] = cx
        env._mushroom_local_y[0, 0] = cy
        env._mushroom_local_z[0, 0] = pz
        env._mushroom_block[0, 0] = int(BLOCK_MERKI)
        env._mushroom_count[0] = 1
        for _ in range(20):
            _force_mushroom_spread_tick(env, chance=1.0, light_max=14)
        merki_mask = env.world.voxels[
            0, lo:hi, lo:hi, pz - 2 : pz + 2,
        ] == int(BLOCK_MERKI)
        count = int(merki_mask.sum().item())
        assert count == 1, f"expected 1 merki under bright sky, got {count}"
    finally:
        env.close()


def _force_cane_growth_tick(env, chance: float = 1.0, light_min: int = 0, max_height: int = 5) -> None:
    from warpcraft.env.globo.flora_kernels import tick_globo_cane_growth_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(env)
    world_layout_packet = make_world_layout(env)
    env.climate.temperature.fill_(20.0)
    wp.launch(
        tick_globo_cane_growth_kernel,
        dim=(env.num_worlds,),
        inputs=[
            env._cached_world_storage, sliding_packet, world_layout_packet,
            env.point_light.level_wp, env._cached_materials.collision_solid,
            env.climate.tick.weather.temperature,
            env._cane_local_x_wp, env._cane_local_y_wp, env._cane_local_z_wp,
            env._cane_block_wp, env._cane_count_wp,
            float(chance), int(light_min), int(max_height), _next_step_wp(env), env._cached_light_edits,
        ],
        device=env.device,
    )
    wp.synchronize()


def test_cane_growth_extends_stack_upward() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz - 1] = BLOCK_GRASSLAND_SOIL
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz : pz + 6] = BLOCK_AIR
        env.world.voxels[0, cx, cy, pz] = int(BLOCK_GEMEDI)
        env.point_light.level[0].fill_(15)
        env._cane_local_x[0, 0] = cx
        env._cane_local_y[0, 0] = cy
        env._cane_local_z[0, 0] = pz
        env._cane_block[0, 0] = int(BLOCK_GEMEDI)
        env._cane_count[0] = 1
        _force_cane_growth_tick(env)
        assert int(env.world.voxels[0, cx, cy, pz + 1].item()) == int(BLOCK_GEMEDI)
    finally:
        env.close()


def test_cane_growth_stops_at_max_height() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz - 1] = BLOCK_GRASSLAND_SOIL
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz : pz + 8] = BLOCK_AIR
        # Stack 5 canes already → at max height; the cell above should
        # stay air after a tick.
        for k in range(5):
            env.world.voxels[0, cx, cy, pz + k] = int(BLOCK_GEMEDI)
        env.point_light.level[0].fill_(15)
        env._cane_local_x[0, 0] = cx
        env._cane_local_y[0, 0] = cy
        env._cane_local_z[0, 0] = pz
        env._cane_block[0, 0] = int(BLOCK_GEMEDI)
        env._cane_count[0] = 1
        _force_cane_growth_tick(env, max_height=5)
        assert int(env.world.voxels[0, cx, cy, pz + 5].item()) == int(BLOCK_AIR)
    finally:
        env.close()


def _force_surface_spread_tick(env, chance: float = 1.0, light_min: int = 0) -> None:
    from warpcraft.env.globo.flora_kernels import tick_globo_surface_spread_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(env)
    world_layout_packet = make_world_layout(env)
    wp.launch(
        tick_globo_surface_spread_kernel,
        dim=(env.num_worlds,),
        inputs=[
            env._cached_world_storage, sliding_packet, world_layout_packet,
            env.point_light.level_wp, env._cached_materials.collision_solid,
            env._barren_local_x_wp, env._barren_local_y_wp, env._barren_local_z_wp,
            env._barren_count_wp,
            env._soil_sediment_lut_wp,
            int(env._sea_level_z),
            float(chance), int(light_min), _next_step_wp(env), env._time_of_day_wp, env._cached_light_edits,
        ],
        device=env.device,
    )
    wp.synchronize()


def test_surface_spread_converts_barren_to_grass_near_neighbor() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        # 3x3 patch of bare sediment with one grass neighbour.
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz] = int(BLOCK_GRASSLAND_BARREN_SOIL)
        env.world.voxels[0, cx + 1, cy, pz] = int(BLOCK_GRASSLAND_SOIL)
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz + 1] = BLOCK_AIR
        env.point_light.level[0].fill_(15)
        env._barren_local_x[0, 0] = cx
        env._barren_local_y[0, 0] = cy
        env._barren_local_z[0, 0] = pz
        env._barren_count[0] = 1
        _force_surface_spread_tick(env)
        assert int(env.world.voxels[0, cx, cy, pz].item()) == int(BLOCK_GRASSLAND_SOIL)
    finally:
        env.close()


def test_surface_spread_skips_with_no_grass_neighbor() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz] = int(BLOCK_GRASSLAND_BARREN_SOIL)
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz + 1] = BLOCK_AIR
        env.point_light.level[0].fill_(15)
        env._barren_local_x[0, 0] = cx
        env._barren_local_y[0, 0] = cy
        env._barren_local_z[0, 0] = pz
        env._barren_count[0] = 1
        _force_surface_spread_tick(env)
        assert int(env.world.voxels[0, cx, cy, pz].item()) == int(BLOCK_GRASSLAND_BARREN_SOIL)
    finally:
        env.close()


def _force_buried_grass_tick(env, chance: float = 1.0, light_max: int = 10) -> None:
    from warpcraft.env.globo.flora_kernels import tick_globo_buried_grass_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(env)
    world_layout_packet = make_world_layout(env)
    wp.launch(
        tick_globo_buried_grass_kernel,
        dim=(env.num_worlds,),
        inputs=[
            env._cached_world_storage, sliding_packet, world_layout_packet,
            env.point_light.level_wp, env._cached_materials.collision_solid,
            env._grass_local_x_wp, env._grass_local_y_wp, env._grass_local_z_wp,
            env._grass_count_wp,
            env._soil_sediment_lut_wp,
            float(chance), int(light_max), _next_step_wp(env), env._cached_light_edits,
        ],
        device=env.device,
    )
    wp.synchronize()


def test_buried_grass_reverts_to_bare_under_shade() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        env.world.voxels[0, cx, cy, pz] = int(BLOCK_GRASSLAND_SOIL)
        env.world.voxels[0, cx, cy, pz + 1] = BLOCK_STONE  # covered
        env.point_light.level[0].fill_(0)
        env._grass_local_x[0, 0] = cx
        env._grass_local_y[0, 0] = cy
        env._grass_local_z[0, 0] = pz
        env._grass_count[0] = 1
        _force_buried_grass_tick(env)
        assert int(env.world.voxels[0, cx, cy, pz].item()) == int(BLOCK_CLAY)
    finally:
        env.close()


def test_buried_grass_keeps_under_daylight() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        env.world.voxels[0, cx, cy, pz] = int(BLOCK_GRASSLAND_SOIL)
        env.world.voxels[0, cx, cy, pz + 1] = BLOCK_AIR
        env.point_light.level[0].fill_(15)
        env._grass_local_x[0, 0] = cx
        env._grass_local_y[0, 0] = cy
        env._grass_local_z[0, 0] = pz
        env._grass_count[0] = 1
        _force_buried_grass_tick(env)
        assert int(env.world.voxels[0, cx, cy, pz].item()) == int(BLOCK_GRASSLAND_SOIL)
    finally:
        env.close()


def _force_undersea_spread_tick(env, chance: float = 1.0, density_cap: int = 9999) -> None:
    from warpcraft.env.globo.flora_kernels import tick_globo_undersea_spread_kernel
    from warpcraft.engine.runtime_api import build_runtime_sliding_component
    from warpcraft.engine.kernel_components import make_world_layout
    sliding_packet = build_runtime_sliding_component(env)
    world_layout_packet = make_world_layout(env)
    wp.launch(
        tick_globo_undersea_spread_kernel,
        dim=(env.num_worlds,),
        inputs=[
            env._cached_world_storage,
            sliding_packet,
            world_layout_packet,
            env._submerged_flora_pickup_view_wp,
            env._undersea_local_x_wp, env._undersea_local_y_wp, env._undersea_local_z_wp,
            env._undersea_block_wp, env._undersea_substrate_wp,
            env._undersea_count_wp,
            int(BLOCK_WATER),
            float(chance), int(density_cap),
            _next_step_wp(env),
        ],
        device=env.device,
    )
    wp.synchronize()


def test_undersea_spread_kelp_lands_on_gravel_seabed() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        # Build a small underwater patch: gravel seabed at pz-1, a
        # column of water from pz to pz+5 across 5×5 cells.  Source
        # kelp lives in the submerged-flora overlay at (cx, cy, pz).
        lo, hi = cx - 2, cx + 3
        env.world.voxels[0, lo:hi, lo:hi, pz - 1] = BLOCK_GRAVEL
        env.world.voxels[0, lo:hi, lo:hi, pz : pz + 6] = BLOCK_WATER
        env._submerged_flora_window[0, cx, cy, pz] = int(BLOCK_KELP)
        env._undersea_local_x[0, 0] = cx
        env._undersea_local_y[0, 0] = cy
        env._undersea_local_z[0, 0] = pz
        env._undersea_block[0, 0] = int(BLOCK_KELP)
        env._undersea_substrate[0, 0] = int(BLOCK_GRAVEL)
        env._undersea_count[0] = 1
        for _ in range(15):
            _force_undersea_spread_tick(env)
        kelp_mask = env._submerged_flora_window[
            0, lo:hi, lo:hi, pz : pz + 6,
        ] == int(BLOCK_KELP)
        count = int(kelp_mask.sum().item())
        assert count >= 2, f"expected ≥ 2 kelp after undersea spread, got {count}"
    finally:
        env.close()


def test_undersea_spread_skips_on_wrong_substrate() -> None:
    # Seagrass requires sand; if the seabed is gravel the substrate
    # check fails and no spread happens.
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        lo, hi = cx - 2, cx + 3
        env.world.voxels[0, lo:hi, lo:hi, pz - 1] = BLOCK_GRAVEL
        env.world.voxels[0, lo:hi, lo:hi, pz : pz + 6] = BLOCK_WATER
        env._submerged_flora_window[0, cx, cy, pz] = int(BLOCK_SEAGRASS)
        env._undersea_local_x[0, 0] = cx
        env._undersea_local_y[0, 0] = cy
        env._undersea_local_z[0, 0] = pz
        env._undersea_block[0, 0] = int(BLOCK_SEAGRASS)
        env._undersea_substrate[0, 0] = int(BLOCK_SAND)  # but seabed is gravel
        env._undersea_count[0] = 1
        for _ in range(15):
            _force_undersea_spread_tick(env)
        sg_mask = env._submerged_flora_window[
            0, lo:hi, lo:hi, pz : pz + 6,
        ] == int(BLOCK_SEAGRASS)
        count = int(sg_mask.sum().item())
        assert count == 1, f"expected exactly 1 seagrass on wrong substrate, got {count}"
    finally:
        env.close()


def test_generated_world_flora_spreads_through_the_normal_step() -> None:
    # Generated Globo worlds find their flora by scanning each window after
    # reset; the per-step systems must tick from those per-world lists. They
    # used to require the same flora in the (always empty) static source
    # world, so spreading, growth and regrowth never ran in create_globo().
    import torch

    from warpcraft.engine.constants import SIMULATION_DT

    env = _small_globo()
    try:
        spreadable = torch.tensor(env._flora_spread_block_ids(), dtype=env.world.voxels.dtype)
        before = int(torch.isin(env.world.voxels[0], spreadable).sum())
        assert int(env._flora_spread_count[0]) > 0
        env._FLORA_SPREAD_CHANCE_PER_SECOND = 1.0 / SIMULATION_DT
        for _ in range(30):
            clear_actions(env.episode.action)
            env.step()
        after = int(torch.isin(env.world.voxels[0], spreadable).sum())
        assert after > before, (before, after)
    finally:
        env.close()


def test_flora_randomness_in_one_world_ignores_other_worlds_step_counts() -> None:
    # Each world seeds its flora rolls from its own step count. Reading world
    # 0's count made every other world's spreading depend on when world 0
    # last reset.
    import torch

    from warpcraft.engine.constants import SIMULATION_DT

    def world_one_after_spreading(world_zero_offset: int) -> torch.Tensor:
        env = create_globo(
            config=GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(64, 64, 64), weather_dynamic=False),
            num_worlds=2, auto_reset=False, exec_mode=0, render_width=32, render_height=32,
        )
        try:
            env._FLORA_SPREAD_CHANCE_PER_SECOND = 1.0 / SIMULATION_DT
            env.player.step_count[0] += world_zero_offset
            for _ in range(20):
                clear_actions(env.episode.action)
                env.step()
            return env.world.voxels[1].clone()
        finally:
            env.close()

    assert torch.equal(world_one_after_spreading(0), world_one_after_spreading(1000))


def test_canes_grow_in_open_daylight_through_the_normal_step() -> None:
    # Cane growth needs noon light >= 13 above the stack. In the open that is
    # sunlight; the rule used to read only emitter light, so canes never grew.
    import torch

    from warpcraft.engine.constants import SIMULATION_DT

    env = _small_globo()
    try:
        canes = torch.tensor(env._cane_spread_block_ids(), dtype=env.world.voxels.dtype)
        before = int(torch.isin(env.world.voxels[0], canes).sum())
        assert int(env._cane_count[0]) > 0
        # Cane growth requires 10..40 C (day 0 starts cool due to seasonal offset).
        env._active_temperature = 20.0
        env._CANE_GROWTH_CHANCE_PER_SECOND = 1.0 / SIMULATION_DT
        for _ in range(5):
            clear_actions(env.episode.action)
            env.step()
        after = int(torch.isin(env.world.voxels[0], canes).sum())
        assert after > before, (before, after)
    finally:
        env.close()


def test_plants_act_at_their_per_step_chance_when_walked_by_gaps() -> None:
    # Plant systems pick acting cells by geometric gaps instead of rolling
    # every cell. Each cell must still act with the per-step chance: 512
    # shaded grass cells at 5% per step lose 1 - 0.95**10 (40.1%) of their
    # grass over ten steps, give or take a few percent.
    from warpcraft.engine.constants import SIMULATION_DT

    env = _small_globo()
    try:
        z = 30
        cells = [(x, y) for x in range(8, 56, 2) for y in range(8, 56, 2)][:512]
        for slot, (x, y) in enumerate(cells):
            env.world.voxels[0, x, y, z] = BLOCK_GRASSLAND_SOIL
            env.world.voxels[0, x, y, z + 1] = BLOCK_STONE
            env._grass_local_x[0, slot], env._grass_local_y[0, slot], env._grass_local_z[0, slot] = x, y, z
        env._grass_count[0] = len(cells)
        env._BURIED_GRASS_CHANCE_PER_SECOND = 0.05 / SIMULATION_DT
        for _ in range(10):
            clear_actions(env.episode.action)
            env.step()
        died = sum(int(env.world.voxels[0, x, y, z]) == int(BLOCK_CLAY) for x, y in cells)
        expected = len(cells) * (1.0 - 0.95 ** 10)
        spread = 5.0 * (len(cells) * 0.401 * 0.599) ** 0.5
        assert abs(died - expected) < spread, (died, expected)
    finally:
        env.close()
