from __future__ import annotations

import pytest
import warp as wp

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_LAVA, BLOCK_STONE, SIMULATION_DT
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.blocks import BLOCK_GRASSLAND_SOIL
from warpcraft.env.globo.flora import BLOCK_EMBER, BLOCK_FLAME, BLOCK_THORNS

# Each test boots a full Globo env — cold Warp compile is minutes.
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


def _seed_flame_with_source(env, *, fx: int, fy: int, fz: int, sx: int, sy: int, sz: int, ttl: float = 1.0) -> None:
    env.world.voxels[0, sx, sy, sz] = int(BLOCK_THORNS)
    env._inject_globo_flame(
        world=0, local_x=fx, local_y=fy, local_z=fz,
        source_x=sx, source_y=sy, source_z=sz, ttl=ttl,
    )


def _force_fire_tick(env) -> None:
    env._tick_fire()
    wp.synchronize()


def test_flame_burns_out_into_ember_when_ttl_expires() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        # 3×3 grassland platform with air column; flame at (cx, cy, pz)
        # and the burning source (thorns) at (cx, cy, pz - 1).
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz - 2] = BLOCK_GRASSLAND_SOIL
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz - 1] = BLOCK_AIR
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz : pz + 3] = BLOCK_AIR
        _seed_flame_with_source(
            env, fx=cx, fy=cy, fz=pz,
            sx=cx, sy=cy, sz=pz - 1,
            # Bypass the burn-time: 0.01 < SIMULATION_DT, so the next
            # tick decrements ttl below zero and triggers the burnout
            # branch.
            ttl=0.001,
        )
        _force_fire_tick(env)
        # Flame cell is now air; source is now ember.
        assert int(env.world.voxels[0, cx, cy, pz].item()) == int(BLOCK_AIR)
        assert int(env.world.voxels[0, cx, cy, pz - 1].item()) == int(BLOCK_EMBER)
    finally:
        env.close()


def test_flame_dies_when_source_is_broken() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz - 2] = BLOCK_GRASSLAND_SOIL
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz - 1] = BLOCK_AIR
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz : pz + 3] = BLOCK_AIR
        _seed_flame_with_source(
            env, fx=cx, fy=cy, fz=pz,
            sx=cx, sy=cy, sz=pz - 1,
            ttl=0.001,
        )
        # Player breaks the burning source before the on_timer fires.
        env.world.voxels[0, cx, cy, pz - 1] = BLOCK_AIR
        _force_fire_tick(env)
        # Flame extinguishes (no source), no ember spawned.
        assert int(env.world.voxels[0, cx, cy, pz].item()) == int(BLOCK_AIR)
        assert int(env.world.voxels[0, cx, cy, pz - 1].item()) == int(BLOCK_AIR)
    finally:
        env.close()


def test_flame_damages_player_via_damage_per_second() -> None:
    # BLOCK_FLAME has `damage_per_second = 200`.  The existing engine
    # contact-damage path applies this to a player overlapping the
    # cell; we verify the wiring lands.
    env = _small_globo()
    try:
        foot_z = 40
        env.world.voxels[0, 18:24, 18:24, foot_z - 1] = BLOCK_STONE
        env.world.voxels[0, 18:24, 18:24, foot_z : foot_z + 6] = BLOCK_AIR
        env.world.voxels[0, 20, 20, foot_z] = int(BLOCK_FLAME)
        env.player.pos[0, 0] = 20.5
        env.player.pos[0, 1] = 20.5
        env.player.pos[0, 2] = float(foot_z)
        env.player.vel[0].zero_()
        env.player.on_ground[0] = 1
        env.player.health[0] = 1000.0
        # Align step_count to the survival tick so contact damage fires.
        env.player.step_count[0] = 58
        from warpcraft.utils.action_tensor_contract import clear_actions
        clear_actions(env.episode.action)
        env.step()
        env.step()
        hp_after = float(env.player.health[0].item())
        assert hp_after < 1000.0, f"expected flame contact damage, hp_after={hp_after}"
    finally:
        env.close()


def test_flame_extinguished_when_rain_active() -> None:
    env = create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(64, 64, 64),
            world_shape=(64, 64, 64),
            weather_dynamic=False,
            weather="overcast_rain",
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )
    try:
        cx, cy, pz = 32, 32, 30
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz - 2] = BLOCK_GRASSLAND_SOIL
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz - 1] = BLOCK_AIR
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, pz:] = BLOCK_AIR
        _seed_flame_with_source(
            env, fx=cx, fy=cy, fz=pz,
            sx=cx, sy=cy, sz=pz - 1,
            ttl=0.001,
        )
        # Only overcast_rain/overcast_heavy_rain/thunderstorm/superstorm
        # (and snowstorm/overcast_snow*) count as gameplay rain/snow.
        assert int(env._rain_active[0].item()) == 1
        _force_fire_tick(env)
        assert int(env.world.voxels[0, cx, cy, pz].item()) == int(BLOCK_AIR)
    finally:
        env.close()


def test_lightning_ignite_writes_flame_when_chance_is_one() -> None:
    # Force a storm event, then let step/render run the real ignition and
    # queued-edit drain so a strike deterministically ignites the platform.
    env = create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(64, 64, 64),
            world_shape=(64, 64, 64),
            weather_dynamic=False,
            weather="thunderstorm",
            lightning_ignite_chance_per_strike=1.0,
            lightning_range_horizontal=0.0,  # strike directly under player
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )
    try:
        # Drop the player onto a stone platform above sea level under open
        # sky, so the bolt falls straight onto the platform.
        from warpcraft.env.globo.flora import BLOCK_FLAME
        cx, cy = 32, 32
        foot_z = env._sea_level_z + 5
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, foot_z - 1] = BLOCK_STONE
        env.world.voxels[0, cx - 1 : cx + 2, cy - 1 : cy + 2, foot_z :] = BLOCK_AIR
        env.player.pos[0, 0] = float(cx) + 0.5
        env.player.pos[0, 1] = float(cy) + 0.5
        env.player.pos[0, 2] = float(foot_z)
        env.player.vel[0].zero_()
        env.player.on_ground[0] = 1

        # Weather state is allocated at construction. Advance an existing
        # burst to the ignition phase on the next real simulation tick.
        from warpcraft.env.globo.weather_kernels import _LIGHTNING_BURST_FLASH_AT_A
        env.render()
        env._reset_globo_fire_state()
        env._lightning_burst_counter.fill_(int(_LIGHTNING_BURST_FLASH_AT_A) + 1)
        env.step()
        env.render(force=True)
        wp.synchronize()
        # The seabed is the stone column at foot_z-1 and the strike
        # picks up the player's (x, y).  The air cell above the
        # seabed is at foot_z, where the flame should land.
        assert int(env.world.voxels[0, cx, cy, foot_z].item()) == int(BLOCK_FLAME)
        assert int(env._flame_count[0].item()) >= 1
    finally:
        env.close()


def test_lava_spark_spawns_nearby_ember() -> None:
    env = _small_globo()
    try:
        # Seed one lava source and force its chance to one; stepping must
        # generate the ember and drain its queued voxel edit into the world.
        cx, cy, pz = 32, 32, 30
        env.world.voxels[0, cx, cy, pz] = int(BLOCK_LAVA)
        env.world.voxels[0, cx - 2 : cx + 3, cy - 2 : cy + 3, pz + 1] = BLOCK_AIR
        env._lava_local_x[0, 0] = cx
        env._lava_local_y[0, 0] = cy
        env._lava_local_z[0, 0] = pz
        env._lava_count[0] = 1
        env._LAVA_SPARK_PER_SECOND = 1.0 / SIMULATION_DT
        env.step()
        env.render(force=True)
        wp.synchronize()
        # An ember should have been written somewhere in the 5×5×5 box
        # around the lava cell.
        import torch
        box = env.world.voxels[0, cx - 2 : cx + 3, cy - 2 : cy + 3, pz - 2 : pz + 3]
        assert int((box == int(BLOCK_EMBER)).sum().item()) >= 1, (
            "expected lava spark to write an ember in the 5×5×5 box"
        )
        assert int(env._ember_count[0].item()) >= 1
        # The ember's glow is applied as an incremental light edit; it must
        # equal a full point-light recompute of the window.
        from warpcraft.engine.light_state import update_point_light
        ember = (env.world.voxels[0] == int(BLOCK_EMBER)).nonzero()[0].tolist()
        produced = env.point_light.level.clone()
        assert int(produced[0, ember[0], ember[1], ember[2]]) > 0
        env.point_light.dirty.fill_(1)
        update_point_light(env)
        window = (slice(None), slice(0, env.window_x), slice(0, env.window_y))
        assert torch.equal(produced[window], env.point_light.level[window])
    finally:
        env.close()


_EXEC_MODES = [0, pytest.param(1, marks=pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA"))]


def _sliding_globo(exec_mode: int):
    from warpcraft.engine.worldgen_noise import WorldGenMode
    return create_globo(
        config=GloboConfig(world_seed=7, world_size=(256, 64, 256), world_shape=(64, 64, 256),
                           seed_mode=WorldGenMode.STABLE_PER_AGENT, weather_dynamic=False),
        num_worlds=1, auto_reset=False, exec_mode=exec_mode, render_width=16, render_height=16,
    )


def _light_flame(env, local_x: int, local_y: int, local_z: int) -> None:
    # A flame recorded in the persistent edits, as gameplay places one, over
    # a flammable block, with a full burn ahead of it.
    ox, oy, oz = int(env.sliding.window_origin_x[0]), int(env.sliding.window_origin_y[0]), int(env.window_origin_z)
    env.edit_voxels([[ox + local_x, oy + local_y, oz + local_z - 1], [ox + local_x, oy + local_y, oz + local_z]],
                    [int(BLOCK_THORNS), int(BLOCK_FLAME)], world_indices=[0])
    env._inject_globo_flame(world=0, local_x=local_x, local_y=local_y, local_z=local_z,
                            source_x=local_x, source_y=local_y, source_z=local_z - 1, ttl=35.0)


def _block_at(env, local_x: int, local_y: int, local_z: int) -> int:
    from warpcraft.engine.window_page_ring import page_ring_local_xy_to_physical_xy
    px, py = page_ring_local_xy_to_physical_xy(
        local_x, local_y, ring_base_px=int(env.sliding.ring_base_px[0]), ring_base_py=int(env.sliding.ring_base_py[0]),
        world_x=int(env.world.voxels.shape[1]), world_y=int(env.world.voxels.shape[2]))
    return int(env.world.voxels[0, px, py, local_z])


def _flames(env) -> list[tuple[int, int, int]]:
    count = int(env._flame_count[0])
    return [(int(env._flame_local_x[0, i]), int(env._flame_local_y[0, i]), int(env._flame_local_z[0, i]))
            for i in range(count)]


@pytest.mark.parametrize("exec_mode", _EXEC_MODES, ids=["cpu", "cuda"])
def test_flames_follow_window_slides_and_burn_out_beyond_the_window(exec_mode) -> None:
    # The fire tick runs on the step the window slides, so the flame list
    # must already have moved; it used to move only after the tick, which then
    # read the wrong cell and dropped every flame while its block burned on.
    # A flame carried out of the window burns out where it stands instead of
    # coming back as an untracked flame.
    from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
    page = WINDOW_PAGE_SIZE_XY
    env = _sliding_globo(exec_mode)
    try:
        z = 200
        _light_flame(env, 40, 30, z)
        _light_flame(env, 2, 30, z)
        origin = int(env.sliding.window_origin_x[0])
        for direction in (1, 1):
            env.player.pos[0, 0] = float(env.window_x // 2 + direction * page)
            env.player.pos[0, 2] = 220.0
            env.episode.action.zero_()
            env.step()
        assert int(env.sliding.window_origin_x[0]) == origin + 2 * page
        assert _flames(env) == [(40 - 2 * page, 30, z)]
        assert 34.0 < float(env._flame_ttl[0, 0]) < 35.0
        assert _block_at(env, 40 - 2 * page, 30, z) == int(BLOCK_FLAME)

        for direction in (-1, -1):
            env.player.pos[0, 0] = float(env.window_x // 2 + direction * page)
            env.player.pos[0, 2] = 220.0
            env.episode.action.zero_()
            env.step()
        assert int(env.sliding.window_origin_x[0]) == origin
        assert _flames(env) == [(40, 30, z)]
        assert _block_at(env, 40, 30, z) == int(BLOCK_FLAME)
        assert _block_at(env, 2, 30, z) == int(BLOCK_AIR)
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", _EXEC_MODES, ids=["cpu", "cuda"])
def test_recenter_keeps_flames_in_the_new_window_and_burns_out_the_rest(exec_mode) -> None:
    # A recenter rescans the block lists, but flames carry timers a scan
    # cannot recover, so they move with the origin instead. They used to
    # keep their old cells, which named different blocks in the new window.
    from warpcraft.engine.player_position import set_player_position
    env = _sliding_globo(exec_mode)
    try:
        z = 200
        _light_flame(env, 50, 30, z)
        _light_flame(env, 5, 30, z)
        ox, oy = int(env.sliding.window_origin_x[0]), int(env.sliding.window_origin_y[0])
        set_player_position(env, pos=[ox + 72.5, oy + 32.5, 220.0], world_indices=[0])
        shift = int(env.sliding.window_origin_x[0]) - ox
        assert 5 - shift < 0 <= 50 - shift, shift
        assert _flames(env)[0] == (50 - shift, 30, z)
        assert _block_at(env, 50 - shift, 30, z) == int(BLOCK_FLAME)
        env.episode.action.zero_()
        env.step()
        assert _flames(env) == [(50 - shift, 30, z)]
        assert float(env._flame_ttl[0, 0]) < 35.0

        set_player_position(env, pos=[ox + 32.5, oy + 32.5, 220.0], world_indices=[0])
        assert int(env.sliding.window_origin_x[0]) == ox
        assert _block_at(env, 50, 30, z) == int(BLOCK_FLAME)
        assert _block_at(env, 5, 30, z) == int(BLOCK_AIR)
    finally:
        env.close()


def test_fire_lists_reuse_burnt_out_slots_and_start_no_fire_when_full() -> None:
    # Burnt-out entries used to keep their slots, so once a list had held its
    # capacity in one episode every later fire was placed with no entry and
    # burned forever. Now a tick drops spent entries, and a fire starts only
    # when its list has a free slot.
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        cap = int(env._MAX_EMBERS_PER_WORLD)
        env.world.voxels[0, cx, cy, pz] = int(BLOCK_LAVA)
        env.world.voxels[0, cx - 2 : cx + 3, cy - 2 : cy + 3, pz - 2 : pz + 3][env.world.voxels[0, cx - 2 : cx + 3, cy - 2 : cy + 3, pz - 2 : pz + 3] != int(BLOCK_LAVA)] = BLOCK_AIR
        env._lava_local_x[0, 0], env._lava_local_y[0, 0], env._lava_local_z[0, 0] = cx, cy, pz
        env._lava_count[0] = 1
        env._LAVA_SPARK_PER_SECOND = 1.0 / SIMULATION_DT

        # A full list of live embers, laid on a slab away from the lava.
        cells = [(x, y) for x in range(4, 20) for y in range(4, 20)][:cap]
        for slot, (x, y) in enumerate(cells):
            env.world.voxels[0, x, y, 10] = int(BLOCK_EMBER)
            env._ember_local_x[0, slot], env._ember_local_y[0, slot], env._ember_local_z[0, slot] = x, y, 10
        env._ember_ttl[0, :cap] = 30.0
        env._ember_count[0] = cap
        _force_fire_tick(env)
        box = env.world.voxels[0, cx - 2 : cx + 3, cy - 2 : cy + 3, pz - 2 : pz + 3]
        assert int((box == int(BLOCK_EMBER)).sum()) == 0, "a spark placed an ember the full list could not hold"
        assert int(env._ember_count[0]) == cap

        # Every ember reaches its 30s check under exposed rain and extinguishes;
        # their slots free up and the next spark is tracked.
        env.world.voxels[0, 4:20, 4:20, 11:] = BLOCK_AIR
        env.world.voxels[0, cx - 2 : cx + 3, cy - 2 : cy + 3, pz + 1:] = BLOCK_AIR
        env._rain_active.fill_(1)
        env._ember_ttl[0, :cap] = 0.001
        _force_fire_tick(env)
        box = env.world.voxels[0, cx - 2 : cx + 3, cy - 2 : cy + 3, pz - 2 : pz + 3]
        assert int((box == int(BLOCK_EMBER)).sum()) == 1
        assert int(env._ember_count[0]) == 1
        env._LAVA_SPARK_PER_SECOND = 0.0
        env._ember_ttl[0, 0] = 0.001
        _force_fire_tick(env)
        box = env.world.voxels[0, cx - 2 : cx + 3, cy - 2 : cy + 3, pz - 2 : pz + 3]
        assert int((box == int(BLOCK_EMBER)).sum()) == 0, "the tracked ember did not burn out"
        assert int(env._ember_count[0]) == 0
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", _EXEC_MODES, ids=["cpu", "cuda"])
def test_lightning_sets_fire_to_the_ground_it_strikes(exec_mode) -> None:
    # The damage strike and the ignition used to draw separate random
    # columns, so a bolt hurt one place and set fire to another.
    from warpcraft.env.globo.weather_kernels import _LIGHTNING_BURST_FLASH_AT_A
    env = create_globo(
        config=GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(64, 64, 64), weather_dynamic=False,
                           weather="thunderstorm", lightning_strike_damage=0.0,
                           lightning_ignite_chance_per_strike=1.0, lightning_range_horizontal=24.0),
        num_worlds=1, auto_reset=False, exec_mode=exec_mode, render_width=16, render_height=16,
    )
    try:
        ground = env._sea_level_z + 4
        env.world.voxels[0, 14:50, 14:50, ground] = BLOCK_STONE
        env.world.voxels[0, 14:50, 14:50, ground + 1 :] = BLOCK_AIR
        env.player.pos[0] = env.player.pos.new_tensor([32.5, 32.5, float(ground + 1)])
        env.player.vel.zero_()
        env.player.on_ground.fill_(1)
        env.render()
        env._reset_globo_fire_state()
        env._lightning_burst_counter.fill_(int(_LIGHTNING_BURST_FLASH_AT_A) + 1)
        env.episode.action.zero_()
        env.step()
        strike = env._lightning_strike
        column = (int(strike.column_x.numpy()[0]), int(strike.column_y.numpy()[0]))
        assert int(strike.ground_z.numpy()[0]) == ground
        assert (column[0], column[1]) != (32, 32)
        assert _flames(env) == [(column[0], column[1], ground + 1)]
        assert int(env.world.voxels[0, column[0], column[1], ground + 1]) == int(BLOCK_FLAME)
    finally:
        env.close()


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_fire_spreads_the_same_way_on_every_cuda_run() -> None:
    # Flames and embers used to tick one thread per slot and claim list slots
    # and edit-queue slots with atomics, so a spreading fire grew different
    # flame lists, and different worlds, from run to run.
    import torch

    def burn():
        env = create_globo(
            config=GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(64, 64, 64), weather_dynamic=False),
            num_worlds=4, auto_reset=False, exec_mode=1, render_width=16, render_height=16,
        )
        try:
            env.world.voxels[:, 16:48, 16:48, 20:24] = int(BLOCK_THORNS)
            env.world.voxels[:, 16:48, 16:48, 24:30] = BLOCK_AIR
            for slot, (x, y) in enumerate([(20, 20), (40, 24), (24, 40), (36, 36)]):
                env.world.voxels[:, x, y, 23] = int(BLOCK_EMBER)
                env._ember_local_x[:, slot], env._ember_local_y[:, slot], env._ember_local_z[:, slot] = x, y, 23
            env._ember_ttl[:, :4] = 0.001
            env._ember_count.fill_(4)
            for _ in range(60):
                # Embers check spread on their 30s timer expiry; expire
                # active embers each tick so 60 steps exercise 60 spread cycles.
                env._ember_ttl.clamp_(max=0.001)
                _force_fire_tick(env)
            assert int(env._flame_count.min()) > 4
            return (env.world.voxels.clone(), env._flame_local_x.clone(), env._flame_local_y.clone(),
                    env._flame_local_z.clone(), env._flame_count.clone(), env._ember_count.clone())
        finally:
            env.close()

    first, second = burn(), burn()
    for a, b in zip(first, second):
        assert torch.equal(a, b)


def test_a_firepuffin_starts_no_ember_while_the_ember_list_is_full() -> None:
    # Firepuffins drop embers into the same list as lava sparks. With the list
    # full, an emitted ember had no entry and smouldered forever.
    from warpcraft.utils.action_tensor_contract import clear_actions
    env = _small_globo()
    try:
        cap = int(env._MAX_EMBERS_PER_WORLD)
        firepuffin = int(env._species_id_for_name("firepuffin"))
        cx, cy, pz = 32, 32, 40
        env.world.voxels[0, cx - 4 : cx + 5, cy - 4 : cy + 5, pz - 1] = BLOCK_STONE
        env.world.voxels[0, cx - 4 : cx + 5, cy - 4 : cy + 5, pz : pz + 6] = BLOCK_AIR
        mobs = env.mobs
        mobs.alive[0].zero_()
        mobs.hp[0].zero_()
        mobs.alive[0, 0] = 1
        mobs.species_id[0, 0] = firepuffin
        wp.to_torch(env._mob_window_state.homes.species)[0, 0] = firepuffin
        mobs.hp[0, 0] = 100.0
        mobs.energy[0, 0] = 1000.0
        mobs.ai_state[0, 0] = 0
        mobs.pos[0, 0] = mobs.pos.new_tensor([cx + 0.5, cy + 0.5, float(pz)])
        table = env._species_table
        chance = table.emission_chance_per_second.numpy()
        chance[firepuffin] = 1.0 / SIMULATION_DT
        table.emission_chance_per_second.assign(chance)
        blast = table.blast_chance_per_second.numpy()
        blast[firepuffin] = 0.0
        table.blast_chance_per_second.assign(blast)

        cells = [(x, y) for x in range(4, 20) for y in range(4, 20)][:cap]
        for slot, (x, y) in enumerate(cells):
            env.world.voxels[0, x, y, 10] = int(BLOCK_EMBER)
            env._ember_local_x[0, slot], env._ember_local_y[0, slot], env._ember_local_z[0, slot] = x, y, 10
        env._ember_ttl[0, :cap] = 30.0
        env._ember_count[0] = cap
        # The ember lands in a random cell around the firepuffin's feet, so
        # give it several tries at an air cell.
        for _ in range(8):
            clear_actions(env.episode.action)
            env.step()
        near = env.world.voxels[0, cx - 4 : cx + 5, cy - 4 : cy + 5, pz - 2 : pz + 4]
        assert int((near == int(BLOCK_EMBER)).sum()) == 0, "the firepuffin placed an ember the full list could not hold"
        assert int(env._ember_count[0]) == cap

        env._ember_ttl[0, :cap] = 0.001
        for _ in range(3):
            clear_actions(env.episode.action)
            env.step()
        near = env.world.voxels[0, cx - 4 : cx + 5, cy - 4 : cy + 5, pz - 2 : pz + 4]
        placed = int((near == int(BLOCK_EMBER)).sum())
        assert placed >= 1 and int(env._ember_count[0]) >= placed
    finally:
        env.close()
