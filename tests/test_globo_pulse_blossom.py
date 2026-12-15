from __future__ import annotations

import pytest
import torch

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE, SIMULATION_DT
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.flora import BLOCK_PULSE_BLOSSOM, BLOCK_PULSE_BLOSSOM_ON
from warpcraft.utils.action_tensor_contract import clear_actions

# Each test instantiates a full Globo env (~10 s warm-cache, several
# minutes on a cold Warp cache).  Skipped by default so the CI job
# timeout doesn't blow up; run with `-m "slow"` to include.
pytestmark = pytest.mark.slow


def _small_globo():
    return create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(64, 64, 64),
            world_shape=(64, 64, 64),
            weather_dynamic=False,
            # Tight timings — one pulse cycle in a handful of steps so
            # the tests don't have to spin for whole seconds.
            pulse_blossom_active_warmup_seconds=0.0,
            pulse_blossom_pulse_interval_seconds=SIMULATION_DT,
            pulse_blossom_pulse_count=3,
            pulse_blossom_dormant_min_seconds=10.0,
            pulse_blossom_dormant_max_seconds=10.0,
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )


def _place_flat_platform(env, cx: int, cy: int, pz: int, radius: int = 3) -> None:
    lo, hi = cx - radius, cx + radius + 1
    env.world.voxels[0, lo:hi, lo:hi, pz - 1] = BLOCK_STONE
    env.world.voxels[0, lo:hi, lo:hi, pz : pz + 4] = BLOCK_AIR


def _put_player_at(env, x: float, y: float, z: float) -> None:
    env.player.pos[0, 0] = x
    env.player.pos[0, 1] = y
    env.player.pos[0, 2] = z
    env.player.vel[0].zero_()
    env.player.on_ground[0] = 1


def test_pulse_blossom_dormant_swaps_to_active_when_timer_expires() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        _place_flat_platform(env, cx, cy, pz)
        _put_player_at(env, cx + 0.5, cy + 0.5, float(pz))
        # Blossom one block away from the player, dormant, timer 0 so
        # the very next tick should swap it to the active node.
        env._inject_globo_pulse_blossom(
            world=0, local_x=cx + 1, local_y=cy, local_z=pz,
            state=0, timer=0.0,
        )
        clear_actions(env.episode.action)
        env.step()
        assert (
            int(env.world.voxels[0, cx + 1, cy, pz].item())
            == int(BLOCK_PULSE_BLOSSOM_ON)
        )
    finally:
        env.close()


def test_pulse_blossom_active_damages_nearby_player() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        _place_flat_platform(env, cx, cy, pz)
        _put_player_at(env, cx + 0.5, cy + 0.5, float(pz))
        env.player.health[0] = env.config.health_max
        # Inject a blossom already in the active-on voxel state, with
        # the warmup already elapsed.  State 1 (warmup-just-finished)
        # advances to state 2 next tick; state 2 damages.
        env._inject_globo_pulse_blossom(
            world=0, local_x=cx + 1, local_y=cy, local_z=pz,
            state=1, timer=0.0,
        )
        # Manually replace the voxel with the active variant — the
        # injector defaults to the dormant block but we want the
        # active phase under test, so override.
        env.world.voxels[0, cx + 1, cy, pz] = int(BLOCK_PULSE_BLOSSOM_ON)
        clear_actions(env.episode.action)
        hp_before = float(env.player.health[0].item())
        # First step: state 1 → 2, no damage yet (matches Luanti
        # p1 == 1 branch).
        env.step()
        # Second step: state 2 fires the first damage pulse.
        env.step()
        hp_after = float(env.player.health[0].item())
        assert hp_after < hp_before, (
            f"player should have taken pulse_blossom damage; "
            f"hp_before={hp_before} hp_after={hp_after}"
        )
        # Damage is ~200 per pulse minus the small ambient drain that
        # may apply on a single step; check we lost the bulk of it.
        assert (hp_before - hp_after) >= 150.0
    finally:
        env.close()


def test_pulse_blossom_active_returns_to_dormant_after_pulse_count() -> None:
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        _place_flat_platform(env, cx, cy, pz)
        _put_player_at(env, cx + 0.5, cy + 0.5, float(pz))
        env.player.health[0] = env.config.health_max
        # State `pulse_count + 2` lands on the "active phase
        # exhausted" branch: the next tick should swap the voxel back
        # to dormant pulse_blossom.
        env._inject_globo_pulse_blossom(
            world=0, local_x=cx + 1, local_y=cy, local_z=pz,
            state=env.config.pulse_blossom_pulse_count + 2,
            timer=0.0,
        )
        env.world.voxels[0, cx + 1, cy, pz] = int(BLOCK_PULSE_BLOSSOM_ON)
        clear_actions(env.episode.action)
        env.step()
        assert (
            int(env.world.voxels[0, cx + 1, cy, pz].item())
            == int(BLOCK_PULSE_BLOSSOM)
        )
        assert int(env._pb_state[0, 0].item()) == 0
    finally:
        env.close()


def test_pulse_blossom_skips_when_voxel_broken() -> None:
    # If the player has broken the pulse_blossom (cell is now air), the
    # state machine should not crash or keep firing — it just resets
    # the timer.
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        _place_flat_platform(env, cx, cy, pz)
        _put_player_at(env, cx + 0.5, cy + 0.5, float(pz))
        env.player.health[0] = env.config.health_max
        env._inject_globo_pulse_blossom(
            world=0, local_x=cx + 1, local_y=cy, local_z=pz,
            state=2, timer=0.0,
        )
        # Player has broken the bloom — voxel is air.
        env.world.voxels[0, cx + 1, cy, pz] = int(BLOCK_AIR)
        clear_actions(env.episode.action)
        hp_before = float(env.player.health[0].item())
        env.step()
        hp_after = float(env.player.health[0].item())
        # No pulse should fire because the voxel is gone.  Allow a
        # tiny survival/body-temp drain.
        assert (hp_before - hp_after) < 10.0
        # State should have reverted to dormant.
        assert int(env._pb_state[0, 0].item()) == 0
    finally:
        env.close()


@pytest.mark.parametrize("execution", ["cpu", "cuda", "captured"])
def test_generated_on_blossoms_cycle_damage_and_keep_their_own_rescan_phase(execution):
    if execution != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from warpcraft.engine.worldgen_noise import WorldGenMode
    env = create_globo(GloboConfig(world_seed=7, world_size=(64,64,256),
        world_shape=(64,64,256), seed_mode=WorldGenMode.STABLE_PER_AGENT,
        weather_dynamic=False, day_night_render_interval=1000,
        pulse_blossom_active_warmup_seconds=2*SIMULATION_DT,
        pulse_blossom_pulse_interval_seconds=SIMULATION_DT, pulse_blossom_pulse_count=2,
        pulse_blossom_pulse_damage=50., pulse_blossom_dormant_min_seconds=3*SIMULATION_DT,
        pulse_blossom_dormant_max_seconds=3*SIMULATION_DT),
        num_worlds=3, auto_reset=False, exec_mode=int(execution != "cpu"),
        render_width=16, render_height=16)
    try:
        # This is a real seeded placement (worldgen places dormant pulse_blossom).
        generated = torch.nonzero(env.world.voxels[2] == int(BLOCK_PULSE_BLOSSOM))
        assert len(generated) > 0
        assert int(env._pb_count[2]) == len(generated)
        x,y,z = map(int, generated[0].tolist())
        # Keep the short damage scenario in this window; recentering is covered
        # separately below. Build only the adjacent player's footing.
        env.sliding.sliding_enabled.zero_()
        env.world.voxels[2,x+1,y,z-1] = BLOCK_STONE
        env.world.voxels[2,x+1,y,z:z+4] = BLOCK_AIR
        env.player.pos[2] = torch.tensor([x+1., y+0.5, float(z)], device=env.torch_device)
        env.player.vel[2].zero_()
        env.player.health[2] = env.config.health_max
        # The pulse checks live actors even when these stationary diagnostic
        # actors are outside the ordinary active movement count.
        env.mobs.alive[2,:2] = 1
        env.mobs.ai_state[2,:2] = 0
        env.mobs.hp[2,:2] = 500.
        env.mobs.pos[2,0] = torch.tensor([x+1.,y+0.5,float(z)],device=env.torch_device)
        env.mobs.pos[2,1] = torch.tensor([x+12.,y+0.5,float(z)],device=env.torch_device)
        env.use_graph_capture = execution == "captured"
        env.episode.render_dirty.fill_(1)
        lit, dark, health = [], [], []
        previous_block = int(BLOCK_PULSE_BLOSSOM)
        for _ in range(16):
            env.episode.action.zero_()
            env.step()
            block = int(env.world.voxels[2,x,y,z])
            if block != previous_block:
                assert int(env.episode.render_dirty[2]) != 0
            env.render()
            previous_block = block
            if block == int(BLOCK_PULSE_BLOSSOM_ON):
                lit.append(int(env.point_light.level[2,x,y,z]))
            else:
                assert block == int(BLOCK_PULSE_BLOSSOM)
                dark.append(int(env.point_light.level[2,x,y,z]))
            health.append(float(env.player.health[2]))
        assert lit and dark and min(lit) >= 10 and min(dark) < min(lit)
        assert min(health) < env.config.health_max - 90.
        assert float(env.mobs.hp[2,0]) <= 400.
        # Survival can regenerate a little HP, but a distant actor takes none
        # of the 50-HP pulse damage.
        assert 500. <= float(env.mobs.hp[2,1]) < 501.

        # Repeated full scans may reorder atomic slots. Source coordinates
        # identify the outgoing phase rather than that incidental slot number.
        indices = torch.tensor([2],dtype=torch.int32,device=env.torch_device)
        for _ in range(10):
            previous = {tuple(p): (int(s),float(t)) for p,s,t in zip(
                env._pb_source_coordinates[2].cpu().tolist(),
                env._pb_state[2].cpu().tolist(),env._pb_timer[2].cpu().tolist())
                if p[0] != -2147483647}
            env._scan_special_blocks_batched(indices)
            for slot in range(int(env._pb_count[2])):
                position = tuple(env._pb_source_coordinates[2,slot].cpu().tolist())
                assert int(env._pb_state[2,slot]) == previous[position][0]
                assert float(env._pb_timer[2,slot]) == pytest.approx(previous[position][1])
        untouched = env._pb_state[2].clone(), env._pb_timer[2].clone()
        env.reset([0])
        torch.testing.assert_close(env._pb_state[2],untouched[0])
        torch.testing.assert_close(env._pb_timer[2],untouched[1])
    finally:
        env.close()


@pytest.mark.parametrize("execution", ["cpu", "cuda", "captured"])
def test_generated_blossom_window_revisit_registers_a_fresh_valid_cycle(execution):
    if execution != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from warpcraft.engine.worldgen_noise import WorldGenMode
    from warpcraft.engine.player_position import set_player_position
    from warpcraft.engine.window_page_ring import page_ring_local_xy_to_physical_xy
    env = create_globo(GloboConfig(world_seed=7,world_size=(128,64,256),
        world_shape=(64,64,256),seed_mode=WorldGenMode.STABLE_PER_AGENT,
        weather_dynamic=False),num_worlds=3,auto_reset=False,exec_mode=int(execution != "cpu"),
        render_width=16,render_height=16)
    try:
        assert env.sliding_enabled_default == 1
        assert int(env._pb_count[2]) > 0
        env.use_graph_capture = execution == "captured"
        # Leave the original generated region, then return far enough that
        # the public positioning API genuinely reconstructs a different window.
        for x in (120.,32.):
            set_player_position(env, pos=[x,32.,160.],world_indices=[2])
            env.step()
            env.render(force=True)
        env.step()
        assert int(env._pb_count[2]) > 0
        for slot in range(int(env._pb_count[2])):
            x,y,z = (int(a[2,slot]) for a in (env._pb_local_x,env._pb_local_y,env._pb_local_z))
            assert int(env._pb_state[2,slot]) == 0
            assert 0. < float(env._pb_timer[2,slot]) <= env.config.pulse_blossom_dormant_max_seconds
        # A one-page movement shift rotates physical storage. The surviving
        # plants must retain their source identity and outgoing dormant phase.
        origin_x = int(env.sliding.window_origin_x[2])
        previous = {tuple(env._pb_source_coordinates[2,s].cpu().tolist())
                    for s in range(int(env._pb_count[2]))}
        set_player_position(env,pos=[origin_x+49.,32.,160.],world_indices=[2])
        env.step()
        assert int(env.sliding.window_origin_x[2]) != origin_x
        assert int(env.sliding.ring_base_px[2]) != 0
        current = set()
        for slot in range(int(env._pb_count[2])):
            x,y,z = (int(a[2,slot]) for a in (env._pb_local_x,env._pb_local_y,env._pb_local_z))
            px,py = page_ring_local_xy_to_physical_xy(x,y,
                ring_base_px=int(env.sliding.ring_base_px[2]),
                ring_base_py=int(env.sliding.ring_base_py[2]),world_x=env.window_x,world_y=env.window_y)
            assert int(env.world.voxels[2,px,py,z]) == int(BLOCK_PULSE_BLOSSOM)
            position = tuple(env._pb_source_coordinates[2,slot].cpu().tolist())
            assert position[:2] == (x+int(env.sliding.window_origin_x[2]),y+int(env.sliding.window_origin_y[2]))
            current.add(position)
        assert current & previous
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode",[0,pytest.param(1,marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="requires CUDA"))])
def test_overlapping_generated_pulses_accumulate_damage_on_every_reset(exec_mode):
    from warpcraft.engine.worldgen_noise import WorldGenMode
    env = create_globo(GloboConfig(world_seed=7,world_size=(64,64,256),
        world_shape=(64,64,256),seed_mode=WorldGenMode.STABLE_PER_AGENT,
        weather_dynamic=False,pulse_blossom_radius_blocks=256,
        pulse_blossom_dormant_min_seconds=0.,pulse_blossom_dormant_max_seconds=0.,
        pulse_blossom_active_warmup_seconds=0.,pulse_blossom_pulse_interval_seconds=SIMULATION_DT,
        pulse_blossom_pulse_count=1,pulse_blossom_pulse_damage=50.),
        num_worlds=3,auto_reset=False,exec_mode=exec_mode,render_width=16,render_height=16)
    try:
        for _ in range(10):
            env.reset([2])
            count = int(env._pb_count[2])
            assert count >= 2
            env.player.health[2] = env.config.health_max
            env.episode.action.zero_()
            env.step()
            env.step()
            env.step()
            damage = env.config.health_max - float(env.player.health[2])
            assert damage == pytest.approx(count*env.config.pulse_blossom_pulse_damage,abs=2.)
    finally:
        env.close()


@pytest.mark.parametrize("execution", ["cpu", "cuda", "captured"])
@pytest.mark.parametrize("axis,direction", [(0,-1),(0,1),(1,-1),(1,1)])
def test_generated_pulse_expiry_on_page_shift_matches_stationary_damage(execution, axis, direction):
    if execution != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from warpcraft.engine.worldgen_noise import WorldGenMode
    from warpcraft.engine.player_position import set_player_position
    source_shape = (128,64,256) if axis == 0 else (64,128,256)
    env = create_globo(GloboConfig(world_seed=7,world_size=source_shape,
        world_shape=(64,64,256),seed_mode=WorldGenMode.STABLE_PER_AGENT,
        weather_dynamic=False,pulse_blossom_radius_blocks=256,
        pulse_blossom_pulse_damage=50.),num_worlds=3,auto_reset=False,
        exec_mode=int(execution != "cpu"),render_width=8,render_height=8)
    try:
        env.use_graph_capture = execution == "captured"
        # Select a naturally generated plant inside both the old and shifted
        # windows. The large radius isolates pulse timing from player distance.
        candidates = []
        for world in range(env.num_worlds):
            origin = int((env.sliding.window_origin_x,env.sliding.window_origin_y)[axis][world])
            for slot in range(int(env._pb_count[world])):
                position = tuple(env._pb_source_coordinates[world,slot].cpu().tolist())
                if origin + 4 <= position[axis] < origin + 60:
                    candidates.append((world,position))
        assert candidates
        world, position = candidates[0]
        for _ in range(10):
            damages = []
            for shifted in (False,True):
                env.reset([world])
                count = int(env._pb_count[world])
                positions = [tuple(p) for p in env._pb_source_coordinates[world,:count].cpu().tolist()]
                slot = positions.index(position)
                env._pb_state[world,:count] = 1
                env._pb_timer[world,:count] = 100.
                env._pb_state[world,slot] = 2
                env._pb_timer[world,slot] = 0.
                sx,sy,sz = (int(a[world,slot]) for a in (env._pb_local_x,env._pb_local_y,env._pb_local_z))
                env.world.voxels[world,sx,sy,sz] = int(BLOCK_PULSE_BLOSSOM_ON)
                env.player.health[world] = env.config.health_max
                origins = [int(env.sliding.window_origin_x[world]),int(env.sliding.window_origin_y[world])]
                pose = [origins[0]+32.,origins[1]+32.,160.]
                if shifted:
                    pose[axis] = origins[axis] + (17. if direction < 0 else 49.)
                set_player_position(env,pos=pose,world_indices=[world])
                env.episode.action.zero_()
                env.step()
                env.render(force=True)
                current_origin = int((env.sliding.window_origin_x,env.sliding.window_origin_y)[axis][world])
                assert current_origin == origins[axis] + (4*direction if shifted else 0)
                positions = [tuple(p) for p in env._pb_source_coordinates[world,:int(env._pb_count[world])].cpu().tolist()]
                slot = positions.index(position)
                assert int(env._pb_state[world,slot]) == 3
                assert float(env._pb_timer[world,slot]) == pytest.approx(env.config.pulse_blossom_pulse_interval_seconds)
                damages.append(env.config.health_max-float(env.player.health[world]))
            assert damages == pytest.approx([50.,50.],abs=0.01)
        if execution == "captured":
            assert env._systems_capture_state["graph"] is not None
    finally:
        env.close()


@pytest.mark.parametrize("execution", ["cpu", "cuda", "captured"])
@pytest.mark.parametrize("phase", [0,1,3],ids=["dormant","warmup","pulsing"])
def test_overlapping_recenter_preserves_generated_blossom_phase_and_block(execution, phase):
    if execution != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from warpcraft.engine.worldgen_noise import WorldGenMode
    from warpcraft.engine.player_position import set_player_position
    env = create_globo(GloboConfig(world_seed=7,world_size=(128,64,256),
        world_shape=(64,64,256),seed_mode=WorldGenMode.STABLE_PER_AGENT,
        weather_dynamic=False),num_worlds=3,auto_reset=False,
        exec_mode=int(execution != "cpu"),render_width=8,render_height=8)
    try:
        env.use_graph_capture = execution == "captured"
        for _ in range(10):
            env.reset([2])
            count = int(env._pb_count[2])
            positions = [tuple(p) for p in env._pb_source_coordinates[2,:count].cpu().tolist()]
            slot = next(s for s,p in enumerate(positions) if 32 <= p[0] < 64)
            position = positions[slot]
            env._pb_state[2,slot] = phase
            env._pb_timer[2,slot] = 12.34
            block = int(BLOCK_PULSE_BLOSSOM if phase == 0 else BLOCK_PULSE_BLOSSOM_ON)
            x,y,z = (int(a[2,slot]) for a in (env._pb_local_x,env._pb_local_y,env._pb_local_z))
            env.world.voxels[2,x,y,z] = block
            siblings = env._pb_state[:2].clone(),env._pb_timer[:2].clone()
            reset_seed = env._pb_reset_seed.clone()
            assert int(env.sliding.window_origin_x[2]) == 32
            set_player_position(env,pos=[31.,32.,160.],world_indices=[2])
            assert int(env.sliding.window_origin_x[2]) == 0
            positions = [tuple(p) for p in env._pb_source_coordinates[2,:int(env._pb_count[2])].cpu().tolist()]
            slot = positions.index(position)
            assert int(env._pb_state[2,slot]) == phase
            assert float(env._pb_timer[2,slot]) == pytest.approx(12.34)
            torch.testing.assert_close(env._pb_reset_seed,reset_seed)
            torch.testing.assert_close(env._pb_state[:2],siblings[0])
            torch.testing.assert_close(env._pb_timer[:2],siblings[1])
            x,y,z = (int(a[2,slot]) for a in (env._pb_local_x,env._pb_local_y,env._pb_local_z))
            assert int(env.world.voxels[2,x,y,z]) == block
            env.episode.action.zero_()
            env.step()
            env.render(force=True)
            assert int(env._pb_state[2,slot]) == phase
            assert float(env._pb_timer[2,slot]) == pytest.approx(12.34-SIMULATION_DT)
            light = int(env.point_light.level[2,x,y,z])
            assert light < 10 if phase == 0 else light >= 10
            # An actual episode reset must still clear this retained phase and
            # reconstruct the generated dormant state without touching siblings.
            siblings = env._pb_state[:2].clone(),env._pb_timer[:2].clone()
            env.reset([2])
            assert torch.all(env._pb_state[2] == -1)
            positions = [tuple(p) for p in env._pb_source_coordinates[2,:int(env._pb_count[2])].cpu().tolist()]
            slot = positions.index(position)
            x,y,z = (int(a[2,slot]) for a in (env._pb_local_x,env._pb_local_y,env._pb_local_z))
            assert int(env.world.voxels[2,x,y,z]) == int(BLOCK_PULSE_BLOSSOM)
            assert not torch.equal(env._pb_reset_seed,reset_seed)
            torch.testing.assert_close(env._pb_state[:2],siblings[0])
            torch.testing.assert_close(env._pb_timer[:2],siblings[1])
        if execution == "captured":
            assert env._systems_capture_state["graph"] is not None
    finally:
        env.close()


def test_pulse_hits_by_distance_from_the_blossom_and_leaves_a_timed_corpse() -> None:
    # Player and mob positions are already column-centered with z at the
    # feet. Adding half a block to every axis moved the hit sphere half a
    # block diagonally, so a player just inside the radius on the +x side
    # was missed. A mob the pulse kills keeps its corpse for
    # corpse_duration_seconds, like every other Globo kill.
    env = _small_globo()
    try:
        cx, cy, pz = 32, 32, 30
        _place_flat_platform(env, cx, cy, pz, radius=6)
        radius = float(env.config.pulse_blossom_radius_blocks)
        blossom_x = cx + 1
        _put_player_at(env, blossom_x + 0.5 + radius - 0.3, cy + 0.5, float(pz))
        env.player.health[0] = env.config.health_max
        mob = 0
        env.mobs.alive[0, mob] = 1
        env.mobs.ai_state[0, mob] = 0
        env.mobs.hp[0, mob] = 1.0
        env.mobs.ai_timer[0, mob] = 99.0
        env.mobs.pos[0, mob] = env.mobs.pos.new_tensor([blossom_x + 0.5, cy - 0.5, float(pz)])
        env._inject_globo_pulse_blossom(world=0, local_x=blossom_x, local_y=cy, local_z=pz, state=1, timer=0.0)
        env.world.voxels[0, blossom_x, cy, pz] = int(BLOCK_PULSE_BLOSSOM_ON)
        hp_before = float(env.player.health[0].item())
        for _ in range(2):
            clear_actions(env.episode.action)
            env.step()
        assert hp_before - float(env.player.health[0].item()) >= 150.0
        assert float(env.mobs.hp[0, mob]) == 0.0
        assert float(env.mobs.ai_timer[0, mob]) == pytest.approx(env.config.corpse_duration_seconds, abs=2 * SIMULATION_DT)
    finally:
        env.close()
