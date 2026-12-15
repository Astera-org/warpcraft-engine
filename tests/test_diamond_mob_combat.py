from __future__ import annotations

# Integration tests for the diamond hostile-mob combat additions:
#   * skeletons are ranged and shoot arrows that damage the player,
#   * line of sight gates aggression — a wall between mob and player stops
#     both the skeleton's arrows and a melee mob's charge,
#   * the catalog matches MC 1.11.2 (Normal) damage values.
#
# These step the real mob runtime (`DiamondMobRuntime.step`) against a
# hand-painted scene rather than mocking pieces, so they exercise the full
# GPU pipeline: AI state machine + LOS raycast + projectile fire/flight +
# player-hit damage.

import pytest

wp = pytest.importorskip("warp")

import torch

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE
from warpcraft.env.diamond import create_diamond_env
from warpcraft.env.diamond.mob_catalog import SKELETON, SPIDER, ZOMBIE

SKELETON_SPECIES_ID = 1
ZOMBIE_SPECIES_ID = 0

# AI states (mirror engine.constants); a mob is "in combat" once it leaves the
# wander states (IDLE/WALK/TURN) for any attack/animation state.
_COMBAT_STATES = {3, 4, 5, 6}  # ATTACK, WINDUP, CHARGE, RETREAT


def _make_env():
    return create_diamond_env(
        world_seed=7,
        world_size=(64, 64, 64),
        world_shape=(32, 32, 64),
        num_worlds=1,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )


def _flat_arena(env) -> None:
    """Clear the window to air with a solid stone floor in cells z<=3."""
    voxels = env.world.voxels
    voxels[0].fill_(BLOCK_AIR)
    voxels[0, :, :, 0:4] = BLOCK_STONE


def _place_player(env, x: float, y: float, z: float) -> None:
    env.player.pos[0, 0] = x
    env.player.pos[0, 1] = y
    env.player.pos[0, 2] = z
    env.player.vel[0] = 0.0
    env.player.yaw[0] = 0.0
    env.player.pitch[0] = 0.0
    env.player.health[0] = 1.0
    env.player.on_ground[0] = 1


def _spawn_single_mob(env, *, species_id: int, x: float, y: float, z: float) -> None:
    """Put one live mob in slot 0 and point the in-window index list at it.

    Driving `rt.step()` directly (instead of `env.step()`) lets the test keep
    the mob pinned in-window without fighting the spawn/despawn bookkeeping.
    """
    rt = env._mob_runtime
    mobs = rt.mobs
    mobs.alive[0].zero_()
    mobs.alive[0, 0] = 1
    mobs.species_id[0, 0] = species_id
    mobs.hp[0, 0] = 20.0
    mobs.pos[0, 0, 0] = x
    mobs.pos[0, 0, 1] = y
    mobs.pos[0, 0, 2] = z
    mobs.vel[0, 0] = 0.0
    mobs.yaw[0, 0] = 0.0
    mobs.target_yaw[0, 0] = 0.0
    mobs.ai_state[0, 0] = 0
    mobs.ai_timer[0, 0] = 0.0
    mobs.attack_timer[0, 0] = 0.0
    mobs.on_ground[0, 0] = 1

    rt.projectiles.alive[0].zero_()
    rt.projectiles.spawn_head[0] = 0

    rt._mob_in_window_indices[0].zero_()
    rt._mob_in_window_indices[0, 0] = 0
    rt._mob_in_window_count[0] = 1


def _run(env, ticks: int):
    """Step the mob runtime `ticks` times; report peak live-arrow count."""
    rt = env._mob_runtime
    peak_arrows = 0
    for _ in range(ticks):
        rt.step()
        peak_arrows = max(peak_arrows, int(rt.projectiles.alive[0].sum().item()))
    return peak_arrows


def test_skeleton_shoots_player_with_line_of_sight():
    env = _make_env()
    _flat_arena(env)
    _place_player(env, 16.5, 16.5, 4.0)
    # Skeleton ~7 blocks away on open ground: inside view + inside the kiting
    # band, so it should hold position and fire.
    _spawn_single_mob(env, species_id=SKELETON_SPECIES_ID, x=23.5, y=16.5, z=4.0)

    start_hp = float(env.player.health[0])
    peak_arrows = _run(env, 150)
    end_hp = float(env.player.health[0])

    assert peak_arrows > 0, "skeleton never spawned an arrow"
    assert end_hp < start_hp, f"player took no arrow damage ({start_hp} -> {end_hp})"
    # Damage must be in MC-HP units scaled by 1/20 — i.e. multiples of 0.2 per
    # arrow. One clean hit drops health to ~0.8; allow several hits.
    assert end_hp <= start_hp - 0.2 + 1e-4


def test_skeleton_blocked_by_wall_does_not_shoot():
    env = _make_env()
    _flat_arena(env)
    _place_player(env, 16.5, 16.5, 4.0)
    _spawn_single_mob(env, species_id=SKELETON_SPECIES_ID, x=23.5, y=16.5, z=4.0)
    # A full-height stone plane fully separates the two halves of the arena,
    # so no amount of wandering opens a sightline (and the 6-tall wall is
    # unjumpable, so the skeleton stays on its side).
    env.world.voxels[0, 20, :, 4:11] = BLOCK_STONE

    start_hp = float(env.player.health[0])
    peak_arrows = _run(env, 150)
    end_hp = float(env.player.health[0])

    assert peak_arrows == 0, "skeleton fired through a solid wall (LOS gate failed)"
    assert end_hp == start_hp, "player took damage with no line of sight"
    assert int(env._mob_runtime.mobs.ai_state[0, 0].item()) not in _COMBAT_STATES


def test_melee_mob_aggression_requires_line_of_sight():
    # Zombie with a clear sightline must enter a combat state; the same zombie
    # behind a wall must stay in a wander state.
    env = _make_env()
    _flat_arena(env)
    _place_player(env, 16.5, 16.5, 4.0)
    _spawn_single_mob(env, species_id=ZOMBIE_SPECIES_ID, x=19.5, y=16.5, z=4.0)
    _run(env, 30)
    assert int(env._mob_runtime.mobs.ai_state[0, 0].item()) in _COMBAT_STATES

    env2 = _make_env()
    _flat_arena(env2)
    _place_player(env2, 16.5, 16.5, 4.0)
    _spawn_single_mob(env2, species_id=ZOMBIE_SPECIES_ID, x=19.5, y=16.5, z=4.0)
    env2.world.voxels[0, 18, :, 4:11] = BLOCK_STONE
    _run(env2, 30)
    assert int(env2._mob_runtime.mobs.ai_state[0, 0].item()) not in _COMBAT_STATES


def test_arrow_render_overlay_runs():
    # The arrow render pass must composite without error once arrows exist.
    env = _make_env()
    _flat_arena(env)
    _place_player(env, 16.5, 16.5, 4.0)
    _spawn_single_mob(env, species_id=SKELETON_SPECIES_ID, x=23.5, y=16.5, z=4.0)
    _run(env, 20)
    env.render(force=True)
    assert env._mob_runtime.projectiles.pos.shape[1] == env._mob_runtime._max_projectiles


def test_catalog_matches_mc_1_11_2_normal():
    # MC 1.11.2 Normal-difficulty melee damage (HP units) and skeleton ranged.
    assert ZOMBIE.attack.damage_groups["fleshy"] == 3.0
    assert SPIDER.attack.damage_groups["fleshy"] == 2.0
    assert SKELETON.attack.is_ranged is True
    assert SKELETON.attack.projectile_speed > 0.0
    assert SKELETON.attack.damage_groups["fleshy"] == 4.0


def test_hostile_mobs_spawn_at_night_and_burn_in_daylight():
    # Hostile mobs read the environment's day clock: none spawn at noon, they
    # spawn at night, and those standing in sky light burn away when noon
    # returns. The mob runtime used to read its own all-zero clock, so every
    # hour looked like midnight.
    env = create_diamond_env(world_seed=42, world_size=(128, 128, 256), world_shape=(64, 64, 256),
                             num_worlds=2, exec_mode=0, render_width=16, render_height=16)
    try:
        runtime = env._mob_runtime
        hostile = slice(runtime._hostile_slot_start, runtime._hostile_slot_start + runtime._hostile_slot_count)

        def run(time_of_day: float, steps: int) -> int:
            for _ in range(steps):
                env.time_of_day.fill_(time_of_day)
                env.episode.action.zero_()
                env.step()
            return int(runtime.mobs.alive[:, hostile].sum())

        runtime.mobs.alive[:, hostile] = 0
        assert run(0.5, 30) == 0
        at_night = run(0.0, 60)
        assert at_night > 0
        assert run(0.5, 30) < at_night
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
def test_skeletons_firing_together_take_arrow_slots_in_mob_order(exec_mode):
    # Arrows fired on one tick used to claim ring slots with an atomic, in
    # thread order, so on CUDA the same volley filled the slots differently
    # from run to run. One thread per world now fires in in-window order.
    env = create_diamond_env(world_seed=7, world_size=(64, 64, 64), world_shape=(32, 32, 64), num_worlds=1,
                             exec_mode=exec_mode, render_width=32, render_height=32)
    try:
        _flat_arena(env)
        _place_player(env, 16.5, 16.5, 4.0)
        rt = env._mob_runtime
        shooters = [(23.5, 16.5), (9.5, 16.5), (16.5, 23.5)]
        _spawn_single_mob(env, species_id=SKELETON_SPECIES_ID, x=shooters[0][0], y=shooters[0][1], z=4.0)
        for slot, (x, y) in enumerate(shooters[1:], start=1):
            rt.mobs.alive[0, slot] = 1
            rt.mobs.species_id[0, slot] = SKELETON_SPECIES_ID
            rt.mobs.hp[0, slot] = 20.0
            rt.mobs.pos[0, slot] = rt.mobs.pos.new_tensor([x, y, 4.0])
            rt.mobs.vel[0, slot] = 0.0
            rt.mobs.on_ground[0, slot] = 1
            rt._mob_in_window_indices[0, slot] = slot
        rt._mob_in_window_count[0] = len(shooters)

        for _ in range(150):
            rt.step()
            if int(rt.projectiles.spawn_head[0]) > 0:
                break
        fired = int(rt.projectiles.spawn_head[0])
        assert fired == len(shooters), f"expected one volley from all three skeletons, got {fired} arrows"
        for slot in range(fired):
            arrow = rt.projectiles.pos[0, slot, :2].tolist()
            assert arrow == pytest.approx(list(rt.mobs.pos[0, slot, :2].tolist()), abs=1e-4), (slot, arrow)
    finally:
        env.close()


def test_mob_point_light_is_read_through_the_window_page_ring():
    # After a slide the window's cells sit in storage through the page ring.
    # Mob shading read point light at the window cell's own index, so it lit
    # mobs from a cell a page away.
    from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_axis_to_physical_axis
    env = create_diamond_env(world_seed=7, world_size=(64, 64, 64), world_shape=(32, 32, 64), num_worlds=1,
                             exec_mode=0, auto_reset=False, render_width=32, render_height=32)
    try:
        env.player.pos[0, 0] = float(env.window_x // 2 + WINDOW_PAGE_SIZE_XY)
        env.episode.action.zero_()
        env.step()
        assert int(env.sliding.ring_base_px[0]) != 0
        rt = env._mob_runtime
        px, py, pz = (float(v) for v in env.player.pos[0])
        env.player.yaw[0] = 0.0
        env.player.pitch[0] = 0.0
        mob = (px, py + 3.0, pz)
        _spawn_single_mob(env, species_id=ZOMBIE_SPECIES_ID, x=mob[0], y=mob[1], z=mob[2])

        def render(light_cells, alive=1):
            rt.mobs.alive[0, 0] = alive
            env.point_light.level.zero_()
            for x, y, z in light_cells:
                env.point_light.level[0, x, y, z] = 10
            env.point_light.dirty.zero_()
            env.point_light.needs_update = False
            env.render(force=True)
            return env.frame.rgba[0, :, :, :3].to(torch.int32).clone()

        def cells(physical):
            out = []
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    for dz in range(0, 3):
                        x, y, z = int(mob[0]) + dx, int(mob[1]) + dy, int(mob[2]) + dz
                        if physical:
                            x = page_ring_local_axis_to_physical_axis(
                                x, ring_base_page=int(env.sliding.ring_base_px[0]), world_extent=int(env.point_light.level.shape[1]))
                            y = page_ring_local_axis_to_physical_axis(
                                y, ring_base_page=int(env.sliding.ring_base_py[0]), world_extent=int(env.point_light.level.shape[2]))
                        out.append((x, y, z))
            return out

        unlit = render([])
        hidden = render([], alive=0)
        mask = (unlit != hidden).any(dim=-1)
        assert int(mask.sum()) > 0, "the mob is not in view"
        lit_true = render(cells(physical=True))
        lit_alias = render(cells(physical=False))
        brightness = lambda frame: float(frame[mask].sum())
        assert brightness(lit_true) > brightness(unlit), "light at the mob's own cells did not light it"
        assert brightness(lit_alias) == brightness(unlit), "light a page away lit the mob"
    finally:
        env.close()


_PASSIVE_SPECIES_ID = 7
_MOB_AI_WALK = 1


def _walk_toward_plus_y(env, slot: int = 0) -> None:
    mobs = env._mob_runtime.mobs
    mobs.yaw[0, slot] = 0.0
    mobs.target_yaw[0, slot] = 0.0
    mobs.ai_state[0, slot] = _MOB_AI_WALK
    mobs.ai_timer[0, slot] = 30.0


def test_a_walking_mob_stops_at_the_player_instead_of_climbing_into_them():
    # A mob blocked by the player used to treat them as a ledge: it hopped
    # forward into the player, or slid along an axis into them.
    from warpcraft.engine.mobs.constants import MOB_COLLISION_RADIUS
    from warpcraft.engine.constants import PLAYER_HALF_WIDTH
    env = _make_env()
    try:
        _flat_arena(env)
        _place_player(env, 16.5, 20.5, 4.0)
        _spawn_single_mob(env, species_id=_PASSIVE_SPECIES_ID, x=16.6, y=18.5, z=4.0)
        rt = env._mob_runtime
        reach = MOB_COLLISION_RADIUS + PLAYER_HALF_WIDTH
        for _ in range(60):
            _walk_toward_plus_y(env)
            rt.step()
            pos = rt.mobs.pos[0, 0]
            gap = float(torch.hypot(pos[0] - 16.5, pos[1] - 20.5))
            assert gap >= reach - 1.0e-3, f"mob moved into the player ({gap:.3f} < {reach:.3f})"
            assert float(pos[2]) < 4.0 + 1.0e-3, "mob hopped at the player"
    finally:
        env.close()


def test_a_mob_close_to_the_player_can_still_walk_away():
    # The player only blocks a move that brings a mob closer. Blocking every
    # move that ended within reach pinned a mob standing near the player: it
    # could not walk away, and the player has no collision to push it.
    env = _make_env()
    try:
        _flat_arena(env)
        _place_player(env, 16.5, 17.0, 4.0)
        _spawn_single_mob(env, species_id=_PASSIVE_SPECIES_ID, x=16.5, y=18.2, z=4.0)
        rt = env._mob_runtime
        for _ in range(30):
            _walk_toward_plus_y(env)
            rt.step()
        assert float(rt.mobs.pos[0, 0, 1]) > 19.0, "the mob near the player could not walk away"
    finally:
        env.close()


def test_a_mob_jumps_a_one_block_step_instead_of_snapping_onto_it():
    # A grounded mob that met a one-block step stepped into its column on the
    # jump tick, and the ground check lifted it a whole block at once.
    env = _make_env()
    try:
        _flat_arena(env)
        env.world.voxels[0, :, 20:, 4] = BLOCK_STONE
        _place_player(env, 4.5, 4.5, 4.0)
        _spawn_single_mob(env, species_id=_PASSIVE_SPECIES_ID, x=16.5, y=18.5, z=4.0)
        rt = env._mob_runtime
        heights = [4.0]
        for _ in range(180):
            _walk_toward_plus_y(env)
            rt.step()
            heights.append(float(rt.mobs.pos[0, 0, 2]))
        rises = [b - a for a, b in zip(heights, heights[1:])]
        assert max(rises) < 0.5, f"the mob rose {max(rises):.2f} blocks in one tick"
        assert float(rt.mobs.pos[0, 0, 1]) > 20.5 and abs(heights[-1] - 5.0) < 1.0e-3, \
            f"the mob did not end up on the step: y={float(rt.mobs.pos[0, 0, 1]):.2f} z={heights[-1]:.2f}"
    finally:
        env.close()


def test_a_mob_turning_round_and_round_keeps_facing_its_target():
    # The stored yaw was never wrapped. After about one and a half turns in
    # one direction the turn toward a target took the long way round, and the
    # mob spun a full circle instead of following it.
    import math
    from warpcraft.engine.constants import MOB_AI_TURN, MOB_MAX_TURN_RATE_PER_SECOND, SIMULATION_DT
    env = _make_env()
    try:
        _flat_arena(env)
        _place_player(env, 4.5, 4.5, 4.0)
        _spawn_single_mob(env, species_id=_PASSIVE_SPECIES_ID, x=16.5, y=16.5, z=4.0)
        rt = env._mob_runtime
        mobs = rt.mobs
        increment = 0.5 * MOB_MAX_TURN_RATE_PER_SECOND * SIMULATION_DT
        steps = int(3 * 2 * math.pi / increment)
        for step in range(1, steps + 1):
            # Targets come from the AI in [0, 2pi), as a wandering mob draws them.
            target = math.fmod(step * increment, 2 * math.pi)
            mobs.target_yaw[0, 0] = target
            mobs.ai_state[0, 0] = MOB_AI_TURN
            mobs.ai_timer[0, 0] = 30.0
            rt.step()
            yaw = float(mobs.yaw[0, 0])
            assert -math.pi - 1e-4 <= yaw <= math.pi + 1e-4, f"yaw {yaw:.3f} left [-pi, pi] at step {step}"
            miss = math.remainder(yaw - target, 2 * math.pi)
            assert abs(miss) < 1e-3, f"mob faces {yaw:.3f}, target {target:.3f}, at step {step}"
    finally:
        env.close()
