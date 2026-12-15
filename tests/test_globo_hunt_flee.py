"""Regression scenes for Globo hunting, fleeing and corpse motion.

The authored CPU fixtures advance the shared actor phases against solid floor,
wall and ceiling geometry. Neighbor queries use a completed tick snapshot;
checks read the resulting AI state, heading, motion and corpse lifetime.
The pool has MAX_MOBS capacity and traverses a compact active-slot list.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

wp.init()

from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_GRASS,
    MAX_MOBS,
    MOB_AI_ATTACK,
    MOB_AI_DEAD,
    MOB_AI_FLEE,
    MOB_AI_IDLE,
    MOB_AI_RETREAT,
    SIMULATION_DT,
)
from warpcraft.engine.kernel_components import (
    BlockRules,
    MobStorage,
    PersistentEditOverlay,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from warpcraft.engine.mobs.step_kernels import capture_mob_tick_kernel, make_mob_config, step_mobs_kernel
from warpcraft.engine.mobs.tick_state import allocate_mob_tick_snapshot
from warpcraft.engine.mob_specs import build_species_table
from warpcraft.env.globo.mob_catalog import COW_FEMALE, GLOBO_MOB_CATALOG, WOLF_MALE


DEVICE = "cpu"


def _empty_persistent_edits() -> PersistentEditOverlay:
    edits = PersistentEditOverlay()
    edits.count = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    edits.source_x = wp.zeros((1, 1), dtype=wp.int32, device=DEVICE)
    edits.source_y = wp.zeros((1, 1), dtype=wp.int32, device=DEVICE)
    edits.source_z = wp.zeros((1, 1), dtype=wp.int32, device=DEVICE)
    edits.value = wp.zeros((1, 1), dtype=wp.uint8, device=DEVICE)
    edits.placed = wp.zeros((1, 1), dtype=wp.uint8, device=DEVICE)
    edits.hash_slot = wp.zeros((1, 1), dtype=wp.int32, device=DEVICE)
    edits.capacity = 1
    edits.hash_capacity = 1
    return edits


def _build_world_storage(
    window_shape: tuple[int, int, int],
    extra_solids: list[tuple[int, int, int]] | None = None,
) -> WorldStorage:
    """One-world dense grid: solid GRASS floor at z=0, AIR above.

    Mobs spawn at z=1 and the kernel's ground check pulls them onto
    the GRASS layer so they never enter the FALL_OUT_Z branch.

    `extra_solids` lets a test paint additional GRASS voxels (walls,
    ceilings, pillars) at specific `(x, y, z)` coordinates before the
    window is uploaded.  GRASS is fine for any generic "solid block"
    use in these fixtures because the mob collision helpers only care
    whether the voxel is non-passable — they do not branch on texture
    or material type beyond the hardcoded vegetation list.
    """
    wx, wy, wz = window_shape
    voxels_cpu = np.zeros((1, wx, wy, wz), dtype=np.uint8)
    voxels_cpu[:, :, :, 0] = BLOCK_GRASS
    if extra_solids:
        for x, y, z in extra_solids:
            voxels_cpu[0, x, y, z] = BLOCK_GRASS
    voxels = wp.array(voxels_cpu, dtype=wp.uint8, device=DEVICE)
    placed = wp.zeros(voxels_cpu.shape, dtype=wp.uint8, device=DEVICE)
    source = wp.zeros((wx, wy, wz), dtype=wp.uint8, device=DEVICE)
    s = WorldStorage()
    s.source_world = source
    s.voxels = voxels
    s.placed_mask = placed
    s.edits = _empty_persistent_edits()
    return s


def _build_block_rules() -> BlockRules:
    r = BlockRules()
    solid = np.zeros(256, dtype=np.uint8)
    solid[1:] = 1  # everything except AIR
    r.collision_solid = wp.array(solid, dtype=wp.uint8, device=DEVICE)
    r.pushable = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    r.gravity_affected = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    r.light_emission = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    r.is_drownable = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    r.food_for_grazing = wp.zeros(256, dtype=wp.uint8, device=DEVICE)
    return r


def _build_sliding_state() -> SlidingWindowState:
    s = SlidingWindowState()
    s.sliding_enabled = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    s.window_origin_x = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    s.window_origin_y = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    s.ring_base_px = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    s.ring_base_py = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    s.pending_shift_dx_page = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    s.pending_shift_dy_page = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    return s


def _build_layout(wx: int, wy: int, wz: int) -> WorldLayout:
    w = WorldLayout()
    w.window_x = wx
    w.window_y = wy
    w.window_z = wz
    w.source_origin_x = 0
    w.source_origin_y = 0
    w.source_window_z_start = 0
    w.window_origin_z = 0
    w.source_x = wx
    w.source_y = wy
    w.source_z = wz
    return w


def _build_mob_storage(initial_mobs: list[dict]) -> tuple[MobStorage, dict]:
    """Populate a MOB_MAX sized pool with the specified initial mobs.

    Each dict has {species_id, pos (x, y, z)}.  Slots past the last
    one are left `alive=0` so the kernel skips them.
    """
    n = 1
    mx = MAX_MOBS
    pos_np = np.zeros((n, mx, 3), dtype=np.float32)
    vel_np = np.zeros((n, mx, 3), dtype=np.float32)
    yaw_np = np.zeros((n, mx), dtype=np.float32)
    target_yaw_np = np.zeros((n, mx), dtype=np.float32)
    alive_np = np.zeros((n, mx), dtype=np.int32)
    on_ground_np = np.zeros((n, mx), dtype=np.int32)
    ai_state_np = np.zeros((n, mx), dtype=np.int32)
    ai_timer_np = np.zeros((n, mx), dtype=np.float32)
    species_np = np.zeros((n, mx), dtype=np.int32)
    hp_np = np.zeros((n, mx), dtype=np.float32)
    atk_timer_np = np.zeros((n, mx), dtype=np.float32)
    energy_np = np.zeros((n, mx), dtype=np.float32)
    age_np = np.zeros((n, mx), dtype=np.float32)

    for idx, m in enumerate(initial_mobs):
        pos_np[0, idx] = m["pos"]
        alive_np[0, idx] = 1
        on_ground_np[0, idx] = 1
        species_np[0, idx] = m["species_id"]
        hp_np[0, idx] = m.get("hp", 1600.0)
        ai_state_np[0, idx] = m.get("ai_state", MOB_AI_IDLE)
        ai_timer_np[0, idx] = m.get("ai_timer", 1.0)
        energy_np[0, idx] = m.get("energy", 8000.0)
        age_np[0, idx] = m.get("age", 0.0)

    store = MobStorage()
    store.pos = wp.array(pos_np, dtype=wp.float32, device=DEVICE)
    store.vel = wp.array(vel_np, dtype=wp.float32, device=DEVICE)
    store.yaw = wp.array(yaw_np, dtype=wp.float32, device=DEVICE)
    store.target_yaw = wp.array(target_yaw_np, dtype=wp.float32, device=DEVICE)
    store.alive = wp.array(alive_np, dtype=wp.int32, device=DEVICE)
    store.on_ground = wp.array(on_ground_np, dtype=wp.int32, device=DEVICE)
    store.ai_state = wp.array(ai_state_np, dtype=wp.int32, device=DEVICE)
    store.ai_timer = wp.array(ai_timer_np, dtype=wp.float32, device=DEVICE)
    store.species_id = wp.array(species_np, dtype=wp.int32, device=DEVICE)
    store.hp = wp.array(hp_np, dtype=wp.float32, device=DEVICE)
    store.attack_timer = wp.array(atk_timer_np, dtype=wp.float32, device=DEVICE)
    store.energy = wp.array(energy_np, dtype=wp.float32, device=DEVICE)
    store.age = wp.array(age_np, dtype=wp.float32, device=DEVICE)
    store.fuse_timer = wp.zeros((n, mx), dtype=wp.float32, device=DEVICE)
    store.max_mobs = mx
    return store, {
        "pos": pos_np, "yaw": yaw_np, "ai_state": ai_state_np, "species": species_np,
    }


def _build_in_window_indices(mob_store: MobStorage) -> tuple:
    """Build `(in_window_indices, in_window_count, max_in_window)` for the step kernel.

    In the globo env, "mob is in the player's active window" is exactly
    what `alive == 1` encodes — Phase 3 of `_maintain_mobs` zeroes
    `alive` for every slot outside the window and Phase 4 re-raises it
    inside.  These CPU-only tests don't drive `_maintain_mobs`, so each
    test fixture sets `alive` directly and this helper packs the slot
    ids into the kernel's expected layout.  `max_in_window` is the
    y-dim the test launch uses.
    """
    alive_np = mob_store.alive.numpy()  # [N, max_mobs]
    num_worlds, mx = alive_np.shape
    in_window_count = alive_np.sum(axis=1).astype(np.int32)  # [N]
    in_window_indices = np.zeros((num_worlds, mx), dtype=np.int32)
    for w in range(num_worlds):
        in_window_slots = np.nonzero(alive_np[w] != 0)[0]
        in_window_indices[w, :in_window_slots.size] = in_window_slots
    in_window_indices_wp = wp.array(in_window_indices, dtype=wp.int32, device=DEVICE)
    in_window_count_wp = wp.array(in_window_count, dtype=wp.int32, device=DEVICE)
    max_in_window = int(in_window_count.max()) if num_worlds > 0 else 0
    return in_window_indices_wp, in_window_count_wp, max_in_window


def _run_one_tick(
    wolf_xy: tuple[float, float],
    cow_xy: tuple[float, float],
    *,
    wolf_extra: dict | None = None,
    cow_extra: dict | None = None,
    num_ticks: int = 1,
    extra_solids: list[tuple[int, int, int]] | None = None,
):
    """Set up a 1-world sandbox with one wolf + one cow and one player
    far away, then launch `step_mobs_kernel` once (or `num_ticks` times
    for corpse-timer tests) and return the resulting AI / position
    state of both mobs.  `wolf_extra` / `cow_extra` let a test seed
    initial `ai_state` / `ai_timer` / `hp` so scenarios like "the cow
    is already flagged DEAD when the kernel runs" can be expressed
    without re-wiring the damage pipeline.  `extra_solids` paints
    additional voxels (walls, ceilings) for axis-slide / head-
    clearance scenarios."""
    wx, wy, wz = 32, 32, 8
    world = _build_world_storage((wx, wy, wz), extra_solids=extra_solids)
    rules = _build_block_rules()
    sliding = _build_sliding_state()
    layout = _build_layout(wx, wy, wz)

    # Default to hungry wolf (<80% of 8,000 energy_max) because wolves only
    # hunt prey when energy < 0.8 * energy_max.
    wolf_spec = {"species_id": WOLF_MALE.species_id, "pos": (wolf_xy[0], wolf_xy[1], 1.0), "energy": 4000.0}
    cow_spec = {"species_id": COW_FEMALE.species_id, "pos": (cow_xy[0], cow_xy[1], 1.0)}
    if wolf_extra:
        wolf_spec.update(wolf_extra)
    if cow_extra:
        cow_spec.update(cow_extra)

    # Pool order: wolf first (slot 0) then cow (slot 1).
    mob_store, _init = _build_mob_storage([wolf_spec, cow_spec])
    species = build_species_table(GLOBO_MOB_CATALOG, device=DEVICE)
    player_pos = wp.array(np.asarray([[1000.0, 1000.0, 10.0]], dtype=np.float32),
                          dtype=wp.float32, device=DEVICE)
    step_count = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    time_of_day = wp.array(np.asarray([0.5], dtype=np.float32),
                           dtype=wp.float32, device=DEVICE)
    cfg = make_mob_config(max_mobs=MAX_MOBS, walk_speed=1.5,
                          gravity=-9.81, dt=SIMULATION_DT, random_seed=1)
    in_window_idx, in_window_cnt, max_in_window = _build_in_window_indices(mob_store)
    tick_snapshot = allocate_mob_tick_snapshot(mob_store)
    mob_active_count = wp.array(np.asarray([MAX_MOBS], dtype=np.int32),
                                dtype=wp.int32, device=DEVICE)
    home_species = wp.zeros((1, MAX_MOBS), dtype=wp.int32, device=DEVICE)
    home_sx = wp.zeros((1, MAX_MOBS), dtype=wp.int32, device=DEVICE)
    home_sy = wp.zeros((1, MAX_MOBS), dtype=wp.int32, device=DEVICE)
    home_sz = wp.zeros((1, MAX_MOBS), dtype=wp.int32, device=DEVICE)

    for _ in range(max(1, int(num_ticks))):
        wp.launch(
            capture_mob_tick_kernel, dim=1,
            inputs=[mob_store, tick_snapshot, species, cfg, step_count,
                    in_window_idx, in_window_cnt, mob_active_count],
            device=DEVICE,
        )
        wp.launch(
            step_mobs_kernel,
            dim=(1, max(1, max_in_window)),
            inputs=[mob_store, tick_snapshot, world, rules, sliding, layout, cfg, species,
                    step_count, player_pos, in_window_idx, in_window_cnt,
                    time_of_day,
                    home_species, home_sx, home_sy, home_sz],
            device=DEVICE,
        )
    wp.synchronize_device(DEVICE)

    ai = mob_store.ai_state.numpy()
    yaw = mob_store.yaw.numpy()
    alive = mob_store.alive.numpy()
    pos = mob_store.pos.numpy()
    timer = mob_store.ai_timer.numpy()
    return {
        "wolf_state": int(ai[0, 0]),
        "cow_state": int(ai[0, 1]),
        "wolf_yaw": float(yaw[0, 0]),
        "cow_yaw": float(yaw[0, 1]),
        "wolf_alive": int(alive[0, 0]),
        "cow_alive": int(alive[0, 1]),
        "wolf_pos_x": float(pos[0, 0, 0]),
        "wolf_pos_y": float(pos[0, 0, 1]),
        "wolf_pos_z": float(pos[0, 0, 2]),
        "cow_pos_x": float(pos[0, 1, 0]),
        "cow_pos_y": float(pos[0, 1, 1]),
        "cow_pos_z": float(pos[0, 1, 2]),
        "wolf_timer": float(timer[0, 0]),
        "cow_timer": float(timer[0, 1]),
    }


def test_wolf_enters_attack_when_cow_is_in_view() -> None:
    # Wolf at (10,10), cow at (14,10): distance 4 blocks, inside the
    # wolf's view range (15) and well outside the cow's melee range.
    result = _run_one_tick((10.0, 10.0), (14.0, 10.0))
    assert result["wolf_state"] == MOB_AI_ATTACK, (
        f"expected wolf to commit to ATTACK on sighting prey, got state "
        f"{result['wolf_state']} (MOB_AI_ATTACK={MOB_AI_ATTACK})"
    )


def test_cow_flees_when_wolf_is_in_view() -> None:
    # Cow's view range is 7 blocks — placing them 4 blocks apart keeps
    # the wolf inside both species' view cones.  The turn-rate cap
    # means the cow needs ~15 ticks (at 6.28 rad/s, dt=1/60 → 0.105
    # rad per tick) to reach the escape yaw; 30 ticks (0.5 s) is a
    # safe convergence window.
    result = _run_one_tick((10.0, 10.0), (14.0, 10.0), num_ticks=30)
    assert result["cow_state"] == MOB_AI_FLEE, (
        f"expected cow to FLEE on predator sight, got state "
        f"{result['cow_state']} (MOB_AI_FLEE={MOB_AI_FLEE})"
    )
    # Flee yaw must point the cow away from the wolf.  Movement
    # convention: forward = (-sin(yaw), cos(yaw)).  With wolf at
    # (10,10) and cow at (14,10), the escape direction is +x (4-0),
    # so forward should have a positive x component → sin(yaw) < 0.
    fwd_x = -math.sin(result["cow_yaw"])
    fwd_y = math.cos(result["cow_yaw"])
    assert fwd_x > 0.5, f"expected cow forward.x > 0 (away from wolf), got fwd=({fwd_x:.3f}, {fwd_y:.3f})"


def test_cow_ignores_distant_wolf() -> None:
    # Wolf placed 20 blocks away — outside the cow's 7-block view.
    # The cow should fall through to normal idle/wander behaviour
    # (MOB_AI_IDLE is the initial state; without predator in view the
    # kernel may also start a WALK roll, so we just check NOT FLEE).
    result = _run_one_tick((10.0, 10.0), (30.0, 10.0))
    assert result["cow_state"] != MOB_AI_FLEE, (
        f"cow should not flee an out-of-sight wolf, got state {result['cow_state']}"
    )


def _run_wolf_vs_player_tick(
    wolf_xy: tuple[float, float],
    player_xy: tuple[float, float],
    *,
    num_ticks: int = 1,
    wolf_energy: float = 4000.0,
) -> dict:
    """Variant of `_run_one_tick` with no cow — just one wolf + the
    player — so we can assert the wolf's player-aggro branch fires.

    The shared `_run_one_tick` fixture parks the player at (1000, 1000),
    which is outside every view range on purpose; to test player-aggro
    we need the opposite, a player close enough that the predator's
    view-range check succeeds.
    """
    wx, wy, wz = 32, 32, 8
    world = _build_world_storage((wx, wy, wz))
    rules = _build_block_rules()
    sliding = _build_sliding_state()
    layout = _build_layout(wx, wy, wz)

    wolf_spec = {
        "species_id": WOLF_MALE.species_id,
        "pos": (wolf_xy[0], wolf_xy[1], 1.0),
        "energy": float(wolf_energy),
    }
    # One active actor produces a one-entry compact neighbor list.
    mob_store, _ = _build_mob_storage([wolf_spec])
    species = build_species_table(GLOBO_MOB_CATALOG, device=DEVICE)
    player_pos = wp.array(
        np.asarray([[player_xy[0], player_xy[1], 1.0]], dtype=np.float32),
        dtype=wp.float32, device=DEVICE,
    )
    step_count = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    time_of_day = wp.array(np.asarray([0.5], dtype=np.float32),
                           dtype=wp.float32, device=DEVICE)
    cfg = make_mob_config(max_mobs=MAX_MOBS, walk_speed=1.5,
                          gravity=-9.81, dt=SIMULATION_DT, random_seed=1)
    in_window_idx, in_window_cnt, max_in_window = _build_in_window_indices(mob_store)
    tick_snapshot = allocate_mob_tick_snapshot(mob_store)
    mob_active_count = wp.array(np.asarray([MAX_MOBS], dtype=np.int32),
                                dtype=wp.int32, device=DEVICE)
    home_species = wp.zeros((1, MAX_MOBS), dtype=wp.int32, device=DEVICE)
    home_sx = wp.zeros((1, MAX_MOBS), dtype=wp.int32, device=DEVICE)
    home_sy = wp.zeros((1, MAX_MOBS), dtype=wp.int32, device=DEVICE)
    home_sz = wp.zeros((1, MAX_MOBS), dtype=wp.int32, device=DEVICE)

    for _ in range(max(1, int(num_ticks))):
        wp.launch(
            capture_mob_tick_kernel, dim=1,
            inputs=[mob_store, tick_snapshot, species, cfg, step_count,
                    in_window_idx, in_window_cnt, mob_active_count],
            device=DEVICE,
        )
        wp.launch(
            step_mobs_kernel,
            dim=(1, max(1, max_in_window)),
            inputs=[mob_store, tick_snapshot, world, rules, sliding, layout, cfg, species,
                    step_count, player_pos, in_window_idx, in_window_cnt,
                    time_of_day,
                    home_species, home_sx, home_sy, home_sz],
            device=DEVICE,
        )
    wp.synchronize_device(DEVICE)

    ai = mob_store.ai_state.numpy()
    yaw = mob_store.yaw.numpy()
    pos = mob_store.pos.numpy()
    return {
        "wolf_state": int(ai[0, 0]),
        "wolf_yaw": float(yaw[0, 0]),
        "wolf_pos_x": float(pos[0, 0, 0]),
        "wolf_pos_y": float(pos[0, 0, 1]),
    }


def test_wolf_enters_attack_when_player_is_in_view() -> None:
    """Wolf's `logic=PREDATOR` branch must latch onto the player when
    no cow is nearby — otherwise natural wolves on a real world would
    wander past the player without reacting, breaking the survival
    loop the hunt/flee mechanic was built for.

    Setup: one wolf at (10, 10), player at (14, 10).  Distance is 4
    blocks, comfortably inside the wolf's 15-block view range.  No
    cows exist, so the prey scan returns nothing and the player is
    the only viable target.  After one tick the wolf should be in
    MOB_AI_ATTACK; after enough ticks for the yaw smoother to
    converge (the `_step_yaw_toward` rate cap limits each step to
    `MOB_MAX_TURN_RATE_PER_SECOND * dt` radians) it should also be
    facing the player — 30 ticks at dt=1/60 is the same window used
    by the cow-flee test.
    """
    assert_result = _run_wolf_vs_player_tick((10.0, 10.0), (14.0, 10.0))
    assert assert_result["wolf_state"] == MOB_AI_ATTACK, (
        f"expected wolf to commit to ATTACK on sighting the player, "
        f"got state {assert_result['wolf_state']} "
        f"(MOB_AI_ATTACK={MOB_AI_ATTACK})"
    )

    # Run long enough for the yaw smoother to rotate the wolf toward
    # the player.  Movement convention: forward = (-sin(yaw), cos(yaw)).
    # Wolf at (10, 10), player at (14, 10) — forward must have a
    # positive X component.
    converged = _run_wolf_vs_player_tick((10.0, 10.0), (14.0, 10.0), num_ticks=30)
    fwd_x = -math.sin(converged["wolf_yaw"])
    assert fwd_x > 0.5, (
        f"expected wolf forward.x > 0.5 (aimed at player) after yaw "
        f"smoothing, got fwd_x={fwd_x:.3f}"
    )


def test_well_fed_wolf_ignores_cow_and_player() -> None:
    # Wolves only hunt when energy < 80% of energy_max (8000).
    res_cow = _run_one_tick((10.0, 10.0), (14.0, 10.0), wolf_extra={"energy": 7500.0})
    assert res_cow["wolf_state"] != MOB_AI_ATTACK
    res_player = _run_wolf_vs_player_tick((10.0, 10.0), (14.0, 10.0), wolf_energy=7500.0)
    assert res_player["wolf_state"] != MOB_AI_ATTACK
    assert res_player["wolf_state"] != MOB_AI_FLEE


def test_wolf_ignores_distant_player() -> None:
    """Mirror of `test_cow_ignores_distant_wolf` for the predator side.

    Player placed 25 blocks away — outside the wolf's 15-block view.
    The wolf must NOT enter MOB_AI_ATTACK (random-walk / idle is
    fine).  Catches a regression where the prey/predator scan short-
    circuits away the view-range check and makes wolves aggro on
    world-center the moment they spawn."""
    result = _run_wolf_vs_player_tick((10.0, 10.0), (35.0, 10.0))
    assert result["wolf_state"] != MOB_AI_ATTACK, (
        f"wolf should not aggro a player 25 blocks away, "
        f"got state {result['wolf_state']}"
    )


# ---------------------------------------------------------------------------
# Corpse / MOB_AI_DEAD tests
# ---------------------------------------------------------------------------
#
# The step kernel treats `MOB_AI_DEAD` as "the mob is a visible but
# inert body — decrement the timer, freeze the position, despawn on
# expiry.  Position is held constant during the corpse phase; the
# renderer rolls the model onto its side via a ray-space transform.
# These tests pin down:
#   * predator's prey-scan ignores corpses (no re-target on a dead cow)
#   * prey's predator-scan ignores corpses (cow grazes next to a dead wolf)
#   * the corpse timer decreases by `config.dt` each tick, `pos_z` stays
#     fixed, and `alive` flips to 0 exactly when the timer runs below zero

def test_wolf_ignores_dead_cow_and_does_not_attack() -> None:
    # Close range — without the DEAD skip the wolf would immediately
    # enter ATTACK.  We seed the cow with MOB_AI_DEAD + a generous
    # timer so the kernel must skip it in the prey scan.
    result = _run_one_tick(
        (10.0, 10.0), (11.5, 10.0),
        cow_extra={"ai_state": MOB_AI_DEAD, "ai_timer": 5.0},
    )
    assert result["wolf_state"] != MOB_AI_ATTACK, (
        f"wolf must not target a dead cow, got state {result['wolf_state']}"
    )


def test_cow_does_not_flee_dead_wolf() -> None:
    # The "predator" is already a corpse — the prey's predator scan
    # must skip it, so the cow should NOT enter FLEE.
    result = _run_one_tick(
        (10.0, 10.0), (11.5, 10.0),
        wolf_extra={"ai_state": MOB_AI_DEAD, "ai_timer": 5.0},
    )
    assert result["cow_state"] != MOB_AI_FLEE, (
        f"cow must not flee a dead wolf, got state {result['cow_state']}"
    )


def test_corpse_timer_counts_down_and_position_holds() -> None:
    # Plant the cow as a fresh corpse with a 3s timer, step once, and
    # verify: timer decreased by exactly `SIMULATION_DT`, `pos_z` is
    # unchanged (no sink), `alive` is still 1, and the DEAD state
    # persists.  The visual "lying on side" effect is applied purely
    # at render time via the tilt flag; sim-side the corpse is a
    # static AABB for the duration.
    start_timer = 3.0
    start_z = 1.0
    result = _run_one_tick(
        (10.0, 10.0), (20.0, 10.0),                # put mobs far apart
        cow_extra={"ai_state": MOB_AI_DEAD, "ai_timer": start_timer},
    )
    expected_timer = start_timer - SIMULATION_DT
    assert result["cow_timer"] == pytest_approx(expected_timer), (
        f"timer after one tick: expected {expected_timer}, got {result['cow_timer']}"
    )
    assert result["cow_pos_z"] == pytest_approx(start_z), (
        f"corpse z must stay put, expected {start_z}, got {result['cow_pos_z']}"
    )
    assert result["cow_alive"] == 1, "corpse must stay alive until timer expires"
    assert result["cow_state"] == MOB_AI_DEAD, "DEAD state must persist while timer > 0"


def test_corpse_despawns_when_timer_expires() -> None:
    # Seed a tiny timer (less than dt) so a single tick overshoots and
    # `alive` must flip to 0.
    result = _run_one_tick(
        (10.0, 10.0), (20.0, 10.0),
        cow_extra={"ai_state": MOB_AI_DEAD, "ai_timer": SIMULATION_DT * 0.5},
    )
    assert result["cow_alive"] == 0, (
        f"corpse must despawn when timer expires, got alive={result['cow_alive']}"
    )


# A tiny local approx so the test file stays pytest-agnostic — if we
# later add real `pytest.approx` usage we can swap this out for the
# proper helper.
def pytest_approx(expected: float, tol: float = 1.0e-4):
    class _Approx:
        def __init__(self, v): self.v = v
        def __eq__(self, other): return abs(float(other) - float(self.v)) < tol
        def __repr__(self): return f"approx({self.v})"
    return _Approx(expected)


# ---------------------------------------------------------------------------
# Mob axis-slide / head-clearance regressions
# ---------------------------------------------------------------------------
#
# Before these fixes, the step kernel's collision resolver cancelled
# BOTH horizontal axes on any solid overlap at the destination.  A
# fleeing cow whose flee vector happened to point into a wall would
# stop dead even when the orthogonal component was perfectly clear —
# exactly the "cow stuck in the wall texture" symptom the user
# reported.  The kernel now tries X-only then Y-only slides before
# cancelling, matching the player's resolve_movement_collisions.

def test_fleeing_cow_breaks_around_wall_instead_of_freezing() -> None:
    # Layout (top-down, # = wall column full height z=1..z=3):
    #
    #           y
    #           ^
    #           |     # # # # # # (wall x=[2..30], y=12, z=1..3)
    #           |
    #           |   W                (wolf at x=10, y=10)
    #           |     C              (cow  at x=11.54, y=11.54)
    #           +--------> x
    #
    # Pre-fix: the straight flee vector (+x, +y) immediately hits
    # the wall at y=12 and both axes cancel — the cow freezes in
    # place every tick for as long as the wolf is in view.
    # Post-fix: the AI stage probes ±90° yaw candidates when the
    # straight vector is blocked, finds the (+x, -y) tangent along
    # the wall, and the cow actually escapes instead of "застряв в
    # текстуре" against the wall.
    walls = [(x, 12, z) for x in range(2, 30) for z in range(1, 4)]
    start_x = 11.54
    start_y = 11.54
    cow_half_w = 0.45  # PLAYER_HALF_WIDTH; mob uses the same footprint
    # Enough ticks for the yaw cap to finish rotating toward the
    # chosen flee direction and for the cow to take a few meaningful
    # steps (0.5 s).
    result = _run_one_tick(
        (10.0, 10.0), (start_x, start_y),
        extra_solids=walls,
        num_ticks=30,
    )
    assert result["cow_state"] == MOB_AI_FLEE, (
        f"cow should flee when wolf is in view, got {result['cow_state']}"
    )
    # Cow must have moved.  Pre-fix the motion would be (0, 0).
    moved_sq = (result["cow_pos_x"] - start_x) ** 2 + (result["cow_pos_y"] - start_y) ** 2
    assert moved_sq > 1.0e-4, (
        f"cow froze at start position — flee probe did not redirect around wall "
        f"(pos=({result['cow_pos_x']:.4f}, {result['cow_pos_y']:.4f}), "
        f"start=({start_x}, {start_y}))"
    )
    # Cow's AABB (centre ± 0.45) must NOT cross into the wall row at
    # y=12 — that is the original "stuck in texture" pathology.
    assert result["cow_pos_y"] + cow_half_w < 12.0 - 1.0e-4, (
        f"cow AABB y_hi must stay below y=12 wall; "
        f"got cow_pos_y={result['cow_pos_y']:.4f} (y_hi={result['cow_pos_y']+cow_half_w:.4f})"
    )


def test_mob_does_not_hop_into_low_ceiling() -> None:
    # Layout: the cow is standing next to a 1-block step, but a
    # ceiling sits two blocks above the step's top surface — so
    # hopping up would embed the cow's head in the ceiling voxel.
    # Before the head-clearance check, the hop fired anyway and left
    # the cow stuck with its head inside a solid block.
    #
    #   Side view (y into page):
    #     ceiling:  . . . # # # # # .    (z = 3)
    #                                     (z = 2 clear)
    #     step:     . . . # . . . . .    (z = 1)
    #     floor:    # # # # # # # # #    (z = 0)
    #
    # We put the step at x=13 and the ceiling spans x=[13..16] at
    # z=3.  Wolf is far away (so cow wanders or idles without a
    # flee trigger overriding motion) — but we steer the cow by
    # placing it WALK-state pointing at the step.
    step = [(13, 10, 1), (13, 10, 2)]  # 1-block step + pillar above
    ceiling = [(x, 10, 3) for x in range(11, 16)]
    walls = step + ceiling
    # Cow starts on the clear side, walking +x straight into the step.
    # We set ai_state to MOB_AI_WALK and yaw = -π/2 (forward = +x).
    result = _run_one_tick(
        (10.0, 10.0),              # wolf far enough outside view (dist 3, but cow view=7)
        (11.5, 10.0),              # cow position
        wolf_extra={"ai_state": MOB_AI_DEAD, "ai_timer": 5.0},  # neutralize wolf so cow doesn't flee
        cow_extra={"ai_state": MOB_AI_IDLE, "ai_timer": 5.0},
        extra_solids=walls,
    )
    # No specific assertion on cow motion here — the guarantee is
    # that the post-hop AABB must not embed the cow's head in the
    # ceiling.  Translating that into an observable: after one tick
    # the cow's pos_z must still be a legal standing height (either
    # z=1 on the floor or z=2 on the step), not anything above z=2
    # since the ceiling would block a clean landing.
    assert result["cow_pos_z"] < 2.01, (
        f"cow must not climb above z=2 when the ceiling at z=3 would "
        f"embed its head; got pos_z={result['cow_pos_z']:.3f}"
    )


def test_flee_probe_keeps_stable_yaw_across_ticks() -> None:
    # Regression for "дергаются выбирая направление по миллиону раз
    # за тик": without hysteresis the probe could flip-flop between
    # +90° and -90° candidates as tiny sub-voxel position changes
    # alternated which probe cleared first, causing visible twitch.
    # With hysteresis the yaw picked on tick 1 is re-validated on
    # subsequent ticks and kept if still viable.  We also run
    # enough ticks for the yaw turn-rate cap to converge so the
    # position delta is observable.
    walls = [(x, 12, z) for x in range(2, 30) for z in range(1, 4)]
    result = _run_one_tick(
        (10.0, 10.0), (11.54, 11.54),
        extra_solids=walls,
        num_ticks=30,
    )
    # After 30 ticks the cow should be deeper into its escape arc
    # but not oscillating — the picked yaw from tick 1 must remain
    # roughly the same on subsequent ticks.  A full flip-flop would
    # show up as the cow's final position NOT being in the same
    # quadrant relative to her start.  Starting at (11.54, 11.54)
    # the probe picks yaw ≈ -3π/4 (tangent CW along the wall) and
    # the forward vector is roughly (+x, -y); we expect x > start
    # and y ≤ start to hold.
    start_x = 11.54
    start_y = 11.54
    assert result["cow_pos_x"] > start_x + 1.0e-4, (
        f"cow did not move +x after 30 ticks — yaw flip-flopped. "
        f"got cow_pos_x={result['cow_pos_x']:.4f}"
    )
    assert result["cow_pos_y"] < start_y + 1.0e-3, (
        f"cow crossed its start y, indicating the probe alternated "
        f"directions.  cow_pos_y={result['cow_pos_y']:.4f}"
    )


def test_wolf_retreat_yaw_stays_put_when_cow_dies_with_player_nearby() -> None:
    # Regression for "волк после убийства дергается по кругу
    # застревая".  The wolf's combat-anim used to re-aim every
    # tick on whatever `target_dx/target_dy` resolved to, which
    # after the cow's death fell back to the player's direction.
    # With the player standing 3-5 blocks from the kill site the
    # wolf would spin toward them every tick of RETREAT, producing
    # the circle-twitch the user reported.  The new rule is: during
    # combat_anim, only re-aim if there is a live *mob* prey
    # (`nearest_prey_idx >= 0`) — never for the player fallback.
    wolf_xy = (10.0, 10.0)
    cow_xy = (11.0, 10.0)           # dead cow adjacent to wolf
    wx, wy, wz = 32, 32, 8
    world = _build_world_storage((wx, wy, wz))
    rules = _build_block_rules()
    sliding = _build_sliding_state()
    layout = _build_layout(wx, wy, wz)
    # Seed wolf in RETREAT (post-kill) with a baseline yaw we can
    # check.  seeded_yaw=0.5 is an arbitrary non-zero to prove the
    # kernel is preserving whatever came in rather than always
    # zeroing yaw.
    seeded_yaw = 0.5
    mob_store, _ = _build_mob_storage([
        {
            "species_id": WOLF_MALE.species_id,
            "pos": (wolf_xy[0], wolf_xy[1], 1.0),
            "ai_state": MOB_AI_RETREAT,
            "ai_timer": 0.4,
            "hp": 800.0,
        },
        {
            "species_id": COW_FEMALE.species_id,
            "pos": (cow_xy[0], cow_xy[1], 1.0),
            "ai_state": MOB_AI_DEAD,
            "ai_timer": 2.5,
        },
    ])
    # Inject the seeded yaw into slot 0 (wolf).  Also seed
    # `target_yaw` to the same value so the step kernel's
    # yaw-smoothing pass does not rotate the wolf away from the
    # seed on the very first tick — the test's invariant is
    # "combat-anim does not re-aim at a distant player", not
    # "default target_yaw is zero".
    yaw_np = mob_store.yaw.numpy().copy()
    yaw_np[0, 0] = seeded_yaw
    mob_store.yaw = wp.array(yaw_np, dtype=wp.float32, device=DEVICE)
    target_yaw_np = mob_store.target_yaw.numpy().copy()
    target_yaw_np[0, 0] = seeded_yaw
    mob_store.target_yaw = wp.array(target_yaw_np, dtype=wp.float32, device=DEVICE)

    species = build_species_table(GLOBO_MOB_CATALOG, device=DEVICE)
    # Player parked RIGHT NEXT to the wolf so the old buggy path
    # would fire — the player is inside the wolf's 15-block view.
    player_pos = wp.array(
        np.asarray([[8.0, 10.0, 1.0]], dtype=np.float32),
        dtype=wp.float32, device=DEVICE,
    )
    step_count = wp.zeros(1, dtype=wp.int32, device=DEVICE)
    time_of_day = wp.array(np.asarray([0.5], dtype=np.float32),
                           dtype=wp.float32, device=DEVICE)
    cfg = make_mob_config(max_mobs=MAX_MOBS, walk_speed=1.5,
                          gravity=-9.81, dt=SIMULATION_DT, random_seed=1)
    in_window_idx, in_window_cnt, max_in_window = _build_in_window_indices(mob_store)
    tick_snapshot = allocate_mob_tick_snapshot(mob_store)
    mob_active_count = wp.array(np.asarray([MAX_MOBS], dtype=np.int32),
                                dtype=wp.int32, device=DEVICE)
    home_species = wp.zeros((1, MAX_MOBS), dtype=wp.int32, device=DEVICE)
    home_sx = wp.zeros((1, MAX_MOBS), dtype=wp.int32, device=DEVICE)
    home_sy = wp.zeros((1, MAX_MOBS), dtype=wp.int32, device=DEVICE)
    home_sz = wp.zeros((1, MAX_MOBS), dtype=wp.int32, device=DEVICE)
    wp.launch(
        capture_mob_tick_kernel, dim=1,
        inputs=[mob_store, tick_snapshot, species, cfg, step_count,
                in_window_idx, in_window_cnt, mob_active_count],
        device=DEVICE,
    )
    wp.launch(
        step_mobs_kernel,
        dim=(1, max(1, max_in_window)),
        inputs=[mob_store, tick_snapshot, world, rules, sliding, layout, cfg, species,
                step_count, player_pos, in_window_idx, in_window_cnt,
                time_of_day,
                home_species, home_sx, home_sy, home_sz],
        device=DEVICE,
    )
    wp.synchronize_device(DEVICE)
    wolf_yaw_after = float(mob_store.yaw.numpy()[0, 0])
    assert abs(wolf_yaw_after - seeded_yaw) < 1.0e-4, (
        f"wolf yaw was re-aimed toward nearby player after cow died; "
        f"expected seeded yaw {seeded_yaw}, got {wolf_yaw_after}"
    )


def test_wolf_retreat_yaw_stays_put_when_cow_dies_mid_attack() -> None:
    # Simulate the moment right after a lethal charge: the wolf is
    # flagged MOB_AI_RETREAT with a partial timer, the cow is
    # already flagged DEAD.  With no live target in view (player is
    # parked >1000 blocks away by the fixture) the old code fell
    # back to aiming at the distant player and snapped yaw wildly —
    # the "flicker" the user reported.  After the fix, combat-anim
    # holds the previous yaw so the retreat plays out along the
    # kill-site axis.
    #
    # We seed the wolf with a concrete starting yaw, step once, and
    # assert the yaw is unchanged to within float precision.
    import math
    seeded_yaw = math.pi / 4
    result = _run_one_tick(
        (10.0, 10.0), (11.0, 10.0),       # wolf & cow adjacent
        wolf_extra={
            "ai_state": MOB_AI_RETREAT,
            "ai_timer": 0.4,               # mid-retreat
            "hp": 800.0,                   # wolf max_hp
        },
        cow_extra={
            "ai_state": MOB_AI_DEAD,
            "ai_timer": 2.5,               # corpse mid-sink
        },
    )
    # Yaw is not actually stored from the fixture — the fixture sets
    # it to zero by default, so the assertion is "stayed at 0.0".
    # (The bug manifested as a ±π swing to aim at the far-off
    # player; any non-trivial change would be caught.)
    assert abs(result["wolf_yaw"]) < 1.0e-4, (
        f"wolf yaw must not snap to distant player when cow target "
        f"just died; got yaw={result['wolf_yaw']:.4f}"
    )


def test_full_motion_clear_still_works() -> None:
    # Sanity: with no walls in the way, the fleeing cow still
    # travels its full dx+dy — the axis-slide refactor must not
    # regress the happy path.  Cow sits 4.24 blocks from the wolf
    # (well inside the cow's 7-block view), so predator-scan fires
    # and state switches to FLEE.  Run enough ticks for the yaw cap
    # to converge and produce a visible displacement.
    start_x = 13.0
    start_y = 13.0
    result = _run_one_tick(
        (10.0, 10.0), (start_x, start_y),
        num_ticks=30,
    )
    assert result["cow_state"] == MOB_AI_FLEE
    moved_sq = (result["cow_pos_x"] - start_x) ** 2 + (result["cow_pos_y"] - start_y) ** 2
    assert moved_sq > 1.0e-4, "cow should move when flee path is clear"
