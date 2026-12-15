from __future__ import annotations

import numpy as np
import pytest

from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.globo import GloboConfig, create_globo

# world_size == world_shape -> no sliding: the window IS the world, so every
# hatched mob is in view and mob window-local coords equal world coords.
_SIZE = (64, 64, 256)
_SEED = 7


def _make(num_worlds: int, seed_mode: WorldGenMode):
    return create_globo(
        config=GloboConfig(world_seed=_SEED, world_size=_SIZE, world_shape=_SIZE, seed_mode=seed_mode),
        num_worlds=num_worlds,
        auto_reset=False,
        exec_mode=0,
        render_width=16,
        render_height=16,
    )


def _nonstandable_live_mobs(env, world: int) -> int:
    """Count live mobs in `world` that are NOT standing on solid ground.

    A standing mob occupies an air cell with a solid cell directly below it.
    """
    n = env._mob_home_count
    alive = env.mobs.alive[world, :n].bool().cpu().numpy()
    pos = env.mobs.pos[world, :n].cpu().numpy()
    vox = env.world.voxels[world].cpu().numpy()
    size_x, size_y, size_z = vox.shape
    bad = 0
    for i in np.where(alive)[0]:
        x, y, z = int(pos[i, 0]), int(pos[i, 1]), int(pos[i, 2])
        if not (0 <= x < size_x and 0 <= y < size_y and 1 <= z < size_z):
            bad += 1
            continue
        if not (vox[x, y, z] == 0 and vox[x, y, z - 1] != 0):
            bad += 1
    return bad


def test_otf_live_mobs_stand_on_their_own_terrain():
    """Every live mob, in every world, stands on that world's regenerated terrain."""
    env = _make(num_worlds=3, seed_mode=WorldGenMode.STABLE_PER_AGENT)
    try:
        env.step()  # _maintain_mobs activates in-window mobs
        assert env._mob_home_count > 0, "no mobs hatched at all"
        for w in range(env.num_worlds):
            live = int(env.mobs.alive[w, : env._mob_home_count].sum().item())
            assert live > 0, f"world {w} has no live mobs"
            bad = _nonstandable_live_mobs(env, w)
            assert bad == 0, f"world {w}: {bad}/{live} live mobs float or are buried"
    finally:
        env.close()


def test_otf_per_reset_regenerates_mobs_onto_new_terrain():
    """A PER_RESET reset draws a new world AND new mobs that fit it."""
    env = _make(num_worlds=1, seed_mode=WorldGenMode.RANDOM)
    try:
        env.step()
        before = env.mobs.pos[0, : env._mob_home_count].cpu().numpy().copy()
        # Regenerate this world (the reset hook bumps the PER_RESET seed counter).
        env.reset([0])
        env.step()
        after = env.mobs.pos[0, : env._mob_home_count].cpu().numpy()
        assert not np.array_equal(before, after), "mobs unchanged after PER_RESET regeneration"
        assert _nonstandable_live_mobs(env, 0) == 0, "regenerated mobs do not fit the new terrain"
    finally:
        env.close()


def test_mob_entering_one_world_leaves_other_worlds_mobs_moving():
    """Activating a mob resets only that mob's velocity.

    The window maintenance pass used to raise one pool-wide flag when any mob
    in any world activated, then zero every mob's velocity in every world.
    """
    env = _make(num_worlds=2, seed_mode=WorldGenMode.STABLE_PER_AGENT)
    try:
        env.step()
        live = [np.flatnonzero(env.mobs.alive[w, : env._mob_home_count].cpu().numpy()) for w in range(2)]
        entering, moving = int(live[0][0]), int(live[1][0])
        env.mobs.alive[0, entering] = 0          # back out of the window, still healthy
        env.mobs.vel[0, entering] = env.mobs.vel.new_tensor([2.0, 0.0, 0.0])
        env.mobs.vel[1, moving] = env.mobs.vel.new_tensor([1.0, -0.5, 0.25])
        env._maintain_mobs()
        assert int(env.mobs.alive[0, entering]) == 1
        assert env.mobs.vel[0, entering].abs().sum().item() == 0.0
        assert env.mobs.vel[1, moving].tolist() == [1.0, -0.5, 0.25]
    finally:
        env.close()


def test_mob_reentering_the_window_keeps_its_health_energy_and_age():
    """A mob that leaves the window and comes back is the same mob.

    Reactivation used to restore full health and energy and reset its age,
    so walking away and back healed every wounded mob.
    """
    env = _make(num_worlds=1, seed_mode=WorldGenMode.STABLE_PER_AGENT)
    try:
        env.step()
        mob = int(np.flatnonzero(env.mobs.alive[0, : env._mob_home_count].cpu().numpy())[0])
        env.mobs.hp[0, mob] = 123.0
        env.mobs.energy[0, mob] = 45.0
        env.mobs.age[0, mob] = 6.0
        env.mobs.alive[0, mob] = 0          # left the window
        env._maintain_mobs()                # its home is visible again
        assert int(env.mobs.alive[0, mob]) == 1
        assert (float(env.mobs.hp[0, mob]), float(env.mobs.energy[0, mob]), float(env.mobs.age[0, mob])) == (123.0, 45.0, 6.0)
    finally:
        env.close()
