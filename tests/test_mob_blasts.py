from __future__ import annotations

# Exploding mobs share the engine's blast effects (`engine/blast_effects.py`):
# the player is damaged inside the blast sphere and every non-air cell in it
# is cleared through the persistent edit overlay. Diamond's creeper spares
# bedrock and removes the mobs it kills; Globo's skipfungus clears bedrock and
# leaves corpses. Both run through their environment's own mob step.
import math

import torch

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_BEDROCK, BLOCK_STONE, MOB_AI_DEAD
from warpcraft.env.diamond import create_diamond_env
from warpcraft.env.globo import GloboConfig, create_globo

FLOOR_Z = 4
CREEPER_SPECIES = 2
COW_SPECIES = 7


def _build_scene(env, mobs, exploding, bystander, foot):
    # A stone slab below FLOOR_Z, air above, one bedrock cell inside the blast
    # sphere, the player one cell beside the exploding mob and a bystander
    # diagonally next to it.
    voxels = env.world.voxels
    voxels.fill_(BLOCK_STONE)
    voxels[:, :, :, FLOOR_Z:] = BLOCK_AIR
    voxels[:, foot[0] + 1, foot[1], FLOOR_Z - 1] = BLOCK_BEDROCK
    env.player.pos[:, 0] = foot[0] - 0.5
    env.player.pos[:, 1] = foot[1] + 0.5
    env.player.pos[:, 2] = float(FLOOR_Z)
    env.player.vel.zero_()
    env.player.health.fill_(1.0)
    env.episode.done.zero_()
    mobs.alive.zero_()
    for slot, (species, hp, offset) in enumerate((exploding, bystander)):
        mobs.alive[:, slot] = 1
        mobs.species_id[:, slot] = species
        mobs.hp[:, slot] = hp
        mobs.ai_state[:, slot] = 0
        mobs.vel[:, slot] = 0.0
        mobs.pos[:, slot] = mobs.pos.new_tensor([foot[0] + 0.5 + offset[0], foot[1] + 0.5 + offset[1], float(FLOOR_Z)])


def _expected_after_blast(before, foot, radius_sq, protected_block):
    expected = before.clone()
    reach = min(int(math.ceil(math.sqrt(radius_sq))), 8)
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            for dz in range(-reach, reach + 1):
                if dx * dx + dy * dy + dz * dz > radius_sq:
                    continue
                cell = expected[:, foot[0] + dx, foot[1] + dy, FLOOR_Z + dz]
                keep = (cell == BLOCK_AIR) | (cell == protected_block)
                expected[:, foot[0] + dx, foot[1] + dy, FLOOR_Z + dz] = torch.where(
                    keep, cell, torch.full_like(cell, BLOCK_AIR))
    return expected


def _carved(before, after):
    return ((before != BLOCK_AIR) & (after == BLOCK_AIR)).reshape(before.shape[0], -1).sum(dim=1)


def test_creeper_blast_spares_bedrock_and_records_its_crater(execution_mode):
    env = create_diamond_env(world_seed=7, world_size=(64, 64, 64), world_shape=(32, 32, 64), num_worlds=2,
                             exec_mode=execution_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        runtime = env._mob_runtime
        foot = (17, 16)
        _build_scene(env, runtime.mobs, (CREEPER_SPECIES, 20.0, (0.0, 0.0)), (COW_SPECIES, 4.0, (1.0, 1.0)), foot)
        runtime.mobs.fuse_timer[:, 0] = 0.01  # the fuse runs out on this step
        runtime._mob_in_window_indices.zero_()
        runtime._mob_in_window_indices[:, 1] = 1
        runtime._mob_in_window_count.fill_(2)
        before = env.world.voxels.clone()

        runtime.step()

        after = env.world.voxels
        assert torch.equal(after, _expected_after_blast(before, (*foot, FLOOR_Z), 3.0 * 3.0, BLOCK_BEDROCK))
        assert torch.equal(env.world.edit_count, _carved(before, after).to(env.world.edit_count.dtype))
        assert int(after[0, foot[0] + 1, foot[1], FLOOR_Z - 1]) == BLOCK_BEDROCK
        assert env.player.health.tolist() == [0.0, 0.0]
        assert env.episode.done.tolist() == [1, 1]
        assert runtime.mobs.alive[:, 0].tolist() == [0, 0]
        assert runtime.mobs.alive[:, 1].tolist() == [0, 0]
    finally:
        env.close()


def test_skipfungus_blast_clears_bedrock_and_leaves_corpses(execution_mode):
    env = create_globo(GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(64, 64, 64), weather_dynamic=False),
                       num_worlds=2, exec_mode=execution_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        foot = (31, 30)
        skipfungus = int(env._species_id_for_name("skipfungus"))
        # A skipfungus explodes when it dies, so hp 0 triggers it this step.
        _build_scene(env, env.mobs, (skipfungus, 0.0, (0.0, 0.0)), (0, 1.0, (1.0, 1.0)), foot)
        env._mob_in_window_indices.zero_()
        env._mob_in_window_indices[:, 1] = 1
        env._mob_in_window_count.fill_(2)
        radius_sq = float(env._cached_globo_component.mob_hazards.skipfungus_blast_radius_sq)
        before = env.world.voxels.clone()

        env._step_mobs()

        after = env.world.voxels
        assert torch.equal(after, _expected_after_blast(before, (*foot, FLOOR_Z), radius_sq, -1))
        assert torch.equal(env.world.edit_count, _carved(before, after).to(env.world.edit_count.dtype))
        assert int(after[0, foot[0] + 1, foot[1], FLOOR_Z - 1]) == BLOCK_AIR
        assert env.player.health.tolist() == [0.0, 0.0]
        assert env.episode.done.tolist() == [1, 1]
        assert env.mobs.alive[:, 0].tolist() == [0, 0]
        assert env.mobs.alive[:, 1].tolist() == [1, 1]
        assert env.mobs.ai_state[:, 1].tolist() == [MOB_AI_DEAD, MOB_AI_DEAD]
    finally:
        env.close()


def test_creepers_detonating_together_all_hit_and_keep_every_crater(execution_mode):
    # Four creepers next to the player blow up on the same step. Each blast
    # must reach the player and the bystander, and the union of their craters
    # must land in both the window and the persistent edit overlay. On CUDA,
    # per-mob threads of one world used to race on health, HP and the edit
    # table, so hits and crater cells were lost.
    env = create_diamond_env(world_seed=7, world_size=(64, 64, 64), world_shape=(32, 32, 64), num_worlds=2,
                             exec_mode=execution_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        runtime = env._mob_runtime
        foot = (17, 16)
        _build_scene(env, runtime.mobs, (CREEPER_SPECIES, 1000.0, (0.0, 0.0)), (COW_SPECIES, 1000.0, (-1.0, -1.0)), foot)
        offsets = ((0.0, 0.0), (-2.0, 1.0), (-2.0, -1.0), (0.0, -2.0))
        mobs = runtime.mobs
        for slot, (dx, dy) in zip((0, 2, 3, 4), offsets):
            mobs.alive[:, slot] = 1
            mobs.species_id[:, slot] = CREEPER_SPECIES
            mobs.hp[:, slot] = 1000.0  # survives the others' blasts to detonate too
            mobs.ai_state[:, slot] = 0
            mobs.vel[:, slot] = 0.0
            mobs.pos[:, slot] = mobs.pos.new_tensor([foot[0] + 0.5 + dx, foot[1] + 0.5 + dy, float(FLOOR_Z)])
            mobs.fuse_timer[:, slot] = 0.01
        env.player.health.fill_(1000.0)
        runtime._mob_in_window_indices.zero_()
        runtime._mob_in_window_indices[:, :5] = torch.tensor([0, 1, 2, 3, 4], dtype=runtime._mob_in_window_indices.dtype)
        runtime._mob_in_window_count.fill_(5)
        before = env.world.voxels.clone()
        blast_damage = float(runtime._species_table.blast_damage.numpy()[CREEPER_SPECIES])
        damage_scale = float(env.movement.fall_damage_hp_scale)

        runtime.step()

        expected = before
        for dx, dy in offsets:
            crater_foot = (int(math.floor(foot[0] + 0.5 + dx)), int(math.floor(foot[1] + 0.5 + dy)), FLOOR_Z)
            expected = _expected_after_blast(expected, crater_foot, 3.0 * 3.0, BLOCK_BEDROCK)
        after = env.world.voxels
        assert torch.equal(after, expected)
        assert torch.equal(env.world.edit_count, _carved(before, after).to(env.world.edit_count.dtype))
        torch.testing.assert_close(env.player.health, torch.full_like(env.player.health, 1000.0 - 4 * blast_damage * damage_scale))
        torch.testing.assert_close(mobs.hp[:, 1], torch.full_like(mobs.hp[:, 1], 1000.0 - 4 * blast_damage))
        assert mobs.alive[:, [0, 2, 3, 4]].sum().item() == 0
    finally:
        env.close()


def test_creeper_crater_is_recorded_at_its_world_cells_in_a_streaming_world(execution_mode):
    # Streaming Diamond worlds put the source origin in the middle of an
    # unbounded world. The mob runtime kept the world layout from before that
    # move, so a crater's persistent edits were recorded 131,072 cells away:
    # the crater healed when the window slid away and back.
    env = create_diamond_env(world_seed=7, world_size=(64, 64, 64), world_shape=(32, 32, 64), num_worlds=2,
                             exec_mode=execution_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        assert env.source_origin_x != 0
        runtime = env._mob_runtime
        foot = (17, 16)
        _build_scene(env, runtime.mobs, (CREEPER_SPECIES, 20.0, (0.0, 0.0)), (COW_SPECIES, 4.0, (1.0, 1.0)), foot)
        runtime.mobs.fuse_timer[:, 0] = 0.01
        runtime._mob_in_window_indices.zero_()
        runtime._mob_in_window_indices[:, 1] = 1
        runtime._mob_in_window_count.fill_(2)
        before = env.world.voxels.clone()

        runtime.step()

        carved = (before != BLOCK_AIR) & (env.world.voxels == BLOCK_AIR)
        for w in range(env.num_worlds):
            local = torch.nonzero(carved[w]).tolist()
            ox, oy = int(env.sliding.window_origin_x[w]), int(env.sliding.window_origin_y[w])
            crater = {(ox + x, oy + y, z + env.window_origin_z) for x, y, z in local}
            count = int(env.world.edit_count[w])
            recorded = {(int(sx) + env.source_origin_x, int(sy) + env.source_origin_y, int(sz) + env.source_origin_z)
                        for sx, sy, sz in zip(env.world.edit_source_x[w, :count], env.world.edit_source_y[w, :count],
                                              env.world.edit_source_z[w, :count])}
            assert crater and recorded == crater, (len(crater), sorted(recorded)[:3], sorted(crater)[:3])
    finally:
        env.close()


def test_a_creeper_after_a_reset_burns_its_whole_fuse_before_detonating(execution_mode):
    # fuse_timer started at 0 and no reset or spawn set it, so a creeper the
    # player first walked up to detonated on that very step (and a slot's
    # next occupant inherited whatever fuse its last creeper left).
    from warpcraft.engine.constants import SIMULATION_DT
    from warpcraft.env.diamond.mob_catalog import CREEPER_FUSE_SECONDS

    env = create_diamond_env(world_seed=7, world_size=(64, 64, 64), world_shape=(32, 32, 64), num_worlds=2,
                             exec_mode=execution_mode, auto_reset=False, render_width=16, render_height=16)
    try:
        runtime = env._mob_runtime
        env.episode.reset[:] = 1
        env.reset_requested_worlds()
        assert bool((runtime.mobs.fuse_timer == CREEPER_FUSE_SECONDS).all())
        foot = (17, 16)
        _build_scene(env, runtime.mobs, (CREEPER_SPECIES, 20.0, (0.0, 0.0)), (COW_SPECIES, 4.0, (5.0, 5.0)), foot)
        runtime._mob_in_window_indices.zero_()
        runtime._mob_in_window_indices[:, 1] = 1
        runtime._mob_in_window_count.fill_(2)
        before = env.world.voxels.clone()

        runtime.step()

        assert torch.equal(env.world.voxels, before)
        assert env.player.health.tolist() == [1.0, 1.0]
        assert runtime.mobs.alive[:, 0].tolist() == [1, 1]
        torch.testing.assert_close(runtime.mobs.fuse_timer[:, 0],
                                   torch.full_like(runtime.mobs.fuse_timer[:, 0], CREEPER_FUSE_SECONDS - SIMULATION_DT))
    finally:
        env.close()
