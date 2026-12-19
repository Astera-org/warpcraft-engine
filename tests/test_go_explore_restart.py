from __future__ import annotations

# Integration test for the Go-Explore state-restart archive.
#
# Drives a real diamond env: stamps a deep "frontier" state — iron+coal+furnace
# in inventory, milestones through furnace, PLUS a dug-out voxel, a persistent
# edit-overlay entry, and a placed workstation — archives it, wipes the world
# back to a pristine surface state, then restores from the archive and asserts
# the FULL world came back (inventory / milestones / position AND the edited
# voxels / overlay / workstation) and that the env steps cleanly afterward.
#
# The voxel + overlay + workstation checks are the point of the full-fidelity
# snapshot: an agent restored to a frontier cell must land back in its own dug
# tunnel with its furnace present, not inside re-filled source rock.

import torch

from warpcraft.env.diamond import create_diamond_env
from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_COAL_ORE,
    BLOCK_FURNACE,
    BLOCK_IRON_ORE,
)
from warpcraft.engine.mobs.constants import MAX_PROJECTILES
from warpcraft.env.diamond.kernels import MILESTONE_FURNACE, MILESTONE_IRON_ORE
from warpcraft.train.ppo.go_explore import GoExploreArchive


def _rl_view(environment):
    # The archive works on the RL environment and also snapshots its
    # observation memory; these tests build custom Diamond worlds directly,
    # so they wrap one with that memory (zeroed, as after a reset).
    from types import SimpleNamespace
    from warpcraft.engine.constants import INVENTORY_SIZE
    device = environment.torch_device
    return SimpleNamespace(
        environment=environment,
        _max_inventory=torch.zeros((environment.num_worlds, INVENTORY_SIZE), dtype=torch.float32, device=device),
        _sticky_jump_counter=torch.zeros((environment.num_worlds,), dtype=torch.int32, device=device),
    )


def test_streamed_restart_preserves_mob_species_and_health_after_reactivation(execution_mode):
    from warpcraft.engine.player_position import set_player_position
    from warpcraft.engine.worldgen_noise import WorldGenMode

    env = create_diamond_env(
        world_gen_mode=WorldGenMode.STABLE_COMMON,
        world_seed=0,
        world_size=(64, 64, 64),
        world_shape=(64, 64, 64),
        num_worlds=1,
        exec_mode=execution_mode,
        auto_reset=False,
        spawn_xy_jitter_radius=0,
        render_width=8,
        render_height=8,
    )
    try:
        for _ in range(10):
            env.reset()
            set_player_position(env, pos=[600., 0., 40.])
            # Cross page boundaries so streaming fills slots with a different
            # population from the surface reset's original spawn templates.
            for _ in range(4):
                origin_x = int(env.sliding.window_origin_x[0])
                origin_y = int(env.sliding.window_origin_y[0])
                set_player_position(env, pos=[origin_x + 60., origin_y + 32., 40.])
                env.step()
            env.step()
            env.render(force=True)
            frontier = env.player.pos[0].clone()
            frontier[0] += env.sliding.window_origin_x[0]
            frontier[1] += env.sliding.window_origin_y[0]
            runtime = env._mob_runtime
            passive_count = runtime._passive_count
            species = runtime.mobs.species_id[0, :passive_count].clone()
            template_health = runtime._initial_hp[0, :passive_count].clone()
            active = runtime.mobs.alive[0, :passive_count].bool().clone()
            assert active.any(), "the streamed window must contain live passive mobs"
            archive = GoExploreArchive(
                _rl_view(env), device=env.torch_device, capacity=1, restore_fraction=1.,
            )
            archive.observe()
            (snapshot,) = archive._cells.values()
            assert snapshot["mobs.pos"].shape == (274, 3)
            assert snapshot["mob_window._initial_species"].shape == (274,)
            assert snapshot["mob_window._home_sx"].shape == (274,)
            env.reset()
            assert ((runtime._initial_species[0, :passive_count] != species) & active).any()
            assert archive.restore(torch.tensor([0], device=env.torch_device)) == 1

            # Exercise actual deactivation and reactivation after restore;
            # checking only the freshly restored live tensors misses the bug.
            away = frontier.clone()
            away[0] += env.window_x
            set_player_position(env, pos=away)
            env.step()
            env.render(force=True)
            reactivating = active & ~runtime.mobs.alive[0, :passive_count].bool()
            assert reactivating.any()
            set_player_position(env, pos=frontier)
            env.step()
            env.render(force=True)
            assert runtime.mobs.alive[0, :passive_count][reactivating].bool().all()
            assert torch.equal(runtime.mobs.species_id[0, :passive_count][reactivating],
                               species[reactivating])
            assert torch.equal(runtime.mobs.hp[0, :passive_count][reactivating],
                               template_health[reactivating])
    finally:
        env.close()


def test_restart_restores_actor_clock_and_bounds_archive_storage(execution_mode):
    import numpy as np
    from warpcraft.engine.source_world import SourceWorld, SpawnPose
    from warpcraft.engine.worldgen_noise import WorldGenMode

    voxels = np.zeros((64,64,32), dtype=np.uint8)
    voxels[:,:,:4] = 3
    source = SourceWorld(voxels, spawn=SpawnPose(16.5,16.5,4.), metadata={
        "mob_positions": [{"sx":18,"sy":18,"sz":4,"species_id":7}]})
    env = create_diamond_env(source_world=source, world_gen_mode=WorldGenMode.PROVIDED,
        world_shape=(32,32,32), num_worlds=2, auto_reset=False, exec_mode=execution_mode,
        spawn_xy_jitter_radius=0, render_width=8, render_height=8)
    runtime = env._mob_runtime
    try:
        for _ in range(10):
            archive = GoExploreArchive(_rl_view(env), device=env.torch_device, capacity=2, restore_fraction=1.)
            env.reset()
            env.time_of_day.fill_(.7)
            runtime.mobs.hp[:, 0] = 3.0
            env.player.health.fill_(0.75)
            env.step()
            # Keep an arrow in a slot beyond the 19 mob slots.
            runtime.projectiles.pos[:, -1] = env.player.pos + env.player.pos.new_tensor([0., 3., 1.5])
            runtime.projectiles.life[:, -1] = 1.0
            runtime.projectiles.alive[:, -1] = 1
            runtime.projectiles.spawn_head.fill_(MAX_PROJECTILES - 1)
            archive.observe()
            (snapshot,) = archive._cells.values()
            assert snapshot["mobs.pos"].shape == (19, 3)
            assert snapshot["mob_window._mob_in_window_indices"].shape == (19,)
            assert snapshot["mob_window._passive_freelist"].shape == (19,)
            assert snapshot["projectiles.alive"].shape == (MAX_PROJECTILES,)
            traces = []
            for _ in range(2):
                env.reset([0])
                assert not runtime.projectiles.alive[0, -1]
                assert archive.restore(torch.tensor([0], device=env.torch_device)) == 1
                assert float(runtime.mobs.hp[0, 0]) == 3.0
                assert runtime.projectiles.alive[0, -1] == 1
                assert runtime.projectiles.spawn_head[0] == MAX_PROJECTILES - 1
                assert env.player.health[0] == 0.75
                env.render(force=True)
                trace = []
                for _ in range(3):
                    env.step()
                    env.render(force=True)
                    trace.append(tuple(field[0].clone() for field in (
                        env.frame.rgba, env.player.pos, env.player.health, env.time_of_day,
                        runtime.mobs.pos, runtime.mobs.alive, runtime.mobs.species_id, runtime.mobs.hp,
                    )))
                traces.append(trace)
            for first, second in zip(*traces):
                for left, right in zip(first, second):
                    assert torch.equal(left, right)
            # New cells exercise eviction; visit metadata is bounded too.
            for height in range(6):
                env.player.pos[:,2] = 4. + height * 8
                archive.observe()
            assert len(archive._cell_visits) <= len(archive) <= 2
            largest = max(sum(t.numel()*t.element_size() for t in snap.values())
                          for snap in archive._cells.values())
            assert archive.storage_bytes <= 2 * largest
            pristine = GoExploreArchive(_rl_view(env), device=env.torch_device, capacity=2, restore_blocks=False)
            env.reset()
            # Archive a different window while the source mob remains at its
            # authored global location, then restart from a surface reset.
            from warpcraft.engine.player_position import set_player_position
            set_player_position(env, pos=[48.5,16.5,6.])
            pristine.observe()
            assert pristine.storage_bytes < archive.storage_bytes
            env.reset([0])
            runtime.projectiles.alive[0, -1] = 1
            assert pristine.restore(torch.tensor([0], device=env.torch_device)) == 1
            expected_x = runtime._initial_sx[0,0] - env.sliding.window_origin_x[0] + .5
            assert runtime.mobs.pos[0,0,0] == expected_x
            assert not runtime.mobs.alive[0,0]
            assert not runtime.projectiles.alive[0].any()
            env.step()
            env.render(force=True)
            assert not runtime.mobs.alive[0,0]
    finally:
        env.close()


def _make_env(execution_mode):
    return create_diamond_env(
        world_seed=42,
        world_size=(128, 128, 256),
        world_shape=(64, 64, 256),
        num_worlds=1,
        exec_mode=execution_mode,
        render_width=32,
        render_height=32,
    )


def test_go_explore_archives_and_restores_frontier_state(execution_mode):
    env = _make_env(execution_mode)
    try:
        # create_diamond_env returns the DiamondEnvironment directly; the
        # archive takes the RL environment, so the world is wrapped with the
        # observation memory the trainer's WarpCraftDiamondEnv carries.
        de = env
        archive = GoExploreArchive(_rl_view(de), device=de.torch_device, restore_fraction=1.0)

        # Stamp a deep frontier state into world 0: inventory + milestones.
        de.player.inventory[0, BLOCK_IRON_ORE] = 5
        de.player.inventory[0, BLOCK_COAL_ORE] = 3
        de.player.inventory[0, BLOCK_FURNACE] = 2
        de.milestones[0, : MILESTONE_FURNACE + 1] = 1  # through the furnace milestone
        frontier_pos = de.player.pos[0].clone()
        frontier_origin_x = int(de.sliding.window_origin_x[0].item())

        # ... and a dug tunnel + persistent edit-overlay entry + a workstation,
        # i.e. the live world edits that must survive a frontier restore.
        dx, dy, dz = 10, 12, 7
        solid_before = int(de.world.voxels[0, dx, dy, dz].item())
        assert solid_before != BLOCK_AIR, "pick a coordinate that starts solid"
        de.world.voxels[0, dx, dy, dz] = BLOCK_AIR     # carve it out
        de.world.placed_mask[0, dx, dy, dz] = 0        # natural block that was dug
        de.world.edit_count[0] = 1
        de.world.edit_source_x[0, 0] = 99
        de.world.edit_source_y[0, 0] = 88
        de.world.edit_source_z[0, 0] = 7
        de.world.edit_value[0, 0] = BLOCK_AIR
        de.world.edit_placed[0, 0] = 0
        de.workstations_count[0] = 1
        de.workstations[0, 0] = de.workstations.new_tensor([dx, dy, dz, BLOCK_FURNACE])

        archive.observe()
        assert len(archive) >= 1, "frontier state should have been archived"

        # Wipe world 0 back to a pristine surface-like state: clear inventory,
        # milestones, move the player, REFILL the dug voxel, drop the overlay
        # and the workstation — exactly what a from-source reset would leave.
        de.player.inventory[0] = 0
        de.milestones[0] = 0
        de.player.pos[0, 2] = frontier_pos[2] + 40.0
        de.world.voxels[0, dx, dy, dz] = solid_before
        de.world.edit_count[0] = 0
        de.world.edit_source_x[0, 0] = -1
        de.world.edit_value[0, 0] = 0
        de.workstations_count[0] = 0
        de.workstations[0, 0] = 0

        # Restore world 0 from the archive (single cell ⇒ deterministic).
        de.player.command.counter.fill_(7)
        de.player.command.native_ticks.fill_(21)
        restored = archive.restore(torch.tensor([0], dtype=torch.long, device=de.torch_device))
        assert restored == 1
        assert int(de.player.command.counter[0]) == 0
        assert int(de.player.command.native_ticks[0]) == 0
        assert bool((de.player.command.counter[1:] == 7).all())
        assert bool((de.player.command.native_ticks[1:] == 21).all())

        # Frontier inventory + milestones + position came back.
        assert int(de.player.inventory[0, BLOCK_IRON_ORE].item()) == 5
        assert int(de.player.inventory[0, BLOCK_COAL_ORE].item()) == 3
        assert int(de.player.inventory[0, BLOCK_FURNACE].item()) == 2
        assert int(de.milestones[0, MILESTONE_IRON_ORE].item()) == 1
        assert int(de.milestones[0, MILESTONE_FURNACE].item()) == 1
        assert torch.allclose(de.player.pos[0], frontier_pos, atol=1e-4)
        assert int(de.sliding.window_origin_x[0].item()) == frontier_origin_x

        # The agent's edited world came back verbatim: the tunnel is dug again,
        # the overlay entry is restored, and the furnace workstation is present.
        assert int(de.world.voxels[0, dx, dy, dz].item()) == BLOCK_AIR
        assert int(de.world.edit_count[0].item()) == 1
        assert int(de.world.edit_source_x[0, 0].item()) == 99
        assert int(de.world.edit_value[0, 0].item()) == BLOCK_AIR
        assert int(de.workstations_count[0].item()) == 1
        assert int(de.workstations[0, 0, 3].item()) == BLOCK_FURNACE
        assert int(de.episode.done[0].item()) == 0

        # The restored state must be a valid world the engine can step.
        env.episode.action[0].zero_()
        env.step()  # must not raise / corrupt
        env.render()
        # Inventory is preserved across a no-op step (nothing consumed it).
        assert int(de.player.inventory[0, BLOCK_IRON_ORE].item()) == 5
    finally:
        env.close()


def test_restore_on_the_rl_env_brings_back_the_inventory_maximum_and_keys_cells_globally(execution_mode):
    # Audit 5.4. The archive snapshotted only the world, so a restore left the
    # wrapper's running inventory maximum at its reset value: the policy saw
    # an iron ore held with a zero inventory_max. Cells were also keyed by
    # window-local position, so one place got a new key whenever the
    # streaming window slid.
    import math
    from warpcraft.engine.player_position import set_player_position
    from warpcraft.env.diamond.rl import make_diamond_env

    env = make_diamond_env(num_envs=1, exec_mode=execution_mode, world_seed=0, cam_res=(16, 16))
    try:
        env.reset()
        world = env.environment
        # Walk the streaming window off the spawn page so local and world
        # coordinates differ.
        for _ in range(4):
            origin_x = int(world.sliding.window_origin_x[0])
            origin_y = int(world.sliding.window_origin_y[0])
            set_player_position(world, pos=[origin_x + 60., origin_y + 32., 40.])
            world.step()
        assert int(world.sliding.window_origin_x[0]) != 0
        world.player.inventory[0, BLOCK_IRON_ORE] = 3
        noop = torch.zeros((1,), dtype=torch.int64, device=env.device)
        env.step(noop)
        assert not bool(world.episode.done[0])
        world.player.inventory[0, BLOCK_IRON_ORE] = 1      # smelted since
        archived_max = env._max_inventory[0].clone()
        assert float(archived_max[BLOCK_IRON_ORE]) == 3.0

        archive = GoExploreArchive(env, device=world.torch_device, restore_fraction=1.0,
                                   pos_bucket=16)
        archive.observe()
        (key,) = archive._cells.keys()
        global_x = float(world.player.pos[0, 0] + world.sliding.window_origin_x[0])
        global_y = float(world.player.pos[0, 1] + world.sliding.window_origin_y[0])
        assert key[1:3] == (math.floor(global_x / 16), math.floor(global_y / 16))

        world_index = torch.tensor([0], device=env.device)
        env._reset_worlds(world_index)
        assert float(env._max_inventory[0].sum()) == 0.0
        assert archive.restore(world_index) == 1
        world.render(force=True)
        observation = env._build_obs()
        assert torch.equal(observation["inventory_max"][0], archived_max)
        assert float(observation["inventory"][0, BLOCK_IRON_ORE]) == 1.0
        env.step(noop)
        assert float(env._max_inventory[0, BLOCK_IRON_ORE]) == 3.0
    finally:
        env.close()


def test_pristine_restore_seeds_passive_homes_around_the_restored_window(execution_mode):
    # Audit 5.4. A pristine restore (restore_blocks=False) re-seeded mobs from
    # the spawn templates of the surface window the reset had just built, so
    # passives were placed around that far-away window and none lived near
    # the restored player.
    import warp as wp
    from warpcraft.engine.player_position import set_player_position
    from warpcraft.env.diamond.rl import make_diamond_env

    env = make_diamond_env(num_envs=1, exec_mode=execution_mode, world_seed=0, cam_res=(16, 16))
    try:
        env.reset()
        world = env.environment
        runtime = world._mob_runtime
        assert world._gpu_mob_seeding_enabled
        for _ in range(4):
            origin_x = int(world.sliding.window_origin_x[0])
            origin_y = int(world.sliding.window_origin_y[0])
            set_player_position(world, pos=[origin_x + 60., origin_y + 32., 40.])
            world.step()
        archive = GoExploreArchive(env, device=world.torch_device, restore_fraction=1.0,
                                   restore_blocks=False)
        archive.observe()
        world_index = torch.tensor([0], device=env.device)
        env._reset_worlds(world_index)
        assert archive.restore(world_index) == 1

        passive_count = runtime._passive_count
        templates = runtime._reset_templates
        alive = wp.to_torch(templates.alive)[0, :passive_count].bool()
        template_x = wp.to_torch(templates.x)[0, :passive_count][alive]
        template_y = wp.to_torch(templates.y)[0, :passive_count][alive]
        center_x = int(world.sliding.window_origin_x[0]) + world.window_x // 2
        center_y = int(world.sliding.window_origin_y[0]) + world.window_y // 2
        assert int(template_x.min()) <= center_x <= int(template_x.max())
        assert int(template_y.min()) <= center_y <= int(template_y.max())
        assert bool(runtime.mobs.alive[0, :passive_count].bool().any())
    finally:
        env.close()
