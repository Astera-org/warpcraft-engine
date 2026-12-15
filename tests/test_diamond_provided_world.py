from __future__ import annotations

# Diamond rules on a caller-provided world.
#
# Research builds its own Diamond terrain (an edited generator output, a fixed
# exported seed) and runs the stock Diamond environment on it with its own
# control-noise settings. This drives that path end to end on CPU: the env
# must keep the provided voxels, apply the movement overrides before build,
# and step and render normally.
import numpy as np
import pytest
import torch
import warp as wp

from warpcraft.engine.constants import BLOCK_BEDROCK, BLOCK_DIRT, BLOCK_GRASS, BLOCK_STONE
from warpcraft.engine.contracts import LocomotionAction
from warpcraft.engine.source_world import SourceWorld
from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.diamond import create_diamond_env
from warpcraft.utils.action_tensor_contract import ActionStep, clear_actions, write_action

SIDE, HEIGHT, GROUND = 64, 48, 20


def _provided_world() -> SourceWorld:
    voxels = np.zeros((SIDE, SIDE, HEIGHT), dtype=np.uint8)
    voxels[:, :, :GROUND - 1] = BLOCK_STONE
    voxels[:, :, GROUND - 1] = BLOCK_DIRT
    voxels[:, :, GROUND] = BLOCK_GRASS
    # One animal: PROVIDED takes animals from the world's metadata, not the GPU seeder.
    return SourceWorld(voxels=voxels, metadata={"mob_positions": [{"sx": 30, "sy": 30, "sz": GROUND + 1, "species_id": 0}]})


def test_stock_diamond_runs_on_a_provided_world_with_movement_overrides() -> None:
    world = _provided_world()
    environment = create_diamond_env(
        world_gen_mode=WorldGenMode.PROVIDED,
        source_world=world,
        world_shape=(SIDE, SIDE, HEIGHT),
        movement_overrides=dict(
            move_noise_enabled=True, move_noise_min=0.95, move_noise_max=1.05,
            camera_noise_enabled=True, camera_noise_min=0.95, camera_noise_max=1.05,
            noise_seed=7,
        ),
        look_delta_deg=30.0,
        spawn_xy_jitter_radius=0,
        num_worlds=2,
        exec_mode=0,
        render_width=16,
        render_height=16,
    )
    try:
        assert environment.movement.move_noise_enabled and environment.movement.camera_noise_enabled
        assert environment.movement.noise_seed == 7
        assert environment.movement.look_delta_deg == 30.0
        assert environment.movement.player_height == pytest.approx(1.80)   # Diamond defaults kept
        assert torch.equal(environment.world.source_world.cpu(), torch.from_numpy(world.voxels))
        mob_runtime = environment._mob_runtime
        assert mob_runtime._passive_source == "metadata" and mob_runtime._passive_count == 1
        assert mob_runtime.mobs.alive[:, 0].tolist() == [1, 1]

        assert bool((environment.player.pos[:, 2] == GROUND + 1).all())   # standing on the grass
        start = environment.player.pos.clone()
        clear_actions(environment.episode.action)
        for world_idx in range(2):
            write_action(environment.episode.action, world_idx, ActionStep(locomotion=LocomotionAction.FORWARD))
        for _ in range(10):
            environment.step()
        environment.render()
        assert bool(((environment.player.pos - start).norm(dim=1) > 0.5).all())
        assert int(environment.frame.rgba[..., :3].max()) > 0
    finally:
        environment.close()


def test_provided_mode_and_source_world_must_come_together() -> None:
    with pytest.raises(ValueError, match="PROVIDED"):
        create_diamond_env(world_gen_mode=WorldGenMode.PROVIDED, num_worlds=1, exec_mode=0)
    with pytest.raises(ValueError, match="PROVIDED"):
        create_diamond_env(world_gen_mode=WorldGenMode.PREGEN_CPU, source_world=_provided_world(), num_worlds=1, exec_mode=0)


def test_dedicated_movement_arguments_cannot_also_be_overridden() -> None:
    with pytest.raises(ValueError, match="move_speed"):
        create_diamond_env(
            world_gen_mode=WorldGenMode.PROVIDED, source_world=_provided_world(),
            movement_overrides={"move_speed": 20.0}, num_worlds=1, exec_mode=0,
        )


def test_wolves_and_rabbits_spawn_on_the_ground_of_the_cold_and_mega_taigas():
    # Cold taiga is covered in snow layer and mega taiga in podzol, and both
    # list only wolves and rabbits; wolves needed grass and rabbits grass,
    # sand or snow, so neither taiga ever had an animal.
    from warpcraft.engine.constants import BLOCK_PODZOL, BLOCK_SNOW_LAYER
    from warpcraft.env.diamond.biomes import BIOME_COLD_TAIGA, BIOME_MEGA_TAIGA
    from warpcraft.env.diamond.mob_catalog import DIAMOND_MOB_CATALOG
    from warpcraft.env.diamond.world_gen import _place_passive_mob_packs

    for biome, ground in ((BIOME_COLD_TAIGA, BLOCK_SNOW_LAYER), (BIOME_MEGA_TAIGA, BLOCK_PODZOL)):
        voxels = np.zeros((128, 128, 32), dtype=np.uint8)
        voxels[:, :, :10] = BLOCK_BEDROCK
        voxels[:, :, 10] = ground
        heightmap = np.full((128, 128), 10, dtype=np.int32)
        placements = _place_passive_mob_packs(voxels, heightmap, np.zeros((128, 128), dtype=np.int32), [biome],
                                              rng=np.random.default_rng(3), catalog=DIAMOND_MOB_CATALOG)
        species = {placement["species_name"] for placement in placements}
        assert species == {"wolf", "rabbit"}, (biome.name, species)


def test_the_streaming_spawn_floor_rule_matches_world_gen_for_every_species_and_block():
    # Streaming worlds pick passive mobs on the GPU with their own copy of
    # the floor rule; it must accept exactly what the CPU generator accepts.
    from warpcraft.env.diamond.mob_catalog import DIAMOND_MOB_CATALOG
    from warpcraft.env.diamond.world_gen import _surface_block_accepts_species
    from warpcraft.env.diamond.world_gen_batched import _mob_floor_accepts, build_diamond_passive_mob_tables

    tables = build_diamond_passive_mob_tables(DIAMOND_MOB_CATALOG)
    floor_rule = tables.floor_rule.numpy()
    rules = np.array([int(floor_rule[int(spec.species_id)]) for spec in DIAMOND_MOB_CATALOG], dtype=np.int32)

    @wp.kernel
    def accepts(rules: wp.array(dtype=int), out: wp.array2d(dtype=int)):
        species, block = wp.tid()
        out[species, block] = int(_mob_floor_accepts(rules[species], wp.uint8(block)))

    out = wp.zeros((len(rules), 256), dtype=int, device="cpu")
    wp.launch(accepts, dim=(len(rules), 256), inputs=[wp.array(rules, dtype=int, device="cpu"), out], device="cpu")
    gpu = out.numpy()
    for row, spec in enumerate(DIAMOND_MOB_CATALOG):
        cpu = [int(_surface_block_accepts_species(spec.name, block)) for block in range(256)]
        assert gpu[row].tolist() == cpu, spec.name
