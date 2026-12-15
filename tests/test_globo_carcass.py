from __future__ import annotations

# Globo carcass integration tests: predators eating corpses and wolf corpses
# hatching skipfungus, stepped through the real environment.
import pytest
import torch
import warp as wp

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_STONE, MOB_AI_DEAD, SIMULATION_DT
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.utils.action_tensor_contract import clear_actions

pytestmark = pytest.mark.slow

WOLF_FEMALE, WOLF_MALE, PEGASUN_FEMALE = 4, 5, 2


def _globo(execution_mode: int):
    return create_globo(config=GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(64, 64, 64),
                                           weather_dynamic=False),
                        num_worlds=1, auto_reset=False, exec_mode=execution_mode, render_width=16, render_height=16)


def _clear_mobs_and_floor(env, cx: int = 32, cy: int = 32, pz: int = 30) -> None:
    env.world.voxels[0, cx - 6:cx + 7, cy - 6:cy + 7, pz - 1] = BLOCK_STONE
    env.world.voxels[0, cx - 6:cx + 7, cy - 6:cy + 7, pz:pz + 4] = BLOCK_AIR
    # Dead, emptied slots are never reactivated by the window maintenance.
    env.mobs.alive[0].zero_()
    env.mobs.hp[0].zero_()


def _home_species(env) -> torch.Tensor:
    return wp.to_torch(env._mob_window_state.homes.species)


def _place(env, slot: int, species: int, x: float, y: float, z: float, *, dead: bool) -> None:
    env.mobs.alive[0, slot] = 1
    env.mobs.species_id[0, slot] = species
    _home_species(env)[0, slot] = species
    env.mobs.pos[0, slot] = env.mobs.pos.new_tensor([x, y, z])
    env.mobs.vel[0, slot].zero_()
    env.mobs.ai_state[0, slot] = MOB_AI_DEAD if dead else 0
    env.mobs.ai_timer[0, slot] = 3.0 if dead else 2.0
    env.mobs.hp[0, slot] = 0.0 if dead else 500.0


@pytest.fixture
def env(execution_mode):
    # The predator race needs parallel threads, so it shows only on CUDA;
    # CPU kernels run one thread after another.
    environment = _globo(execution_mode)
    yield environment
    environment.close()


def test_two_predators_cannot_both_eat_one_corpse(env) -> None:
    # Predators are separate threads and may pick the same corpse in one
    # launch; only one may eat it. Both used to gain its energy.
    _clear_mobs_and_floor(env)
    _place(env, 0, WOLF_FEMALE, 32.5, 32.5, 30.0, dead=False)
    _place(env, 1, WOLF_MALE, 32.5, 32.5, 30.0, dead=False)
    _place(env, 2, PEGASUN_FEMALE, 33.0, 32.5, 30.0, dead=True)
    env.mobs.energy[0, :2] = 100.0
    before = float(env.mobs.energy[0, :2].sum())

    clear_actions(env.episode.action)
    env.step()

    gained = float(env.mobs.energy[0, :2].sum()) - before
    assert int(env.mobs.alive[0, 2]) == 0
    assert gained == pytest.approx(600.0, abs=50.0), gained


def test_wolf_corpses_hatch_skipfungus_with_fresh_rolls_and_keep_the_species(env) -> None:
    # Each step must roll again: a corpse that misses once can hatch later.
    # The roll used a constant step term, so a corpse that missed once never
    # hatched. The hatched mob's home keeps the new species so it does not
    # turn back into a wolf when it leaves and re-enters the window.
    _clear_mobs_and_floor(env)
    corpses = 16
    for slot in range(corpses):
        _place(env, slot, WOLF_FEMALE, 27.5 + (slot % 4) * 3.0, 27.5 + (slot // 4) * 3.0, 30.0, dead=True)
    env.mobs.ai_timer[0, :corpses] = 99.0
    hazards = env._cached_globo_component.mob_hazards
    hazards.skipfungus_corpse_spawn_chance_per_second = 0.5 / SIMULATION_DT
    skipfungus = int(hazards.skipfungus_species_id)

    for _ in range(10):
        clear_actions(env.episode.action)
        env.step()

    hatched = env.mobs.species_id[0, :corpses] == skipfungus
    assert int(hatched.sum()) >= corpses - 1, env.mobs.species_id[0, :corpses].tolist()
    homes = _home_species(env)[0, :corpses]
    assert torch.equal(homes[hatched], env.mobs.species_id[0, :corpses][hatched])


def test_a_starving_mob_dies_and_stays_dead(env) -> None:
    # Starving cleared `alive` but left health, so window maintenance took
    # the mob for one coming back into view and revived it every step, and
    # its next life step killed it again; it never left the in-window list.
    _clear_mobs_and_floor(env)
    drain = wp.to_torch(env._species_table.energy_drain_per_second)
    species = int(torch.nonzero(drain > 0.0)[0])
    _place(env, 0, species, 32.5, 32.5, 30.0, dead=False)
    env.mobs.energy[0, 0] = 1.0e-4

    for _ in range(3):
        clear_actions(env.episode.action)
        env.step()
        assert int(env.mobs.alive[0, 0]) == 0
        assert float(env.mobs.hp[0, 0]) == 0.0
        env._maintain_mobs()
        assert int(env.mobs.alive[0, 0]) == 0
        listed = env._mob_window_state.indices.numpy()[0, :int(env._mob_window_state.in_window_count.numpy()[0])]
        assert 0 not in listed.tolist()


def test_each_hungry_predator_in_reach_eats_its_own_corpse(env) -> None:
    # Predators take corpses in slot order: the first eats the nearest, the
    # next takes the nearest one left. Parallel predators used to race for
    # the nearest corpse on CUDA, the loser going hungry and the winner
    # depending on thread timing.
    _clear_mobs_and_floor(env)
    _place(env, 0, WOLF_FEMALE, 32.5, 32.5, 30.0, dead=False)
    _place(env, 1, WOLF_MALE, 32.5, 32.5, 30.0, dead=False)
    _place(env, 2, PEGASUN_FEMALE, 33.0, 32.5, 30.0, dead=True)
    _place(env, 3, PEGASUN_FEMALE, 33.5, 32.5, 30.0, dead=True)
    env.mobs.energy[0, :2] = 100.0

    clear_actions(env.episode.action)
    env.step()

    assert int(env.mobs.alive[0, 2]) == 0 and int(env.mobs.alive[0, 3]) == 0
    gained = env.mobs.energy[0, :2] - 100.0
    assert float(gained.min()) == pytest.approx(600.0, abs=50.0), gained.tolist()
