from __future__ import annotations

from dataclasses import dataclass

import warp as wp

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_APPLE, BLOCK_SNOW, BLOCK_SNOW_LAYER
from .blocks import (
    BLOCK_COFFEE,
    BLOCK_DAWN_CACTUS,
    BLOCK_FRESHWATER,
    BLOCK_GALANTA,
    BLOCK_GOLDCAP,
    BLOCK_HAKIMI,
    BLOCK_MARBHAN,
    BLOCK_MERKI,
    BLOCK_MOMO,
    BLOCK_MARAKA_NUT,
    BLOCK_NEBIYI,
    BLOCK_SASARAN_CONE,
    BLOCK_SEA_LETTUCE,
    BLOCK_SUMAC,
    BLOCK_TANGKAL_FRUIT,
    BLOCK_THORNS,
    BLOCK_THORNS_FRUIT,
    BLOCK_TIKUSATI,
    BLOCK_WIHA,
    BLOCK_ZUFANI,
)


@dataclass
class FoodEffect:
    block_id: int
    hunger_delta: float = 0.0
    thirst_delta: float = 0.0
    energy_delta: float = 0.0
    hp_delta: float = 0.0
    body_temp_delta: float = 0.0
    despawn_chance: float = 1.0
    pickup_replacement_block: int = int(BLOCK_AIR)


GLOBO_FOOD_TABLE: list[FoodEffect] = [
    # apple: {0, 0, 10, 0, 0}
    FoodEffect(
        block_id=BLOCK_APPLE,
        hunger_delta=10.0,
    ),
    # snow block: {0, 100, 0, -200, -2}
    FoodEffect(
        block_id=BLOCK_SNOW,
        thirst_delta=100.0,
        energy_delta=-200.0,
        body_temp_delta=-2.0,
    ),
    # thin snow layer: {0, 50, 0, -100, -1}
    FoodEffect(
        block_id=BLOCK_SNOW_LAYER,
        thirst_delta=50.0,
        energy_delta=-100.0,
        body_temp_delta=-1.0,
    ),
    # maraka_nut: {0, 0, 9, 10, 0}
    FoodEffect(
        block_id=BLOCK_MARAKA_NUT,
        hunger_delta=9.0,
        energy_delta=10.0,
    ),
    # tangkal_fruit: {0, 40, 20, 5, 0}
    FoodEffect(
        block_id=BLOCK_TANGKAL_FRUIT,
        hunger_delta=20.0,
        thirst_delta=40.0,
        energy_delta=5.0,
    ),
    # sasaran_cone: {0, 0, 15, 0, +3}
    FoodEffect(
        block_id=BLOCK_SASARAN_CONE,
        hunger_delta=15.0,
        body_temp_delta=3.0,
    ),
    # freshwater source: drinking restores +1,000 thirst without consuming the cell.
    FoodEffect(
        block_id=BLOCK_FRESHWATER,
        thirst_delta=1000.0,
        despawn_chance=0.0,
    ),
    # wiha: {0, 4, 2, 0, 0}
    FoodEffect(
        block_id=BLOCK_WIHA,
        hunger_delta=2.0,
        thirst_delta=4.0,
    ),
    # zufani: {0, 0, 6, 0, 0}
    FoodEffect(
        block_id=BLOCK_ZUFANI,
        hunger_delta=6.0,
    ),
    # galanta: {0, 1, 3, 0, 0}
    FoodEffect(
        block_id=BLOCK_GALANTA,
        hunger_delta=3.0,
        thirst_delta=1.0,
    ),
    # momo: {0, 1, 12, 0, 0}
    FoodEffect(
        block_id=BLOCK_MOMO,
        hunger_delta=12.0,
        thirst_delta=1.0,
    ),
    # sea_lettuce: {0, 0, 5, -10, 0}
    FoodEffect(
        block_id=BLOCK_SEA_LETTUCE,
        hunger_delta=5.0,
        energy_delta=-10.0,
    ),
    # nebiyi: {0, 0, 1, -10, 0} — toxic mushroom
    FoodEffect(
        block_id=BLOCK_NEBIYI,
        hunger_delta=1.0,
        energy_delta=-10.0,
    ),
    # marbhan: {0, 0, 1, -10, 0} — toxic mushroom
    FoodEffect(
        block_id=BLOCK_MARBHAN,
        hunger_delta=1.0,
        energy_delta=-10.0,
    ),
    # merki: {50, 0, 0, -10, 0} — medicinal mushroom
    FoodEffect(
        block_id=BLOCK_MERKI,
        hp_delta=50.0,
        energy_delta=-10.0,
    ),
    # hakimi: {50, 0, 0, -10, 0} — medicinal herb
    FoodEffect(
        block_id=BLOCK_HAKIMI,
        hp_delta=50.0,
        energy_delta=-10.0,
    ),
    # tikusati: {0, 0, -2, 2, 0} — stimulant
    FoodEffect(
        block_id=BLOCK_TIKUSATI,
        hunger_delta=-2.0,
        energy_delta=2.0,
    ),
    # Punch / use effect plants:
    FoodEffect(
        block_id=BLOCK_COFFEE,
        energy_delta=200.0,
        despawn_chance=1.0,
    ),
    FoodEffect(
        block_id=BLOCK_GOLDCAP,
        hp_delta=100.0,
        despawn_chance=1.0,
    ),
    FoodEffect(
        block_id=BLOCK_SUMAC,
        hp_delta=-100.0,
        despawn_chance=0.0,
    ),
    FoodEffect(
        block_id=BLOCK_DAWN_CACTUS,
        hp_delta=-50.0,
        despawn_chance=0.0,
    ),
    FoodEffect(
        block_id=BLOCK_THORNS_FRUIT,
        hunger_delta=100.0,
        despawn_chance=1.0,
        pickup_replacement_block=int(BLOCK_THORNS),
    ),
]


@wp.struct
class FoodRulesTable:
    num_items: int
    block_ids: wp.array(dtype=wp.int32)
    hunger_delta: wp.array(dtype=wp.float32)
    thirst_delta: wp.array(dtype=wp.float32)
    energy_delta: wp.array(dtype=wp.float32)
    hp_delta: wp.array(dtype=wp.float32)
    body_temp_delta: wp.array(dtype=wp.float32)
    despawn_chance: wp.array(dtype=wp.float32)
    pickup_replacement_block: wp.array(dtype=wp.int32)


def build_food_rules_table(effects: list[FoodEffect], *, device) -> FoodRulesTable:
    n = len(effects)
    t = FoodRulesTable()
    t.num_items = n
    t.block_ids = wp.array([e.block_id for e in effects], dtype=wp.int32, device=device)
    t.hunger_delta = wp.array([e.hunger_delta for e in effects], dtype=wp.float32, device=device)
    t.thirst_delta = wp.array([e.thirst_delta for e in effects], dtype=wp.float32, device=device)
    t.energy_delta = wp.array([e.energy_delta for e in effects], dtype=wp.float32, device=device)
    t.hp_delta = wp.array([e.hp_delta for e in effects], dtype=wp.float32, device=device)
    t.body_temp_delta = wp.array([e.body_temp_delta for e in effects], dtype=wp.float32, device=device)
    t.despawn_chance = wp.array([e.despawn_chance for e in effects], dtype=wp.float32, device=device)
    t.pickup_replacement_block = wp.array(
        [e.pickup_replacement_block for e in effects], dtype=wp.int32, device=device,
    )
    return t
