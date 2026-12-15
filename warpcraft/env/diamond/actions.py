from __future__ import annotations

# Diamond's crafting vocabulary for the fourth action channel
# (`ActionChannel.CRAFT`). The step kernel resolves each value against the
# player's inventory, nearby workstations and the recipe table.
from enum import IntEnum


class CraftAction(IntEnum):
    NOOP = 0
    CRAFT_PLANKS = 1
    CRAFT_STICK = 2
    CRAFT_CRAFTING_TABLE = 3
    PLACE_CRAFTING_TABLE = 4
    CRAFT_WOODEN_PICKAXE = 5
    CRAFT_STONE_PICKAXE = 6
    CRAFT_IRON_PICKAXE = 7
    CRAFT_FURNACE = 8
    PLACE_FURNACE = 9
    SMELT_IRON_INGOT = 10
    EQUIP_WOODEN_PICKAXE = 11
    EQUIP_STONE_PICKAXE = 12
    EQUIP_IRON_PICKAXE = 13
    EQUIP_HAND = 14
    PLACE_DIRT = 15
    NUM_ACTIONS = 16
