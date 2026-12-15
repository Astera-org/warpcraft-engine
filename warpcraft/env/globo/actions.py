from __future__ import annotations

# Globo's hotbar and inventory vocabulary for the fourth action channel
# (`ActionChannel.CRAFT`): select the egg, a loot slot or the sleep item, or
# drop a loot slot's stack.
from enum import IntEnum


class GloboInventoryAction(IntEnum):
    NOOP = 0
    SELECT_EGG = 1
    SELECT_LOOT_SLOT_0 = 2
    SELECT_LOOT_SLOT_1 = 3
    DROP_LOOT_SLOT_0 = 4
    DROP_LOOT_SLOT_1 = 5
    SELECT_SLEEP = 6
    NUM_ACTIONS = 7
