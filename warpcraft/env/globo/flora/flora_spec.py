# Per-species flora descriptor.
#
# A FloraSpec is the env's typed packet for one plant: how it looks
# (drawtype, texture asset), how it interacts with the player
# (collision, climbable, contact damage, light), and what biomes
# place it. Core material fields are explicit; placement extents and
# flammability have defaults declared below. Zero light and damage
# values mean that the species emits neither.
#
# The drawtype constants come from engine/material_tables.py and
# are part of the engine's public contract — DRAWTYPE_CUBE for solid
# blocks, DRAWTYPE_XCROSS for Luanti-style plantlike sprites.
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FloraSpec:
    """Description of one plant species the env wants to register.

    Engine-facing fields (write straight into MaterialTables):
      block_id         — uint8 slot in the voxel grid for this species.
      drawtype         — DRAWTYPE_CUBE or DRAWTYPE_XCROSS.
      collision_solid  — 1 if blocks the player, 0 if pass-through.
      climbable        — 1 if the player can climb it like a ladder.
      light_source     — 0..15, light level emitted by the block.
      damage_per_second— HP/sec the engine bleeds while the player
                         overlaps the block (Luanti `damage_per_second`).

    Env-facing fields (consumed by env-side mapgen / loaders):
      name             — short identifier, matches Luanti node name
                         minus the `nodes_nature:` prefix.
      texture_path     — logical path relative to warpcraft/env/globo;
                         resolves to generated art or a selected pack override.
      place_on_soils   — tuple of soil block ids this species spawns on.
      fill_ratio       — base placement probability per eligible cell,
                         adapted from the source decoration rule.
      y_min_luanti     — minimum Luanti y (sea level == 1) for placement.
                         Converted to absolute z at scatter time using
                         the world's water_level (z = water_level + y - 1).
      y_max_luanti     — maximum Luanti y for placement.  Default 31,000
                         is Luanti's MAX_MAP_GENERATION_LIMIT, i.e. "no
                         upper limit".
    """

    block_id: int
    name: str
    texture_path: str
    drawtype: int
    collision_solid: int
    climbable: int
    light_source: int
    damage_per_second: int
    place_on_soils: tuple[int, ...]
    fill_ratio: float
    y_min_luanti: int = 1
    y_max_luanti: int = 31000
    # Luanti decoration `place_offset_y`: vertical offset of the
    # placed block from the surface cell (heightmap for dry scatter,
    # seabed for submerged scatter).  Default 1 = one cell above the
    # surface (the natural place for a plant).  Sea-bean stalks set
    # this to 3..5 to put a single block at water level regardless
    # of how deep the seabed sits.
    place_offset_y: int = 1
    # Vertical extent of the placement column.  Default 1 = single
    # block at heightmap+1 (the original simple-decoration behaviour).
    # Luanti `cane_plant` species (gemedi, cana, tiken, chalin) author
    # a 7-block schematic with yslice probabilities; we approximate
    # that by writing `column_height` consecutive blocks straight up
    # from the surface — enough for the engine's climbable check to
    # see a continuous ladder and let the player scale it.
    column_height: int = 1
    # Underwater placement.  When True, scatter walks the seabed
    # (highest non-air-non-water cell per column) instead of the dry
    # surface, requires the cell directly above to be BLOCK_WATER,
    # and only places where seabed_z + 1 ≤ water_level.  Mirrors
    # Luanti `plantlike_rooted` placement on `*_wet_salty` substrates.
    submerged: bool = False
    flammable_level: int = 0


__all__ = ["FloraSpec"]
