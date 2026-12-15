# Push every flora spec into the engine's per-block material tables.
#
# Pure data plumbing.  No kernels, no behaviour: by the time
# register_flora returns, MaterialTables looks exactly the way it
# would have if a hand-written engine default had set up these
# species, except the engine itself never had to know their names.
#
# Texture resolution happens in warpcraft/env/globo/textures.py. Material
# authoring binds the resulting atlas indices alongside these behavior rules.
from __future__ import annotations

from warpcraft.engine.material_tables import MaterialTables

from .flora_spec import FloraSpec


def register_flora(
    tables: MaterialTables,
    flora: tuple[FloraSpec, ...],
) -> None:
    """Write per-block engine tables for every species in `flora`.

    Mutates `tables` in place — caller passes the freshly built
    MaterialTables before handing it to the engine. Plants (every
    non-solid species) are replaceable and floor-attached, because the
    Luanti `plantlike` / `nodebox` plants we port are buildable_to and
    drop when their support goes. A solid cube such as glow stone is
    neither: placing a block next to it must not erase it, and digging
    below it must not break it.
    """
    for spec in flora:
        b = int(spec.block_id)
        tables.drawtype[b]          = spec.drawtype
        tables.collision_solid[b]   = spec.collision_solid
        tables.climbable[b]         = spec.climbable
        tables.light_emission[b]    = spec.light_source
        tables.damage_per_second[b] = spec.damage_per_second
        tables.flammable_level[b]   = spec.flammable_level
        plant = 1 if spec.collision_solid == 0 else 0
        tables.replaceable[b]       = plant
        tables.floor_attached[b]    = plant


__all__ = ["register_flora"]
