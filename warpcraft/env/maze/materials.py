from __future__ import annotations

# Both maze tasks use untextured, non-pushable voxel materials. The task
# supplies its own palette and target collision rules; atlas storage and the
# remaining stock tables have one shared construction path.
import numpy as np

from warpcraft.engine.material_tables import (
    MaterialTables, build_default_pushable_table,
    build_default_gravity_affected_table, build_default_drawtype_table,
)


def build_maze_material_tables(*, face_colors: np.ndarray, collision_solid: np.ndarray) -> MaterialTables:
    from warpcraft.engine.texture_atlas import NO_TEXTURE, TEXTURE_SIZE
    return MaterialTables(
        face_colors=face_colors,
        collision_solid=collision_solid,
        pushable=build_default_pushable_table(),
        gravity_affected=build_default_gravity_affected_table(),
        texture_atlas_rgba=np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8),
        face_texture_index=np.full((256, 6), NO_TEXTURE, dtype=np.int32),
        drawtype=build_default_drawtype_table(),
        xcross_texture_atlas_rgba=np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8),
        xcross_texture_index=np.full((256,), NO_TEXTURE, dtype=np.int32),
    )
