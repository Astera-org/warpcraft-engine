from __future__ import annotations

# Noon light for Globo's light-dependent rules.
#
# Body-temperature shelter, sleep shelter, cane growth, grass regrowth and
# die-off, and mushroom spread all compare a cell's light against thresholds
# on Luanti's 0-15 scale, read as if it were noon. In Luanti that is the
# brighter of sunlight and the light that emitters (flames, lava, glowing
# flora) spread. The engine's point-light field holds only the emitters, so
# reading it alone made every open field look pitch dark: full shelter in
# the open, and no daylight growth anywhere.
#
#     cell (x, y, z)
#         |
#         +-- any collision-solid block above it in the column?
#         |       no  -> full sunlight (15)
#         |       yes -> emitter light only (point-light field)
#
# Sunlight is a column test, not a propagated field: a cell under an overhang
# right next to open sky reads as fully shaded rather than Luanti's 14. That
# matches the engine's own sky seed, which also stops at the first solid
# block from the top.
import warp as wp

from warpcraft.engine.grid_access import get_block_by_window_coords
from warpcraft.engine.grid_types import GridShape, WindowVoxelView, grid_coord
from warpcraft.engine.light_propagation import read_light_level

GLOBO_SUNLIGHT = wp.constant(15)


@wp.func
def globo_noon_light(
    point_light: wp.array4d(dtype=wp.uint8),
    collision_solid: wp.array(dtype=wp.uint8),
    window: WindowVoxelView,
    world: int,
    x: int,
    y: int,
    z: int,
    shape: GridShape,
) -> int:
    emitted = read_light_level(point_light, window, world, x, y, z, shape)
    if x < 0 or x >= shape.x or y < 0 or y >= shape.y or z < 0 or z >= shape.z:
        return emitted
    for above in range(z, shape.z):
        block = get_block_by_window_coords(window, world, grid_coord(x, y, above), shape)
        if collision_solid[block] != wp.uint8(0):
            return emitted
    return GLOBO_SUNLIGHT
