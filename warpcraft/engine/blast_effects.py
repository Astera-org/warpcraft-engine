from __future__ import annotations

# Shared effects of an exploding mob.
#
# Diamond's creeper and Globo's skipfungus decide differently when to explode
# and what happens to other mobs, but the blast itself is the same: the player
# takes damage inside the blast sphere, and every non-air cell inside it is
# cleared through the persistent edit path so the crater survives window
# slides. The environments keep their own triggers, mob rules and light
# bookkeeping and call these functions for the common part.
import warp as wp

from .constants import BLOCK_AIR
from .grid_access import get_block_by_window_coords
from .grid_types import grid_coord, grid_shape, window_voxel_view
from .kernel_components import EpisodeState, PlayerState, SlidingWindowState, WorldLayout, WorldStorage
from .persistent_edit_kernels import apply_window_edit

# Cube half-extent searched for crater cells. It bounds the work of one blast
# kernel thread; larger radii still only clear this many cells out.
BLAST_CRATER_MAX_REACH = 8


# Cube half-extent to search for a blast of this radius, capped so one blast
# never walks more than (2 * 8 + 1)^3 cells.
@wp.func
def blast_crater_reach(radius: float) -> int:
    reach = int(wp.ceil(radius))
    if reach > BLAST_CRATER_MAX_REACH:
        reach = BLAST_CRATER_MAX_REACH
    return reach


# Damage the player if their feet lie inside the blast sphere, clamp health at
# zero and end the episode when it reaches zero.
@wp.func
def damage_player_in_blast(
    player: PlayerState,
    episode: EpisodeState,
    world: int,
    center_x: float,
    center_y: float,
    center_z: float,
    radius_sq: float,
    damage: float,
) -> None:
    # As with mob hits, a world whose episode already ended this step or
    # whose reset is pending takes no damage.
    if episode.done[world] != 0 or episode.reset[world] != 0:
        return
    dx = player.pos[world, 0] - center_x
    dy = player.pos[world, 1] - center_y
    dz = player.pos[world, 2] - center_z
    if dx * dx + dy * dy + dz * dz > radius_sq:
        return
    new_hp = player.health[world] - damage
    if new_hp < 0.0:
        new_hp = 0.0
    player.health[world] = new_hp
    if new_hp <= 0.0 and episode.done[world] == 0:
        episode.done[world] = 1


# Clear every non-air cell within `radius_sq` of the foot cell, searching the
# cube of half-extent `reach`. Cells of `protected_block` survive; -1 protects
# nothing. Edits go through the persistent overlay so the crater is kept when
# the window slides away and back.
@wp.func
def carve_blast_crater(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    foot_x: int,
    foot_y: int,
    foot_z: int,
    reach: int,
    radius_sq: float,
    protected_block: int,
) -> None:
    window = window_voxel_view(
        storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    for bx in range(-reach, reach + 1):
        for by in range(-reach, reach + 1):
            for bz in range(-reach, reach + 1):
                if wp.float(bx * bx + by * by + bz * bz) > radius_sq:
                    continue
                coord = grid_coord(foot_x + bx, foot_y + by, foot_z + bz)
                cell = get_block_by_window_coords(window, world, coord, shape)
                if cell == int(BLOCK_AIR):
                    continue
                if cell == protected_block:
                    continue
                apply_window_edit(storage, sliding, geometry, world, coord, int(BLOCK_AIR), 0)


__all__ = [
    "BLAST_CRATER_MAX_REACH",
    "blast_crater_reach",
    "carve_blast_crater",
    "damage_player_in_blast",
]
