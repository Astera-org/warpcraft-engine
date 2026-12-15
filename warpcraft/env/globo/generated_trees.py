from __future__ import annotations

# Original tree geometry for Globo's built-in appearance. These small, static
# prototypes are authored once and packed into the existing device schematic
# bank. World placement, rotation and reset generation remain device work.
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from warpcraft.engine.mts_schematic import SCHEM_IGNORE, Schematic
from .blocks import (
    BLOCK_MARAKA_LEAVES, BLOCK_MARAKA_NUT, BLOCK_MARAKA_TREE,
    BLOCK_TANGKAL_FRUIT, BLOCK_TANGKAL_LEAVES, BLOCK_TANGKAL_TREE,
)
from .flora import (
    BLOCK_KAGUM_LEAVES, BLOCK_KAGUM_POD, BLOCK_KAGUM_TREE,
    BLOCK_SASARAN_CONE, BLOCK_SASARAN_LEAVES, BLOCK_SASARAN_TREE,
)


@dataclass(frozen=True)
class TreeShapeSpec:
    height: int
    radius: int
    crown_depth: int
    trunk_block: int
    leaf_block: int
    fruit_block: int
    conifer: bool


TREE_SHAPES = {
    "maraka_tree": TreeShapeSpec(14, 4, 7, BLOCK_MARAKA_TREE, BLOCK_MARAKA_LEAVES, BLOCK_MARAKA_NUT, False),
    "tangkal_young": TreeShapeSpec(18, 4, 8, BLOCK_TANGKAL_TREE, BLOCK_TANGKAL_LEAVES, BLOCK_TANGKAL_FRUIT, False),
    "tangkal_tree": TreeShapeSpec(25, 6, 11, BLOCK_TANGKAL_TREE, BLOCK_TANGKAL_LEAVES, BLOCK_TANGKAL_FRUIT, False),
    "tangkal_old": TreeShapeSpec(29, 7, 15, BLOCK_TANGKAL_TREE, BLOCK_TANGKAL_LEAVES, BLOCK_TANGKAL_FRUIT, False),
    "kagum1": TreeShapeSpec(12, 4, 7, BLOCK_KAGUM_TREE, BLOCK_KAGUM_LEAVES, BLOCK_KAGUM_POD, False),
    "sasaran1": TreeShapeSpec(23, 5, 16, BLOCK_SASARAN_TREE, BLOCK_SASARAN_LEAVES, BLOCK_SASARAN_CONE, True),
}


@lru_cache(maxsize=len(TREE_SHAPES))
def generate_tree_schematic(name: str) -> Schematic:
    """Build a voxel prototype from cylinders, ellipsoids and tapered layers.

    Empty cells preserve the surrounding world. The formulas and dimensions
    are authored here; no saved third-party tree is an input to generation.
    """
    spec = TREE_SHAPES[name]
    width = 2 * spec.radius + 1
    blocks = np.full((width, width, spec.height), SCHEM_IGNORE, dtype=np.uint8)
    center = spec.radius
    crown_base = spec.height - spec.crown_depth
    horizontal_x, horizontal_y = np.ogrid[-center:center + 1, -center:center + 1]
    horizontal_distance = horizontal_x * horizontal_x + horizontal_y * horizontal_y

    for height in range(crown_base, spec.height):
        if spec.conifer:
            remaining = (spec.height - height) / spec.crown_depth
            radius = max(1.0, spec.radius * remaining)
            # Alternating broad and narrow layers make a stepped evergreen.
            if (height - crown_base) % 3 == 2:
                radius *= 0.65
        else:
            vertical = (height - (crown_base + (spec.crown_depth - 1) / 2)) / (spec.crown_depth / 2)
            radius = spec.radius * np.sqrt(max(0.0, 1.0 - vertical * vertical))
        blocks[:, :, height][horizontal_distance <= radius * radius] = spec.leaf_block

    trunk_top = spec.height - 1 if spec.conifer else crown_base + spec.crown_depth // 2
    blocks[center, center, :trunk_top] = spec.trunk_block
    if not spec.conifer:
        # Four rising limbs support the crown without tracing a stored mesh.
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for length in range(1, max(2, spec.radius - 1)):
                height = crown_base + length
                blocks[center + dx * length, center + dy * length, height] = spec.trunk_block

    # Sparse fruit replaces lower canopy cells. Coordinate arithmetic keeps
    # prototypes deterministic without introducing a simulation randomizer.
    for x, y, height in np.argwhere(blocks == spec.leaf_block):
        if height < crown_base + spec.crown_depth // 2 and (x * 11 + y * 7 + height * 3) % 19 == 0:
            blocks[x, y, height] = spec.fruit_block

    blocks.setflags(write=False)
    slice_probability = np.full(spec.height, 127, dtype=np.uint8)
    slice_probability.setflags(write=False)
    return Schematic(
        name=name, size_x=width, size_y=width, size_z=spec.height,
        blocks=blocks, y_slice_prob=slice_probability,
    )
