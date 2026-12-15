from __future__ import annotations

# The engine generates crack artwork or loads a user override, then uploads it. Tasks supply
# break progress separately, so the projection pass has no content dependency.
from dataclasses import dataclass

import numpy as np

from warpcraft.resources import ResourceId

CRACK_STAGES: int = 10
CRACK_TILE:   int = 16
CRACK_ATLAS_RESOURCE = ResourceId("warpcraft.resources", "textures/crack_atlas.png")


def generate_crack_atlas() -> np.ndarray:
    """Generate or load the crack atlas as uint8 RGBA [STAGES*TILE, TILE, 4]."""
    from warpcraft.resources.asset_directory import load_visual_texture, resolve_asset_directory

    arr = load_visual_texture(CRACK_ATLAS_RESOURCE, resolve_asset_directory())
    expected = (CRACK_STAGES * CRACK_TILE, CRACK_TILE, 4)
    if arr.shape != expected:
        raise ValueError(f"crack atlas shape {arr.shape} != expected {expected}")
    return arr


@dataclass(frozen=True)
class CrackTexture:
    atlas: object
    stages: int
    tile: int

    @classmethod
    def load(cls, device) -> CrackTexture:
        import warp as wp

        return cls(wp.array(generate_crack_atlas(), dtype=wp.uint8, device=device), CRACK_STAGES, CRACK_TILE)


__all__ = ["CRACK_STAGES", "CRACK_TILE", "CrackTexture", "generate_crack_atlas"]
