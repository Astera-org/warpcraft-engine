from __future__ import annotations

# Weather atlases are generated at construction unless the selected asset
# directory contains PNG overrides. Snow/rain stay native 16-pixel sprites;
# dust uses four fixed crops from a generated or user-provided 512-pixel sheet.

import numpy as np

from warpcraft.resources import ResourceId
from warpcraft.resources.asset_directory import load_visual_texture, resolve_asset_directory

GLOBO_ENV_ANCHOR = "warpcraft.env.globo"


# Three logical snowflake slots share one atlas. Generated sprites are
# available by default; PNG overrides retain the upstream filename mapping.
# The render kernel chooses a frame deterministically for each particle slot.
SNOWFLAKE_FILENAMES: tuple[str, ...] = (
    "snowflake_1.png",
    "snowflake_2.png",
    "snowflake_3.png",
)

# Four rain slots use streak-shaped generated sprites or PNG overrides.
# Heavy rain increases slot density rather than adding the upstream
# full-screen heavy_rain_drops overlay.
RAINDROP_FILENAMES: tuple[str, ...] = (
    "light_rain_raindrop_1.png",
    "light_rain_raindrop_2.png",
    "light_rain_raindrop_3.png",
    "light_rain_raindrop_4.png",
)

# Native texture side length for both snowflakes and raindrops.
# Stamped directly, no scaling: the rendered frame is typically 32
# or 64 pixels wide so a 16-pixel sprite reads as a credible
# speck / streak-in-foreground even though only 1–14 of those 16²
# pixels are opaque.
PARTICLE_TEX_SIZE = 16


def _load_particle_atlas(filenames: tuple[str, ...], kind: str) -> np.ndarray:
    """Shared atlas-loader plumbing used by both snow and rain.

    `kind` is a free-form string only used in error messages so a
    missing raindrop doesn't show up with "snowflake texture missing"
    and vice versa.  Channel layout + alpha-threshold contract is
    identical for both kinds — the kernel's sampling code doesn't
    know which weather it's rendering.
    """
    frames: list[np.ndarray] = []
    for name in filenames:
        pixels = load_visual_texture(ResourceId(GLOBO_ENV_ANCHOR, f"climate/textures/{name}"),
                                     resolve_asset_directory())
        if pixels.shape != (PARTICLE_TEX_SIZE, PARTICLE_TEX_SIZE, 4):
            raise ValueError(
                f"{kind} texture {name} has shape {pixels.shape}, "
                f"expected ({PARTICLE_TEX_SIZE}, {PARTICLE_TEX_SIZE}, 4); "
                f"provide a native 16×16 PNG"
            )
        frames.append(pixels)
    atlas = np.stack(frames, axis=0)
    assert atlas.shape == (len(filenames), PARTICLE_TEX_SIZE, PARTICLE_TEX_SIZE, 4)
    return atlas


def load_snowflake_atlas() -> np.ndarray:
    """Build generated or user-provided snowflakes as [3, 16, 16, 4]."""
    return _load_particle_atlas(SNOWFLAKE_FILENAMES, "snowflake")


def load_raindrop_atlas() -> np.ndarray:
    """Build generated or user-provided rain streaks as [4, 16, 16, 4]."""
    return _load_particle_atlas(RAINDROP_FILENAMES, "raindrop")


# Dust frames use fixed, nonoverlapping crops from one large source. The
# generated sheet uses sparse geometric specks; a user pack can supply a PNG
# with the same crop coverage without changing particle state or kernels.
_DUST_SOURCE_FILENAME = "duststorm.png"
_DUST_CROP_OFFSETS: tuple[tuple[int, int], ...] = (
    (40, 40),
    (200, 80),
    (320, 220),
    (100, 380),
)


def load_dust_atlas() -> np.ndarray:
    """Build four 16×16 dust crops from the generated or user-provided sheet."""
    source = load_visual_texture(ResourceId(GLOBO_ENV_ANCHOR, f"climate/textures/{_DUST_SOURCE_FILENAME}"),
                                 resolve_asset_directory())
    h, w, _ = source.shape
    frames: list[np.ndarray] = []
    for (oy, ox) in _DUST_CROP_OFFSETS:
        if oy + PARTICLE_TEX_SIZE > h or ox + PARTICLE_TEX_SIZE > w:
            raise ValueError(
                f"dust crop offset ({oy}, {ox}) + {PARTICLE_TEX_SIZE} exceeds "
                f"source size ({h}, {w}); update _DUST_CROP_OFFSETS or recopy "
                f"a larger source texture"
            )
        patch = source[oy : oy + PARTICLE_TEX_SIZE, ox : ox + PARTICLE_TEX_SIZE, :]
        frames.append(patch.copy())
    atlas = np.stack(frames, axis=0)
    assert atlas.shape == (len(_DUST_CROP_OFFSETS), PARTICLE_TEX_SIZE, PARTICLE_TEX_SIZE, 4)
    return atlas


__all__ = [
    "PARTICLE_TEX_SIZE",
    "RAINDROP_FILENAMES",
    "SNOWFLAKE_FILENAMES",
    "load_dust_atlas",
    "load_raindrop_atlas",
    "load_snowflake_atlas",
]
