from __future__ import annotations

# Palette-backed defaults for the built-in material tables.
#
# Missing texture indices instruct the runtime to bake face colors into its
# atlas. This default is independent of working directory and installed assets;
# environments supply their own textured content explicitly.
import numpy as np

from .constants import BLOCK_ID_TABLE_SIZE
from .texture_atlas import NO_TEXTURE, TEXTURE_SIZE


def build_default_texture_tables_rgba() -> tuple[np.ndarray, np.ndarray]:
    return (
        np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8),
        np.full((BLOCK_ID_TABLE_SIZE, 6), NO_TEXTURE, dtype=np.int32),
    )


def build_default_xcross_texture_tables_rgba() -> tuple[np.ndarray, np.ndarray]:
    return (
        np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8),
        np.full((BLOCK_ID_TABLE_SIZE,), NO_TEXTURE, dtype=np.int32),
    )


# Append an environment's cube and xcross atlases after the engine defaults.
#
# Environment texture builders number their own tiles from zero. Appending
# them after the default atlases and shifting every textured entry by the
# default tile count lets one atlas and one index table serve both engine and
# environment blocks; an environment entry replaces the default for its block.
def merge_env_texture_tables_rgba(
    env_atlas: np.ndarray,
    env_face_tex: np.ndarray,
    env_xcross_atlas: np.ndarray,
    env_xcross_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base_atlas, base_face_tex = build_default_texture_tables_rgba()
    base_xcross_atlas, base_xcross_index = build_default_xcross_texture_tables_rgba()

    atlas = np.concatenate([base_atlas, env_atlas], axis=0)
    face_tex = base_face_tex.copy()
    textured = env_face_tex != NO_TEXTURE
    rows, faces = env_face_tex.shape
    face_tex[:rows, :faces][textured] = env_face_tex[textured] + base_atlas.shape[0] // TEXTURE_SIZE

    xcross_atlas = np.concatenate([base_xcross_atlas, env_xcross_atlas], axis=0)
    xcross_index = base_xcross_index.copy()
    textured = env_xcross_index != NO_TEXTURE
    xcross_index[:env_xcross_index.shape[0]][textured] = (
        env_xcross_index[textured] + base_xcross_atlas.shape[0] // TEXTURE_SIZE
    )
    return atlas, face_tex, xcross_atlas, xcross_index
