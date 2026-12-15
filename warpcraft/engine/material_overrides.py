from __future__ import annotations

# Material IDs belong to the selected environment. At construction, local PNGs
# replace its derived atlas entries without changing collision or task rules.
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from warpcraft.resources.asset_directory import resolve_asset_directory, resolve_asset_path
from .texture_atlas import TEXTURE_SIZE, load_texture_rgba

if TYPE_CHECKING:
    from .material_tables import MaterialTables

FACE_NAMES = ("pos_x", "neg_x", "pos_y", "neg_y", "pos_z", "neg_z")


def apply_material_overrides(tables: MaterialTables, environment_name: str) -> MaterialTables:
    asset_directory = resolve_asset_directory()
    directory = asset_directory / "blocks" / environment_name
    if not directory.exists():
        return tables
    face_index = tables.face_texture_index.copy()
    sprite_index = tables.xcross_texture_index.copy()
    faces = [tables.texture_atlas_rgba]
    sprites = [tables.xcross_texture_atlas_rgba]
    face_count = faces[0].shape[0] // TEXTURE_SIZE
    sprite_count = sprites[0].shape[0] // TEXTURE_SIZE
    prefix = f"blocks/{environment_name}"
    for block_id in range(1, len(face_index)):
        all_faces = resolve_asset_path(f"{prefix}/{block_id}.png", asset_directory)
        if all_faces is not None:
            tile = load_texture_rgba(all_faces)
            faces.append(tile)
            face_index[block_id, :] = face_count
            face_count += 1
            sprites.append(tile)
            sprite_index[block_id] = sprite_count
            sprite_count += 1
        for face, name in enumerate(FACE_NAMES):
            path = resolve_asset_path(f"{prefix}/{block_id}/{name}.png", asset_directory)
            if path is not None:
                faces.append(load_texture_rgba(path))
                face_index[block_id, face] = face_count
                face_count += 1
        path = resolve_asset_path(f"{prefix}/{block_id}/sprite.png", asset_directory)
        if path is not None:
            sprites.append(load_texture_rgba(path))
            sprite_index[block_id] = sprite_count
            sprite_count += 1
    return replace(tables, texture_atlas_rgba=np.concatenate(faces), face_texture_index=face_index,
                   xcross_texture_atlas_rgba=np.concatenate(sprites), xcross_texture_index=sprite_index)
