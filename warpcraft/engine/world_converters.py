# Convert external world exports into the canonical Z-up SourceWorld.
# Palette translation, cropping and spawn metadata belong to authoring.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .source_world import SourceWorld, SpawnPose, fit_source_world_to_runtime_window


# An export is <prefix>.npz (voxels) plus <prefix>.json (metadata). The
# extensions are appended, not substituted: Path.with_suffix replaced the last
# dotted part, so the prefixes "world.v1.2" and "world.v1.3" both wrote
# world.v1.npz. A prefix given as either file's path (".npz" or ".json", as
# the viewer's --world often is) names the same export, for writers and
# loaders alike.
def exported_world_prefix(path: Path) -> Path:
    path = Path(path)
    if path.suffix in (".npz", ".json"):
        return path.with_suffix("")
    return path


def exported_world_paths(output_prefix: Path) -> tuple[Path, Path]:
    prefix = exported_world_prefix(output_prefix)
    return (prefix.with_name(prefix.name + ".npz"),
            prefix.with_name(prefix.name + ".json"))


def load_exported_world(output_prefix: Path) -> tuple[np.ndarray, dict]:
    voxels_path, metadata_path = exported_world_paths(output_prefix)
    with np.load(voxels_path, allow_pickle=False) as archive:
        voxels = np.asarray(archive["voxels"], dtype=np.uint8, order="C")
    metadata = json.loads(metadata_path.read_text())
    return voxels, metadata


def convert_exported_world_to_source_world(
    voxels: np.ndarray,
    metadata: dict,
) -> SourceWorld:
    coord_sys = metadata.get("coordinate_system")
    if coord_sys is None:
        raise ValueError("exported world metadata must include coordinate_system")

    if coord_sys == "z_up":
        converted = np.asarray(voxels, dtype=np.uint8, order="C")
        ox, oy, oz = metadata["origin_block_coords"]
        return SourceWorld(converted, ox, oy, oz, metadata,
                           spawn=_exported_spawn(metadata, converted.shape, (ox, oy, oz)))

    if coord_sys == "y_up":
        converted = np.asarray(voxels.transpose(0, 2, 1), dtype=np.uint8, order="C")
        luanti_ox, luanti_oy, luanti_oz = metadata["origin_block_coords"]
        return SourceWorld(
            converted,
            luanti_ox,
            luanti_oz,
            luanti_oy,
            metadata,
            spawn=_exported_spawn(metadata, converted.shape, (luanti_ox, luanti_oz, luanti_oy)),
        )

    raise ValueError(f"unsupported coordinate_system: {coord_sys}")


# Exported block coordinates are global feet positions in the export's axis
# convention. A level spawn outside the exported crop remains metadata only.
def _exported_spawn(metadata: dict, shape, origin) -> SpawnPose | None:
    if "spawn_block_coords" not in metadata:
        return None
    coordinates = np.asarray(metadata["spawn_block_coords"], dtype=np.float64)
    if coordinates.shape != (3,) or not np.isfinite(coordinates).all():
        raise ValueError("spawn_block_coords must contain three finite coordinates")
    if metadata["coordinate_system"] == "y_up":
        coordinates = coordinates[[0, 2, 1]]
    local = coordinates - np.asarray(origin)
    if np.any(local < 0) or np.any(local >= np.asarray(shape)):
        return None
    return SpawnPose(*map(float, coordinates))


def load_warpcraft_source_world(
    output_prefix: Path,
    *,
    fit_runtime_window: bool = True,
    center_block_coords: tuple[int, int, int] | None = None,
) -> SourceWorld:
    voxels, metadata = load_exported_world(output_prefix)
    source_world = convert_exported_world_to_source_world(voxels, metadata)
    if fit_runtime_window:
        return fit_source_world_to_runtime_window(
            source_world,
            center_block_coords=center_block_coords,
        )
    return source_world


__all__ = [
    "exported_world_paths",
    "convert_exported_world_to_source_world",
    "exported_world_prefix",
    "load_exported_world",
    "load_warpcraft_source_world",
]
