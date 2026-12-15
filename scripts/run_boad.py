#!/usr/bin/env python3
from __future__ import annotations

# BOAD world import/crop helper.
#
# File map:
#   ensure the raw Luanti world is imported
#   crop it to the BOAD arena window
#   print load/use instructions
#
# This is operational glue around the generic Luanti importer, not engine code.
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from warpcraft.engine.world_converters import exported_world_paths
from warpcraft.utils.private_state import private_state_dir

import import_luanti_world as ilu


DEFAULT_DB = Path.home() / "Library/Application Support/minetest/worlds/boad_world/map.sqlite"

BOAD_ARENA_SIZE = 60
BOAD_ARENA_CENTER = (0, 0, 9)  # warpcraft world coords (z-up), items at z=9


def _default_prefix_for(path: Path) -> Path:
    # Reuse an existing export prefix when the user passes .npz; a database
    # exports under the user's private ~/.cache/warpcraft.
    if path.suffix == ".sqlite":
        return private_state_dir() / "boad_import"
    if path.suffix == ".npz":
        return path.with_suffix("")
    return path


def _ensure_imported(path: Path, output_prefix: Path, *, force_reimport: bool) -> Path:
    # Accept either raw map.sqlite or an already-exported .npz prefix.
    if path.suffix == ".sqlite":
        if force_reimport or not exported_world_paths(output_prefix)[0].exists():
            ilu.export_world(path, output_prefix)
        return output_prefix
    if path.suffix == ".npz":
        return path.with_suffix("")
    return path


def crop_to_arena(
    prefix: Path,
    arena_size: int = BOAD_ARENA_SIZE,
    center: tuple[int, int, int] = BOAD_ARENA_CENTER,
) -> Path:
    # BOAD training uses a small local arena cutout instead of the full imported world.
    from warpcraft.engine.source_world import fit_source_world_to_runtime_window
    from warpcraft.engine.world_converters import convert_exported_world_to_source_world, load_exported_world

    voxels, metadata = load_exported_world(prefix)
    prepared = convert_exported_world_to_source_world(voxels, metadata)

    pad = 2
    target = (arena_size + pad, arena_size + pad, 32)
    fitted = fit_source_world_to_runtime_window(
        prepared, target_shape=target, center_block_coords=center,
    )

    cropped_prefix = Path(str(prefix) + "_arena")
    cropped_voxels_path, cropped_metadata_path = exported_world_paths(cropped_prefix)
    np.savez_compressed(cropped_voxels_path, voxels=fitted.voxels)
    cropped_meta = dict(metadata)
    cropped_meta["origin_block_coords"] = list(fitted.origin_block_coords)
    cropped_meta["coordinate_system"] = "z_up"
    cropped_meta["window_shape"] = list(fitted.voxels.shape)
    cropped_meta["arena_size"] = arena_size
    cropped_meta["arena_center"] = list(center)
    cropped_metadata_path.write_text(
        json.dumps(cropped_meta, indent=2, sort_keys=True)
    )
    return cropped_prefix


def _print_world_info(prefix: Path) -> None:
    # Show the operator what import landed on disk.
    voxels_path, metadata_path = exported_world_paths(prefix)
    voxels = np.load(voxels_path)["voxels"]
    meta = json.loads(metadata_path.read_text())
    print(f"BOAD world: shape={tuple(int(v) for v in voxels.shape)} dtype={voxels.dtype}")
    print(f"Origin: {tuple(int(v) for v in meta['origin_block_coords'])}")
    print(f"Blocks: {sum(int(v) for v in meta['block_counts'].values()):,}")
    print(f"Non-air: {int(np.count_nonzero(voxels)):,}")
    print(f"Unknown names: {len(meta.get('unknown_name_counts', {}))}")


def main() -> None:
    # CLI entry point for BOAD import and arena crop generation.
    parser = argparse.ArgumentParser(
        description="Import the BOAD Luanti world into local warpcraft export files."
    )
    parser.add_argument("world_path", nargs="?", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output-prefix", type=Path, default=None)
    parser.add_argument("--force-reimport", action="store_true")
    parser.add_argument("--info", action="store_true")
    parser.add_argument("--arena-size", type=int, default=BOAD_ARENA_SIZE)
    args = parser.parse_args()

    raw_prefix = _ensure_imported(
        args.world_path,
        args.output_prefix or _default_prefix_for(args.world_path),
        force_reimport=args.force_reimport,
    )

    prefix = crop_to_arena(raw_prefix, arena_size=args.arena_size)
    _print_world_info(prefix)

    if args.info:
        return

    print(
        "\nLoad it from Python with:\n"
        "from pathlib import Path\n"
        "from warpcraft.engine.world_converters import load_warpcraft_source_world\n"
        f"source = load_warpcraft_source_world(Path('{prefix}'))\n"
    )


if __name__ == "__main__":
    main()
