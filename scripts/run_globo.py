#!/usr/bin/env python3
from __future__ import annotations

# Globo world import helper.
#
# File map:
#   ensure the raw Luanti world is imported
#   print summary stats
#   print Python loading instructions
#
# Unlike BOAD, this script currently keeps the full imported world rather than
# cropping to a smaller arena.
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import import_luanti_world as ilu
from warpcraft.engine.world_converters import exported_world_paths
from warpcraft.utils.private_state import private_state_dir


DEFAULT_DB = Path.home() / "Library/Application Support/minetest/worlds/globo_world/map.sqlite"


def _default_prefix_for(path: Path) -> Path:
    # Reuse an existing export prefix when the user already points at .npz; a
    # database exports under the user's private ~/.cache/warpcraft.
    if path.suffix == ".sqlite":
        return private_state_dir() / "globo_import"
    if path.suffix == ".npz":
        return path.with_suffix("")
    return path


def _ensure_imported(path: Path, output_prefix: Path, *, force_reimport: bool) -> Path:
    # Accept either raw map.sqlite or an existing exported prefix.
    if path.suffix == ".sqlite":
        if force_reimport or not exported_world_paths(output_prefix)[0].exists():
            ilu.export_world(path, output_prefix)
        return output_prefix
    if path.suffix == ".npz":
        return path.with_suffix("")
    return path


def _print_world_info(prefix: Path) -> None:
    # Print a quick human-readable summary of the imported Globo export.
    voxels_path, metadata_path = exported_world_paths(prefix)
    voxels = np.load(voxels_path)["voxels"]
    meta = json.loads(metadata_path.read_text())
    print(f"Globo world: shape={tuple(int(v) for v in voxels.shape)} dtype={voxels.dtype}")
    print(f"Origin: {tuple(int(v) for v in meta['origin_block_coords'])}")
    print(f"Blocks: {sum(int(v) for v in meta['block_counts'].values()):,}")
    print(f"Non-air: {int(np.count_nonzero(voxels)):,}")
    print(f"Unknown names: {len(meta.get('unknown_name_counts', {}))}")


def main() -> None:
    # CLI entry point for Globo import and summary printing.
    parser = argparse.ArgumentParser(
        description="Import the Globo Luanti world into local warpcraft export files."
    )
    parser.add_argument("world_path", nargs="?", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output-prefix", type=Path, default=None)
    parser.add_argument("--force-reimport", action="store_true")
    parser.add_argument("--info", action="store_true")
    args = parser.parse_args()

    prefix = _ensure_imported(
        args.world_path,
        args.output_prefix or _default_prefix_for(args.world_path),
        force_reimport=args.force_reimport,
    )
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
