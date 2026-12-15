#!/usr/bin/env python3
from __future__ import annotations

# Luanti -> warpcraft world importer.
#
# File map:
#   parse compressed mapblock blobs
#   classify Luanti nodes into warpcraft blocks
#   stitch mapblocks into one dense exported voxel world
#
# This is an offline importer, not runtime engine code. The output is a dense
# export file pair that engine/source_world.py can later adapt into runtime form.
import argparse
import json
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zstandard

# Exported worlds are read by the engine, so block ids come from the engine's
# table instead of local copies that can drift when the table is renumbered.
from warpcraft.engine.world_converters import exported_world_paths
from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_APPLE,
    BLOCK_BEDROCK,
    BLOCK_DIRT,
    BLOCK_GRASS,
    BLOCK_LEAVES,
    BLOCK_ROSE,
    BLOCK_SAND,
    BLOCK_SNOW,
    BLOCK_STONE,
    BLOCK_WATER,
    BLOCK_WOOD,
)


CHUNK_SIDE = 16
CHUNK_VOLUME = CHUNK_SIDE ** 3
# map.sqlite is untrusted input. One decompressed MapBlock (4,096 nodes plus
# its metadata) stays far below this budget, and the dense export covers the
# bounding box of every stored MapBlock, so two blocks at opposite world
# edges must fail before allocation instead of requesting petabytes.
MAX_MAPBLOCK_BYTES = 4 * 1024 * 1024
MAX_EXPORT_VOXELS = 1 << 31


_EXACT_LUANTI_NAME_MAP = {
    "animals:darkasthaan_spawn": BLOCK_SNOW,
    "animals:impethu_eggs": BLOCK_SNOW,
    "animals:kubwakubwa_eggs": BLOCK_SNOW,
    "animals:mongoose_spawn": BLOCK_SNOW,
    "animals:pegasun_spawn": BLOCK_SNOW,
    "animals:puma_spawn": BLOCK_SNOW,
    "animals:sneachan_spawn": BLOCK_SNOW,
    "animals:wolf_spawn": BLOCK_SNOW,
    "main:balloo_hyce_plant": BLOCK_ROSE,
    "main:dawn_cactus": BLOCK_WOOD,
    "main:goldcap": BLOCK_ROSE,
    "main:moon_berry": BLOCK_APPLE,
    "main:papaya": BLOCK_APPLE,
    "main:potatoes": BLOCK_APPLE,
    "main:pulse_blossom": BLOCK_ROSE,
    "main:sea_beans": BLOCK_APPLE,
    "main:thorns": BLOCK_WOOD,
    "nodes_nature:bronach": BLOCK_LEAVES,
    "nodes_nature:cana": BLOCK_GRASS,
    "nodes_nature:chalin": BLOCK_GRASS,
    "nodes_nature:clay": BLOCK_DIRT,
    "nodes_nature:conglomerate": BLOCK_STONE,
    "nodes_nature:damo": BLOCK_GRASS,
    "nodes_nature:gitiri": BLOCK_LEAVES,
    "nodes_nature:granite": BLOCK_STONE,
    "nodes_nature:gravel": BLOCK_SAND,
    "nodes_nature:gravel_wet": BLOCK_SAND,
    "nodes_nature:hakimi": BLOCK_ROSE,
    "nodes_nature:kagum_pod": BLOCK_APPLE,
    "nodes_nature:loam": BLOCK_DIRT,
    "nodes_nature:maraka_nut": BLOCK_APPLE,
    "nodes_nature:moss": BLOCK_GRASS,
    "nodes_nature:sari": BLOCK_GRASS,
    "nodes_nature:silt": BLOCK_DIRT,
    "nodes_nature:silt_wet": BLOCK_DIRT,
    "nodes_nature:silt_wet_salty": BLOCK_DIRT,
    "nodes_nature:slope_inner_silt": BLOCK_DIRT,
    "nodes_nature:slope_inner_silt_wet": BLOCK_DIRT,
    "nodes_nature:slope_inner_silt_wet_salty": BLOCK_DIRT,
    "nodes_nature:slope_outer_silt": BLOCK_DIRT,
    "nodes_nature:slope_outer_silt_wet": BLOCK_DIRT,
    "nodes_nature:slope_outer_silt_wet_salty": BLOCK_DIRT,
    "nodes_nature:slope_pike_silt": BLOCK_DIRT,
    "nodes_nature:slope_silt": BLOCK_DIRT,
    "nodes_nature:slope_silt_wet": BLOCK_DIRT,
    "nodes_nature:slope_silt_wet_salty": BLOCK_DIRT,
    "nodes_nature:tangkal_fruit": BLOCK_APPLE,
    "nodes_nature:tanai": BLOCK_GRASS,
    "nodes_nature:vansano": BLOCK_ROSE,
}


@dataclass
class MapBlock:
    # One raw Luanti mapblock plus its local content-id name table.
    position: tuple[int, int, int]
    names: dict[int, str]
    param0: np.ndarray


@dataclass
class ImportStats:
    # Keep the three related reporting maps together during import assembly.
    name_counts: dict[str, int]
    unknown_name_counts: dict[str, int]
    block_counts: dict[int, int]


def classify_luanti_name(name: str) -> tuple[int, bool]:
    # Map a Luanti node name into one warpcraft block id plus a fallback flag.
    lname = name.lower()

    exact = _EXACT_LUANTI_NAME_MAP.get(lname)
    if exact is not None:
        return exact, False

    if lname in ("air", "ignore"):
        return BLOCK_AIR, False
    if lname.startswith("animals:") and lname.endswith("_eggs"):
        return BLOCK_SNOW, False
    if lname.startswith("animals:") and ("_spawn" in lname or lname.endswith("_herd")):
        return BLOCK_SNOW, False
    if "bedrock" in lname:
        return BLOCK_BEDROCK, False
    if "water" in lname:
        return BLOCK_WATER, False
    if any(token in lname for token in ("granite", "basalt", "gneiss", "limestone", "conglomerate", "sandstone", "siltstone", "claystone")):
        return BLOCK_STONE, False
    if "sand" in lname:
        return BLOCK_SAND, False
    if "gravel" in lname:
        return BLOCK_SAND, False
    if "snow" in lname:
        return BLOCK_SNOW, False
    if any(token in lname for token in ("silt", "clay", "loam")):
        return BLOCK_DIRT, False
    if "moss" in lname:
        return BLOCK_GRASS, False
    if "leaves" in lname or "leaf" in lname:
        return BLOCK_LEAVES, False
    if any(token in lname for token in ("fruit", "berry", "nut", "bean", "beans", "potato", "pod", "papaya")):
        return BLOCK_APPLE, False
    if "apple" in lname:
        return BLOCK_APPLE, False
    if any(token in lname for token in ("cactus", "thorn", "thorns")):
        return BLOCK_WOOD, False
    if "wood" in lname or "tree" in lname or "log" in lname:
        return BLOCK_WOOD, False
    if any(token in lname for token in ("flower", "blossom", "hakimi", "vansano", "goldcap", "fung", "fungus")):
        return BLOCK_ROSE, False
    if "grass" in lname:
        return BLOCK_GRASS, False
    if "rose" in lname:
        return BLOCK_ROSE, False
    if "dirt" in lname or "soil" in lname:
        return BLOCK_DIRT, False
    if "stone" in lname or "cobble" in lname or "ore" in lname:
        return BLOCK_STONE, False

    return BLOCK_STONE, True


def luanti_name_to_warpcraft_block(name: str) -> int:
    return classify_luanti_name(name)[0]


def parse_mapblock_blob(
    blob: bytes,
    decompressor: zstandard.ZstdDecompressor | None = None,
) -> tuple[dict[int, str], np.ndarray]:
    # Decode one compressed Luanti mapblock payload into node ids and names.
    if not blob:
        raise ValueError("empty MapBlock blob")

    version = blob[0]
    if version < 29:
        raise ValueError(f"unsupported MapBlock version {version}; only v29+ is supported")

    if decompressor is None:
        decompressor = zstandard.ZstdDecompressor()

    chunks: list[bytes] = []
    total = 0
    with decompressor.stream_reader(blob[1:]) as reader:
        while chunk := reader.read(65536):
            total += len(chunk)
            if total > MAX_MAPBLOCK_BYTES:
                raise ValueError(f"MapBlock decompresses beyond {MAX_MAPBLOCK_BYTES:,} bytes")
            chunks.append(chunk)
    payload = b"".join(chunks)
    view = memoryview(payload)
    offset = 0

    # Every field is read through _take, which refuses to run past the end of
    # the payload: a short slice used to decode quietly into truncated names
    # or a short node array, and param1/param2 were skipped unchecked.
    def _take(size: int, what: str) -> memoryview:
        nonlocal offset
        if offset + size > len(view):
            raise ValueError(f"MapBlock payload truncated in {what}: needs {offset + size} bytes, has {len(view)}")
        field = view[offset:offset + size]
        offset += size
        return field

    _take(1 + 2 + 4, "header")

    mapping_version = _take(1, "mapping version")[0]
    if mapping_version != 0:
        raise ValueError(f"unsupported mapping_version {mapping_version}")

    num_mappings = struct.unpack(">H", _take(2, "mapping count"))[0]

    names: dict[int, str] = {}
    for _ in range(num_mappings):
        content_id = struct.unpack(">H", _take(2, "mapping id"))[0]
        name_len = struct.unpack(">H", _take(2, "mapping name length"))[0]
        names[content_id] = bytes(_take(name_len, "mapping name")).decode("utf-8")

    content_width = _take(1, "content width")[0]
    params_width = _take(1, "params width")[0]

    if params_width != 2:
        raise ValueError(f"unsupported params_width {params_width}")

    if content_width == 2:
        param0 = np.frombuffer(_take(CHUNK_VOLUME * 2, "param0"), dtype=">u2").astype(np.uint16)
    elif content_width == 1:
        param0 = np.frombuffer(_take(CHUNK_VOLUME, "param0"), dtype=np.uint8).astype(np.uint16)
    else:
        raise ValueError(f"unsupported content_width {content_width}")

    _take(CHUNK_VOLUME, "param1")
    _take(CHUNK_VOLUME, "param2")

    return names, param0


def iter_mapblocks(db_path: Path) -> list[MapBlock]:
    # Read all mapblocks eagerly so later assembly can compute global bounds.
    decompressor = zstandard.ZstdDecompressor()

    # Import one read snapshot of the ordinary Luanti blocks table. A read-only
    # URI preserves committed WAL data without creating or changing the world;
    # views and virtual tables would introduce executable schema into this path.
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        conn.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        schema = conn.execute(
            "SELECT type, sql FROM main.sqlite_schema WHERE name='blocks'"
        ).fetchone()
        if schema is None or schema[0] != "table" or not schema[1].lstrip().upper().startswith("CREATE TABLE"):
            raise ValueError("Luanti import requires an ordinary blocks table; views and virtual tables are unsupported")
        columns = {row[1] for row in conn.execute("PRAGMA main.table_info(blocks)")}
        if not {"x", "y", "z", "data"}.issubset(columns):
            raise ValueError("Luanti blocks table must contain x, y, z and data columns")
        rows = conn.execute(
            "SELECT x, y, z, data FROM main.blocks ORDER BY x, y, z"
        ).fetchall()
    finally:
        conn.close()

    blocks: list[MapBlock] = []
    for bx, by, bz, blob in rows:
        names, param0 = parse_mapblock_blob(blob, decompressor)
        blocks.append(MapBlock((bx, by, bz), names, param0))

    return blocks


def decode_block_nodes(block: MapBlock) -> np.ndarray:
    # Resolve one mapblock's content ids into a dense 16^3 warpcraft chunk.
    voxels = np.zeros(CHUNK_VOLUME, dtype=np.uint8)
    for idx, content_id in enumerate(block.param0):
        name = block.names.get(int(content_id), "ignore")
        voxels[idx] = luanti_name_to_warpcraft_block(name)
    return voxels.reshape((CHUNK_SIDE, CHUNK_SIDE, CHUNK_SIDE), order="F")


def _mapblock_bounds(
    blocks: list[MapBlock],
) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    # Convert block-grid bounds into dense voxel-grid bounds.
    xs = [b.position[0] for b in blocks]
    ys = [b.position[1] for b in blocks]
    zs = [b.position[2] for b in blocks]
    min_block = (min(xs), min(ys), min(zs))
    max_block = (max(xs), max(ys), max(zs))
    shape = (
        (max_block[0] - min_block[0] + 1) * CHUNK_SIDE,
        (max_block[1] - min_block[1] + 1) * CHUNK_SIDE,
        (max_block[2] - min_block[2] + 1) * CHUNK_SIDE,
    )
    return min_block, max_block, shape


def _accumulate_import_stats(stats: ImportStats, block: MapBlock) -> None:
    # Keep reporting counters in sync with the same content-id iteration used
    # during chunk decoding.
    for content_id in block.param0:
        name = block.names.get(int(content_id), "ignore")
        stats.name_counts[name] = stats.name_counts.get(name, 0) + 1
        mapped_block, used_fallback = classify_luanti_name(name)
        stats.block_counts[mapped_block] = stats.block_counts.get(mapped_block, 0) + 1
        if used_fallback:
            stats.unknown_name_counts[name] = stats.unknown_name_counts.get(name, 0) + 1


def _build_import_metadata(
    db_path: Path,
    *,
    blocks: list[MapBlock],
    min_block: tuple[int, int, int],
    max_block: tuple[int, int, int],
    shape: tuple[int, int, int],
    stats: ImportStats,
) -> dict:
    # Serialize the offline import result so downstream tools can inspect it
    # without re-reading the SQLite world.
    return {
        "source_db_path": str(db_path),
        "world_name": db_path.parent.name,
        "num_mapblocks": len(blocks),
        "min_block": list(min_block),
        "max_block": list(max_block),
        "coordinate_system": "y_up",
        "origin_block_coords": [
            min_block[0] * CHUNK_SIDE,
            min_block[1] * CHUNK_SIDE,
            min_block[2] * CHUNK_SIDE,
        ],
        "window_shape": list(shape),
        "name_counts": dict(sorted(stats.name_counts.items())),
        "unknown_name_counts": dict(sorted(stats.unknown_name_counts.items())),
        "block_counts": {str(k): v for k, v in sorted(stats.block_counts.items())},
    }


def load_world(db_path: Path) -> tuple[np.ndarray, dict]:
    # Assemble all mapblocks into one dense exported voxel world plus metadata.
    blocks = iter_mapblocks(db_path)
    if not blocks:
        raise ValueError("map.sqlite contains no blocks")

    min_block, max_block, shape = _mapblock_bounds(blocks)
    voxel_count = shape[0] * shape[1] * shape[2]
    if voxel_count > MAX_EXPORT_VOXELS:
        raise ValueError(
            f"MapBlocks span {shape} voxels ({voxel_count:,}), more than the {MAX_EXPORT_VOXELS:,} "
            f"a dense export allows; blocks lie between {min_block} and {max_block}"
        )

    voxels = np.zeros(shape, dtype=np.uint8)
    stats = ImportStats(
        name_counts={},
        unknown_name_counts={},
        block_counts={},
    )

    for block in blocks:
        bx, by, bz = block.position
        ox = (bx - min_block[0]) * CHUNK_SIDE
        oy = (by - min_block[1]) * CHUNK_SIDE
        oz = (bz - min_block[2]) * CHUNK_SIDE
        chunk_voxels = decode_block_nodes(block)
        voxels[ox:ox + CHUNK_SIDE, oy:oy + CHUNK_SIDE, oz:oz + CHUNK_SIDE] = chunk_voxels
        _accumulate_import_stats(stats, block)

    metadata = _build_import_metadata(
        db_path,
        blocks=blocks,
        min_block=min_block,
        max_block=max_block,
        shape=shape,
        stats=stats,
    )
    return voxels, metadata


def export_world(db_path: Path, output_prefix: Path) -> None:
    # Write the offline import result in the repo's standard .npz + .json format.
    voxels, metadata = load_world(db_path)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    voxels_path, metadata_path = exported_world_paths(output_prefix)
    np.savez_compressed(voxels_path, voxels=voxels)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))


def main() -> None:
    # CLI entry point for one-shot Luanti world import.
    parser = argparse.ArgumentParser(
        description="Import a Luanti/Minetest map.sqlite world into a dense warpcraft voxel grid."
    )
    parser.add_argument("db_path", type=Path, help="Path to Luanti map.sqlite")
    parser.add_argument(
        "output_prefix",
        type=Path,
        help="Output prefix; writes <prefix>.npz and <prefix>.json",
    )
    args = parser.parse_args()

    export_world(args.db_path, args.output_prefix)


if __name__ == "__main__":
    main()
