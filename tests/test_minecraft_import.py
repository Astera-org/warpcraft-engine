#!/usr/bin/env python3
from __future__ import annotations

# Minecraft importer integration tests.
#
# These write a tiny anvil world that stores one chunk in each block-state
# layout Minecraft Java has used since 1.13, run the same export users run
# from the command line, and load the result the way the engine does:
#
#   1.13-1.15   `Palette` + `BlockStates`, indices packed back to back, so an
#               index can straddle two 64-bit longs
#   1.16-1.17   `Palette` + `BlockStates`, each long padded to whole indices
#   1.18+       `block_states: {palette, data}`, with `data` omitted when the
#               palette has one entry (every all-air or all-stone section)
import gzip
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import import_minecraft_world as imw

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_PLANKS, BLOCK_REEDS, BLOCK_STONE, BLOCK_WOOD
from warpcraft.engine.world_converters import load_warpcraft_source_world

TAG_BYTE, TAG_INT, TAG_STRING, TAG_LIST, TAG_COMPOUND, TAG_LONG_ARRAY = 1, 3, 8, 9, 10, 12


# --- Minimal NBT writer: each value is a (tag, payload) pair. ---------------

def _nbt_payload(tag: int, value) -> bytes:
    if tag == TAG_BYTE:
        return struct.pack(">b", value)
    if tag == TAG_INT:
        return struct.pack(">i", value)
    if tag == TAG_STRING:
        raw = value.encode()
        return struct.pack(">H", len(raw)) + raw
    if tag == TAG_LONG_ARRAY:
        longs = np.asarray(value, dtype=">i8")
        return struct.pack(">i", longs.size) + longs.tobytes()
    if tag == TAG_LIST:
        item_tag, items = value
        return struct.pack(">bi", item_tag, len(items)) + b"".join(_nbt_payload(item_tag, item) for item in items)
    if tag == TAG_COMPOUND:
        body = b""
        for name, (child_tag, child) in value.items():
            raw = name.encode()
            body += struct.pack(">bH", child_tag, len(raw)) + raw + _nbt_payload(child_tag, child)
        return body + b"\x00"
    raise ValueError(tag)


def _nbt_root(fields: dict) -> bytes:
    return bytes((TAG_COMPOUND, 0, 0)) + _nbt_payload(TAG_COMPOUND, fields)


def _palette(names: list[str]):
    return (TAG_LIST, (TAG_COMPOUND, [{"Name": (TAG_STRING, f"minecraft:{name}")} for name in names]))


# --- Block-state index packing in both long layouts. ------------------------

def _pack_padded(idx: np.ndarray, bits: int) -> np.ndarray:
    per_long = 64 // bits
    count = -(-idx.size // per_long)
    padded = np.zeros(count * per_long, dtype=np.uint64)
    padded[: idx.size] = idx
    shifts = np.arange(per_long, dtype=np.uint64) * np.uint64(bits)
    return np.bitwise_or.reduce(padded.reshape(count, per_long) << shifts, axis=1).view(np.int64)


def _pack_tight(idx: np.ndarray, bits: int) -> np.ndarray:
    stream = ((idx[:, None] >> np.arange(bits)) & 1).astype(np.uint8).reshape(-1)
    return np.packbits(stream, bitorder="little").view("<u8").astype(np.uint64).view(np.int64)


def _section_index(x: int, y: int, z: int) -> int:
    # Sections store blocks in YZX order.
    return y * 256 + z * 16 + x


def _write_region(path: Path, chunks: dict[tuple[int, int], bytes]) -> None:
    header = bytearray(2 * imw.SECTOR_BYTES)
    body = bytearray()
    sector = 2
    for (cx, cz), nbt in chunks.items():
        compressed = zlib.compress(nbt)
        record = struct.pack(">IB", len(compressed) + 1, 2) + compressed
        sectors = -(-len(record) // imw.SECTOR_BYTES)
        record += b"\x00" * (sectors * imw.SECTOR_BYTES - len(record))
        struct.pack_into(">I", header, 4 * (cx + 32 * cz), (sector << 8) | sectors)
        body += record
        sector += sectors
    path.write_bytes(bytes(header) + bytes(body))


# Seventeen entries force 5-bit indices: 64 is not a multiple of 5, so the
# padded (342 longs) and tight (320 longs) layouts differ, and index 12 of
# the tight layout straddles the first two longs.
WIDE_PALETTE = (["air", "stone", "oak_stairs", "spruce_slab", "birch_fence", "dark_oak_trapdoor",
                 "bamboo_stairs", "bamboo_planks", "bamboo"] + ["dirt"] * 7 + ["oak_log"])
WIDE_EXPECTED = {
    (0, 0): BLOCK_STONE,
    (1, 0): BLOCK_PLANKS,   # oak_stairs
    (2, 0): BLOCK_PLANKS,   # spruce_slab
    (3, 0): BLOCK_PLANKS,   # birch_fence
    (4, 0): BLOCK_PLANKS,   # dark_oak_trapdoor
    (5, 0): BLOCK_PLANKS,   # bamboo_stairs, not the plant
    (6, 0): BLOCK_PLANKS,   # bamboo_planks
    (7, 0): BLOCK_REEDS,    # the bamboo plant
    (12, 0): BLOCK_WOOD,    # oak_log at the straddling index
}


def _wide_section_indices() -> np.ndarray:
    idx = np.zeros(imw.SECTION_VOLUME, dtype=np.int64)
    for (x, z), name_index in zip(WIDE_EXPECTED, (1, 2, 3, 4, 5, 6, 7, 8, 16)):
        idx[_section_index(x, 0, z)] = name_index
    return idx


def _write_world(world_dir: Path) -> None:
    region_dir = world_dir / "region"
    region_dir.mkdir(parents=True)
    wide = _wide_section_indices()

    padded_1_17 = _nbt_root({
        "DataVersion": (TAG_INT, 2730),
        "Level": (TAG_COMPOUND, {
            "Sections": (TAG_LIST, (TAG_COMPOUND, [
                {"Y": (TAG_BYTE, -1)},  # light-only section, no blocks
                {"Y": (TAG_BYTE, 0), "Palette": _palette(WIDE_PALETTE), "BlockStates": (TAG_LONG_ARRAY, _pack_padded(wide, 5))},
            ])),
        }),
    })

    surface = np.zeros(imw.SECTION_VOLUME, dtype=np.int64)
    surface[_section_index(5, 0, 6)] = 2
    block_states_1_18 = _nbt_root({
        "DataVersion": (TAG_INT, 2975),
        "sections": (TAG_LIST, (TAG_COMPOUND, [
            {"Y": (TAG_BYTE, 0), "block_states": (TAG_COMPOUND, {
                "palette": _palette(["air", "stone", "oak_stairs"]),
                "data": (TAG_LONG_ARRAY, _pack_padded(surface, 4)),
            })},
            # One-entry palette, no `data`: the whole section is stone.
            {"Y": (TAG_BYTE, 1), "block_states": (TAG_COMPOUND, {"palette": _palette(["stone"])})},
        ])),
    })

    tight_1_15 = _nbt_root({
        "DataVersion": (TAG_INT, 2230),
        "Level": (TAG_COMPOUND, {
            "Sections": (TAG_LIST, (TAG_COMPOUND, [
                {"Y": (TAG_BYTE, 0), "Palette": _palette(WIDE_PALETTE), "BlockStates": (TAG_LONG_ARRAY, _pack_tight(wide, 5))},
            ])),
        }),
    })

    _write_region(region_dir / "r.0.0.mca", {(0, 0): padded_1_17, (1, 0): block_states_1_18, (2, 0): tight_1_15})

    # The player's bed spawn comes first in the file, so a raw byte search for
    # `SpawnX` would read it instead of the world spawn.
    level = _nbt_root({"Data": (TAG_COMPOUND, {
        "Player": (TAG_COMPOUND, {"SpawnX": (TAG_INT, 999), "SpawnY": (TAG_INT, 999), "SpawnZ": (TAG_INT, 999)}),
        "SpawnX": (TAG_INT, 20),
        "SpawnY": (TAG_INT, 17),
        "SpawnZ": (TAG_INT, 5),
    })})
    (world_dir / "level.dat").write_bytes(gzip.compress(level))


def test_minecraft_import_reads_every_block_state_layout(tmp_path: Path) -> None:
    world_dir = tmp_path / "mc_world"
    _write_world(world_dir)
    out_prefix = tmp_path / "imported"

    # Three chunks along x: 1.16-1.17 padded, 1.18+ block_states, 1.13-1.15 tight.
    imw.export_world(world_dir, out_prefix, center_xz=(24, 8), size_xz=(48, 16), y_range=(0, 32), workers=1)
    voxels = np.load(out_prefix.with_suffix(".npz"))["voxels"]
    assert voxels.shape == (48, 16, 32)  # (mc_x, mc_z, mc_y)

    for chunk_x0 in (0, 32):  # the padded and tight chunks hold the same blocks
        for (x, z), block in WIDE_EXPECTED.items():
            assert int(voxels[chunk_x0 + x, z, 0]) == block, (chunk_x0, x, z)
        assert int(voxels[chunk_x0 + 7, 7, 0]) == BLOCK_AIR

    assert int(voxels[16 + 5, 6, 0]) == BLOCK_PLANKS
    assert int(voxels[16 + 6, 6, 0]) == BLOCK_AIR
    assert np.all(voxels[16:32, :, 16:32] == BLOCK_STONE)

    prepared = load_warpcraft_source_world(out_prefix, fit_runtime_window=False)
    assert prepared.metadata["spawn_block_coords"] == [20, 5, 17]
    assert prepared.metadata["num_chunks"] == 3
    assert prepared.metadata["unknown_name_counts"] == {}
    # Six wooden shapes and planks in each wide chunk, one in the 1.18+ chunk.
    assert int(np.count_nonzero(prepared.voxels == BLOCK_PLANKS)) == 2 * 6 + 1


def test_minecraft_import_rejects_a_section_that_indexes_past_its_palette(tmp_path: Path) -> None:
    world_dir = tmp_path / "corrupt_world"
    (world_dir / "region").mkdir(parents=True)
    idx = np.zeros(imw.SECTION_VOLUME, dtype=np.int64)
    idx[100] = 9  # palette has two entries
    chunk = _nbt_root({"sections": (TAG_LIST, (TAG_COMPOUND, [{"Y": (TAG_BYTE, 0), "block_states": (TAG_COMPOUND, {
        "palette": _palette(["air", "stone"]),
        "data": (TAG_LONG_ARRAY, _pack_padded(idx, 4)),
    })}]))})
    _write_region(world_dir / "region" / "r.0.0.mca", {(0, 0): chunk})

    with pytest.raises(ValueError, match=r"r\.0\.0\.mca chunk \(0, 0\) section Y=0: .*entry 9 of a 2-entry palette"):
        imw.import_world(world_dir, center_xz=(8, 8), size_xz=(16, 16), y_range=(0, 16), workers=1)
