#!/usr/bin/env python3
from __future__ import annotations

# Luanti importer integration tests.
#
# These synthesize tiny test worlds and exercise the same import scripts users
# run from the command line.
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

import pytest
pytestmark = pytest.mark.slow
import numpy as np

zstandard = pytest.importorskip("zstandard")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import import_luanti_world as ilu

from warpcraft.engine.constants import BLOCK_APPLE, BLOCK_ROSE, BLOCK_SNOW
from warpcraft.engine.world_converters import load_warpcraft_source_world


def encode_mapblock(names: dict[int, str], param0: np.ndarray) -> bytes:
    payload = bytearray()
    payload.append(0)
    payload.extend(struct.pack(">H", 0))
    payload.extend(struct.pack(">I", 0))

    payload.append(0)
    payload.extend(struct.pack(">H", len(names)))
    for content_id, name in sorted(names.items()):
        encoded = name.encode("utf-8")
        payload.extend(struct.pack(">H", content_id))
        payload.extend(struct.pack(">H", len(encoded)))
        payload.extend(encoded)

    payload.append(2)
    payload.append(2)
    payload.extend(param0.astype(">u2").tobytes())
    payload.extend(bytes(ilu.CHUNK_VOLUME))
    payload.extend(bytes(ilu.CHUNK_VOLUME))

    payload.append(0)
    payload.extend(struct.pack(">H", 0))
    payload.append(0)
    payload.extend(struct.pack(">H", 0))
    payload.append(10)
    payload.extend(struct.pack(">H", 0))

    return bytes([29]) + zstandard.ZstdCompressor(write_content_size=False).compress(bytes(payload))


def write_block(
    conn: sqlite3.Connection,
    bx: int,
    by: int,
    bz: int,
    names: dict[int, str],
    assignments: list[tuple[int, int, int, int]],
) -> None:
    param0 = np.zeros(ilu.CHUNK_VOLUME, dtype=np.uint16)
    for x, y, z, content_id in assignments:
        idx = z * 16 * 16 + y * 16 + x
        param0[idx] = content_id

    conn.execute(
        "INSERT INTO blocks (x, y, z, data) VALUES (?, ?, ?, ?)",
        (bx, by, bz, encode_mapblock(names, param0)),
    )


def _make_world_db(world_dir: Path) -> Path:
    world_dir.mkdir(parents=True, exist_ok=True)
    db_path = world_dir / "map.sqlite"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE blocks (x INTEGER, y INTEGER, z INTEGER, data BLOB NOT NULL, PRIMARY KEY (x, y, z))"
        )
        names = {
            0: "air",
            1: "main:dirt_with_grass",
            2: "main:stone",
            3: "main:water_source",
            4: "main:mystery_node",
            5: "main:apple",
            6: "main:snowblock",
            7: "main:rose",
        }
        write_block(conn, 0, 0, 0, names, [
            (1, 2, 3, 1),
            (15, 0, 15, 2),
            (2, 1, 4, 4),
            (3, 1, 5, 5),
            (4, 1, 5, 6),
            (5, 1, 5, 7),
        ])
        write_block(conn, 1, 0, 0, names, [
            (0, 0, 0, 3),
        ])
        conn.commit()
    finally:
        conn.close()
    return db_path


def test_local_luanti_import_round_trip(tmp_path: Path) -> None:
    db_path = _make_world_db(tmp_path / "boad_world")
    out_prefix = tmp_path / "imported_world"

    voxels, meta = ilu.load_world(db_path)
    assert tuple(voxels.shape) == (32, 16, 16)
    assert int(voxels[1, 2, 3]) == ilu.BLOCK_GRASS
    assert int(voxels[15, 0, 15]) == ilu.BLOCK_STONE
    assert int(voxels[2, 1, 4]) == ilu.BLOCK_STONE
    # Pickups must land on the engine's ids, which the envs place and render.
    assert int(voxels[3, 1, 5]) == BLOCK_APPLE
    assert int(voxels[4, 1, 5]) == BLOCK_SNOW
    assert int(voxels[5, 1, 5]) == BLOCK_ROSE
    assert int(voxels[16, 0, 0]) == ilu.BLOCK_WATER

    assert meta["world_name"] == "boad_world"
    assert meta["source_db_path"] == str(db_path)
    assert meta["num_mapblocks"] == 2
    assert meta["coordinate_system"] == "y_up"
    assert meta["origin_block_coords"] == [0, 0, 0]
    assert meta["unknown_name_counts"] == {"main:mystery_node": 1}
    assert meta["block_counts"]["3"] == 2

    ilu.export_world(db_path, out_prefix)
    assert out_prefix.with_suffix(".npz").exists()
    assert out_prefix.with_suffix(".json").exists()

    prepared = load_warpcraft_source_world(out_prefix, fit_runtime_window=False)
    assert tuple(prepared.voxels.shape) == (32, 16, 16)
    assert int(prepared.voxels[1, 3, 2]) == ilu.BLOCK_GRASS
    assert int(prepared.voxels[15, 15, 0]) == ilu.BLOCK_STONE
    assert int(prepared.voxels[16, 0, 0]) == ilu.BLOCK_WATER
    assert prepared.origin_block_coords == (0, 0, 0)
    assert prepared.metadata["world_name"] == "boad_world"


def test_run_boad_info_smoke(tmp_path: Path) -> None:
    db_path = _make_world_db(tmp_path / "boad_world")
    out_prefix = tmp_path / "boad_export"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_boad.py",
            str(db_path),
            "--output-prefix",
            str(out_prefix),
            "--force-reimport",
            "--info",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "BOAD world: shape=(62, 62, 32)" in proc.stdout
    arena_prefix = Path(str(out_prefix) + "_arena")
    assert arena_prefix.with_suffix(".npz").exists()
    assert arena_prefix.with_suffix(".json").exists()


def test_run_globo_info_smoke(tmp_path: Path) -> None:
    db_path = _make_world_db(tmp_path / "globo_world")
    out_prefix = tmp_path / "globo_export"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_globo.py",
            str(db_path),
            "--output-prefix",
            str(out_prefix),
            "--force-reimport",
            "--info",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "Globo world: shape=(32, 16, 16)" in proc.stdout
    assert out_prefix.with_suffix(".npz").exists()
    assert out_prefix.with_suffix(".json").exists()


def test_a_truncated_mapblock_is_refused_instead_of_imported_short(tmp_path: Path) -> None:
    # The decoder skipped param1/param2 without checking the payload held
    # them and sliced names and param0 past its end, so a cut-off block
    # imported quietly. Every truncation point must now raise.
    names = {0: "air", 1: "main:stone"}
    param0 = np.ones(ilu.CHUNK_VOLUME, dtype=np.uint16)
    whole = zstandard.ZstdDecompressor().decompress(encode_mapblock(names, param0)[1:], max_output_size=1 << 20)
    header = 1 + 2 + 4 + 1 + 2
    param0_end = header + 4 + len("air") + 4 + len("main:stone") + 2 + ilu.CHUNK_VOLUME * 2
    compressor = zstandard.ZstdCompressor(write_content_size=False)
    assert ilu.parse_mapblock_blob(bytes([29]) + compressor.compress(whole))[1].shape == (ilu.CHUNK_VOLUME,)
    for cut in (header + 4 + 2, param0_end - 1, param0_end + ilu.CHUNK_VOLUME, param0_end + 2 * ilu.CHUNK_VOLUME - 1):
        with pytest.raises(ValueError, match="truncated"):
            ilu.parse_mapblock_blob(bytes([29]) + compressor.compress(whole[:cut]))


def test_exports_to_dotted_prefixes_stay_separate(tmp_path: Path) -> None:
    # Path.with_suffix replaced a dotted prefix's last part, so the exports
    # "world.v1.2" and "world.v1.3" both landed in world.v1.npz and the
    # second overwrote the first.
    db_path = _make_world_db(tmp_path / "boad_world")
    other_db = tmp_path / "other_world" / "map.sqlite"
    other_db.parent.mkdir()
    conn = sqlite3.connect(other_db)
    try:
        conn.execute("CREATE TABLE blocks (x INTEGER, y INTEGER, z INTEGER, data BLOB NOT NULL, PRIMARY KEY (x, y, z))")
        write_block(conn, 0, 0, 0, {0: "air", 2: "main:stone"}, [(7, 7, 7, 2)])
        conn.commit()
    finally:
        conn.close()
    first, second = tmp_path / "out" / "world.v1.2", tmp_path / "out" / "world.v1.3"
    ilu.export_world(db_path, first)
    ilu.export_world(other_db, second)
    assert sorted(path.name for path in first.parent.iterdir()) == [
        "world.v1.2.json", "world.v1.2.npz", "world.v1.3.json", "world.v1.3.npz"]
    assert load_warpcraft_source_world(first, fit_runtime_window=False).voxels.shape == (32, 16, 16)
    assert load_warpcraft_source_world(second, fit_runtime_window=False).voxels.shape == (16, 16, 16)
    # The loaders also take the path of either export file, as the viewer's
    # --world is often given; appending the extension there looked for
    # world.v1.3.npz.npz.
    for path in (second.with_name("world.v1.3.npz"), second.with_name("world.v1.3.json")):
        assert load_warpcraft_source_world(path, fit_runtime_window=False).voxels.shape == (16, 16, 16)
    # Writers take such a path too: an export to "named.npz" is named.npz and
    # named.json, not named.npz.npz, and loads by either name.
    named = tmp_path / "named" / "named.npz"
    ilu.export_world(other_db, named)
    assert sorted(path.name for path in named.parent.iterdir()) == ["named.json", "named.npz"]
    for path in (named, named.with_suffix("")):
        assert load_warpcraft_source_world(path, fit_runtime_window=False).voxels.shape == (16, 16, 16)
