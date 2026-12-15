from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Mapping
import zlib

import numpy as np

# Read the current MTS format directly with explicit binary NumPy operations.
# Importing the engine must never replace process-wide numpy.fromstring.
# The MTS header describes dimensions and the node palette; compressed node
# arrays supply the schematic contents.


SCHEM_IGNORE = np.uint8(255)


@dataclass(frozen=True)
class Schematic:
    """A parsed schematic in our z-up coordinate system.

    `blocks[x, y, z]` holds a `BLOCK_*` id or `SCHEM_IGNORE` for cells
    that should leave the existing world voxel untouched when the
    schematic is stamped.
    """
    name: str                          # source filename without extension
    size_x: int
    size_y: int                        # horizontal depth (our world y)
    size_z: int                        # vertical (our world z)
    blocks: np.ndarray                 # uint8, shape (sx, sy, sz)
    y_slice_prob: np.ndarray           # uint8 — Luanti y-slice probability


# A schematic stamps trees and structures; real ones are a few thousand cells.
MAX_SCHEMATIC_CELLS = 1 << 24

def load_mts(
    path: str,
    *,
    name_to_block: Mapping[str, int],
) -> Schematic:
    """Read an MTS v4 file and return a Schematic in our frame.

    Args:
        path: Filesystem path to the `.mts` file.
        name_to_block: Map from Luanti node names (e.g.
            ``"nodes_nature:tangkal_tree"``) to our `BLOCK_*` ids.
            Nodes absent from the map become `SCHEM_IGNORE`.

    Returns a `Schematic` whose `blocks` array is directly stampable
    via `stamp_schematic`.
    """
    with Path(path).open("rb") as source:
        def read_exact(count: int) -> bytes:
            value = source.read(count)
            if len(value) != count:
                raise ValueError(f"truncated MTS file: {path}")
            return value

        signature, version, sx, sy_luanti, sz_luanti = struct.unpack(">4s4H", read_exact(12))
        if signature != b"MTSM" or version != 4:
            raise ValueError(f"expected MTS v4 schematic: {path}")
        if min(sx, sy_luanti, sz_luanti) < 1:
            raise ValueError(f"MTS dimensions must be positive: {path}")
        y_probs = np.frombuffer(read_exact(sy_luanti), dtype=np.uint8).copy()
        node_count = struct.unpack(">H", read_exact(2))[0]
        nodes = []
        for _ in range(node_count):
            length = struct.unpack(">H", read_exact(2))[0]
            nodes.append(read_exact(length).decode("utf-8"))
        # Each axis may claim up to 65,535 cells; the payload budget follows
        # the claim, so bound it before decompressing untrusted data.
        volume = int(sx) * int(sy_luanti) * int(sz_luanti)
        if volume > MAX_SCHEMATIC_CELLS:
            raise ValueError(f"MTS dimensions {sx}x{sy_luanti}x{sz_luanti} exceed {MAX_SCHEMATIC_CELLS:,} cells: {path}")
        decoder = zlib.decompressobj()
        try:
            payload = decoder.decompress(source.read(), volume * 4 + 1)
        except zlib.error as exc:
            raise ValueError(f"invalid compressed MTS data: {path}") from exc
        if len(payload) != volume * 4 or not decoder.eof or decoder.unused_data:
            raise ValueError(f"MTS voxel payload does not match its dimensions: {path}")
    # Serialized cells vary X first, then Luanti Y (vertical), then Z. Map
    # names before transposing to our X/Y(horizontal)/Z(vertical) storage.
    node_ids = np.frombuffer(payload, dtype=">u2", count=volume).reshape(sz_luanti, sy_luanti, sx)
    if node_count == 0 or int(node_ids.max()) >= node_count:
        raise ValueError(f"MTS voxel references an unknown node id: {path}")

    id_to_block = np.array(
        [int(name_to_block.get(n, int(SCHEM_IGNORE))) for n in nodes],
        dtype=np.int32,
    )
    mapped_luanti = id_to_block[node_ids]

    blocks_our = np.transpose(mapped_luanti, (2, 0, 1)).astype(np.uint8).copy()

    name_base = os.path.splitext(os.path.basename(path))[0]
    return Schematic(
        name=name_base,
        size_x=int(sx),
        size_y=int(sz_luanti),
        size_z=int(sy_luanti),
        blocks=blocks_our,
        y_slice_prob=y_probs,
    )


def rotate_schematic_z(blocks: np.ndarray, quarter_turns: int) -> np.ndarray:
    """Rotate a schematic around its z axis.

    `quarter_turns` ∈ {0, 1, 2, 3}.  Follows `np.rot90`'s CCW
    convention.  Returns a contiguous array; z dim is unchanged.
    """
    q = int(quarter_turns) % 4
    if q == 0:
        return blocks
    return np.ascontiguousarray(np.rot90(blocks, k=q, axes=(0, 1)))


def stamp_schematic(
    voxels: np.ndarray,
    schem_blocks: np.ndarray,
    *,
    anchor_x: int,
    anchor_y: int,
    anchor_z: int,
    place_center_xy: bool = True,
) -> None:
    """Stamp `schem_blocks` into `voxels` at an anchor position.

    `anchor_(x, y, z)` is the world column where the schematic's
    (center if `place_center_xy`, otherwise 0-corner) lands at the
    schematic's bottom (schematic z=0 ↔ world z=anchor_z).

    Cells equal to `SCHEM_IGNORE` are left untouched — this preserves
    ground under the trunk and lets Luanti's `air` / `tree_mark`
    markers act as "transparent" cells instead of carving holes.

    Out-of-bounds schematic cells are silently clipped so schematics
    near the world edge just get cropped rather than erroring out.
    """
    sx, sy, sz = schem_blocks.shape
    size_x, size_y, size_z = voxels.shape

    if place_center_xy:
        x0 = anchor_x - sx // 2
        y0 = anchor_y - sy // 2
    else:
        x0 = anchor_x
        y0 = anchor_y
    z0 = anchor_z

    xa = max(0, x0)
    xb = min(size_x, x0 + sx)
    ya = max(0, y0)
    yb = min(size_y, y0 + sy)
    za = max(0, z0)
    zb = min(size_z, z0 + sz)
    if xa >= xb or ya >= yb or za >= zb:
        return

    sub = schem_blocks[xa - x0:xb - x0,
                       ya - y0:yb - y0,
                       za - z0:zb - z0]
    mask = sub != SCHEM_IGNORE
    target = voxels[xa:xb, ya:yb, za:zb]
    target[mask] = sub[mask]


__all__ = [
    "Schematic",
    "SCHEM_IGNORE",
    "load_mts",
    "rotate_schematic_z",
    "stamp_schematic",
]
