from __future__ import annotations

# CPU import and cuboid extraction for optional B3D/OBJ mob meshes.
#
# This module is the engine-side replacement for the hand-tuned cuboid
# constants and guessed UV rects we used to sprinkle through per-env
# texture files.  Given a `.b3d` (Blitz3D) mesh and its companion PNG,
# it produces a structured `LuantiMobModel` describing:
#
#   * one `MobCuboid` per geometrically-disconnected piece of the mesh —
#     these correspond to the individual body parts (body, head, legs,
#     wings, …) as laid out in Blockbench / mobs_redo
#   * each cuboid's axis-aligned bounding box in warpcraft coordinates
#     (Z-up, +Y forward), with `feet on the ground` = Z 0
#   * each cuboid's six face UV rects (in normalized 0..1 coords) taken
#     straight from the mesh's vertex texcoords — this eliminates the
#     guess-the-offset dance that otherwise happens in env-local
#     texture loaders
#   * the PNG sheet loaded as RGBA so callers can slice per-face tiles
#
# External mesh parsing loads assimp-py on demand. Generated default geometry
# is provided separately by resources.generated_visuals and needs no parser.
#
# Coordinate conventions:
#   Blitz3D / Luanti model: X right, Y up,     +Z backward
#   Warpcraft:              X right, Y forward, Z up
# We remap at load time so every downstream consumer sees the warpcraft
# convention directly.  Additionally the mesh is shifted vertically so
# the lowest point lands at Z=0 (feet on ground), and scaled by
# `pixels_per_block` (Luanti defaults to 16 px == 1 block).
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


_DEFAULT_PIXELS_PER_BLOCK = 16.0
# Normal threshold: a triangle counts as "pointing along axis A" if its
# axis-A normal component exceeds this (i.e. ≥~45°).  Cuboid faces in
# Luanti mobs are always axis-aligned, so the real values are ±1 and
# this threshold is only a tolerance against floating-point noise.
_AXIS_NORMAL_THRESHOLD = 0.7

# Face names and their associated local-axis direction.  Order matches
# what the rendering side expects for a 6-face cube lookup.
FACE_ORDER: tuple[str, ...] = (
    "x_minus", "x_plus", "y_minus", "y_plus", "z_minus", "z_plus",
)
_FACE_AXIS: dict[str, tuple[int, int]] = {
    "x_minus": (0, -1),
    "x_plus":  (0, +1),
    "y_minus": (1, -1),
    "y_plus":  (1, +1),
    "z_minus": (2, -1),
    "z_plus":  (2, +1),
}


@dataclass(frozen=True)
class MobCuboid:
    """One axis-aligned body part extracted from a Luanti mob mesh."""

    name: str                 # bone name the cuboid is closest to (or "part_<i>")
    center: np.ndarray        # [3] center in warpcraft local coords
    half_extents: np.ndarray  # [3] half-sizes along (x, y, z)
    # Six face UV rectangles in normalized 0..1 coords, keyed by FACE_ORDER.
    # Each entry is (u_min, v_min, u_max, v_max).
    face_uv_rects: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class LuantiMobModel:
    """Parsed Luanti mob: geometry + texture, ready to drive an env renderer."""

    cuboids: tuple[MobCuboid, ...]
    texture_rgba: np.ndarray      # (H, W, 4) uint8
    pixels_per_block: float       # scale used at load time (informative)
    mesh_aabb_min: np.ndarray     # [3] before centering / ground alignment
    mesh_aabb_max: np.ndarray     # [3]


# ---------------------------------------------------------------------------
# Model files → raw numpy arrays
# ---------------------------------------------------------------------------

def _load_model_mesh(model_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, "object"]:
    """Load B3D or OBJ geometry with assimp-py as one flat triangle mesh.

    OBJ objects and material groups are parts of one authored model. Keep
    every part, offsetting its local triangle indices into the combined
    vertex/UV arrays. The catalog PNG supplies the skin for every part.

    B3D imports select the sub-mesh with the most vertices rather than
    combining every alternate body or accessory. Representative layouts are:

      * "primary first" — the silhouette is in mesh 0 with decorative
        overlays in the remainder (Animalia mooshroom = body + horns).
      * "primary last / interleaved" — used by `mobs_mc`: the pig packs
        baby (#0) + adult body (#1) + saddle (#2), and the enderman packs
        eight held-block face quads (#0..#7) before the body (#8).
        Upstream Lua paints the decorative sub-meshes with `blank.png`,
        so only the body-mesh is visibly rendered.

    This selects the main body in those layouts. It is an import heuristic,
    not a general guarantee that every authored B3D uses that organization.

    Returns:
        vertices: (V, 3) float32 — positions in the model's native frame
        uvs:      (V, 2) float32 — UV channel 0
        tris:     (F, 3) uint32  — triangle vertex indices
        root:     assimp_py.Node — the scene's root node (for bones)
    """
    try:
        import assimp_py as ap
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "loading B3D/OBJ meshes needs the `mesh` extra: pip install 'warpcraft[mesh]'",
            name=exc.name,
        ) from exc

    # `Process_FlipUVs` is mandatory: supported Luanti `.b3d` models (Blockbench
    # mobs_mc, Blender Animalia, Blitz3D Globo) were authored against
    # OpenGL bottom-left V convention, but our `wp.Texture2D` sampler
    # uses top-left V (DirectX/PNG image-row convention).  Without the
    # flip, UV islands sit on the wrong rows of the skin: every MC
    # humanoid (zombie, skeleton, witch, etc.) reads body pixels onto
    # the head and head pixels into empty atlas space, and even the
    # animalia cow ends up sampling the un-textured background between
    # its skin patches.  The FlipUVs step lands the islands back on
    # the cuboid faces they were authored against.
    scene = ap.import_file(
        str(model_path),
        ap.Process_Triangulate
        | ap.Process_JoinIdenticalVertices
        | ap.Process_FlipUVs,
    )
    if scene.num_meshes < 1:
        raise ValueError(f"{model_path.name} has no meshes")
    if model_path.suffix.lower() == ".obj":
        meshes = scene.meshes
    else:
        meshes = [max(scene.meshes, key=lambda mesh: mesh.num_vertices)]

    vertex_parts, uv_parts, triangle_parts = [], [], []
    vertex_offset = 0
    for mesh_index, mesh in enumerate(meshes):
        vertices = np.frombuffer(mesh.vertices, dtype=np.float32).reshape(-1, 3)
        if not mesh.texcoords or mesh.texcoords[0] is None:
            raise ValueError(f"mesh {mesh_index} in {model_path.name} has no UV channel 0")
        uvs = np.frombuffer(mesh.texcoords[0], dtype=np.float32).reshape(
            -1, mesh.num_uv_components[0])[:, :2]
        triangles = np.frombuffer(mesh.indices, dtype=np.uint32).reshape(-1, 3)
        vertex_parts.append(vertices)
        uv_parts.append(uvs)
        triangle_parts.append(triangles + vertex_offset)
        vertex_offset += len(vertices)
    return (np.concatenate(vertex_parts), np.concatenate(uv_parts),
            np.concatenate(triangle_parts), scene.root_node)


# ---------------------------------------------------------------------------
# Bone world positions (for labelling cuboids by proximity)
# ---------------------------------------------------------------------------

def _walk_bone_world_positions(
    root,                                       # assimp_py.Node
    parent_world: np.ndarray | None = None,
    out: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Collect every named bone's world-space translation, in .b3d coords."""
    if out is None:
        out = {}
    if parent_world is None:
        parent_world = np.eye(4, dtype=np.float32)
    local = np.asarray(root.transformation, dtype=np.float32)
    world = parent_world @ local
    out[root.name] = world[:3, 3].copy()
    for child in root.children:
        _walk_bone_world_positions(child, world, out)
    return out


# ---------------------------------------------------------------------------
# Mesh → disconnected components (each = one cuboid body part)
# ---------------------------------------------------------------------------

def _connected_vertex_components(
    num_vertices: int,
    tris: np.ndarray,
    *,
    vertices: np.ndarray | None = None,
    weld_positions: bool = False,
) -> list[np.ndarray]:
    """Union-find on vertex indices via shared triangles.

    Two modes, chosen by the caller:

      * **Default (`weld_positions=False`)** — only triangle-adjacent
        vertex indices are unioned.  This matches the Blockbench
        pipeline where every body part is authored as an isolated
        cuboid with its own 24 vertices; the UV unwrap leaves cube-to-
        cube corners split, and the generator relies on that split to
        pull each cuboid out as a separate component.  Pegasun and
        wolf both live in this regime.

      * **`weld_positions=True`** — after the triangle-adjacency
        unions, vertices that share a 3D position (rounded to a
        1e-4-precision integer grid) are also merged into the same
        component.  This recovers rigged single-mesh models
        (Blender/Animalia style, e.g. `herbivore.b3d`) where UV seams
        split the animal into dozens of paper-thin UV islands that
        each fail the downstream degenerate-plane check — welding by
        position reconnects the islands into one whole-body component.
        The caller must pass the vertex positions via `vertices`.
    """
    parent = np.arange(num_vertices, dtype=np.int64)

    def find(x: int) -> int:
        # Iterative path compression.
        root = x
        while parent[root] != root:
            root = int(parent[root])
        while parent[x] != root:
            nxt = int(parent[x])
            parent[x] = root
            x = nxt
        return root

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b, c in tris:
        union(int(a), int(b))
        union(int(b), int(c))

    if weld_positions:
        if vertices is None:
            raise ValueError(
                "weld_positions=True requires `vertices` to be passed"
            )
        # Quantise to 1e-4 block units so floating-point jitter doesn't
        # split welds, then hash each unique (qx, qy, qz) into the
        # first vertex we saw there.  Every subsequent vertex at that
        # position gets unioned with the representative.
        quant = np.round(vertices * 1.0e4).astype(np.int64)
        pos_to_rep: dict[tuple[int, int, int], int] = {}
        for v_idx in range(num_vertices):
            key = (
                int(quant[v_idx, 0]),
                int(quant[v_idx, 1]),
                int(quant[v_idx, 2]),
            )
            rep = pos_to_rep.get(key)
            if rep is None:
                pos_to_rep[key] = v_idx
            else:
                union(v_idx, rep)

    groups: dict[int, list[int]] = {}
    for v in range(num_vertices):
        groups.setdefault(find(v), []).append(v)
    return [np.asarray(vs, dtype=np.int64) for vs in groups.values()]


# ---------------------------------------------------------------------------
# Cuboid extraction
# ---------------------------------------------------------------------------

def _triangle_normals(
    vertices_blitz: np.ndarray, tris: np.ndarray
) -> np.ndarray:
    """Per-triangle outward normals in the mesh's native frame."""
    v0 = vertices_blitz[tris[:, 0]]
    v1 = vertices_blitz[tris[:, 1]]
    v2 = vertices_blitz[tris[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    lengths[lengths < 1e-12] = 1.0
    return (n / lengths).astype(np.float32)


def _component_face_uv_rects(
    component_verts: np.ndarray,
    component_tris: np.ndarray,
    uvs: np.ndarray,
    normals_warp: np.ndarray,
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
) -> dict[str, tuple[float, float, float, float]]:
    """For each of the 6 axis-aligned faces, compute the UV rect from its triangles."""
    rects: dict[str, tuple[float, float, float, float]] = {}
    for face_name in FACE_ORDER:
        axis, sign = _FACE_AXIS[face_name]
        # Keep triangles whose warpcraft-space normal points along this face.
        mask = (normals_warp[:, axis] * sign) > _AXIS_NORMAL_THRESHOLD
        if not mask.any():
            continue
        # UVs for all vertices used by matching triangles.
        tri_vert_ids = component_tris[mask].reshape(-1)
        face_uv = uvs[tri_vert_ids]
        rects[face_name] = (
            float(face_uv[:, 0].min()),
            float(face_uv[:, 1].min()),
            float(face_uv[:, 0].max()),
            float(face_uv[:, 1].max()),
        )
    return rects


def _label_cuboid(
    center_blitz: np.ndarray,
    bone_positions: dict[str, np.ndarray],
    index: int,
) -> str:
    """Pick the bone name whose world position is closest to the cuboid center."""
    if not bone_positions:
        return f"part_{index}"
    best_name = f"part_{index}"
    best_dist = float("inf")
    for name, pos in bone_positions.items():
        d = float(np.linalg.norm(pos - center_blitz))
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def load_luanti_mob_model(
    b3d_path: Path | str,
    texture_path: Path | str,
    *,
    pixels_per_block: float = _DEFAULT_PIXELS_PER_BLOCK,
) -> LuantiMobModel:
    """Parse a Luanti `.b3d` mesh + companion PNG and return a solid model.

    The resulting `LuantiMobModel` is pure CPU data — no torch, no warp —
    so it can be consumed from env-creation code on any platform.

    Parameters
    ----------
    b3d_path:
        Path to the Luanti `.b3d` mesh file.
    texture_path:
        Path to the PNG the mesh is UV-unwrapped against.
    pixels_per_block:
        How many Luanti model units equal one warpcraft block.  Luanti's
        Blockbench convention is 16 pixels per block.
    """
    b3d_path = Path(b3d_path)
    texture_path = Path(texture_path)

    vertices_blitz, uvs, tris, root_node = _load_model_mesh(b3d_path)
    # Axis remap Blitz3D/Luanti (X right, Y up, +Z *away* from viewer) →
    # warpcraft (X right, +Y forward, Z up).  Luanti mob models are
    # authored with the face pointing toward -Z, so we negate Z when it
    # becomes warpcraft's forward axis — this puts the head at +Y so
    # yaw=0 (cos(0)=+Y) means "the mob is looking forward", matching the
    # convention used by the cow rig and step_mobs_kernel.
    vertices_warp = np.empty_like(vertices_blitz)
    vertices_warp[:, 0] = vertices_blitz[:, 0]
    vertices_warp[:, 1] = -vertices_blitz[:, 2]
    vertices_warp[:, 2] = vertices_blitz[:, 1]

    # Scale to blocks and shift so lowest point is at Z=0.
    inv = 1.0 / float(pixels_per_block)
    vertices_warp *= inv
    z_shift = float(vertices_warp[:, 2].min())
    vertices_warp[:, 2] -= z_shift

    mesh_aabb_min = vertices_warp.min(axis=0).astype(np.float32)
    mesh_aabb_max = vertices_warp.max(axis=0).astype(np.float32)

    # Triangle normals in warpcraft frame — used to classify faces.
    tri_normals_warp = _triangle_normals(vertices_warp, tris.astype(np.int64))

    bone_positions_blitz = _walk_bone_world_positions(root_node)
    # Remap bone world positions through the same axis swap + scale + shift
    # so their coordinates are comparable to cuboid centers when labelling.
    bone_positions_warp: dict[str, np.ndarray] = {}
    for name, p in bone_positions_blitz.items():
        warp = np.array([p[0], -p[2], p[1]], dtype=np.float32) * inv
        warp[2] -= z_shift
        bone_positions_warp[name] = warp

    # Degenerate components (one axis with near-zero extent) are
    # double-sided planes like the inner face of a flat wing — they
    # never produce a visible hit on their own and dropping them keeps
    # the kernel loop short.  The smallest genuine cuboid in a Luanti
    # chicken is the foot sole (half ≈ 2.5e-3 on the Z axis), so a 1e-3
    # threshold cleanly separates real cuboids from paper-thin planes.
    min_extent = 1.0e-3

    def _extract_cuboids_from_components(
        components: list[np.ndarray],
    ) -> list[MobCuboid]:
        out: list[MobCuboid] = []
        for comp_idx, comp_verts in enumerate(components):
            comp_xyz = vertices_warp[comp_verts]
            aabb_min = comp_xyz.min(axis=0)
            aabb_max = comp_xyz.max(axis=0)
            center = 0.5 * (aabb_min + aabb_max)
            half_extents = 0.5 * (aabb_max - aabb_min)

            if float(half_extents.min()) < min_extent:
                continue  # degenerate plane — skip

            # Triangles whose ALL three verts live in this component.
            comp_set = set(int(v) for v in comp_verts)
            tri_mask = np.array(
                [all(int(v) in comp_set for v in tri) for tri in tris],
                dtype=bool,
            )
            comp_tris = tris[tri_mask].astype(np.int64)
            comp_tri_normals = tri_normals_warp[tri_mask]

            face_rects = _component_face_uv_rects(
                comp_verts, comp_tris, uvs, comp_tri_normals, aabb_min, aabb_max,
            )
            name = _label_cuboid(center, bone_positions_warp, comp_idx)
            out.append(MobCuboid(
                name=name,
                center=center.astype(np.float32),
                half_extents=half_extents.astype(np.float32),
                face_uv_rects=face_rects,
            ))
        return out

    # Union-find on triangle-adjacent vertex indices.  Blockbench-
    # authored meshes (pegasun, wolf) resolve cleanly here because each
    # body part is an isolated cuboid with its own vertices.  Rigged
    # single-mesh models (Blender/Animalia-style, e.g. `herbivore.b3d`)
    # intentionally fail this path — callers that need those meshes
    # should use `build_mob_mesh_bank` (raw triangle rendering) instead
    # of squeezing them through the cuboid extractor.
    components = _connected_vertex_components(
        vertices_warp.shape[0], tris.astype(np.int64),
    )
    cuboids = _extract_cuboids_from_components(components)

    # Sort cuboids by name for deterministic iteration (handy for tests).
    cuboids.sort(key=lambda c: c.name)

    with Image.open(texture_path) as image:
        texture_rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()

    return LuantiMobModel(
        cuboids=tuple(cuboids),
        texture_rgba=texture_rgba,
        pixels_per_block=float(pixels_per_block),
        mesh_aabb_min=mesh_aabb_min,
        mesh_aabb_max=mesh_aabb_max,
    )


# ---------------------------------------------------------------------------
# GPU-ready atlas + cuboid arrays
# ---------------------------------------------------------------------------
#
# Once a `LuantiMobModel` (or a group of variants sharing one mesh) is
# parsed, the rendering side needs a flat CPU-side numeric bundle:
# stacked texture tiles in one ndarray, per-cuboid centers/half-extents
# as (N, 3) arrays, and per-face UV rects as (N, 6, 4).  That is what
# `MobAtlasBuild` is.  Callers upload those arrays to GPU without caring
# about cuboid names, bones, or source meshes.


@dataclass(frozen=True)
class MobAtlasBuild:
    """Per-species CPU bundle ready for GPU upload.

    All fields are plain numpy arrays — no torch, no warp — so any env
    can consume this from its `__init__` without pulling GPU deps.

    Attributes
    ----------
    atlas_rgba:
        Stacked per-variant tiles, shape (V * T, T, 4) uint8.  Variant 0
        occupies rows [0:T], variant 1 [T:2T] and so on.  Kernels sample
        with ``atlas_v = (variant_idx + tile_v) / V`` — identical to the
        cow atlas convention.
    num_variants, tile_size:
        V and T above.  Typical Luanti mob: V=2 (female/male), T=128.
    cuboid_centers:
        (N, 3) float32.  Local-frame cuboid centers, in warpcraft blocks.
    cuboid_half_extents:
        (N, 3) float32.  Matching half-sizes.
    cuboid_face_uv:
        (N, 6, 4) float32.  Per-cuboid, per-face UV rect in TILE-normalized
        coordinates (0..1), ordered (u_min, v_min, u_max, v_max).  Face
        order matches `FACE_ORDER`: x_minus, x_plus, y_minus, y_plus,
        z_minus, z_plus.  Missing faces (from culled back-sides in the
        source mesh) have a zero rect; see `cuboid_face_valid` to tell
        them apart.
    cuboid_face_valid:
        (N, 6) uint8 mask.  1 if the corresponding UV rect is authored,
        0 if the source mesh skipped that face.  Kernels use this to
        short-circuit hit tests for non-existent faces.
    bounding_radius_sq:
        Squared radius of the minimum sphere at the mob origin enclosing
        every cuboid corner.  Used by the broad-phase sphere cull.
    cuboid_names:
        (N,) names for debugging / logging.  Not read by the kernel.
    """

    atlas_rgba: np.ndarray
    num_variants: int
    tile_size: int
    cuboid_centers: np.ndarray
    cuboid_half_extents: np.ndarray
    cuboid_face_uv: np.ndarray
    cuboid_face_valid: np.ndarray
    bounding_radius_sq: float
    cuboid_names: tuple[str, ...]

    @property
    def num_cuboids(self) -> int:
        return int(self.cuboid_centers.shape[0])


def _resize_tile_rgba(rgba: np.ndarray, tile_size: int) -> np.ndarray:
    """Resize a (H, W, 4) RGBA image to (tile_size, tile_size, 4) with NEAREST."""
    if rgba.shape[0] == tile_size and rgba.shape[1] == tile_size:
        return np.ascontiguousarray(rgba, dtype=np.uint8)
    with Image.fromarray(np.ascontiguousarray(rgba, dtype=np.uint8)) as im:
        resized = im.resize((tile_size, tile_size), Image.Resampling.NEAREST)
        return np.asarray(resized, dtype=np.uint8).copy()


def build_mob_atlas(
    variants: list[LuantiMobModel],
    *,
    tile_size: int = 128,
) -> MobAtlasBuild:
    """Combine N `LuantiMobModel` variants into a single GPU-ready bundle.

    All variants must share the same cuboid list — i.e. be skins of the
    same mesh.  We assert the variant[0] geometry defines the cuboids;
    variant[1..V-1] contribute only their PNGs to stack into the atlas.

    Raises if the list is empty or if variants disagree on cuboid count.
    """
    if not variants:
        raise ValueError("build_mob_atlas requires at least one variant")
    head = variants[0]
    for i, v in enumerate(variants[1:], start=1):
        if len(v.cuboids) != len(head.cuboids):
            raise ValueError(
                f"variant {i} has {len(v.cuboids)} cuboids, "
                f"but variant 0 has {len(head.cuboids)} — skins must share geometry"
            )

    num_variants = len(variants)
    tiles = [_resize_tile_rgba(v.texture_rgba, tile_size) for v in variants]
    atlas_rgba = np.concatenate(tiles, axis=0).astype(np.uint8, copy=False)

    n_cuboids = len(head.cuboids)
    if n_cuboids == 0:
        # No connected component produced usable cuboid extents. Report the
        # model here so callers can diagnose an unsuitable mesh or degenerate
        # geometry before normalization tries to reduce an empty array.
        raise ValueError(
            f"mesh produced 0 cuboids (mesh likely rigged / non-Blockbench "
            f"style — try a different .b3d or add support in "
            f"load_luanti_mob_model)"
        )
    centers = np.zeros((n_cuboids, 3), dtype=np.float32)
    half_extents = np.zeros((n_cuboids, 3), dtype=np.float32)
    face_uv = np.zeros((n_cuboids, 6, 4), dtype=np.float32)
    face_valid = np.zeros((n_cuboids, 6), dtype=np.uint8)
    names: list[str] = []

    for ci, cuboid in enumerate(head.cuboids):
        centers[ci] = cuboid.center
        half_extents[ci] = cuboid.half_extents
        names.append(cuboid.name)
        for fi, face_name in enumerate(FACE_ORDER):
            rect = cuboid.face_uv_rects.get(face_name)
            if rect is None:
                continue
            # Clamp UV rects to [0, 1] — Luanti assets sometimes have
            # vertex UVs fractionally outside the sheet due to float
            # rounding; clamping keeps atlas sampling in-bounds.
            u0, v0, u1, v1 = rect
            face_uv[ci, fi, 0] = float(max(0.0, min(1.0, u0)))
            face_uv[ci, fi, 1] = float(max(0.0, min(1.0, v0)))
            face_uv[ci, fi, 2] = float(max(0.0, min(1.0, u1)))
            face_uv[ci, fi, 3] = float(max(0.0, min(1.0, v1)))
            face_valid[ci, fi] = 1

    # Bounding sphere squared radius: worst-case distance from mob origin
    # to any corner of any cuboid.  For each cuboid the outermost corner
    # is at |center| + half_extents (componentwise).
    abs_center = np.abs(centers)
    outer = abs_center + half_extents
    bounding_radius = float((outer * outer).sum(axis=1).max())
    # 5% margin against floating-point slop.
    bounding_radius_sq = bounding_radius * 1.05

    return MobAtlasBuild(
        atlas_rgba=np.ascontiguousarray(atlas_rgba),
        num_variants=num_variants,
        tile_size=int(tile_size),
        cuboid_centers=centers,
        cuboid_half_extents=half_extents,
        cuboid_face_uv=face_uv,
        cuboid_face_valid=face_valid,
        bounding_radius_sq=bounding_radius_sq,
        cuboid_names=tuple(names),
    )


__all__ = [
    "FACE_ORDER",
    "LuantiMobModel",
    "MobAtlasBuild",
    "MobCuboid",
    "build_mob_atlas",
    "load_luanti_mob_model",
]
