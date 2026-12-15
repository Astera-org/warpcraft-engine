# Represent authored dense terrain and its coordinate metadata on CPU.
# Runtime terrain providers decide how the active window is reconstructed.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from .constants import BLOCK_AIR, PLAYER_HEIGHT, WINDOW_PAGE_SIZE_XY, WORLD_X, WORLD_Y, WORLD_Z


DEFAULT_RUNTIME_SPAWN_Z = 9


@dataclass(frozen=True)
class SpawnPose:
    """Authored spawn in global block coordinates.

    `z` is the feet height, the same convention as `player.pos[:, 2]` and
    `set_player_position`. `yaw` is radians, 0 = facing +Y.
    """

    x: float
    y: float
    z: float
    yaw: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite([self.x, self.y, self.z, self.yaw]).all():
            raise ValueError("spawn pose must contain finite coordinates and yaw")


@dataclass(frozen=True)
class SourceWorld:
    voxels: npt.NDArray[np.uint8]                        # CPU numpy uint8
    origin_x: int = 0                                   # CPU int
    origin_y: int = 0                                   # CPU int
    origin_z: int = 0                                   # CPU int
    metadata: dict[str, Any] = field(default_factory=dict)  # CPU dict
    # An authored spawn places the initial window and directs the standard
    # reset pose. When absent, the runtime uses its spawn-search policy.
    # Environments with custom resets may choose their own spawn positions.
    spawn: SpawnPose | None = None

    def __post_init__(self) -> None:
        if self.voxels.ndim != 3 or any(size <= 0 for size in self.voxels.shape):
            raise ValueError("source voxels must have three positive dimensions")

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(v) for v in self.voxels.shape)

    def __getitem__(self, key):
        return self.voxels[key]

    def __setitem__(self, key, value) -> None:
        self.voxels[key] = value

    @property
    def origin_block_coords(self) -> tuple[int, int, int]:
        return (self.origin_x, self.origin_y, self.origin_z)

    def environment_kwargs(self) -> dict[str, object]:
        return {"source_world": self}


def find_source_spawn_z(
    voxels: np.ndarray,
    spawn_x: int,
    spawn_y: int,
    *,
    from_top: bool = False,
    collision_solid: np.ndarray | None = None,
) -> int:
    spawn_x = int(np.clip(spawn_x, 0, voxels.shape[0] - 1))
    spawn_y = int(np.clip(spawn_y, 0, voxels.shape[1] - 1))
    max_clear_z = int(np.ceil(float(PLAYER_HEIGHT) - 1.0e-4)) - 1

    z_range = range(voxels.shape[2] - 2, -1, -1) if from_top else range(0, voxels.shape[2] - 1)
    for z in z_range:
        block = int(voxels[spawn_x, spawn_y, z])
        if block == BLOCK_AIR:
            continue
        if collision_solid is not None and int(collision_solid[block]) == 0:
            continue
        above = z + 1
        top = above + max_clear_z
        if top >= voxels.shape[2]:
            continue
        if np.any(voxels[spawn_x, spawn_y, above : top + 1] != BLOCK_AIR):
            continue
        return above
    return voxels.shape[2] // 2


def _non_air_bounds(voxels: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    occupied_x = np.flatnonzero(np.any(voxels != BLOCK_AIR, axis=(1, 2)))
    occupied_y = np.flatnonzero(np.any(voxels != BLOCK_AIR, axis=(0, 2)))
    occupied_z = np.flatnonzero(np.any(voxels != BLOCK_AIR, axis=(0, 1)))
    if occupied_x.size == 0 or occupied_y.size == 0 or occupied_z.size == 0:
        return None
    mins = np.array([occupied_x[0], occupied_y[0], occupied_z[0]], dtype=np.int64)
    maxs = np.array([occupied_x[-1], occupied_y[-1], occupied_z[-1]], dtype=np.int64)
    return mins, maxs


def default_runtime_center_block_coords(
    source_world: SourceWorld,
    *,
    target_shape: tuple[int, int, int] = (WORLD_X, WORLD_Y, WORLD_Z),
    runtime_spawn_z: int = DEFAULT_RUNTIME_SPAWN_Z,
) -> tuple[int, int, int]:
    src = np.asarray(source_world.voxels, dtype=np.uint8, order="C")
    src_origin = np.array(source_world.origin_block_coords, dtype=np.int64)
    dst_shape = np.array(target_shape, dtype=np.int64)

    bounds = _non_air_bounds(src)
    if source_world.spawn is not None:
        spawn = source_world.spawn
        center_xy = np.floor(np.asarray([spawn.x, spawn.y]) - src_origin[:2]).astype(np.int64)
    elif bounds is None:
        center_xy = np.array(src.shape[:2], dtype=np.int64) // 2
    else:
        mins, maxs = bounds
        center_xy = (mins[:2] + maxs[:2]) // 2

    spawn_z_local = (int(np.floor(source_world.spawn.z - src_origin[2]))
                     if source_world.spawn is not None
                     else find_source_spawn_z(src, int(center_xy[0]), int(center_xy[1])))
    desired_start_z = max(0, spawn_z_local - int(runtime_spawn_z))
    max_start_z = max(0, src.shape[2] - int(dst_shape[2]))
    start_z = min(desired_start_z, max_start_z)
    center_z = start_z + int(dst_shape[2] // 2)

    center_local = np.array([int(center_xy[0]), int(center_xy[1]), int(center_z)], dtype=np.int64)
    return tuple((src_origin + center_local).tolist())


def fit_source_world_to_runtime_window(
    source_world: SourceWorld,
    *,
    target_shape: tuple[int, int, int] = (WORLD_X, WORLD_Y, WORLD_Z),
    center_block_coords: tuple[int, int, int] | None = None,
) -> SourceWorld:
    src = np.asarray(source_world.voxels, dtype=np.uint8, order="C")
    if tuple(src.shape) == tuple(target_shape):
        return source_world

    src_origin = np.array(source_world.origin_block_coords, dtype=np.int64)
    src_shape = np.array(src.shape, dtype=np.int64)
    dst_shape = np.array(target_shape, dtype=np.int64)

    if center_block_coords is None:
        center_block_coords = default_runtime_center_block_coords(
            source_world,
            target_shape=target_shape,
        )
    center = np.array(center_block_coords, dtype=np.int64)
    center_local = center - src_origin

    src_start = center_local - dst_shape // 2
    src_start = np.minimum(np.maximum(src_start, 0), np.maximum(src_shape - dst_shape, 0))
    src_end = np.minimum(src_start + dst_shape, src_shape)

    dst = np.zeros(tuple(dst_shape.tolist()), dtype=np.uint8)
    copy_shape = src_end - src_start
    dst_start = np.maximum((dst_shape - copy_shape) // 2, 0)
    dst_end = dst_start + copy_shape

    dst[
        dst_start[0]:dst_end[0],
        dst_start[1]:dst_end[1],
        dst_start[2]:dst_end[2],
    ] = src[
        src_start[0]:src_end[0],
        src_start[1]:src_end[1],
        src_start[2]:src_end[2],
    ]

    metadata = dict(source_world.metadata)
    metadata["runtime_window_shape"] = list(target_shape)
    metadata["runtime_window_source_start"] = src_start.tolist()
    metadata["runtime_window_source_end"] = src_end.tolist()
    metadata["runtime_window_center_block_coords"] = list(center_block_coords)
    metadata["runtime_window_pad_start"] = dst_start.tolist()

    new_origin = src_origin + src_start - dst_start
    return SourceWorld(
        voxels=dst,
        origin_x=int(new_origin[0]),
        origin_y=int(new_origin[1]),
        origin_z=int(new_origin[2]),
        metadata=metadata,
        spawn=source_world.spawn,
    )


def compute_runtime_window_layout(
    source_world: SourceWorld,
    *,
    requested_window_shape: tuple[int, int, int],
    spawn_from_top: bool = False,
    spawn_z_offset: int = DEFAULT_RUNTIME_SPAWN_Z,
    spawn_source_xy: tuple[int, int] | None = None,
    collision_solid: np.ndarray | None = None,
) -> tuple[tuple[int, int, int], int, int, int, int]:
    source_x, source_y, source_z = (int(v) for v in source_world.voxels.shape)
    requested_x, requested_y, requested_z = (int(v) for v in requested_window_shape)

    if source_x <= requested_x and source_y <= requested_y and source_z <= requested_z:
        return (
            (source_x, source_y, source_z),
            int(source_world.origin_x),
            int(source_world.origin_y),
            0,
            0,
        )

    needs_x_sliding = source_x > requested_x
    needs_y_sliding = source_y > requested_y
    if (needs_x_sliding and requested_x % WINDOW_PAGE_SIZE_XY != 0) or (
        needs_y_sliding and requested_y % WINDOW_PAGE_SIZE_XY != 0
    ):
        raise ValueError(
            f"sliding windows require x/y extents divisible by {WINDOW_PAGE_SIZE_XY}, "
            f"got world_shape={requested_window_shape}"
        )

    # The initial window is placed around the spawn: the authored one when the
    # world names it, otherwise the env's hint or the source centre with a
    # floor search for z.
    spawn = source_world.spawn
    if spawn is not None:
        spawn_source_x = int(np.clip(int(np.floor(spawn.x)) - source_world.origin_x, 0, source_x - 1))
        spawn_source_y = int(np.clip(int(np.floor(spawn.y)) - source_world.origin_y, 0, source_y - 1))
        spawn_source_z = int(np.floor(spawn.z)) - source_world.origin_z
    else:
        if spawn_source_xy is not None:
            spawn_source_x = int(np.clip(spawn_source_xy[0], 0, source_x - 1))
            spawn_source_y = int(np.clip(spawn_source_xy[1], 0, source_y - 1))
        else:
            spawn_source_x = source_x // 2
            spawn_source_y = source_y // 2
        spawn_source_z = find_source_spawn_z(
            source_world.voxels,
            spawn_source_x,
            spawn_source_y,
            from_top=spawn_from_top,
            collision_solid=collision_solid,
        )
    max_source_window_z_start = max(0, source_z - requested_z)
    source_window_z_start = int(
        min(max(0, spawn_source_z - spawn_z_offset), max_source_window_z_start)
    )

    # A sliding axis centres on the spawn and stays inside the source, the
    # same rule `set_player_position` uses when it recenters a window. An axis
    # that does not slide never moves, so its window keeps the fixed placement
    # around the source centre whatever the spawn.
    if needs_x_sliding:
        start_x = int(np.clip(spawn_source_x - requested_x // 2, 0, source_x - requested_x))
    else:
        start_x = source_x // 2 - requested_x // 2
    if needs_y_sliding:
        start_y = int(np.clip(spawn_source_y - requested_y // 2, 0, source_y - requested_y))
    else:
        start_y = source_y // 2 - requested_y // 2

    return (
        (requested_x, requested_y, requested_z),
        int(source_world.origin_x + start_x),
        int(source_world.origin_y + start_y),
        source_window_z_start,
        int(1 if needs_x_sliding or needs_y_sliding else 0),
    )


def extract_initial_runtime_window(
    source_world: SourceWorld,
    *,
    requested_window_shape: tuple[int, int, int],
) -> tuple[np.ndarray, tuple[int, int, int], int, int, int]:
    active_window_shape, initial_window_origin_x, initial_window_origin_y, source_window_z_start, _ = (
        compute_runtime_window_layout(
            source_world,
            requested_window_shape=requested_window_shape,
        )
    )
    source_x0 = int(initial_window_origin_x - source_world.origin_x)
    source_y0 = int(initial_window_origin_y - source_world.origin_y)
    source_z0 = int(source_window_z_start)
    # A window can be larger than the source along an axis that does not
    # slide (its start is then negative) while another axis slides. The
    # runtime fills what the source does not cover with air; so does this
    # copy, instead of slicing from a negative start.
    window_start = (source_x0, source_y0, source_z0)
    active_voxels = np.zeros(active_window_shape, dtype=np.uint8)
    source_lo = [max(0, start) for start in window_start]
    source_hi = [
        min(int(source_world.voxels.shape[axis]), window_start[axis] + int(active_window_shape[axis]))
        for axis in range(3)
    ]
    if all(lo < hi for lo, hi in zip(source_lo, source_hi)):
        active_voxels[
            source_lo[0] - source_x0 : source_hi[0] - source_x0,
            source_lo[1] - source_y0 : source_hi[1] - source_y0,
            source_lo[2] - source_z0 : source_hi[2] - source_z0,
        ] = source_world.voxels[
            source_lo[0] : source_hi[0],
            source_lo[1] : source_hi[1],
            source_lo[2] : source_hi[2],
        ]
    return active_voxels, active_window_shape, source_x0, source_y0, source_z0


__all__ = [
    "SourceWorld",
    "SpawnPose",
    "compute_runtime_window_layout",
    "default_runtime_center_block_coords",
    "extract_initial_runtime_window",
    "find_source_spawn_z",
    "fit_source_world_to_runtime_window",
]
