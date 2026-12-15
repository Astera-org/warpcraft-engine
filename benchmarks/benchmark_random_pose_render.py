#!/usr/bin/env python3
from __future__ import annotations

# Random-pose render benchmark.
#
# File map:
#   find playable cells -> sample many camera poses -> time repeated renders
#
# This isolates renderer throughput from gameplay stepping.
import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_utils import benchmark_device_name, print_benchmark_header
from warpcraft.engine.constants import CAMERA_PITCH_MAX
from warpcraft.env.escape_room import build_escape_room_spec, create_escape_room, default_escape_room_layout


@dataclass(frozen=True)
class RenderBenchmarkResult:
    renders_s: float
    rays_s: float
    avg_render_ms: float
    mean_finite_depth: float
    p90_finite_depth: float
    max_finite_depth: float


def authored_room_cells(
    *,
    world_shape: tuple[int, int, int],
    wall_thickness: int,
    separator_thickness: int | None,
) -> list[tuple[int, int]]:
    # Sample directly from the authored room plan instead of reverse-engineering
    # connected components from stamped voxels.
    layout = default_escape_room_layout(
        world_shape=world_shape,
        wall_thickness=wall_thickness,
        separator_thickness=separator_thickness,
    )
    room_x_min = wall_thickness
    room_x_max = world_shape[0] - wall_thickness
    room_cells: list[tuple[int, int]] = []
    for room_y_min, room_y_max in layout.chamber_y:
        for x in range(room_x_min, room_x_max):
            for y in range(room_y_min, room_y_max):
                room_cells.append((x, y))
    if len(room_cells) < 3:
        raise RuntimeError(f"expected at least 3 interior rooms, found {len(room_cells)} cells")
    return room_cells


def sample_pitches(rng: np.random.Generator, pitch_mode: str, count: int) -> np.ndarray:
    # Generate pitch angles with a chosen distribution so the benchmark can test
    # flat, tilted, or random camera directions.
    pitch_limit = math.radians(CAMERA_PITCH_MAX)
    if pitch_mode == "horizontal":
        return np.zeros((count,), dtype=np.float32)
    if pitch_mode == "up45":
        return np.full((count,), math.radians(45.0), dtype=np.float32)
    if pitch_mode == "random":
        z = rng.uniform(-math.sin(pitch_limit), math.sin(pitch_limit), size=count)
        return np.arcsin(z).astype(np.float32)
    raise ValueError(f"unsupported pitch mode: {pitch_mode}")


def sync_if_needed(exec_mode: int, gpu_id: int) -> None:
    # Synchronize GPU work before or after timed sections.
    if exec_mode == 1 and torch.cuda.is_available():
        torch.cuda.synchronize(gpu_id)


def default_exec_mode() -> int:
    # Prefer CUDA when both torch and Warp can use it.
    return 1 if torch.cuda.is_available() and wp.is_cuda_available() else 0


def assign_random_room_poses(
    environment,
    room_cells: list[tuple[int, int]],
    pitch_mode: str,
    seed: int,
) -> None:
    # Write a batch of randomized camera poses directly into the environment tensors so
    # each world renders from a different part of the puzzle.
    rng = np.random.default_rng(seed)
    cells = np.asarray(room_cells, dtype=np.int32)
    sample_idx = rng.integers(0, len(cells), size=environment.num_worlds)
    picked = cells[sample_idx]
    x = picked[:, 0].astype(np.float32) + 0.5
    y = picked[:, 1].astype(np.float32) + 0.5
    z = np.full((environment.num_worlds,), 8.0, dtype=np.float32)
    yaw = rng.uniform(0.0, 2.0 * math.pi, size=environment.num_worlds).astype(np.float32)
    pitch = sample_pitches(rng, pitch_mode, environment.num_worlds)

    environment.player.pos[:, 0].copy_(torch.from_numpy(x).to(environment.torch_device))
    environment.player.pos[:, 1].copy_(torch.from_numpy(y).to(environment.torch_device))
    environment.player.pos[:, 2].copy_(torch.from_numpy(z).to(environment.torch_device))
    environment.player.yaw.copy_(torch.from_numpy(yaw).to(environment.torch_device))
    environment.player.pitch.copy_(torch.from_numpy(pitch).to(environment.torch_device))


def run_single(
    *,
    environment_kwargs: dict,
    room_cells: list[tuple[int, int]],
    pitch_mode: str,
    seed: int,
    exec_mode: int,
    gpu_id: int,
    num_renders: int,
    warmup_renders: int,
) -> RenderBenchmarkResult:
    # Build one environment, scatter randomized poses, render repeatedly, then summarize
    # both throughput and depth-buffer statistics.
    environment = create_escape_room(**environment_kwargs)
    assign_random_room_poses(environment, room_cells, pitch_mode, seed)

    for _ in range(warmup_renders):
        environment.render(force=True)
    sync_if_needed(exec_mode, gpu_id)

    t0 = time.perf_counter()
    for _ in range(num_renders):
        environment.render(force=True)
    sync_if_needed(exec_mode, gpu_id)
    elapsed = time.perf_counter() - t0

    depth = environment.frame.depth.float().cpu().numpy()[..., 0]
    finite = depth[np.isfinite(depth)]
    if finite.size == 0:
        raise AssertionError("render produced no finite depth samples")

    renders_s = num_renders / elapsed
    total_rays = num_renders * environment.num_worlds * environment.render_width * environment.render_height
    rays_s = total_rays / elapsed
    avg_render_ms = 1000.0 / renders_s

    return RenderBenchmarkResult(
        renders_s=renders_s,
        rays_s=rays_s,
        avg_render_ms=avg_render_ms,
        mean_finite_depth=float(finite.mean()),
        p90_finite_depth=float(np.percentile(finite, 90.0)),
        max_finite_depth=float(finite.max()),
    )


def print_result(prefix: str, result: RenderBenchmarkResult) -> None:
    # Flat key=value output keeps the benchmark easy to parse in scripts.
    print(f"{prefix}_renders_per_second={result.renders_s:.3f}")
    print(f"{prefix}_rays_per_second={result.rays_s:.3f}")
    print(f"{prefix}_avg_render_ms={result.avg_render_ms:.6f}")
    print(f"{prefix}_mean_finite_depth={result.mean_finite_depth:.6f}")
    print(f"{prefix}_p90_finite_depth={result.p90_finite_depth:.6f}")
    print(f"{prefix}_max_finite_depth={result.max_finite_depth:.6f}")


def main() -> None:
    # CLI benchmark entry point.
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-worlds", type=int, default=4096)
    parser.add_argument("--num-renders", type=int, default=128)
    parser.add_argument("--warmup-renders", type=int, default=16)
    parser.add_argument("--exec-mode", type=int, default=None)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--rand-seed", type=int, default=42)
    parser.add_argument("--render-width", type=int, default=32)
    parser.add_argument("--render-height", type=int, default=32)
    parser.add_argument("--wall-thickness", type=int, default=1)
    parser.add_argument("--separator-thickness", type=int, default=None)
    parser.add_argument(
        "--pitch-mode",
        choices=("horizontal", "up45", "random"),
        default="random",
        help="Camera pitch distribution across sampled room poses.",
    )
    args = parser.parse_args()
    exec_mode = default_exec_mode() if args.exec_mode is None else args.exec_mode

    spec = build_escape_room_spec(
        wall_thickness=args.wall_thickness,
        separator_thickness=args.separator_thickness,
    )
    room_cells = authored_room_cells(
        world_shape=tuple(int(v) for v in spec.world.voxels.shape),
        wall_thickness=args.wall_thickness,
        separator_thickness=args.separator_thickness,
    )

    common_environment_kwargs = dict(
        gpu_id=args.gpu_id,
        num_worlds=args.num_worlds,
        rand_seed=args.rand_seed,
        auto_reset=True,
        exec_mode=exec_mode,
        render_width=args.render_width,
        render_height=args.render_height,
        wall_thickness=args.wall_thickness,
        separator_thickness=args.separator_thickness,
    )

    print_benchmark_header(
        "warpcraft_random_room_render_benchmark",
        gpu_id=args.gpu_id,
        torch_cuda_available=int(torch.cuda.is_available()),
        cuda_device_name=benchmark_device_name(args.gpu_id),
        num_worlds=args.num_worlds,
        num_renders=args.num_renders,
        warmup_renders=args.warmup_renders,
        exec_mode=exec_mode,
        rand_seed=args.rand_seed,
        render_width=args.render_width,
        render_height=args.render_height,
        wall_thickness=args.wall_thickness,
        separator_thickness=(
            args.separator_thickness if args.separator_thickness is not None else args.wall_thickness
        ),
        pitch_mode=args.pitch_mode,
        room_cells=len(room_cells),
        world_shape="64x64x64",
        workload="escape_room",
    )

    dense = run_single(
        environment_kwargs=common_environment_kwargs,
        room_cells=room_cells,
        pitch_mode=args.pitch_mode,
        seed=args.rand_seed,
        exec_mode=exec_mode,
        gpu_id=args.gpu_id,
        num_renders=args.num_renders,
        warmup_renders=args.warmup_renders,
    )
    print_result("dense", dense)


if __name__ == "__main__":
    main()
