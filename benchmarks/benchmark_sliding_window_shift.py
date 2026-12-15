#!/usr/bin/env python3
from __future__ import annotations

# Sliding-window refill benchmark.
#
# File map:
#   build one large shared source world
#   -> run a dense local 64^3 window against it
#   -> compare centered stepping vs one-page x-shift every step
#   -> report cold and warm env-steps/second
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_utils import benchmark_device_name, print_benchmark_header
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.constants import BLOCK_BEDROCK, BLOCK_DIRT, BLOCK_GRASS
from warpcraft.engine.source_world import SourceWorld


ACTIVE_WORLD_SHAPE = (64, 64, 64)
NO_SHIFT_TARGET_X = 32.0
SHIFT_TARGET_X = 36.25
TARGET_Y = 32.0


def sync_if_needed(exec_mode: int, gpu_id: int) -> None:
    if exec_mode == 1 and torch.cuda.is_available():
        torch.cuda.synchronize(gpu_id)


def build_large_source_world(source_x: int) -> np.ndarray:
    world_x, world_y, world_z = ACTIVE_WORLD_SHAPE
    if source_x < world_x:
        raise ValueError(f"source_x must be >= {world_x}, got {source_x}")

    voxels = np.zeros((source_x, world_y, world_z), dtype=np.uint8)
    voxels[:, :, 0:5] = BLOCK_BEDROCK
    voxels[:, :, 5:7] = BLOCK_DIRT
    voxels[:, :, 7] = BLOCK_GRASS

    xs = np.arange(source_x, dtype=np.uint16)[:, None]
    ys = np.arange(world_y, dtype=np.uint16)[None, :]
    voxels[:, :, 8] = np.asarray((xs * 13 + ys * 7) % 250 + 1, dtype=np.uint8)
    return voxels


def run_once(
    *,
    source_world: np.ndarray,
    num_worlds: int,
    num_steps: int,
    warmup_steps: int,
    exec_mode: int,
    gpu_id: int,
    target_x: float,
) -> tuple[float, int, int]:
    environment = create_world(
        num_worlds=num_worlds,
        auto_reset=False,
        exec_mode=exec_mode,
        gpu_id=gpu_id,
        source_world=SourceWorld(voxels=source_world),
        world_shape=ACTIVE_WORLD_SHAPE,
        render_width=8,
        render_height=8,
    )
    action = environment.episode.action
    reset = environment.episode.reset
    action.zero_()
    reset.zero_()

    for _ in range(warmup_steps):
        environment.player.vel.zero_()
        environment.player.pos[:, 0].fill_(target_x)
        environment.player.pos[:, 1].fill_(TARGET_Y)
        environment.step()
    sync_if_needed(exec_mode, gpu_id)

    t0 = time.perf_counter()
    for _ in range(num_steps):
        environment.player.vel.zero_()
        environment.player.pos[:, 0].fill_(target_x)
        environment.player.pos[:, 1].fill_(TARGET_Y)
        environment.step()
    sync_if_needed(exec_mode, gpu_id)
    elapsed = time.perf_counter() - t0

    env_steps_per_second = (num_steps * num_worlds) / elapsed
    final_window_origin_x = int(environment.sliding.window_origin_x[0].item())
    final_ring_base_px = int(environment.sliding.ring_base_px[0].item())
    return env_steps_per_second, final_window_origin_x, final_ring_base_px


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-x", type=int, default=1024)
    parser.add_argument("--num-worlds", type=int, default=4096)
    parser.add_argument("--num-steps", type=int, default=256)
    parser.add_argument("--warmup-steps", type=int, default=16)
    parser.add_argument("--measure-repeats", type=int, default=2)
    parser.add_argument("--exec-mode", type=int, default=1)
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()

    source_world = build_large_source_world(args.source_x)
    print_benchmark_header(
        "warpcraft_sliding_window_shift_benchmark",
        gpu_id=args.gpu_id,
        torch_cuda_available=int(torch.cuda.is_available()),
        cuda_device_name=benchmark_device_name(args.gpu_id),
        source_world_shape=f"{source_world.shape[0]}x{source_world.shape[1]}x{source_world.shape[2]}",
        active_window_shape="64x64x64",
        num_worlds=args.num_worlds,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        measure_repeats=args.measure_repeats,
        exec_mode=args.exec_mode,
        render_every=0,
        workload="sliding_window_shift",
        no_shift_target_x=f"{NO_SHIFT_TARGET_X:.2f}",
        shift_target_x=f"{SHIFT_TARGET_X:.2f}",
    )

    for mode_name, target_x in (("no_shift", NO_SHIFT_TARGET_X), ("shift_every_step", SHIFT_TARGET_X)):
        cold_env_sps, cold_origin_x, cold_ring_base_px = run_once(
            source_world=source_world,
            num_worlds=args.num_worlds,
            num_steps=args.num_steps,
            warmup_steps=args.warmup_steps,
            exec_mode=args.exec_mode,
            gpu_id=args.gpu_id,
            target_x=target_x,
        )
        print(
            f"cold_run mode={mode_name} "
            f"env_steps_per_second={cold_env_sps:.3f} "
            f"final_window_origin_x={cold_origin_x} "
            f"final_ring_base_px={cold_ring_base_px}"
        )

        series: list[float] = []
        final_origin_x = cold_origin_x
        final_ring_base_px = cold_ring_base_px
        for _ in range(args.measure_repeats):
            env_sps, final_origin_x, final_ring_base_px = run_once(
                source_world=source_world,
                num_worlds=args.num_worlds,
                num_steps=args.num_steps,
                warmup_steps=args.warmup_steps,
                exec_mode=args.exec_mode,
                gpu_id=args.gpu_id,
                target_x=target_x,
            )
            series.append(env_sps)
        formatted = ",".join(f"{value:.3f}" for value in series)
        print(
            f"warm_runs mode={mode_name} "
            f"env_steps_per_second=[{formatted}] "
            f"median_env_steps_per_second={statistics.median(series):.3f} "
            f"final_window_origin_x={final_origin_x} "
            f"final_ring_base_px={final_ring_base_px}"
        )


if __name__ == "__main__":
    main()
