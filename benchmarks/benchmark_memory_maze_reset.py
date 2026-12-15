#!/usr/bin/env python3
from __future__ import annotations

# Memory Maze reset-heavy benchmark.
#
# File map:
#   create many Memory Maze worlds
#   -> request reset on every world every step
#   -> measure reset-heavy env steps/s
#   -> verify episode indices advanced as expected
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_utils import benchmark_device_name, print_benchmark_header
from warpcraft.env.memory_maze import create_memory_maze
from warpcraft.utils.action_tensor_contract import clear_actions, clear_resets


def sync_if_needed(exec_mode: int, gpu_id: int) -> None:
    if exec_mode == 1 and torch.cuda.is_available():
        torch.cuda.synchronize(gpu_id)


def _maze_state(environment):
    return environment.env_state


def run_once(
    *,
    maze_size: int,
    num_worlds: int,
    num_steps: int,
    warmup_steps: int,
    exec_mode: int,
    gpu_id: int,
    rand_seed: int,
) -> dict[str, float]:
    environment = create_memory_maze(
        maze_size=maze_size,
        num_worlds=num_worlds,
        auto_reset=False,
        exec_mode=exec_mode,
        gpu_id=gpu_id,
        rand_seed=rand_seed,
        render_width=32,
        render_height=32,
    )
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    for _ in range(warmup_steps):
        reset.fill_(1)
        environment.step()
    sync_if_needed(exec_mode, gpu_id)

    before_episode_index = _maze_state(environment).episode_index.clone()
    t0 = time.perf_counter()
    for _ in range(num_steps):
        reset.fill_(1)
        environment.step()
    sync_if_needed(exec_mode, gpu_id)
    elapsed = time.perf_counter() - t0

    after_episode_index = _maze_state(environment).episode_index.clone()
    episode_delta = after_episode_index - before_episode_index
    if int((episode_delta != num_steps).sum().item()) != 0:
        raise AssertionError("reset-heavy benchmark did not advance all episode indices by num_steps")

    return {
        "env_steps_per_second": (num_steps * environment.num_worlds) / elapsed,
        "mean_episode_index_delta": float(episode_delta.to(torch.float32).mean().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maze-size", type=int, default=15)
    parser.add_argument("--num-worlds", type=int, default=4096)
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=16)
    parser.add_argument("--exec-mode", type=int, default=1)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--measure-repeats", type=int, default=3)
    parser.add_argument("--rand-seed", type=int, default=42)
    args = parser.parse_args()

    print_benchmark_header(
        "warpcraft_memory_maze_reset_benchmark",
        gpu_id=args.gpu_id,
        torch_cuda_available=int(torch.cuda.is_available()),
        cuda_device_name=benchmark_device_name(args.gpu_id),
        maze_size=args.maze_size,
        num_worlds=args.num_worlds,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        exec_mode=args.exec_mode,
        rand_seed=args.rand_seed,
        measure_repeats=args.measure_repeats,
        render_every=0,
        reset_mode="all_worlds_every_step",
        world_shape="64x64x64",
        workload="memory_maze",
    )

    for repeat_idx in range(args.measure_repeats):
        metrics = run_once(
            maze_size=args.maze_size,
            num_worlds=args.num_worlds,
            num_steps=args.num_steps,
            warmup_steps=args.warmup_steps,
            exec_mode=args.exec_mode,
            gpu_id=args.gpu_id,
            rand_seed=args.rand_seed,
        )
        metric_parts = [f"repeat={repeat_idx}"]
        for key, value in metrics.items():
            metric_parts.append(f"{key}={value:.6f}")
        print(" ".join(metric_parts))


if __name__ == "__main__":
    main()
