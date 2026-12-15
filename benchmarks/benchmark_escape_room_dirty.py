#!/usr/bin/env python3
from __future__ import annotations

# Escape-room mutation-mix benchmark.
#
# File map:
#   set up a visible camera angle
#   -> move every world every step
#   -> let only a fraction of worlds mutate visible voxels each step
#   -> measure env-steps/second and average worlds dirty before render
#
# This does not measure an incremental renderer by itself. It measures a mixed
# workload where all cameras move and only some worlds also mutate blocks.
import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_utils import benchmark_device_name, print_benchmark_header
from warpcraft.env.escape_room import create_escape_room
from warpcraft.utils.debug_tensor_contract import PlayerDebugField, RenderDirtyState
from warpcraft.utils.action_tensor_contract import ActionChannel, InteractAction, LocomotionAction, LookAction


def sync_if_needed(exec_mode: int, gpu_id: int) -> None:
    # Synchronize GPU work at timing boundaries.
    if exec_mode == 1 and torch.cuda.is_available():
        torch.cuda.synchronize(gpu_id)


def prepare_views(environment):
    # Collect the tensors this benchmark mutates or inspects every iteration.
    action = environment.episode.action
    reset = environment.episode.reset
    dirty = environment.episode.render_dirty
    debug = environment.player.debug
    action.zero_()
    reset.zero_()
    return action, dirty, debug


def look_down_setup(environment, action: torch.Tensor, exec_mode: int, gpu_id: int) -> None:
    # Tilt the camera down so break/place actions interact with visible blocks.
    action.zero_()
    action[:, ActionChannel.LOOK] = int(LookAction.LOOK_DOWN)
    for _ in range(9):
        environment.step()
        environment.render()
    action.zero_()
    sync_if_needed(exec_mode, gpu_id)


def apply_actions(action: torch.Tensor, dirty_worlds: int, place_phase: bool) -> None:
    # Move every world sideways, but only let the first `dirty_worlds` mutate
    # voxels so the benchmark can control how much rendering work becomes dirty.
    action.zero_()
    action[:, ActionChannel.LOCOMOTION] = int(LocomotionAction.STRAFE_RIGHT)
    if dirty_worlds > 0:
        interact = int(InteractAction.PLACE_BLOCK if place_phase else InteractAction.BREAK_BLOCK)
        action[:dirty_worlds, ActionChannel.INTERACT] = interact


def run_once(
    *,
    num_worlds: int,
    num_steps: int,
    warmup_steps: int,
    exec_mode: int,
    gpu_id: int,
    render_width: int,
    render_height: int,
    dirty_fraction: float,
) -> tuple[float, float, int]:
    # Run one benchmark sample and return:
    #
    #   env_steps_per_second, avg_dirty_worlds_before_render, moved_worlds
    environment = create_escape_room(
        num_worlds=num_worlds,
        auto_reset=True,
        exec_mode=exec_mode,
        gpu_id=gpu_id,
        render_width=render_width,
        render_height=render_height,
    )
    action, dirty, debug = prepare_views(environment)
    look_down_setup(environment, action, exec_mode, gpu_id)
    target_dirty = min(num_worlds, max(0, int(round(num_worlds * dirty_fraction))))
    action_phases = torch.empty((2, *action.shape), dtype=action.dtype, device=action.device)
    for phase in range(2):
        apply_actions(action_phases[phase], target_dirty, phase == 0)

    for step_idx in range(warmup_steps):
        action.copy_(action_phases[step_idx % 2])
        environment.step()
        environment.render()
    sync_if_needed(exec_mode, gpu_id)

    start_debug = debug.clone()
    dirty_counts = torch.zeros_like(dirty, dtype=torch.int64)
    t0 = time.perf_counter()
    for step_idx in range(num_steps):
        action.copy_(action_phases[step_idx % 2])
        environment.step()
        # RenderDirtyState is 0/1. Accumulate per world before render clears
        # the flags, then reduce once outside timing. A scalar read here
        # fences every step instead of measuring the asynchronous pipeline.
        dirty_counts.add_(dirty)
        environment.render()
    sync_if_needed(exec_mode, gpu_id)
    elapsed = time.perf_counter() - t0

    end_debug = debug.clone()
    dx = end_debug[:, PlayerDebugField.POS_X] - start_debug[:, PlayerDebugField.POS_X]
    dy = end_debug[:, PlayerDebugField.POS_Y] - start_debug[:, PlayerDebugField.POS_Y]
    displacement = torch.sqrt(dx * dx + dy * dy)
    moved_worlds = int((displacement > 0.05).sum().item())
    if moved_worlds == 0:
        raise AssertionError("benchmark workload did not move any worlds")

    avg_dirty_worlds = int(dirty_counts.sum().item()) / num_steps if num_steps > 0 else 0.0
    env_steps_per_second = (num_steps * num_worlds) / elapsed
    return env_steps_per_second, avg_dirty_worlds, moved_worlds


def main() -> None:
    # CLI benchmark entry point.
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-worlds", type=int, default=4096)
    parser.add_argument("--num-steps", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--exec-mode", type=int, default=1)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--render-width", type=int, default=32)
    parser.add_argument("--render-height", type=int, default=32)
    parser.add_argument("--measure-repeats", type=int, default=2)
    parser.add_argument("--cold-mutating-world-fraction", type=float, dest="cold_mutating_world_fraction")
    parser.add_argument("--cold-dirty-fraction", type=float, dest="cold_mutating_world_fraction", help=argparse.SUPPRESS)
    parser.add_argument("--mutating-world-fraction", type=float, action="append", dest="mutating_world_fractions")
    parser.add_argument("--dirty-fraction", type=float, action="append", dest="mutating_world_fractions", help=argparse.SUPPRESS)
    args = parser.parse_args()

    cold_mutating_world_fraction = (
        float(args.cold_mutating_world_fraction)
        if args.cold_mutating_world_fraction is not None
        else 0.01
    )
    mutating_world_fractions = tuple(args.mutating_world_fractions or (0.01, 0.10, 1.00))
    print_benchmark_header(
        "warpcraft_escape_room_mutation_mix_benchmark",
        gpu_id=args.gpu_id,
        torch_cuda_available=int(torch.cuda.is_available()),
        cuda_device_name=benchmark_device_name(args.gpu_id),
        num_worlds=args.num_worlds,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        exec_mode=args.exec_mode,
        render_width=args.render_width,
        render_height=args.render_height,
        measure_repeats=args.measure_repeats,
        cold_mutating_world_fraction=f"{cold_mutating_world_fraction:.2f}",
        mutating_world_fractions=",".join(f"{value:.2f}" for value in mutating_world_fractions),
        render_every=1,
        action_mode="strafe_right_plus_alternating_place_break",
        camera_moves_every_step=1,
        voxel_mutation_scope="first_k_worlds_only",
        window_shape="64x64x64",
        workload="escape_room",
    )

    cold_env_sps, cold_dirty, cold_moved = run_once(
        num_worlds=args.num_worlds,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        exec_mode=args.exec_mode,
        gpu_id=args.gpu_id,
        render_width=args.render_width,
        render_height=args.render_height,
        dirty_fraction=cold_mutating_world_fraction,
    )
    print(
        f"cold_run mutating_world_fraction={cold_mutating_world_fraction:.2f} "
        f"env_steps_per_second={cold_env_sps:.3f} "
        f"avg_worlds_dirty_before_render={cold_dirty:.3f} "
        f"moved_worlds={cold_moved}"
    )

    for dirty_fraction in mutating_world_fractions:
        series: list[float] = []
        dirty_series: list[float] = []
        moved_series: list[int] = []
        for _ in range(args.measure_repeats):
            env_sps, avg_dirty_worlds, moved_worlds = run_once(
                num_worlds=args.num_worlds,
                num_steps=args.num_steps,
                warmup_steps=args.warmup_steps,
                exec_mode=args.exec_mode,
                gpu_id=args.gpu_id,
                render_width=args.render_width,
                render_height=args.render_height,
                dirty_fraction=dirty_fraction,
            )
            series.append(env_sps)
            dirty_series.append(avg_dirty_worlds)
            moved_series.append(moved_worlds)
        formatted = ",".join(f"{value:.3f}" for value in series)
        print(
            f"warm_runs mutating_world_fraction={dirty_fraction:.2f} "
            f"env_steps_per_second=[{formatted}] "
            f"median_env_steps_per_second={statistics.median(series):.3f} "
            f"avg_worlds_dirty_before_render={statistics.mean(dirty_series):.3f} "
            f"moved_worlds={max(moved_series)}"
        )


if __name__ == "__main__":
    main()
