#!/usr/bin/env python3
from __future__ import annotations

# Many-rooms mutation-mix benchmark.
#
# File map:
#   set up a downward-looking camera angle
#   -> keep cameras stable during the timed loop
#   -> let only a fraction of worlds mutate visible voxels each step
#   -> measure env-steps/second and average worlds dirty before render
#
# This complements the canonical many_rooms hotpath benchmark. The hotpath lane
# measures movement + render over evolving worlds. This script adds a controlled
# break/place workload so many_rooms also has an explicit dirty-fraction sweep.
#
# Unlike escape_room, ordinary many_rooms movement quickly dirties every world
# through door and push-block interactions. To keep the dirty-fraction knob
# meaningful, the timed loop holds locomotion fixed and isolates dirtiness to
# explicit break/place actions on the selected subset.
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
from warpcraft.env.many_rooms import create_many_rooms
from warpcraft.utils.action_tensor_contract import ActionChannel, InteractAction, LocomotionAction, LookAction
from warpcraft.utils.debug_tensor_contract import RenderDirtyState


LOOK_DOWN_STEPS = 9


def sync_if_needed(exec_mode: int, gpu_id: int) -> None:
    # Synchronize GPU work at timing boundaries.
    if exec_mode == 1 and torch.cuda.is_available():
        torch.cuda.synchronize(gpu_id)


def prepare_views(environment):
    # Collect the tensors this benchmark mutates or inspects every iteration.
    action = environment.episode.action
    reset = environment.episode.reset
    dirty = environment.episode.render_dirty
    action.zero_()
    reset.zero_()
    return action, dirty


def look_down_setup(environment, action: torch.Tensor, exec_mode: int, gpu_id: int) -> None:
    # Tilt the camera down so alternating break/place actions hit visible floor cells.
    action.zero_()
    action[:, ActionChannel.LOOK] = int(LookAction.LOOK_DOWN)
    for _ in range(LOOK_DOWN_STEPS):
        environment.step()
        environment.render()
    action.zero_()
    sync_if_needed(exec_mode, gpu_id)


def apply_actions(action: torch.Tensor, dirty_worlds: int, place_phase: bool) -> None:
    # Keep locomotion fixed during the timed loop and only let the first
    # `dirty_worlds` mutate voxels so the benchmark can control dirty rendering
    # work directly.
    action.zero_()
    action[:, ActionChannel.LOCOMOTION] = int(LocomotionAction.NOOP)
    if dirty_worlds > 0:
        interact = int(InteractAction.PLACE_BLOCK if place_phase else InteractAction.BREAK_BLOCK)
        action[:dirty_worlds, ActionChannel.INTERACT] = interact


def dirty_world_count(dirty: torch.Tensor) -> torch.Tensor:
    # Count how many worlds are marked as needing a fresh render. The count
    # stays on the device so the timed loop never waits for the GPU.
    return (dirty != int(RenderDirtyState.CLEAN)).sum()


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
    rand_seed: int = 123,
) -> tuple[float, float]:
    # Run one benchmark sample and return:
    #
    #   env_steps_per_second, avg_dirty_worlds_before_render
    environment = create_many_rooms(
        num_worlds=num_worlds,
        auto_reset=True,
        exec_mode=exec_mode,
        gpu_id=gpu_id,
        rand_seed=rand_seed,
        render_width=render_width,
        render_height=render_height,
    )
    action, dirty = prepare_views(environment)
    look_down_setup(environment, action, exec_mode, gpu_id)
    target_dirty = min(num_worlds, max(0, int(round(num_worlds * dirty_fraction))))

    for step_idx in range(warmup_steps):
        apply_actions(action, target_dirty, (step_idx % 2) == 0)
        environment.step()
        environment.render()
    sync_if_needed(exec_mode, gpu_id)

    dirty_total = torch.zeros((), dtype=torch.int64, device=dirty.device)
    t0 = time.perf_counter()
    for step_idx in range(num_steps):
        # Continue the global place/break alternation across warmup and timed
        # steps so the workload keeps mutating the same visible cells instead of
        # repeating PLACE into an already occupied voxel after warmup.
        apply_actions(action, target_dirty, ((warmup_steps + step_idx) % 2) == 0)
        environment.step()
        dirty_total += dirty_world_count(dirty)
        environment.render()
    sync_if_needed(exec_mode, gpu_id)
    elapsed = time.perf_counter() - t0

    avg_dirty_worlds = int(dirty_total.item()) / num_steps if num_steps > 0 else 0.0
    if target_dirty > 0 and avg_dirty_worlds <= 0.0:
        raise AssertionError("benchmark workload did not dirty any worlds")

    env_steps_per_second = (num_steps * num_worlds) / elapsed
    return env_steps_per_second, avg_dirty_worlds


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
    parser.add_argument("--rand-seed", type=int, default=123)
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
        "warpcraft_many_rooms_mutation_mix_benchmark",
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
        rand_seed=args.rand_seed,
        cold_mutating_world_fraction=f"{cold_mutating_world_fraction:.2f}",
        mutating_world_fractions=",".join(f"{value:.2f}" for value in mutating_world_fractions),
        render_every=1,
        action_mode="alternating_place_break_dirty_subset",
        camera_setup=f"{LOOK_DOWN_STEPS}x_look_down_warmup",
        camera_moves_every_step=0,
        voxel_mutation_scope="first_k_worlds_only",
        window_shape="64x64x64",
        workload="many_rooms",
    )

    cold_env_sps, cold_dirty = run_once(
        num_worlds=args.num_worlds,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        exec_mode=args.exec_mode,
        gpu_id=args.gpu_id,
        render_width=args.render_width,
        render_height=args.render_height,
        dirty_fraction=cold_mutating_world_fraction,
        rand_seed=args.rand_seed,
    )
    print(
        f"cold_run mutating_world_fraction={cold_mutating_world_fraction:.2f} "
        f"env_steps_per_second={cold_env_sps:.3f} "
        f"avg_worlds_dirty_before_render={cold_dirty:.3f}"
    )

    for dirty_fraction in mutating_world_fractions:
        series: list[float] = []
        dirty_series: list[float] = []
        for repeat_idx in range(args.measure_repeats):
            env_sps, avg_dirty_worlds = run_once(
                num_worlds=args.num_worlds,
                num_steps=args.num_steps,
                warmup_steps=args.warmup_steps,
                exec_mode=args.exec_mode,
                gpu_id=args.gpu_id,
                render_width=args.render_width,
                render_height=args.render_height,
                dirty_fraction=dirty_fraction,
                rand_seed=args.rand_seed + repeat_idx,
            )
            series.append(env_sps)
            dirty_series.append(avg_dirty_worlds)
        formatted = ",".join(f"{value:.3f}" for value in series)
        print(
            f"warm_runs mutating_world_fraction={dirty_fraction:.2f} "
            f"env_steps_per_second=[{formatted}] "
            f"median_env_steps_per_second={statistics.median(series):.3f} "
            f"avg_worlds_dirty_before_render={statistics.mean(dirty_series):.3f}"
        )


if __name__ == "__main__":
    main()
