#!/usr/bin/env python3
from __future__ import annotations

# Detailed many_rooms hot-path profiler.
#
# File map:
#   create one benchmark configuration
#   drive a deterministic random-walk workload
#   time step / render / refill split points
#
# This script exists to explain where time goes, not just to print one headline
# env_steps/s number.
import argparse
import time
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_utils import benchmark_device_name, print_benchmark_header
from warpcraft.engine.contracts import ActionChannel, InteractAction, LocomotionAction, LookAction
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
from warpcraft.env.many_rooms import create_many_rooms


def _prepare_cuda_device(gpu_id: int) -> None:
    # Torch events record against the current CUDA device. Bind that device
    # explicitly so event timing matches the environment tensors and Warp kernels.
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)


def _sync(gpu_id: int) -> None:
    # Benchmark timings are meaningless until all queued CUDA work finishes.
    if torch.cuda.is_available():
        torch.cuda.synchronize(gpu_id)


def _choice_tensor(values: tuple[int, ...], *, steps: int, num_worlds: int, device: torch.device, seed: int) -> torch.Tensor:
    # Pre-sample one action schedule tensor so the timing loop avoids Python RNG overhead.
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    value_tensor = torch.tensor(values, dtype=torch.int32)
    indices = torch.randint(len(values), (steps, num_worlds), generator=gen, dtype=torch.int64)
    return value_tensor[indices].to(device=device, dtype=torch.int32)


def _apply_actions(action: torch.Tensor, locomotion: torch.Tensor, look: torch.Tensor, interact: torch.Tensor) -> None:
    # Materialize one pre-sampled locomotion/look/interact batch into the environment action tensor.
    action.zero_()
    action[:, ActionChannel.LOCOMOTION] = locomotion
    action[:, ActionChannel.LOOK] = look
    action[:, ActionChannel.INTERACT] = interact


def run_profile(
    *,
    num_worlds: int,
    num_steps: int,
    warmup_steps: int,
    gpu_id: int,
    rand_seed: int,
    render_width: int,
    render_height: int,
    track_shifts: bool,
    permanent_edit: bool = False,
) -> dict[str, float]:
    # Profile one benchmark configuration and return split timing metrics.
    _prepare_cuda_device(gpu_id)
    environment = create_many_rooms(
        num_worlds=num_worlds,
        auto_reset=False,
        exec_mode=1,
        gpu_id=gpu_id,
        rand_seed=rand_seed,
        render_width=render_width,
        render_height=render_height,
    )
    if permanent_edit:
        # Keep the authored corner block unchanged so the paired workload
        # measures reset replay overhead with the same scene and actions.
        environment.edit_source_voxels(
            [[environment.source_origin_x, environment.source_origin_y, environment.source_origin_z]],
            int(environment.world.source_world[0, 0, 0]),
        )
    action = environment.episode.action
    reset = environment.episode.reset
    action.zero_()
    reset.zero_()

    locomotion_values = (
        int(LocomotionAction.NOOP),
        int(LocomotionAction.FORWARD),
        int(LocomotionAction.BACKWARD),
        int(LocomotionAction.STRAFE_LEFT),
        int(LocomotionAction.STRAFE_RIGHT),
    )
    look_values = (
        int(LookAction.NOOP),
        int(LookAction.LOOK_LEFT),
        int(LookAction.LOOK_RIGHT),
    )
    interact_values = (
        int(InteractAction.NOOP),
        int(InteractAction.NOOP),
        int(InteractAction.NOOP),
        int(InteractAction.BREAK_BLOCK),
    )
    total_steps = warmup_steps + num_steps
    locomotion_schedule = _choice_tensor(
        locomotion_values,
        steps=total_steps,
        num_worlds=num_worlds,
        device=action.device,
        seed=rand_seed,
    )
    look_schedule = _choice_tensor(
        look_values,
        steps=total_steps,
        num_worlds=num_worlds,
        device=action.device,
        seed=rand_seed + 1,
    )
    interact_schedule = _choice_tensor(
        interact_values,
        steps=total_steps,
        num_worlds=num_worlds,
        device=action.device,
        seed=rand_seed + 2,
    )

    for step_idx in range(warmup_steps):
        _apply_actions(action, locomotion_schedule[step_idx], look_schedule[step_idx], interact_schedule[step_idx])
        environment.step()
        environment.render()
    _sync(gpu_id)

    action_start_events: list[torch.cuda.Event] = []
    action_end_events: list[torch.cuda.Event] = []
    step_start_events: list[torch.cuda.Event] = []
    step_end_events: list[torch.cuda.Event] = []
    render_start_events: list[torch.cuda.Event] = []
    render_end_events: list[torch.cuda.Event] = []
    cpu_action_s = 0.0
    prev_window_origin_x = None
    prev_window_origin_y = None
    if track_shifts:
        prev_window_origin_x = environment.sliding.window_origin_x.clone()
        prev_window_origin_y = environment.sliding.window_origin_y.clone()
        # Shift counts accumulate on the device and are read after the timed loop.
        shifted_world_steps = torch.zeros((), dtype=torch.int64, device=prev_window_origin_x.device)
        axis_page_shifts = torch.zeros_like(shifted_world_steps)

    t0 = time.perf_counter()
    for timed_idx in range(num_steps):
        step_idx = warmup_steps + timed_idx

        action_cpu_t0 = time.perf_counter()
        action_start = torch.cuda.Event(enable_timing=True)
        action_end = torch.cuda.Event(enable_timing=True)
        action_start.record()
        torch.cuda.nvtx.range_push("prepare_action")
        _apply_actions(action, locomotion_schedule[step_idx], look_schedule[step_idx], interact_schedule[step_idx])
        torch.cuda.nvtx.range_pop()
        action_end.record()
        cpu_action_s += time.perf_counter() - action_cpu_t0
        action_start_events.append(action_start)
        action_end_events.append(action_end)

        step_start = torch.cuda.Event(enable_timing=True)
        step_end = torch.cuda.Event(enable_timing=True)
        step_start.record()
        torch.cuda.nvtx.range_push("environment.step")
        environment.step()
        torch.cuda.nvtx.range_pop()
        step_end.record()
        step_start_events.append(step_start)
        step_end_events.append(step_end)
        if track_shifts:
            cur_window_origin_x = environment.sliding.window_origin_x
            cur_window_origin_y = environment.sliding.window_origin_y
            delta_x = (cur_window_origin_x - prev_window_origin_x).abs()
            delta_y = (cur_window_origin_y - prev_window_origin_y).abs()
            shifted_world_steps += ((delta_x != 0) | (delta_y != 0)).sum()
            # Window origins move in whole pages, so each sum divides exactly.
            axis_page_shifts += (delta_x + delta_y).sum() // WINDOW_PAGE_SIZE_XY
            prev_window_origin_x = cur_window_origin_x.clone()
            prev_window_origin_y = cur_window_origin_y.clone()

        render_start = torch.cuda.Event(enable_timing=True)
        render_end = torch.cuda.Event(enable_timing=True)
        render_start.record()
        torch.cuda.nvtx.range_push("environment.render")
        environment.render()
        torch.cuda.nvtx.range_pop()
        render_end.record()
        render_start_events.append(render_start)
        render_end_events.append(render_end)
    _sync(gpu_id)
    elapsed_s = time.perf_counter() - t0

    action_gpu_ms = sum(start.elapsed_time(end) for start, end in zip(action_start_events, action_end_events))
    step_gpu_ms = sum(start.elapsed_time(end) for start, end in zip(step_start_events, step_end_events))
    render_gpu_ms = sum(start.elapsed_time(end) for start, end in zip(render_start_events, render_end_events))
    total_gpu_ms = action_gpu_ms + step_gpu_ms + render_gpu_ms
    env_steps_per_second = (num_steps * num_worlds) / elapsed_s

    result = {
        "env_steps_per_second": env_steps_per_second,
        "elapsed_s": elapsed_s,
        "cpu_action_s": cpu_action_s,
        "action_gpu_ms": action_gpu_ms,
        "step_gpu_ms": step_gpu_ms,
        "render_gpu_ms": render_gpu_ms,
        "total_gpu_ms": total_gpu_ms,
        "avg_action_gpu_ms": action_gpu_ms / num_steps,
        "avg_step_gpu_ms": step_gpu_ms / num_steps,
        "avg_render_gpu_ms": render_gpu_ms / num_steps,
        "avg_cpu_action_ms": (cpu_action_s * 1000.0) / num_steps,
        "render_share_pct": (render_gpu_ms / total_gpu_ms) * 100.0 if total_gpu_ms > 0.0 else 0.0,
        "step_share_pct": (step_gpu_ms / total_gpu_ms) * 100.0 if total_gpu_ms > 0.0 else 0.0,
        "action_share_pct": (action_gpu_ms / total_gpu_ms) * 100.0 if total_gpu_ms > 0.0 else 0.0,
    }
    if track_shifts:
        shifted_world_steps = int(shifted_world_steps.item())
        axis_page_shifts = int(axis_page_shifts.item())
        result["shifted_world_steps"] = float(shifted_world_steps)
        result["axis_page_shifts"] = float(axis_page_shifts)
        result["mean_shifted_worlds_per_step"] = shifted_world_steps / num_steps
        result["mean_axis_page_shifts_per_step"] = axis_page_shifts / num_steps
    return result


def main() -> None:
    # CLI entry point for the detailed many_rooms profiler.
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-worlds", type=int, default=4096)
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=16)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--rand-seed", type=int, default=123)
    parser.add_argument("--render-width", type=int, default=32)
    parser.add_argument("--render-height", type=int, default=32)
    parser.add_argument("--track-shifts", action="store_true")
    parser.add_argument("--permanent-edit", action="store_true", help="Enable one permanent voxel edit to measure reset replay overhead.")
    args = parser.parse_args()

    print_benchmark_header(
        "warpcraft_many_rooms_hotpath_profile",
        gpu_id=args.gpu_id,
        torch_cuda_available=int(torch.cuda.is_available()),
        cuda_device_name=benchmark_device_name(args.gpu_id),
        num_worlds=args.num_worlds,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        rand_seed=args.rand_seed,
        render_width=args.render_width,
        render_height=args.render_height,
        workload="many_rooms_hotpath_profile",
        action_schedule="deterministic_random_walk",
        interact_schedule="25pct_break_block",
        permanent_edit=int(args.permanent_edit),
    )
    result = run_profile(
        num_worlds=args.num_worlds,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        gpu_id=args.gpu_id,
        rand_seed=args.rand_seed,
        render_width=args.render_width,
        render_height=args.render_height,
        track_shifts=args.track_shifts,
        permanent_edit=args.permanent_edit,
    )
    for key, value in result.items():
        print(f"{key}={value:.6f}")


if __name__ == "__main__":
    main()
