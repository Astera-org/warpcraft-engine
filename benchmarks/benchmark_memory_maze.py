#!/usr/bin/env python3
from __future__ import annotations

# Memory Maze movement benchmark.
#
# File map:
#   create many Memory Maze worlds
#   -> drive them with a simple anti-stall controller
#   -> render every step
#   -> report throughput plus actual movement/yaw evidence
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
from warpcraft.engine.contracts import ActionChannel, LocomotionAction, LookAction
from warpcraft.env.memory_maze import create_memory_maze
from warpcraft.utils.debug_tensor_contract import PlayerDebugField
from warpcraft.utils.action_tensor_contract import clear_actions, clear_resets


def sync_if_needed(exec_mode: int, gpu_id: int) -> None:
    if exec_mode == 1 and torch.cuda.is_available():
        torch.cuda.synchronize(gpu_id)


def angle_delta_tensor(current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    tau = 2.0 * torch.pi
    return torch.remainder(current - previous + torch.pi, tau) - torch.pi


def write_batched_memory_maze_actions(
    action_tensor: torch.Tensor,
    *,
    step_idx: int,
    stalled_steps: torch.Tensor,
    world_indices: torch.Tensor,
) -> None:
    action_tensor.zero_()
    turn_mask = stalled_steps >= 3
    left_turn_mask = turn_mask & (((step_idx // 3 + world_indices) & 1) == 0)
    right_turn_mask = turn_mask & ~left_turn_mask

    phase = step_idx % 24
    if phase in (6, 18):
        action_tensor[:, ActionChannel.LOCOMOTION] = int(LocomotionAction.FORWARD)
        action_tensor[:, ActionChannel.LOOK] = int(LookAction.LOOK_LEFT)
    elif phase == 12:
        action_tensor[:, ActionChannel.LOCOMOTION] = int(LocomotionAction.FORWARD)
        action_tensor[:, ActionChannel.LOOK] = int(LookAction.LOOK_RIGHT)
    else:
        action_tensor[:, ActionChannel.LOCOMOTION] = int(LocomotionAction.FORWARD)

    action_tensor[left_turn_mask, ActionChannel.LOCOMOTION] = int(LocomotionAction.NOOP)
    action_tensor[left_turn_mask, ActionChannel.LOOK] = int(LookAction.LOOK_LEFT)
    action_tensor[right_turn_mask, ActionChannel.LOCOMOTION] = int(LocomotionAction.NOOP)
    action_tensor[right_turn_mask, ActionChannel.LOOK] = int(LookAction.LOOK_RIGHT)


def format_metric(value: float) -> str:
    if abs(value) >= 1000.0:
        return f"{value:,.0f}"
    return f"{value:.2f}"


def run_once(
    *,
    maze_size: int,
    num_worlds: int,
    num_steps: int,
    warmup_steps: int,
    exec_mode: int,
    gpu_id: int,
    render_width: int,
    render_height: int,
    rand_seed: int,
) -> dict[str, float]:
    environment = create_memory_maze(
        maze_size=maze_size,
        num_worlds=num_worlds,
        auto_reset=False,
        exec_mode=exec_mode,
        gpu_id=gpu_id,
        rand_seed=rand_seed,
        render_width=render_width,
        render_height=render_height,
    )
    action = environment.episode.action
    reset = environment.episode.reset
    debug = environment.player.debug
    reward = environment.episode.reward
    clear_actions(action)
    clear_resets(reset)
    world_indices = torch.arange(environment.num_worlds, device=environment.torch_device, dtype=torch.int32)

    stalled_steps = torch.zeros((environment.num_worlds,), dtype=torch.int32, device=environment.torch_device)
    prev_pos = environment.player.pos[:, :2].clone()
    prev_yaw = environment.player.yaw.clone()

    for step_idx in range(warmup_steps):
        write_batched_memory_maze_actions(
            action,
            step_idx=step_idx,
            stalled_steps=stalled_steps,
            world_indices=world_indices,
        )
        environment.step()
        environment.render()
        curr_pos = environment.player.pos[:, :2]
        moved = torch.linalg.norm(curr_pos - prev_pos, dim=1)
        stalled_steps = torch.where(moved < 1e-3, stalled_steps + 1, torch.zeros_like(stalled_steps))
        prev_pos = curr_pos.clone()
        prev_yaw = environment.player.yaw.clone()
    sync_if_needed(exec_mode, gpu_id)

    start_debug = debug.clone()
    total_path = torch.zeros((environment.num_worlds,), dtype=torch.float32, device=environment.torch_device)
    total_yaw_change = torch.zeros((environment.num_worlds,), dtype=torch.float32, device=environment.torch_device)
    reward_sum = torch.zeros((environment.num_worlds,), dtype=torch.float32, device=environment.torch_device)

    t0 = time.perf_counter()
    for step_idx in range(num_steps):
        write_batched_memory_maze_actions(
            action,
            step_idx=step_idx + warmup_steps,
            stalled_steps=stalled_steps,
            world_indices=world_indices,
        )
        environment.step()
        environment.render()

        curr_pos = environment.player.pos[:, :2]
        curr_yaw = environment.player.yaw.clone()
        moved = torch.linalg.norm(curr_pos - prev_pos, dim=1)
        total_path += moved
        total_yaw_change += angle_delta_tensor(curr_yaw, prev_yaw).abs()
        reward_sum += reward
        stalled_steps = torch.where(moved < 1e-3, stalled_steps + 1, torch.zeros_like(stalled_steps))
        prev_pos = curr_pos.clone()
        prev_yaw = curr_yaw
    sync_if_needed(exec_mode, gpu_id)
    elapsed = time.perf_counter() - t0

    end_debug = debug.clone()
    dx = end_debug[:, PlayerDebugField.POS_X] - start_debug[:, PlayerDebugField.POS_X]
    dy = end_debug[:, PlayerDebugField.POS_Y] - start_debug[:, PlayerDebugField.POS_Y]
    net_displacement = torch.sqrt(dx * dx + dy * dy)
    moved_worlds = int((total_path > 0.25).sum().item())
    turning_worlds = int((total_yaw_change > 0.10).sum().item())
    if moved_worlds == 0:
        raise AssertionError("benchmark workload barely moved: moved_worlds=0")
    if turning_worlds == 0:
        raise AssertionError("benchmark workload barely turned: turning_worlds=0")

    return {
        "env_steps_per_second": (num_steps * environment.num_worlds) / elapsed,
        "frames_per_second": (num_steps * environment.num_worlds) / elapsed,
        "mean_path_length_xy": float(total_path.mean().item()),
        "mean_net_displacement_xy": float(net_displacement.mean().item()),
        "mean_total_yaw_change_rad": float(total_yaw_change.mean().item()),
        "moved_worlds": float(moved_worlds),
        "turning_worlds": float(turning_worlds),
        "reward_sum": float(reward_sum.sum().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maze-size", type=int, default=9)
    parser.add_argument("--num-worlds", type=int, default=1024)
    parser.add_argument("--num-steps", type=int, default=1024)
    parser.add_argument("--warmup-steps", type=int, default=64)
    parser.add_argument("--exec-mode", type=int, default=1)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--render-width", type=int, default=128)
    parser.add_argument("--render-height", type=int, default=128)
    parser.add_argument("--measure-repeats", type=int, default=3)
    parser.add_argument("--rand-seed", type=int, default=42)
    args = parser.parse_args()

    print_benchmark_header(
        "warpcraft_memory_maze_benchmark",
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
        render_width=args.render_width,
        render_height=args.render_height,
        render_every=1,
        action_mode="anti_stall_forward_turn",
        window_shape="64x64x64",
        workload="memory_maze",
    )

    results: list[dict[str, float]] = []
    for repeat_idx in range(args.measure_repeats):
        results.append(
            run_once(
                maze_size=args.maze_size,
                num_worlds=args.num_worlds,
                num_steps=args.num_steps,
                warmup_steps=args.warmup_steps,
                exec_mode=args.exec_mode,
                gpu_id=args.gpu_id,
                render_width=args.render_width,
                render_height=args.render_height,
                rand_seed=args.rand_seed + repeat_idx,
            )
        )

    for key in (
        "env_steps_per_second",
        "frames_per_second",
        "mean_path_length_xy",
        "mean_net_displacement_xy",
        "mean_total_yaw_change_rad",
        "moved_worlds",
        "turning_worlds",
        "reward_sum",
    ):
        series = [result[key] for result in results]
        formatted = ",".join(format_metric(value) for value in series)
        print(f"{key}=[{formatted}] median_{key}={format_metric(statistics.median(series))}")


if __name__ == "__main__":
    main()
