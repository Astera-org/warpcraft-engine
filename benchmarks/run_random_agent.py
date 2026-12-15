#!/usr/bin/env python3
from __future__ import annotations

# Random-policy throughput benchmark.
#
# File map:
#   create a plain engine world -> write random actions each tick -> report
#   throughput, rewards, done rate, and timeout rate
#
# This is a quick smoke benchmark for the generic engine without env-specific
# scripts layered on top.
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import warpcraft.engine.runtime_api as engine
from benchmarks.benchmark_utils import benchmark_device_name, benchmark_git_metadata, print_benchmark_header
from warpcraft.engine.constants import BLOCK_BEDROCK, BLOCK_DIRT, BLOCK_GRASS, WORLD_X, WORLD_Y, WORLD_Z
from warpcraft.engine.source_world import SourceWorld
from warpcraft.utils.action_tensor_contract import (
    ActionChannel,
    InteractAction,
    LocomotionAction,
    LookAction,
    clear_actions,
    clear_resets,
)


def sync_if_needed(exec_mode: int, gpu_id: int) -> None:
    # Synchronize GPU work before or after timed sections.
    if exec_mode == 1 and torch.cuda.is_available():
        torch.cuda.synchronize(gpu_id)


def _write_random_actions(action_view: torch.Tensor, rng: torch.Generator) -> None:
    # Fill every world's action row with independent random discrete actions.
    action_view[:, ActionChannel.LOCOMOTION] = torch.randint(
        0, int(LocomotionAction.NUM_ACTIONS),
        (action_view.shape[0],),
        generator=rng,
        dtype=action_view.dtype,
        device=action_view.device,
    )
    action_view[:, ActionChannel.LOOK] = torch.randint(
        0, int(LookAction.NUM_ACTIONS),
        (action_view.shape[0],),
        generator=rng,
        dtype=action_view.dtype,
        device=action_view.device,
    )
    action_view[:, ActionChannel.INTERACT] = torch.randint(
        0, int(InteractAction.NUM_ACTIONS),
        (action_view.shape[0],),
        generator=rng,
        dtype=action_view.dtype,
        device=action_view.device,
    )


def make_flat_source_world():
    voxels = np.zeros((WORLD_X, WORLD_Y, WORLD_Z), dtype=np.uint8)
    voxels[:, :, 0:5] = BLOCK_BEDROCK
    voxels[:, :, 5:8] = BLOCK_DIRT
    voxels[:, :, 8] = BLOCK_GRASS
    return SourceWorld(voxels=voxels, origin_x=0, origin_y=0, origin_z=0, metadata={})


def main() -> None:
    # CLI benchmark entry point.
    parser = argparse.ArgumentParser(
        description="Run a random policy against warpcraft-gen and report throughput.")
    parser.add_argument("--num-worlds", type=int, default=256)
    parser.add_argument("--num-steps", type=int, default=256)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--exec-mode", type=int, default=0, help="0=CPU, 1=CUDA")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--rand-seed", type=int, default=42)
    parser.add_argument("--render-every", type=int, default=0)
    parser.add_argument("--render-width", type=int, default=32)
    parser.add_argument("--render-height", type=int, default=32)
    parser.add_argument("--json", action="store_true", help="emit metrics as JSON")
    args = parser.parse_args()

    environment = engine.create_world(
        source_world=make_flat_source_world(),
        gpu_id=args.gpu_id,
        num_worlds=args.num_worlds,
        rand_seed=args.rand_seed,
        auto_reset=True,
        exec_mode=args.exec_mode,
        render_width=args.render_width,
        render_height=args.render_height,
    )

    action_view = environment.episode.action
    reset_view = environment.episode.reset
    reward_view = environment.episode.reward
    done_view = environment.episode.done
    timeout_view = environment.episode.time_limit

    clear_actions(action_view)
    clear_resets(reset_view)

    rng_device = action_view.device
    rng = torch.Generator(device=rng_device).manual_seed(args.rand_seed)

    for step_idx in range(args.warmup_steps):
        _write_random_actions(action_view, rng)
        environment.step()
        if args.render_every > 0 and (step_idx % args.render_every) == 0:
            environment.render()

    sync_if_needed(args.exec_mode, args.gpu_id)

    # Episode totals accumulate on the device and are read once after the
    # timed loop, so no step waits for the GPU.
    reward_sum = torch.zeros((), dtype=torch.float64, device=reward_view.device)
    done_sum = torch.zeros_like(reward_sum)
    timeout_sum = torch.zeros_like(reward_sum)
    render_calls = 0

    t0 = time.perf_counter()
    for step_idx in range(args.num_steps):
        _write_random_actions(action_view, rng)
        environment.step()
        if args.render_every > 0 and (step_idx % args.render_every) == 0:
            environment.render()
            render_calls += 1

        reward_sum += reward_view.sum(dtype=torch.float64)
        done_sum += done_view.sum(dtype=torch.float64)
        timeout_sum += timeout_view.sum(dtype=torch.float64)

    sync_if_needed(args.exec_mode, args.gpu_id)
    elapsed = time.perf_counter() - t0
    reward_sum, done_sum, timeout_sum = (float(total.item()) for total in (reward_sum, done_sum, timeout_sum))

    metrics = {
        "num_worlds": float(args.num_worlds),
        "num_steps": float(args.num_steps),
        "render_calls": float(render_calls),
        "steps_per_second": args.num_steps / elapsed,
        "env_steps_per_second": (args.num_steps * args.num_worlds) / elapsed,
        "mean_reward_per_step": reward_sum / (args.num_steps * args.num_worlds),
        "done_rate": done_sum / (args.num_steps * args.num_worlds),
        "timeout_rate": timeout_sum / (args.num_steps * args.num_worlds),
    }

    if args.json:
        git_meta = benchmark_git_metadata()
        metrics.update(
            {
                "git_commit": git_meta["git_commit"],
                "git_commit_short": git_meta["git_commit_short"],
                "git_worktree_dirty": float(git_meta["git_worktree_dirty"]),
            }
        )
        print(json.dumps(metrics, indent=2, sort_keys=True))
        return

    print_benchmark_header(
        "warpcraft_random_agent_benchmark",
        gpu_id=args.gpu_id,
        torch_cuda_available=int(torch.cuda.is_available()),
        cuda_device_name=benchmark_device_name(args.gpu_id),
        num_worlds=args.num_worlds,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        exec_mode=args.exec_mode,
        rand_seed=args.rand_seed,
        render_every=args.render_every,
        render_width=args.render_width,
        render_height=args.render_height,
        workload="random_agent",
    )
    for key, value in metrics.items():
        if key in {"num_worlds", "num_steps", "render_calls"}:
            print(f"{key}={int(value)}")
        else:
            print(f"{key}={value:.6f}")


if __name__ == "__main__":
    main()
