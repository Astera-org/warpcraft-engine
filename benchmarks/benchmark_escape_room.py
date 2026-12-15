#!/usr/bin/env python3
from __future__ import annotations

# Escape-room throughput benchmark.
#
# File map:
#   build many escape-room worlds -> drive random-walk workload -> time step/render
#
# Exercises movement, look, and interaction (25% break-block) to measure
# realistic throughput rather than idle-agent overhead.
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_utils import benchmark_device_name, print_benchmark_header
from warpcraft.engine.contracts import ActionChannel, InteractAction, LocomotionAction, LookAction
from warpcraft.env.escape_room import create_escape_room
from warpcraft.utils.action_tensor_contract import clear_resets


def sync_if_needed(exec_mode: int, gpu_id: int) -> None:
    if exec_mode == 1 and torch.cuda.is_available():
        torch.cuda.synchronize(gpu_id)


def _choice_tensor(values: tuple[int, ...], *, steps: int, num_worlds: int, device: torch.device, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    value_tensor = torch.tensor(values, dtype=torch.int32, device=device)
    indices = torch.randint(
        len(values),
        (steps, num_worlds),
        generator=generator,
        dtype=torch.int64,
        device=device,
    )
    return value_tensor[indices]


def _apply_actions(action: torch.Tensor, locomotion: torch.Tensor, look: torch.Tensor, interact: torch.Tensor) -> None:
    action.zero_()
    action[:, ActionChannel.LOCOMOTION] = locomotion
    action[:, ActionChannel.LOOK] = look
    action[:, ActionChannel.INTERACT] = interact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-worlds", type=int, default=4096)
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--exec-mode", type=int, default=1, help="0=CPU, 1=CUDA")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--render-width", type=int, default=32)
    parser.add_argument("--render-height", type=int, default=32)
    parser.add_argument("--render-every", type=int, default=1)
    parser.add_argument("--rand-seed", type=int, default=123)
    args = parser.parse_args()

    environment = create_escape_room(
        num_worlds=args.num_worlds,
        auto_reset=True,
        exec_mode=args.exec_mode,
        gpu_id=args.gpu_id,
        render_width=args.render_width,
        render_height=args.render_height,
    )
    action = environment.episode.action
    clear_resets(environment.episode.reset)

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
    total_steps = args.warmup_steps + args.num_steps
    locomotion_schedule = _choice_tensor(
        locomotion_values, steps=total_steps, num_worlds=args.num_worlds,
        device=action.device, seed=args.rand_seed,
    )
    look_schedule = _choice_tensor(
        look_values, steps=total_steps, num_worlds=args.num_worlds,
        device=action.device, seed=args.rand_seed + 1,
    )
    interact_schedule = _choice_tensor(
        interact_values, steps=total_steps, num_worlds=args.num_worlds,
        device=action.device, seed=args.rand_seed + 2,
    )

    for step_idx in range(args.warmup_steps):
        _apply_actions(action, locomotion_schedule[step_idx], look_schedule[step_idx], interact_schedule[step_idx])
        environment.step()
        if args.render_every > 0:
            environment.render()

    sync_if_needed(args.exec_mode, args.gpu_id)

    t0 = time.perf_counter()
    render_calls = 0
    for timed_idx in range(args.num_steps):
        step_idx = args.warmup_steps + timed_idx
        _apply_actions(action, locomotion_schedule[step_idx], look_schedule[step_idx], interact_schedule[step_idx])
        environment.step()
        if args.render_every > 0 and (timed_idx % args.render_every) == 0:
            environment.render()
            render_calls += 1
    sync_if_needed(args.exec_mode, args.gpu_id)
    elapsed = time.perf_counter() - t0
    env_sps = (args.num_steps * args.num_worlds) / elapsed
    m_sps = env_sps / 1_000_000
    print_benchmark_header(
        "warpcraft_escape_room_benchmark",
        gpu_id=args.gpu_id,
        torch_cuda_available=int(torch.cuda.is_available()),
        cuda_device_name=benchmark_device_name(args.gpu_id),
        num_worlds=args.num_worlds,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        exec_mode=args.exec_mode,
        render_width=args.render_width,
        render_height=args.render_height,
        render_every=args.render_every,
        auto_reset=1,
        rand_seed=args.rand_seed,
        world_shape="64x64x64",
        workload="escape_room",
        action_schedule="deterministic_random_walk",
        interact_schedule="25pct_break_block",
    )
    print(f"render_calls={render_calls}")
    print(f"elapsed_s={elapsed:.6f}")
    print(f"env_steps_per_second={env_sps:.3f}")
    print(f"m_sps={m_sps:.2f}")


if __name__ == "__main__":
    main()
