#!/usr/bin/env python3
from __future__ import annotations

# Globo throughput benchmark.
#
# Measures step + render throughput for the Globo survival arena with the
# day/night cycle active. The default configuration (4096 worlds, 32x32
# render, render_every=1) matches the size used by `make benchmark`, so
# numbers from this lane and that target are directly comparable.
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
from warpcraft.env.globo import GloboConfig, create_globo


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


def run_benchmark(
    *,
    num_worlds: int,
    num_steps: int,
    warmup_steps: int,
    exec_mode: int,
    gpu_id: int,
    rand_seed: int,
    world_seed: int,
    render_width: int,
    render_height: int,
    render_every: int,
    day_length_seconds: float,
    day_night_render_interval: int,
) -> dict[str, float]:
    config = GloboConfig(
        world_seed=world_seed,
        day_length_seconds=day_length_seconds,
        day_night_render_interval=day_night_render_interval,
    )
    environment = create_globo(
        config=config,
        num_worlds=num_worlds,
        auto_reset=True,
        exec_mode=exec_mode,
        gpu_id=gpu_id,
        render_width=render_width,
        render_height=render_height,
    )
    action = environment.episode.action
    reset = environment.episode.reset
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
        _apply_actions(
            action,
            locomotion_schedule[step_idx],
            look_schedule[step_idx],
            interact_schedule[step_idx],
        )
        environment.step()
        if render_every > 0:
            environment.render()

    sync_if_needed(exec_mode, gpu_id)

    t0 = time.perf_counter()
    render_calls = 0
    for timed_idx in range(num_steps):
        step_idx = warmup_steps + timed_idx
        _apply_actions(
            action,
            locomotion_schedule[step_idx],
            look_schedule[step_idx],
            interact_schedule[step_idx],
        )
        environment.step()
        if render_every > 0 and (timed_idx % render_every) == 0:
            environment.render()
            render_calls += 1
    sync_if_needed(exec_mode, gpu_id)
    elapsed = time.perf_counter() - t0
    env_sps = (num_steps * num_worlds) / elapsed
    return {
        "elapsed_s": elapsed,
        "env_steps_per_second": env_sps,
        "m_sps": env_sps / 1_000_000,
        "render_calls": float(render_calls),
    }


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
    parser.add_argument("--world-seed", type=int, default=17)
    parser.add_argument("--day-length-seconds", type=float, default=120.0)
    parser.add_argument("--day-night-render-interval", type=int, default=4)
    args = parser.parse_args()
    result = run_benchmark(
        num_worlds=args.num_worlds,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        exec_mode=args.exec_mode,
        gpu_id=args.gpu_id,
        rand_seed=args.rand_seed,
        world_seed=args.world_seed,
        render_width=args.render_width,
        render_height=args.render_height,
        render_every=args.render_every,
        day_length_seconds=args.day_length_seconds,
        day_night_render_interval=args.day_night_render_interval,
    )
    config = GloboConfig()
    print_benchmark_header(
        "warpcraft_globo_benchmark",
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
        world_seed=args.world_seed,
        world_shape=f"{config.world_shape[0]}x{config.world_shape[1]}x{config.world_shape[2]}",
        workload="globo",
        action_schedule="deterministic_random_walk",
        interact_schedule="25pct_break_block",
        day_length_seconds=args.day_length_seconds,
        day_night_render_interval=args.day_night_render_interval,
    )
    print(f"render_calls={int(result['render_calls'])}")
    print(f"elapsed_s={result['elapsed_s']:.6f}")
    print(f"env_steps_per_second={result['env_steps_per_second']:.3f}")
    print(f"m_sps={result['m_sps']:.2f}")


if __name__ == "__main__":
    main()
