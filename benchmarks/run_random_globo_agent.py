#!/usr/bin/env python3
# Random-policy agent for the Globo survival environment.
#
# File map:
#   create globo world -> write random actions each tick (move + look +
#   interact) -> report throughput, rewards, done rate, survival stats
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_utils import benchmark_device_name, benchmark_git_metadata, print_benchmark_header
from warpcraft.engine.contracts import ActionChannel, InteractAction, LocomotionAction, LookAction
from warpcraft.env.globo import GloboConfig, create_globo


def sync_if_needed(exec_mode: int, gpu_id: int) -> None:
    if exec_mode == 1 and torch.cuda.is_available():
        torch.cuda.synchronize(gpu_id)


def _write_random_actions(action_view: torch.Tensor, rng: torch.Generator) -> None:
    n = action_view.shape[0]
    action_view[:, ActionChannel.LOCOMOTION] = torch.randint(
        0, int(LocomotionAction.NUM_ACTIONS), (n,),
        generator=rng, dtype=action_view.dtype, device=action_view.device,
    )
    action_view[:, ActionChannel.LOOK] = torch.randint(
        0, int(LookAction.NUM_ACTIONS), (n,),
        generator=rng, dtype=action_view.dtype, device=action_view.device,
    )
    action_view[:, ActionChannel.INTERACT] = torch.randint(
        0, int(InteractAction.NUM_ACTIONS), (n,),
        generator=rng, dtype=action_view.dtype, device=action_view.device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a random policy against Globo and report throughput.")
    parser.add_argument("--num-worlds", type=int, default=4096)
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--exec-mode", type=int, default=1, help="0=CPU, 1=CUDA")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--rand-seed", type=int, default=42)
    parser.add_argument("--world-seed", type=int, default=17)
    parser.add_argument("--render-every", type=int, default=1)
    parser.add_argument("--render-width", type=int, default=32)
    parser.add_argument("--render-height", type=int, default=32)
    parser.add_argument("--json", action="store_true", help="emit metrics as JSON")
    parser.add_argument(
        "--world-gen-mode", type=str, default="random",
        choices=["stable_common", "stable_per_agent", "random"],
        help="Streaming world-gen seed policy (globo has no pregen modes). "
             "Default: random.",
    )
    args = parser.parse_args()

    from warpcraft.engine.worldgen_noise import WorldGenMode
    config = GloboConfig(world_seed=args.world_seed, seed_mode=WorldGenMode(args.world_gen_mode))
    environment = create_globo(
        config=config,
        num_worlds=args.num_worlds,
        auto_reset=True,
        exec_mode=args.exec_mode,
        gpu_id=args.gpu_id,
        render_width=args.render_width,
        render_height=args.render_height,
    )

    action_view = environment.episode.action
    reset_view = environment.episode.reset
    reward_view = environment.episode.reward
    done_view = environment.episode.done
    timeout_view = environment.episode.time_limit

    reset_view.zero_()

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

    # Survival stat snapshot at end of run.
    mean_health = float(environment.player.health.mean().item())
    mean_hunger = float(environment.player.hunger.mean().item())
    mean_thirst = float(environment.player.thirst.mean().item())
    mean_energy = float(environment.player.energy.mean().item())
    mean_score = float(environment.player.score.mean().item())

    env_sps = (args.num_steps * args.num_worlds) / elapsed
    metrics = {
        "num_worlds": float(args.num_worlds),
        "num_steps": float(args.num_steps),
        "render_calls": float(render_calls),
        "steps_per_second": args.num_steps / elapsed,
        "env_steps_per_second": env_sps,
        "m_sps": env_sps / 1_000_000,
        "mean_reward_per_step": reward_sum / (args.num_steps * args.num_worlds),
        "done_rate": done_sum / (args.num_steps * args.num_worlds),
        "timeout_rate": timeout_sum / (args.num_steps * args.num_worlds),
        "mean_health": mean_health,
        "mean_hunger": mean_hunger,
        "mean_thirst": mean_thirst,
        "mean_energy": mean_energy,
        "mean_score": mean_score,
    }

    if args.json:
        git_meta = benchmark_git_metadata()
        metrics.update({
            "git_commit": git_meta["git_commit"],
            "git_commit_short": git_meta["git_commit_short"],
            "git_worktree_dirty": float(git_meta["git_worktree_dirty"]),
        })
        print(json.dumps(metrics, indent=2, sort_keys=True))
        return

    print_benchmark_header(
        "warpcraft_random_globo_agent",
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
        world_shape=f"{config.world_shape[0]}x{config.world_shape[1]}x{config.world_shape[2]}",
        world_size=f"{config.world_size[0]}x{config.world_size[1]}x{config.world_size[2]}",
        workload="random_globo_agent",
    )
    for key, value in metrics.items():
        if key in {"num_worlds", "num_steps", "render_calls"}:
            print(f"{key}={int(value)}")
        else:
            print(f"{key}={value:.6f}")


if __name__ == "__main__":
    main()
