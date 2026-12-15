#!/usr/bin/env python3
# Random-policy agent for the diamond environment.
#
# File map:
#   create diamond world -> write random actions each tick (move + look +
#   interact + craft) -> report throughput, rewards, done rate, milestone stats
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
from warpcraft.env.diamond.actions import CraftAction
from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.diamond import create_diamond_env
from warpcraft.utils.action_tensor_contract import clear_actions, clear_resets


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
    action_view[:, ActionChannel.CRAFT] = torch.randint(
        0, int(CraftAction.NUM_ACTIONS), (n,),
        generator=rng, dtype=action_view.dtype, device=action_view.device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a random policy against the diamond environment and report throughput.")
    parser.add_argument("--num-worlds", type=int, default=4096)
    parser.add_argument("--num-steps", type=int, default=10000)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--exec-mode", type=int, default=0, help="0=CPU, 1=CUDA")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--rand-seed", type=int, default=42)
    parser.add_argument("--world-seed", type=int, default=42)
    parser.add_argument("--render-every", type=int, default=0)
    parser.add_argument("--render-width", type=int, default=32)
    parser.add_argument("--render-height", type=int, default=32)
    parser.add_argument(
        "--enable-cave-lighting",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Toggle the diamond cave skylight pipeline. Off by default to "
             "match the unlit headline benchmark; pass --enable-cave-lighting "
             "to measure the cave-darken render path.",
    )
    parser.add_argument("--json", action="store_true", help="emit metrics as JSON")
    parser.add_argument(
        "--minecraft-textures",
        action="store_true",
        help="Load the bundled Minecraft 1.11.2 block textures instead of the "
             "procedural defaults.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="After the timed run, profile a short loop with torch.profiler and "
             "print a per-CUDA-kernel self-time breakdown. "
             "Does not affect the reported M SPS",
    )
    parser.add_argument("--profile-steps", type=int, default=60,
                        help="Steps to profile when --profile is set")
    parser.add_argument(
        "--world-gen-mode", type=str, default="random",
        choices=[m.value for m in WorldGenMode if m is not WorldGenMode.PROVIDED],
        help="World generation mode: pregen_cpu / pregen_gpu (one shared world, "
             "copy-on-slide) or stable_common / stable_per_agent / random "
             "(on-the-fly streaming). Default: random.",
    )
    args = parser.parse_args()

    environment = create_diamond_env(
        world_seed=args.world_seed,
        world_size=(1024, 1024, 256),
        world_shape=(64, 64, 256),
        num_worlds=args.num_worlds,
        auto_reset=True,
        exec_mode=args.exec_mode,
        gpu_id=args.gpu_id,
        rand_seed=args.rand_seed,
        render_width=args.render_width,
        render_height=args.render_height,
        use_minecraft_textures=args.minecraft_textures,
        world_gen_mode=WorldGenMode(args.world_gen_mode),
        enable_cave_lighting=args.enable_cave_lighting,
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

    reward_acc = torch.zeros((), dtype=torch.float64, device=reward_view.device)
    done_acc = torch.zeros((), dtype=torch.float64, device=done_view.device)
    timeout_acc = torch.zeros((), dtype=torch.float64, device=timeout_view.device)
    render_calls = 0

    t0 = time.perf_counter()
    for step_idx in range(args.num_steps):
        _write_random_actions(action_view, rng)
        environment.step()
        if args.render_every > 0 and (step_idx % args.render_every) == 0:
            environment.render()
            render_calls += 1

        reward_acc += reward_view.sum()
        done_acc += done_view.sum()
        timeout_acc += timeout_view.sum()

    sync_if_needed(args.exec_mode, args.gpu_id)
    elapsed = time.perf_counter() - t0

    if args.profile:
        _profile_kernel_breakdown(environment, action_view, rng, args)

    reward_sum = float(reward_acc.item())
    done_sum = float(done_acc.item())
    timeout_sum = float(timeout_acc.item())

    # Milestone summary across all worlds.
    milestones = environment.milestones
    milestone_counts = [int(milestones[:, i].sum().item()) for i in range(milestones.shape[1])]
    milestone_names = [
        "log", "planks", "stick", "craft_table", "wood_pick",
        "cobble", "stone_pick", "iron_ore", "furnace",
        "iron_ingot", "iron_pick", "diamond",
    ]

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
    }
    # Report the lighting path the environment actually ran.
    metrics["enable_cave_lighting"] = float(environment.enable_cave_lighting)
    for name, count in zip(milestone_names, milestone_counts):
        metrics[f"milestone_{name}"] = float(count)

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
        "warpcraft_random_diamond_agent",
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
        world_gen_mode=args.world_gen_mode,
        workload="random_diamond_agent",
    )
    for key, value in metrics.items():
        if key in {"num_worlds", "num_steps", "render_calls", "enable_cave_lighting"} or key.startswith("milestone_"):
            print(f"{key}={int(value)}")
        else:
            print(f"{key}={value:.6f}")


def _profile_kernel_breakdown(environment, action_view, rng, args) -> None:
    import sys

    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities, record_shapes=False) as prof:
        for step_idx in range(args.profile_steps):
            _write_random_actions(action_view, rng)
            environment.step()
            if args.render_every > 0 and (step_idx % args.render_every) == 0:
                environment.render()
        sync_if_needed(args.exec_mode, args.gpu_id)

    averages = prof.key_averages()
    total_self = sum(e.self_device_time_total for e in averages) or 1.0
    ranked = sorted(averages, key=lambda e: e.self_device_time_total, reverse=True)

    print(file=sys.stderr)
    print(f"=== CUDA kernel self-time over {args.profile_steps} steps "
          f"({args.num_worlds} worlds) ===", file=sys.stderr)
    for entry in ranked[:25]:
        ms = entry.self_device_time_total / 1000.0
        if ms <= 0.0:
            continue
        pct = 100.0 * entry.self_device_time_total / total_self
        print(f"{ms:9.2f} ms  {pct:5.1f}%  {entry.key[:64]}", file=sys.stderr)
    print(f"total device self-time: {total_self / 1000.0:.1f} ms", file=sys.stderr)


if __name__ == "__main__":
    main()
