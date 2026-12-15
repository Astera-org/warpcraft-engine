#!/usr/bin/env python3
from __future__ import annotations

# Greenfield big-world render throughput benchmark.
#
# File map:
#   load an imported Minecraft source world (e.g. 17408x17408 Greenfield) ->
#   build many sliding-window runtimes over it -> drive a random-action policy
#   with a render every step -> report M SPS and the step/render split.
#
# This benchmark exists to measure the render hot path on large imported
# worlds, where most pixels miss the small active window and fall through to
# the far-render source continuation. It is the headline lane for judging
# render optimizations on big worlds. Render happens every step (no
# render_every cheating); the default comparison point is render_every=1.
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import warpcraft.engine.runtime_api as engine
from benchmarks.benchmark_utils import benchmark_device_name, print_benchmark_header
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
from warpcraft.engine.world_converters import load_warpcraft_source_world
from warpcraft.utils.action_tensor_contract import (
    ActionChannel,
    InteractAction,
    LocomotionAction,
    LookAction,
    clear_actions,
    clear_resets,
)


def _write_random_actions(action_view: torch.Tensor, rng: torch.Generator) -> None:
    # Fill every world's action row with independent random discrete actions,
    # sampled on device so no per-step host work sneaks into the timed loop.
    n = action_view.shape[0]
    action_view[:, ActionChannel.LOCOMOTION] = torch.randint(
        0, int(LocomotionAction.NUM_ACTIONS), (n,), generator=rng, dtype=action_view.dtype, device=action_view.device
    )
    action_view[:, ActionChannel.LOOK] = torch.randint(
        0, int(LookAction.NUM_ACTIONS), (n,), generator=rng, dtype=action_view.dtype, device=action_view.device
    )
    action_view[:, ActionChannel.INTERACT] = torch.randint(
        0, int(InteractAction.NUM_ACTIONS), (n,), generator=rng, dtype=action_view.dtype, device=action_view.device
    )


def build_runtime(
    *,
    world_prefix: Path,
    num_worlds: int,
    gpu_id: int,
    render_width: int,
    render_height: int,
    max_window_xy: int,
    max_episode_steps: int,
    draw_distance: int,
):
    # Build the sliding-window runtime over the full source world. The source
    # stays full-size (one shared GPU buffer); each world gets a small active
    # window that the page ring slides as the player walks the city.
    source = load_warpcraft_source_world(world_prefix, fit_runtime_window=False)
    sx, sy, sz = (int(v) for v in source.voxels.shape)

    window_x = min(sx, max_window_xy)
    window_y = min(sy, max_window_xy)
    if window_x < sx:
        window_x -= window_x % WINDOW_PAGE_SIZE_XY
    if window_y < sy:
        window_y -= window_y % WINDOW_PAGE_SIZE_XY

    environment = engine.create_world(
        source_world=source,
        exec_mode=1,
        gpu_id=gpu_id,
        num_worlds=num_worlds,
        auto_reset=True,
        render_width=render_width,
        render_height=render_height,
        world_shape=(window_x, window_y, sz),
        max_episode_steps=max_episode_steps,
    )
    # Spawn on the city surface, not in a basement: search ground from the top.
    # Every reset reads this, so set it before the surface reset below.
    environment.spawn_search_from_top = 1
    if draw_distance >= 0:
        environment.far_render_draw_distance = draw_distance
    return environment, (sx, sy, sz), (window_x, window_y, sz)


def run(
    *,
    world_prefix: Path,
    num_worlds: int,
    num_steps: int,
    warmup_steps: int,
    gpu_id: int,
    rand_seed: int,
    render_width: int,
    render_height: int,
    max_window_xy: int,
    draw_distance: int,
) -> dict[str, float]:
    torch.cuda.set_device(gpu_id)
    environment, source_shape, window_shape = build_runtime(
        world_prefix=world_prefix,
        num_worlds=num_worlds,
        gpu_id=gpu_id,
        render_width=render_width,
        render_height=render_height,
        max_window_xy=max_window_xy,
        max_episode_steps=num_steps + warmup_steps + 1,
        draw_distance=draw_distance,
    )
    action_view = environment.episode.action
    reset_view = environment.episode.reset
    clear_actions(action_view)
    clear_resets(reset_view)

    # Force one surface reset for every world before timing so the players
    # start on the city surface where the far-render path is exercised.
    reset_view[:] = 1
    environment.step()
    clear_resets(reset_view)

    rng = torch.Generator(device=action_view.device).manual_seed(rand_seed)

    for _ in range(warmup_steps):
        _write_random_actions(action_view, rng)
        environment.step()
        environment.render()
    torch.cuda.synchronize(gpu_id)

    # Each step records its own events; they are read after the one sync at
    # the end, so the timed loop never waits for the GPU.
    step_events = []
    t0 = time.perf_counter()
    for _ in range(num_steps):
        _write_random_actions(action_view, rng)
        step_start, step_end, render_end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        step_start.record()
        environment.step()
        step_end.record()
        environment.render()
        render_end.record()
        step_events.append((step_start, step_end, render_end))
    torch.cuda.synchronize(gpu_id)
    elapsed = time.perf_counter() - t0
    step_ms = sum(start.elapsed_time(end) for start, end, _ in step_events)
    render_ms = sum(end.elapsed_time(render) for _, end, render in step_events)

    env_sps = (num_steps * num_worlds) / elapsed
    total_gpu_ms = step_ms + render_ms
    return {
        "num_worlds": float(num_worlds),
        "num_steps": float(num_steps),
        "source_x": float(source_shape[0]),
        "source_y": float(source_shape[1]),
        "source_z": float(source_shape[2]),
        "window_x": float(window_shape[0]),
        "window_y": float(window_shape[1]),
        "window_z": float(window_shape[2]),
        "elapsed_s": elapsed,
        "env_steps_per_second": env_sps,
        "m_sps": env_sps / 1.0e6,
        "avg_step_gpu_ms": step_ms / num_steps,
        "avg_render_gpu_ms": render_ms / num_steps,
        "render_share_pct": (render_ms / total_gpu_ms) * 100.0 if total_gpu_ms > 0.0 else 0.0,
        "draw_distance": float(draw_distance),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Greenfield big-world render throughput benchmark.")
    parser.add_argument("world_prefix", type=Path, help="Imported world prefix (no extension), e.g. /tmp/greenfield/gf_17k")
    parser.add_argument("--num-worlds", type=int, default=4096)
    parser.add_argument("--num-steps", type=int, default=10000)
    parser.add_argument("--warmup-steps", type=int, default=32)
    parser.add_argument("--gpu-id", type=int, default=4)
    parser.add_argument("--rand-seed", type=int, default=123)
    parser.add_argument("--render-width", type=int, default=64)
    parser.add_argument("--render-height", type=int, default=64)
    parser.add_argument("--max-window-xy", type=int, default=64)
    parser.add_argument("--draw-distance", type=int, default=0,
                        help="far-render draw-distance cap in source voxels "
                             "(0 = legacy unbounded march, negative = engine resolution-matched auto default)")
    args = parser.parse_args()

    result = run(
        world_prefix=args.world_prefix,
        num_worlds=args.num_worlds,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        gpu_id=args.gpu_id,
        rand_seed=args.rand_seed,
        render_width=args.render_width,
        render_height=args.render_height,
        max_window_xy=args.max_window_xy,
        draw_distance=args.draw_distance,
    )
    print_benchmark_header(
        "warpcraft_greenfield_benchmark",
        gpu_id=args.gpu_id,
        torch_cuda_available=int(torch.cuda.is_available()),
        cuda_device_name=benchmark_device_name(args.gpu_id),
        num_worlds=args.num_worlds,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        rand_seed=args.rand_seed,
        render_width=args.render_width,
        render_height=args.render_height,
        max_window_xy=args.max_window_xy,
        workload="greenfield_random_agent_render_every_step",
    )
    for key, value in result.items():
        print(f"{key}={value:.6f}")


if __name__ == "__main__":
    main()
