#!/usr/bin/env python3
# GPU handoff microbenchmark.
#
# This file measures the narrow "Warp render -> Torch observe -> Warp act"
# zero-copy loop, not the main warpcraft gameplay runtime.
"""Minimal GPU zero-copy observe-compute-act loop benchmark.

Renders a Mandelbrot fractal via a Warp kernel into a GPU tensor,
computes torch.mean() as the "agent action", and feeds it back into
the next render call -- closing the loop with zero CPU copies.

Usage:
    python benchmarks/benchmark_gpu_loop.py
    python benchmarks/benchmark_gpu_loop.py --device cuda:1
"""
from __future__ import annotations

# Zero-copy Warp <-> PyTorch microbenchmark.
#
# File map:
#   Warp fractal render -> torch reduction -> feed result back into Warp
#
# This is a narrow benchmark for GPU handoff overhead, not the main game loop.
import argparse
import time
from pathlib import Path
import sys

import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_utils import print_benchmark_header


# ---------------------------------------------------------------------------
# Warp kernel: batched Mandelbrot renderer
# ---------------------------------------------------------------------------

@wp.kernel
def mandelbrot_kernel(
    out: wp.array3d(dtype=wp.float32),
    num_worlds: int,
    height: int,
    width: int,
    t: float,
    action: float,
):
    # Render one Mandelbrot intensity sample per pixel. The time and action
    # inputs perturb the complex-plane coordinates so the loop has feedback.
    """Write a Mandelbrot intensity into out[world, row, col]."""
    tid = wp.tid()
    w = tid // (height * width)
    rem = tid % (height * width)
    row = rem // width
    col = rem % width

    # Map pixel to complex plane [-2,1] x [-1.2,1.2], shifted by time + action
    cx = -0.5 + action * 0.01 + 3.0 * (float(col) / float(width) - 0.5) + wp.sin(t * 0.1) * 0.3
    cy = 2.4 * (float(row) / float(height) - 0.5) + wp.cos(t * 0.13 + float(w) * 0.5) * 0.2

    zx = float(0.0)
    zy = float(0.0)
    iteration = int(0)
    max_iter = 64

    while iteration < max_iter and zx * zx + zy * zy < 4.0:
        tmp = zx * zx - zy * zy + cx
        zy = 2.0 * zx * zy + cy
        zx = tmp
        iteration = iteration + 1

    out[w, row, col] = float(iteration) / float(max_iter)


# ---------------------------------------------------------------------------
# Benchmark helpers
# ---------------------------------------------------------------------------

def _sync(use_cuda: bool):
    # Synchronize both runtimes before measuring throughput.
    """Synchronize Warp and optionally CUDA."""
    wp.synchronize()
    if use_cuda:
        torch.cuda.synchronize()


def run_benchmark(
    num_worlds: int,
    height: int,
    width: int,
    warmup: int,
    steps: int,
    device: str,
) -> float:
    # Core benchmark loop:
    #
    #   Warp writes image -> torch reads same memory -> scalar action -> next Warp launch
    """Run the observe-compute-act loop; return steps per second."""
    torch_device = torch.device(device)
    use_cuda = torch_device.type == "cuda"

    # Allocate GPU tensor shared between Warp and PyTorch (zero-copy)
    img_torch = torch.zeros(
        (num_worlds, height, width), dtype=torch.float32, device=torch_device
    )
    img_warp = wp.from_torch(img_torch)

    total_threads = num_worlds * height * width
    action = 0.0

    # Warmup
    for i in range(warmup):
        wp.launch(
            mandelbrot_kernel,
            dim=total_threads,
            inputs=[img_warp, num_worlds, height, width, float(i) * 0.01, action],
            device=device,
        )
        _sync(use_cuda)
        action = img_torch.mean().item()

    # Timed run
    _sync(use_cuda)
    t0 = time.perf_counter()

    for i in range(steps):
        wp.launch(
            mandelbrot_kernel,
            dim=total_threads,
            inputs=[img_warp, num_worlds, height, width, float(warmup + i) * 0.01, action],
            device=device,
        )
        # Zero-copy: img_torch already points at same GPU memory
        action = img_torch.mean().item()

    _sync(use_cuda)
    elapsed = time.perf_counter() - t0
    return steps / elapsed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

CONFIGS = [
    # (label, num_worlds, height, width)
    ("1 world,  64x64", 1, 64, 64),
    ("1 world, 512x512", 1, 512, 512),
    ("32 worlds,  64x64", 32, 64, 64),
    ("32 worlds, 128x128", 32, 128, 128),
    ("128 worlds,  64x64", 128, 64, 64),
]


def main():
    # CLI benchmark entry point.
    parser = argparse.ArgumentParser(description="GPU zero-copy loop benchmark")
    parser.add_argument("--device", default=None, help="Warp/torch device (auto-detects cuda/cpu)")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()

    wp.init()

    if args.device is None:
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print_benchmark_header(
        "warpcraft_gpu_loop_benchmark",
        device=args.device,
        warmup=args.warmup,
        steps=args.steps,
        workload="gpu_loop_microbenchmark",
    )
    print("-" * 52)
    print(f"{'Config':<24} {'Pixels/frame':>13} {'SPS':>10}")
    print("-" * 52)

    for label, nw, h, w in CONFIGS:
        sps = run_benchmark(nw, h, w, args.warmup, args.steps, args.device)
        pixels = nw * h * w
        print(f"{label:<24} {pixels:>13,} {sps:>10,.0f}")

    print("-" * 52)


if __name__ == "__main__":
    main()
