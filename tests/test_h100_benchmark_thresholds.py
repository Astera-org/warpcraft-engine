#!/usr/bin/env python3
from __future__ import annotations

# Opt-in throughput floor checks for the Hopper benchmark GPUs.
#
# The floors were set on an H100; an H200 is the same architecture with more
# memory bandwidth, so it must clear them too. They stay skipped on other
# machines and act as a separate performance guardrail from the
# self-contained local regression suite.
import statistics
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from benchmarks.benchmark_escape_room_dirty import run_once as run_escape_room_dirty_once
from benchmarks.benchmark_memory_maze import run_once as run_memory_maze_once


# DO NOT CHANGE THRESHOLDS — if a test fails, fix the regression, don't lower the bar.
ESCAPE_ROOM_WARM_THRESHOLD = 6_000_000.0
MEMORY_MAZE_MEDIAN_THRESHOLD = 4_000_000.0
# Choose the benchmark GPU with `CUDA_VISIBLE_DEVICES`; inside the test process
# it is always cuda:0.
BENCH_GPU_ID = 0


def _has_hopper_benchmark_gpu() -> bool:
    if not torch.cuda.is_available():
        return False
    name = torch.cuda.get_device_name(BENCH_GPU_ID)
    return "H100" in name or "H200" in name


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not _has_hopper_benchmark_gpu(),
        reason="requires an NVIDIA H100 or H200 GPU",
    ),
]


@pytest.mark.h100
def test_escape_room_h100_warm_throughput_floor() -> None:
    # Lecture note:
    #
    # We do not judge escape-room throughput from the first process-cold run.
    # The kernel compile path and first-launch overhead pull that number down.
    #
    # Instead:
    #
    #   1. run one ignored warmup sample
    #   2. measure three warm samples per dirty fraction
    #   3. require each warm median to stay above the floor
    ignored_cold_env_sps, _, _ = run_escape_room_dirty_once(
        num_worlds=4096,
        num_steps=256,
        warmup_steps=8,
        exec_mode=1,
        gpu_id=BENCH_GPU_ID,
        render_width=32,
        render_height=32,
        dirty_fraction=0.01,
    )
    assert ignored_cold_env_sps > 0.0

    warm_medians: dict[float, float] = {}
    for dirty_fraction in (0.01, 0.10, 1.00):
        series: list[float] = []
        for _ in range(3):
            env_sps, _, _ = run_escape_room_dirty_once(
                num_worlds=4096,
                num_steps=256,
                warmup_steps=8,
                exec_mode=1,
                gpu_id=BENCH_GPU_ID,
                render_width=32,
                render_height=32,
                dirty_fraction=dirty_fraction,
            )
            series.append(env_sps)
        warm_medians[dirty_fraction] = statistics.median(series)

    for dirty_fraction, median_env_sps in warm_medians.items():
        print(f"escape room dirty_fraction={dirty_fraction:.2f}: warm median {median_env_sps / 1_000_000:,.2f} M SPS")
        assert median_env_sps >= ESCAPE_ROOM_WARM_THRESHOLD, (
            f"escape room warm median below floor for dirty_fraction={dirty_fraction:.2f}: "
            f"{median_env_sps / 1_000_000:,.2f} M SPS < {ESCAPE_ROOM_WARM_THRESHOLD / 1_000_000:,.2f} M SPS"
        )


@pytest.mark.h100
def test_memory_maze_h100_median_throughput_floor() -> None:
    # Memory Maze shows the same first-run dip as escape room, so we discard one
    # warmup sample and then judge the median of the warmed repeats.
    ignored = run_memory_maze_once(
        maze_size=9,
        num_worlds=4096,
        num_steps=64,
        warmup_steps=8,
        exec_mode=1,
        gpu_id=BENCH_GPU_ID,
        render_width=32,
        render_height=32,
        rand_seed=42,
    )
    assert ignored["env_steps_per_second"] > 0.0

    warmed_series: list[float] = []
    for offset in range(3):
        result = run_memory_maze_once(
            maze_size=9,
            num_worlds=4096,
            num_steps=64,
            warmup_steps=8,
            exec_mode=1,
            gpu_id=BENCH_GPU_ID,
            render_width=32,
            render_height=32,
            rand_seed=42 + offset,
        )
        warmed_series.append(result["env_steps_per_second"])

    median_env_sps = statistics.median(warmed_series)
    print(f"memory maze warm median {median_env_sps / 1_000_000:,.2f} M SPS")
    assert median_env_sps >= MEMORY_MAZE_MEDIAN_THRESHOLD, (
        "memory maze warmed median below floor: "
        f"{median_env_sps / 1_000_000:,.2f} M SPS < {MEMORY_MAZE_MEDIAN_THRESHOLD / 1_000_000:,.2f} M SPS"
    )
