#!/usr/bin/env python3
from __future__ import annotations

# Benchmark CLI contract tests.
#
# These tests do not validate performance floors. They validate that benchmark
# scripts run and emit the metadata fields humans and dashboards depend on.
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")


def _run_script(script_name: str, *args: str) -> tuple[list[str], dict[str, str]]:
    # Execute one benchmark exactly the way a user would and parse its header line.
    script = ROOT / "benchmarks" / script_name
    proc = subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise AssertionError(f"{script_name} produced no output")
    benchmark_lines = [line for line in lines if line.startswith("warpcraft")]
    if not benchmark_lines:
        raise AssertionError(f"{script_name} produced no benchmark header line: {lines!r}")
    fields: dict[str, str] = {}
    for line in lines:
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        fields[key] = value
    return lines, fields


def _assert_git_fields(fields: dict[str, str]) -> None:
    # Every benchmark report must carry enough git metadata to be attributable later.
    assert "git_commit" in fields
    assert len(fields["git_commit"]) >= 7
    assert "git_commit_short" in fields
    assert len(fields["git_commit_short"]) >= 7
    assert fields["git_worktree_dirty"] in {"0", "1"}


def test_escape_room_dirty_benchmark_reports_git_commit() -> None:
    lines, fields = _run_script(
        "benchmark_escape_room_dirty.py",
        "--num-worlds",
        "4",
        "--num-steps",
        "2",
        "--warmup-steps",
        "1",
        "--measure-repeats",
        "1",
        "--render-width",
        "8",
        "--render-height",
        "8",
        "--exec-mode",
        "0",
        "--cold-dirty-fraction",
        "0.25",
        "--dirty-fraction",
        "0.50",
    )
    assert "warpcraft_escape_room_mutation_mix_benchmark" in lines
    _assert_git_fields(fields)
    assert fields["window_shape"] == "64x64x64"
    assert fields["workload"] == "escape_room"
    assert fields["render_every"] == "1"
    assert fields["cold_mutating_world_fraction"] == "0.25"
    assert fields["mutating_world_fractions"] == "0.50"
    assert any(line.startswith("cold_run mutating_world_fraction=0.25 ") for line in lines)
    assert any(line.startswith("warm_runs mutating_world_fraction=0.50 ") for line in lines)


def test_memory_maze_benchmark_reports_git_commit() -> None:
    lines, fields = _run_script(
        "benchmark_memory_maze.py",
        "--maze-size",
        "9",
        "--num-worlds",
        "16",
        "--num-steps",
        "16",
        "--warmup-steps",
        "4",
        "--measure-repeats",
        "1",
        "--render-width",
        "8",
        "--render-height",
        "8",
        "--exec-mode",
        "0",
        "--rand-seed",
        "123",
    )
    assert "warpcraft_memory_maze_benchmark" in lines
    _assert_git_fields(fields)
    assert fields["window_shape"] == "64x64x64"
    assert fields["workload"] == "memory_maze"
    assert fields["render_every"] == "1"
    assert any("median_env_steps_per_second=" in line for line in lines)


def test_sliding_window_shift_benchmark_reports_git_commit() -> None:
    lines, fields = _run_script(
        "benchmark_sliding_window_shift.py",
        "--source-x",
        "128",
        "--num-worlds",
        "4",
        "--num-steps",
        "4",
        "--warmup-steps",
        "1",
        "--measure-repeats",
        "1",
        "--exec-mode",
        "0",
    )
    assert "warpcraft_sliding_window_shift_benchmark" in lines
    _assert_git_fields(fields)
    assert fields["active_window_shape"] == "64x64x64"
    assert fields["workload"] == "sliding_window_shift"
    assert fields["render_every"] == "0"
    assert any(line.startswith("cold_run mode=no_shift ") for line in lines)
    assert any(line.startswith("warm_runs mode=shift_every_step ") for line in lines)


def test_many_rooms_edited_continuation_benchmark_reports_git_commit() -> None:
    lines, fields = _run_script(
        "benchmark_many_rooms_far_render_with_source_edits.py",
        "--num-worlds",
        "4",
        "--num-renders",
        "2",
        "--warmup-renders",
        "1",
        "--exec-mode",
        "0",
        "--render-width",
        "17",
        "--render-height",
        "17",
    )
    assert "warpcraft_many_rooms_edited_continuation_benchmark" in lines
    _assert_git_fields(fields)
    assert fields["workload"] == "many_rooms_edited_continuation"
    assert fields["num_worlds"] == "4"
    assert fields["render_width"] == "17"
    assert fields["render_height"] == "17"
    assert "renders_per_second" in fields
    assert "edited_overlay_cells" in fields


def test_many_rooms_dirty_benchmark_reports_git_commit() -> None:
    lines, fields = _run_script(
        "benchmark_many_rooms_dirty.py",
        "--num-worlds",
        "4",
        "--num-steps",
        "2",
        "--warmup-steps",
        "1",
        "--measure-repeats",
        "1",
        "--render-width",
        "8",
        "--render-height",
        "8",
        "--exec-mode",
        "0",
        "--cold-dirty-fraction",
        "0.25",
        "--dirty-fraction",
        "0.50",
    )
    assert "warpcraft_many_rooms_mutation_mix_benchmark" in lines
    _assert_git_fields(fields)
    assert fields["window_shape"] == "64x64x64"
    assert fields["workload"] == "many_rooms"
    assert fields["render_every"] == "1"
    assert fields["cold_mutating_world_fraction"] == "0.25"
    assert fields["mutating_world_fractions"] == "0.50"
    assert fields["action_mode"] == "alternating_place_break_dirty_subset"
    assert any(line.startswith("cold_run mutating_world_fraction=0.25 ") for line in lines)
    assert any(line.startswith("warm_runs mutating_world_fraction=0.50 ") for line in lines)


def test_random_pose_render_benchmark_reports_git_commit() -> None:
    lines, fields = _run_script(
        "benchmark_random_pose_render.py",
        "--num-worlds",
        "4",
        "--num-renders",
        "2",
        "--warmup-renders",
        "1",
        "--exec-mode",
        "0",
        "--render-width",
        "8",
        "--render-height",
        "8",
        "--rand-seed",
        "123",
    )
    assert "warpcraft_random_room_render_benchmark" in lines
    _assert_git_fields(fields)
    assert fields["workload"] == "escape_room"
    assert fields["room_cells"].isdigit()
    assert "dense_renders_per_second" in fields
    assert "dense_avg_render_ms" in fields


def test_random_agent_benchmark_reports_git_commit() -> None:
    lines, fields = _run_script(
        "run_random_agent.py",
        "--num-worlds",
        "4",
        "--num-steps",
        "2",
        "--warmup-steps",
        "1",
        "--exec-mode",
        "0",
        "--render-width",
        "8",
        "--render-height",
        "8",
        "--render-every",
        "1",
    )
    assert "warpcraft_random_agent_benchmark" in lines
    _assert_git_fields(fields)
    assert fields["workload"] == "random_agent"
    assert fields["render_every"] == "1"
    assert "env_steps_per_second" in fields
    assert "done_rate" in fields


def test_boad_benchmark_reports_git_commit() -> None:
    lines, fields = _run_script(
        "benchmark_boad.py",
        "--num-worlds",
        "4",
        "--num-steps",
        "2",
        "--warmup-steps",
        "1",
        "--exec-mode",
        "0",
        "--render-width",
        "8",
        "--render-height",
        "8",
        "--render-every",
        "1",
        "--rand-seed",
        "123",
    )
    assert "warpcraft_boad_benchmark" in lines
    _assert_git_fields(fields)
    assert fields["workload"] == "boad"
    assert fields["auto_reset"] == "1"
    assert fields["render_every"] == "1"
    assert fields["rand_seed"] == "123"
    assert fields["action_schedule"] == "deterministic_random_walk"
    assert fields["interact_schedule"] == "25pct_break_block"
    assert "env_steps_per_second" in fields
    assert "render_calls" in fields


def test_globo_benchmark_reports_git_commit() -> None:
    lines, fields = _run_script(
        "benchmark_globo.py",
        "--num-worlds",
        "4",
        "--num-steps",
        "2",
        "--warmup-steps",
        "1",
        "--exec-mode",
        "0",
        "--render-width",
        "8",
        "--render-height",
        "8",
        "--render-every",
        "1",
        "--rand-seed",
        "123",
        "--day-length-seconds",
        "120.0",
    )
    assert "warpcraft_globo_benchmark" in lines
    _assert_git_fields(fields)
    assert fields["workload"] == "globo"
    assert fields["auto_reset"] == "1"
    assert fields["render_every"] == "1"
    assert fields["rand_seed"] == "123"
    assert fields["action_schedule"] == "deterministic_random_walk"
    assert fields["interact_schedule"] == "25pct_break_block"
    assert fields["day_length_seconds"] == "120.0"
    assert "env_steps_per_second" in fields
    assert "render_calls" in fields


@pytest.mark.parametrize("cave_lighting", [True, False])
def test_random_diamond_agent_runs_the_cave_lighting_path_it_was_asked_for(cave_lighting) -> None:
    lines, fields = _run_script(
        "run_random_diamond_agent.py",
        "--num-worlds", "2", "--num-steps", "2", "--warmup-steps", "1",
        "--exec-mode", "0", "--render-width", "8", "--render-height", "8",
        "--render-every", "1",
        "--enable-cave-lighting" if cave_lighting else "--no-enable-cave-lighting",
    )
    assert "warpcraft_random_diamond_agent" in lines
    assert fields["enable_cave_lighting"] == ("1" if cave_lighting else "0")
