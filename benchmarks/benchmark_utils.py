from __future__ import annotations

# Shared benchmark reporting helpers.
#
# File map:
#   git metadata discovery
#   runtime metadata reporting
#   consistent benchmark headers
#
# Benchmarks are only useful when their provenance is obvious. These helpers
# stamp every run with the exact repo commit and a dirty-worktree flag so later
# comparisons do not mix results from different trees by accident.
import subprocess
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def _git_stdout(*args: str) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"
    return proc.stdout.strip() or "unknown"


def benchmark_git_metadata() -> dict[str, str]:
    # Lecture note:
    #
    # Benchmark numbers without provenance are almost useless.
    #
    # We report:
    #
    #   git_commit
    #       exact tree identity for reproducibility
    #
    #   git_commit_short
    #       compact human-readable shorthand
    #
    #   git_worktree_dirty
    #       whether local edits were present during the run
    #
    # This turns a loose console printout into something a future engineer can
    # actually trust and compare.
    commit = _git_stdout("rev-parse", "HEAD")
    short = _git_stdout("rev-parse", "--short", "HEAD")
    dirty = _git_stdout("status", "--short")
    return {
        "git_commit": commit,
        "git_commit_short": short,
        "git_worktree_dirty": "1" if dirty != "unknown" and bool(dirty) else "0",
    }


def benchmark_device_name(gpu_id: int) -> str:
    if not torch.cuda.is_available():
        return "cpu"
    return torch.cuda.get_device_name(gpu_id)


def print_benchmark_header(name: str, **metadata: object) -> None:
    # Print one flat key=value header block so analysis tools can parse runs
    # consistently across all benchmark entry points.
    print(name)
    for key, value in benchmark_git_metadata().items():
        print(f"{key}={value}")
    for key, value in metadata.items():
        print(f"{key}={value}")
