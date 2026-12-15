#!/usr/bin/env python3
from __future__ import annotations

# A public source copy starts from committed files, selected by ownership and
# purpose. Git metadata and unrelated checkout contents never enter the copy.
import argparse
import io
from pathlib import Path
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_SOURCE_PATHS = (
    "warpcraft", "scripts", "tests", "benchmarks",
    ".github/workflows/warpcraft-ci.yml",
    ".github/workflows/warpcraft-release.yml",
    ".gitattributes", ".gitignore", ".python-version",
    "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "CONTRIBUTING.md",
    "SECURITY.md", "pyproject.toml", "uv.lock",
    "Makefile", "Dockerfile", "Dockerfile.base", ".dockerignore",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy committed public source into an empty directory, without Git history.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT) or ROOT.is_relative_to(output):
        raise ValueError("output must be outside the source checkout and its ancestors")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("output must be an empty directory")
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", *PUBLIC_SOURCE_PATHS], cwd=ROOT,
    ).decode()
    if changes:
        raise ValueError("commit public source changes before exporting")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    content = subprocess.check_output(
        ["git", "archive", "--format=tar", revision, "--", *PUBLIC_SOURCE_PATHS], cwd=ROOT,
    )
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(content)) as archive:
        count = sum(member.isfile() for member in archive.getmembers())
        archive.extractall(output, filter="data")
    print(f"Copied {count:,} committed files from {revision} to {output}")
    print("The copy has no Git history. Redistribution approval remains a separate release gate.")


if __name__ == "__main__":
    main()
