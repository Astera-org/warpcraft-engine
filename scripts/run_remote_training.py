#!/usr/bin/env python3
from __future__ import annotations

# Make targets forward structured arguments; this is the single shell-quoting
# boundary between the local CLI and the namespaced remote training modules.
import argparse
import shlex
import subprocess


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--trainer", required=True, choices=("torch_ppo", "ppo", "dreamerv3"))
    parser.add_argument("--extra-args", default="", help="Additional trainer flags, parsed as arguments rather than shell code")
    parser.add_argument("training_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("gpu must be nonnegative")
    forwarded = args.training_args
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    forwarded += shlex.split(args.extra_args)
    command = ["env", f"CUDA_VISIBLE_DEVICES={args.gpu}", "PYTHONUNBUFFERED=1",
               "uv", "run", "--frozen", "python", "-m", f"warpcraft.train.{args.trainer}", *forwarded]
    remote = f"cd {shlex.quote(args.directory)} && {shlex.join(command)}"
    return subprocess.run(["ssh", "-tt", "--", args.host, remote]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
