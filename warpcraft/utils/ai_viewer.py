#!/usr/bin/env python3
from __future__ import annotations

# CLI client for the browser viewer server.
#
# File map:
#   connect to viewer -> send command sequences -> save returned JPEG frames
#
# This is a lightweight harness for smoke-testing interactivity and collecting
# visual artifacts without opening a browser.
import argparse
import asyncio
import json
import random
from pathlib import Path

from warpcraft.utils.private_state import private_state_dir

VIEWER_RESPONSE_TIMEOUT_S = 10.0

COMMANDS = {
    "forward": {"move_forward": True},
    "backward": {"move_backward": True},
    "left": {"turn_left": True},
    "right": {"turn_right": True},
    "look_up": {"look_up": True},
    "look_down": {"look_down": True},
    "jump": {"jump": True},
    "break": {"break_block": True},
    "place": {"place_block": True},
    "sleep": {"sleep": True},
    "noop": {},
}

TEST_PROFILES = {
    "default": {
        "changes": ("forward", "backward", "left", "right", "look_up", "look_down", "jump"),
        "static": (),
    },
    "memory_maze": {
        "changes": ("forward", "left", "right"),
        "static": ("look_up", "look_down", "jump", "backward"),
    },
    "new_memory_maze": {
        "changes": ("forward", "left", "right"),
        "static": ("look_up", "look_down", "jump", "backward"),
    },
}


async def recv_frame(ws) -> bytes:
    # The viewer protocol sends an optional JSON text message (log lines, env
    # state) followed by a binary JPEG frame. Skip any text messages and return
    # the first binary message.
    while True:
        msg = await asyncio.wait_for(ws.recv(), timeout=VIEWER_RESPONSE_TIMEOUT_S)
        if isinstance(msg, bytes):
            return msg


async def connect(host: str, port: int):
    # Open the WebSocket, submit neutral controls and receive a JPEG frame.
    # This checks frame delivery; the server's independent render loop may
    # provide its initial frame before those controls are consumed.
    import websockets

    ws = await websockets.connect(f"ws://{host}:{port}", compression=None)
    try:
        await ws.send(json.dumps({}))
        await recv_frame(ws)
        return ws
    except Exception:
        await ws.close()
        raise


async def step(ws, cmd: dict[str, bool], count: int = 1) -> bytes:
    # Send a named command for several client exchanges, then request neutral
    # controls. The server merges controls asynchronously; exchange count is
    # not an exact number of simulation ticks. Use this for interaction smoke
    # checks, not deterministic episode replay.
    for _ in range(count):
        await ws.send(json.dumps(cmd))
        await recv_frame(ws)
    await ws.send(json.dumps({}))
    return await recv_frame(ws)


def save(data: bytes, name: str) -> str:
    # Persist a returned JPEG frame under a predictable filename so humans and
    # automation can inspect the result after the scripted run.
    # Frames go to the user's private ~/.cache/warpcraft/ai_viewer, not a
    # shared /tmp name another account could pre-create or link elsewhere.
    out_dir = private_state_dir() / "ai_viewer"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / name
    path.write_bytes(data)
    return str(path)


async def do_commands(host: str, port: int, commands: list[tuple[str, int]]) -> None:
    # Execute a scripted command sequence and save frames between groups.
    # The script makes requested inputs repeatable; asynchronous stepping and
    # frame delivery do not guarantee identical simulation frames per run.
    ws = await connect(host, port)
    try:
        last_frame = b""
        for idx, (name, count) in enumerate(commands):
            last_frame = await step(ws, COMMANDS[name], count)
            path = save(last_frame, f"do_{idx:02d}_{name}_{count}.jpg")
            print(f"{name} x{count} -> {path}")
        if last_frame:
            save(last_frame, "frame.jpg")
    finally:
        await ws.close()


async def do_test(host: str, port: int, profile: str) -> None:
    # Viewer protocol smoke profile based on JPEG changes. Expected motion
    # should change the scene; idle-frame checks assume a static environment.
    # Weather, clocks, actors and asynchronous frame delivery can change pixels
    # even when the submitted action is neutral. Use golden render tests for
    # exact simulation correctness.
    spec = TEST_PROFILES[profile]
    ws = await connect(host, port)
    try:
        baseline = await step(ws, {})
        for name in spec["changes"]:
            frame = await step(ws, COMMANDS[name], 10)
            print(f"{name}: {'PASS' if frame != baseline else 'FAIL'}")
            baseline = frame
        for name in spec["static"]:
            frame = await step(ws, COMMANDS[name], 10)
            print(f"{name}: {'PASS' if frame == baseline else 'FAIL'}")
    finally:
        await ws.close()


async def do_random(host: str, port: int, steps: int) -> None:
    # This mode fuzzes the viewer path with random command bursts.
    # It is useful for quickly exercising the live control/render loop without
    # hand-authoring a scenario.
    ws = await connect(host, port)
    try:
        action_names = ["forward", "backward", "left", "right", "look_up", "look_down", "jump", "noop"]
        for idx in range(steps):
            name = random.choice(action_names)
            count = random.randint(1, 10)
            frame = await step(ws, COMMANDS[name], count)
            path = save(frame, f"random_{idx:02d}_{name}_{count}.jpg")
            print(f"{name} x{count} -> {path}")
    finally:
        await ws.close()


def parse_do_args(args: list[str]) -> list[tuple[str, int]]:
    # Parse the compact `do` CLI syntax:
    #
    #   do forward 5 look_down 2 noop
    #
    # into the structured form:
    #
    #   [("forward", 5), ("look_down", 2), ("noop", 1)]
    commands = []
    idx = 0
    while idx < len(args):
        cmd = args[idx]
        if cmd not in COMMANDS:
            raise SystemExit(f"unknown command {cmd}")
        idx += 1
        count = 1
        if idx < len(args) and args[idx].isdigit():
            count = int(args[idx])
            idx += 1
        commands.append((cmd, count))
    return commands or [("noop", 1)]


def main() -> None:
    # CLI entry point for the scripted viewer client.
    #
    # The subcommands expose three different operating modes:
    #
    #   test
    #       run the visual smoke-test profile
    #
    #   random
    #       fuzz the viewer with random action bursts
    #
    #   do
    #       run an explicit scripted sequence
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--profile", choices=tuple(TEST_PROFILES), default="default")
    sub = parser.add_subparsers(dest="mode")
    sub.add_parser("test")
    random_parser = sub.add_parser("random")
    random_parser.add_argument("--steps", type=int, default=20)
    do_parser = sub.add_parser("do")
    do_parser.add_argument("commands", nargs="*")
    args = parser.parse_args()

    if args.mode == "test":
        asyncio.run(do_test(args.host, args.port, args.profile))
    elif args.mode == "random":
        asyncio.run(do_random(args.host, args.port, args.steps))
    elif args.mode == "do":
        asyncio.run(do_commands(args.host, args.port, parse_do_args(args.commands)))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
