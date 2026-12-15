#!/usr/bin/env python3
from __future__ import annotations

# Web viewer process smoke tests.
#
# These launch the real viewer server, wait for HTTP readiness, and validate the
# basic browser-facing process contract.
import asyncio
import json
import os
import signal
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

import pytest


websockets = pytest.importorskip("websockets")


ROOT = Path(__file__).resolve().parents[1]
SERVER_SCRIPT = ROOT / "warpcraft" / "utils" / "web_viewer.py"


def _free_port() -> int:
    # Ask the OS for a throwaway localhost port so smoke tests can run in parallel.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_http(proc: subprocess.Popen[str], url: str, timeout_s: float = 30.0) -> str:
    # Poll the server until the HTTP page is actually reachable or the process dies.
    #
    # The viewer subprocess boots a full torch + Warp + env + HTTP/WS stack and
    # may compile kernels on first launch. Under parallel test execution (`-n`)
    # the box is CPU-bound by sibling workers, so cold startup can take well over
    # ten seconds. Keep this readiness window generous to avoid flaky timeouts;
    # a genuinely broken server is caught immediately by the `proc.poll()` branch.
    deadline = time.time() + timeout_s
    last_error: Exception | None = None
    while time.time() < deadline:
        if proc.poll() is not None:
            output = proc.stdout.read() if proc.stdout is not None else ""
            raise AssertionError(f"server exited early while waiting for {url}\n{output}")
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as exc:
            last_error = exc
            time.sleep(0.1)
    # Dump whatever the server logged so a real (non-timing) hang is debuggable.
    proc.terminate()
    try:
        output = proc.stdout.read() if proc.stdout is not None else ""
    except Exception:
        output = ""
    raise AssertionError(f"timed out waiting for {url}: {last_error}\n{output}")


async def _exercise_ws(ws_port: int, *, mode: str, timeout_s: float = 10.0) -> None:
    # Drive the real websocket protocol and assert that control messages change frames.
    async def recv_jpeg(ws, timeout_each_s: float = 5.0) -> bytes:
        deadline = time.time() + timeout_each_s
        while time.time() < deadline:
            remaining = max(0.1, deadline - time.time())
            payload = await asyncio.wait_for(ws.recv(), remaining)
            if isinstance(payload, bytes):
                assert payload[:2] == b"\xFF\xD8"
                return payload
            # Skip text messages (JSON log lines from the viewer).
        raise AssertionError("timed out waiting for JPEG frame")

    async def wait_for_changed_frame(ws, previous: bytes, timeout_s: float = 5.0) -> bytes:
        latest = previous
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            latest = await recv_jpeg(ws, timeout_each_s=timeout_s)
            if latest != previous:
                return latest
        raise AssertionError("viewer stream never produced a changed frame")

    deadline = time.time() + timeout_s
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            async with websockets.connect(f"ws://127.0.0.1:{ws_port}", compression=None) as ws:
                baseline = await recv_jpeg(ws)
                streamed = await recv_jpeg(ws)
                assert isinstance(streamed, bytes)
                assert streamed[:2] == b"\xFF\xD8"

                if mode == "escape_room":
                    await ws.send(json.dumps({"move_forward": True}))
                    moved = await wait_for_changed_frame(ws, streamed)
                    await ws.send(json.dumps({}))

                    await ws.send(json.dumps({"turn_right": True}))
                    turned = await wait_for_changed_frame(ws, moved)
                    await ws.send(json.dumps({}))

                    assert baseline != moved
                    assert moved != turned
                    return

                current = streamed
                changed = False
                probe_sequence = (
                    {"turn_right": True},
                    {"turn_left": True},
                    {"move_forward": True},
                    {"move_forward": True, "turn_right": True},
                    {"move_forward": True, "turn_left": True},
                )
                for command in probe_sequence:
                    await ws.send(json.dumps(command))
                    next_frame = await wait_for_changed_frame(ws, current)
                    await ws.send(json.dumps({}))
                    if next_frame != current:
                        changed = True
                    current = next_frame
                assert changed
                return
        except OSError as exc:
            last_error = exc
            await asyncio.sleep(0.1)
    raise AssertionError(f"timed out waiting for ws://127.0.0.1:{ws_port}: {last_error}")


def _run_server_smoke(extra_args: list[str], *, mode: str, shutdown_signal: signal.Signals) -> None:
    # Boot the real viewer subprocess and run one HTTP + websocket smoke session.
    http_port = _free_port()
    ws_port = _free_port()
    env = os.environ.copy()
    proc = subprocess.Popen(
        [
            sys.executable,
            str(SERVER_SCRIPT),
            "--host",
            "127.0.0.1",
            "--port",
            str(http_port),
            "--ws-port",
            str(ws_port),
            *extra_args,
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        html = _wait_for_http(proc, f"http://127.0.0.1:{http_port}/")
        assert "<html" in html.lower()
        asyncio.run(_exercise_ws(ws_port, mode=mode))
    finally:
        proc.send_signal(shutdown_signal)
        try:
            output, _ = proc.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            output, _ = proc.communicate(timeout=5.0)
        # Close the captured stdout pipe so the test does not leak the fd
        # (otherwise pytest reports a ResourceWarning for the unclosed file).
        if proc.stdout is not None:
            proc.stdout.close()
    # Windows implements SIGTERM through TerminateProcess, with exit status 1.
    expected_returncode = 1 if os.name == "nt" else 0
    assert proc.returncode == expected_returncode, (
        f"viewer failed to shut down on {shutdown_signal.name}: {proc.returncode}\n{output}"
    )


@pytest.mark.parametrize(
        ("extra_args", "mode"),
        [
            ([], "escape_room"),
            (["--env", "boad"], "boad"),
            (["--env", "many_rooms"], "many_rooms"),
            (["--env", "memory_maze", "--memory-maze-size", "9"], "memory_maze"),
        ],
        ids=["escape_room", "boad", "many_rooms", "memory_maze"],
    )
@pytest.mark.parametrize("shutdown_signal", [
    pytest.param(signal.SIGINT, id="interrupt", marks=pytest.mark.skipif(
        os.name == "nt", reason="requires POSIX process signals")),
    pytest.param(signal.SIGTERM, id="terminate"),
])
def test_web_viewer_modes_smoke(extra_args: list[str], mode: str, shutdown_signal: signal.Signals) -> None:
    _run_server_smoke(extra_args, mode=mode, shutdown_signal=shutdown_signal)
