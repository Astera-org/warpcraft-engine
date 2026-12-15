from __future__ import annotations

# Run this optional live-viewer lane on an assigned GPU. A real launcher and
# child simulate/render while a second launch must preserve their listener.
# Unexpected child failure must remain a failure at the launcher boundary.
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import pytest
import torch

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an assigned CUDA viewer lane")]
ROOT = Path(__file__).resolve().parents[1]


def _wait_for_launcher(process, log, http_port):
    deadline = time.monotonic() + 180
    while True:
        assert process.poll() is None, log.read_text()
        text = log.read_text()
        match = re.search(r"^pid=(\d+)$", text, re.MULTILINE)
        if match is not None:
            with urllib.request.urlopen(f"http://127.0.0.1:{http_port}", timeout=2) as response:
                assert b"<canvas" in response.read()
            return int(match.group(1))
        assert time.monotonic() < deadline, text
        time.sleep(0.1)


@pytest.mark.parametrize("environment_name,bind_host", [("diamond", "127.0.0.1"), ("globo", "0.0.0.0")])
def test_gpu_launcher_preserves_existing_viewer_and_propagates_child_failure(environment_name, bind_host, tmp_path):
    with socket.socket() as http, socket.socket() as websocket:
        http.bind((bind_host, 0))
        websocket.bind((bind_host, 0))
        http_port = http.getsockname()[1]
        ws_port = websocket.getsockname()[1]
    command = [sys.executable, "scripts/run_web_viewer_server_local.py", "--env", environment_name,
               "--exec-mode", "1", "--gpu-id", "0", "--host", bind_host,
               "--http-port", str(http_port), "--ws-port", str(ws_port),
               "--render-width", "512", "--render-height", "512", "--target-fps", "128"]
    environment = dict(os.environ, PYTHONUNBUFFERED="1")
    # An inherited visibility mask belongs to the scheduler/operator. The
    # launcher must preserve it when selecting a logical device in that mask.
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visibility is None:
        visibility = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True,
        ).splitlines()[0].strip()
    environment["CUDA_VISIBLE_DEVICES"] = visibility
    log = tmp_path / "launcher.log"
    with log.open("w") as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            child_pid = _wait_for_launcher(process, log, http_port)
            child_visibility = [value for value in Path(f"/proc/{child_pid}/environ").read_bytes().split(b"\0")
                                if value.startswith(b"CUDA_VISIBLE_DEVICES=")]
            assert child_visibility == [f"CUDA_VISIBLE_DEVICES={visibility}".encode()]

            def exercise_viewer():
                result = subprocess.run(
                    [sys.executable, "-m", "warpcraft.utils.ai_viewer", "--host", "127.0.0.1",
                     "--port", str(ws_port), "test"], cwd=ROOT, capture_output=True, text=True, timeout=90,
                )
                assert result.returncode == 0, result.stdout + result.stderr
                assert "FAIL" not in result.stdout, result.stdout

            exercise_viewer()
            refused = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                                     text=True, timeout=30)
            assert refused.returncode != 0
            assert "unavailable" in refused.stderr
            assert process.poll() is None
            exercise_viewer()
            assert "installing missing python deps" not in log.read_text()
            os.kill(child_pid, signal.SIGKILL)
            assert process.wait(timeout=30) == 128 + signal.SIGKILL
            (tmp_path / "first-launch.log").write_bytes(log.read_bytes())
            stream.seek(0)
            stream.truncate()
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            child_pid = _wait_for_launcher(process, log, http_port)
            exercise_viewer()
            if environment_name == "diamond":
                os.killpg(process.pid, signal.SIGINT)
            else:
                process.terminate()
            assert process.wait(timeout=45) == 0, log.read_text()
            assert not Path(f"/proc/{child_pid}").exists()
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
