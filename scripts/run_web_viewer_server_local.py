#!/usr/bin/env python3
from __future__ import annotations

# Launch an owned viewer with the caller's locked interpreter and GPU mask.
# Port conflicts fail before startup; child status and bounded shutdown stay
# attached to the process this launcher created.
import argparse
import datetime as dt
import importlib.util
import os
import socket
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from warpcraft.utils.private_state import private_state_dir
from warpcraft.utils.viewer_constants import DEFAULT_TARGET_FPS


DEFAULT_ENV = "globo"
DEFAULT_GPU_ID = 0
DEFAULT_EXEC_MODE = 1
DEFAULT_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 8084
DEFAULT_WS_PORT = 8085
DEFAULT_RENDER_WIDTH = 512
DEFAULT_RENDER_HEIGHT = 512
LOCAL_VIEWER_RUNTIME_DEPS = ("numpy", "PIL", "websockets", "warp", "torch")


@dataclass(frozen=True)
class ViewerLaunchConfig:
    env_name: str = DEFAULT_ENV
    gpu_id: int = DEFAULT_GPU_ID
    exec_mode: int = DEFAULT_EXEC_MODE
    host: str = DEFAULT_HOST
    http_port: int = DEFAULT_HTTP_PORT
    ws_port: int = DEFAULT_WS_PORT
    render_width: int = DEFAULT_RENDER_WIDTH
    render_height: int = DEFAULT_RENDER_HEIGHT
    target_fps: float = DEFAULT_TARGET_FPS
    policy_checkpoint: str | None = None
    diamond_world_seed: int | None = None
    diamond_move_speed: float | None = None
    diamond_look_delta_deg: float | None = None
    minecraft_textures: bool = False

    @property
    def connect_host(self) -> str:
        return "127.0.0.1" if self.host == "0.0.0.0" else self.host


def timestamp_now() -> str:
    return dt.datetime.now().isoformat(timespec="milliseconds")


def elapsed_ms(start_s: float) -> float:
    return (time.perf_counter() - start_s) * 1000.0


def log_timing(message: str) -> None:
    print(f"[launcher {timestamp_now()}] {message}", flush=True)


def run_timed_step(label: str, fn, *args, **kwargs):
    log_timing(f"start {label}")
    start_s = time.perf_counter()
    result = fn(*args, **kwargs)
    log_timing(f"done {label} in {elapsed_ms(start_s):.1f} ms")
    return result


def parse_args() -> ViewerLaunchConfig:
    parser = argparse.ArgumentParser(description="Launch web viewer server on local GPU")
    parser.add_argument("--env", dest="env_name", default=DEFAULT_ENV)
    parser.add_argument("--gpu-id", type=int, default=DEFAULT_GPU_ID)
    parser.add_argument("--exec-mode", type=int, default=DEFAULT_EXEC_MODE)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--http-port", type=int, default=DEFAULT_HTTP_PORT)
    parser.add_argument("--ws-port", type=int, default=DEFAULT_WS_PORT)
    parser.add_argument("--render-width", type=int, default=DEFAULT_RENDER_WIDTH)
    parser.add_argument("--render-height", type=int, default=DEFAULT_RENDER_HEIGHT)
    parser.add_argument("--target-fps", type=float, default=DEFAULT_TARGET_FPS)
    parser.add_argument(
        "--policy-checkpoint",
        type=str,
        default=None,
        help="Supported PPO or Dreamer policy checkpoint. The viewer "
             "loads compatible metadata and plays the policy automatically.",
    )
    parser.add_argument(
        "--diamond-world-seed",
        type=int,
        default=None,
        help="World seed passed through to the diamond env. Use 6 to match "
             "the curriculum training worlds. Auto-filled from checkpoint "
             "metadata when --policy-checkpoint is supplied.",
    )
    parser.add_argument(
        "--diamond-move-speed",
        type=float,
        default=None,
        help="Diamond walk speed override. Auto-filled from checkpoint.",
    )
    parser.add_argument(
        "--diamond-look-delta-deg",
        type=float,
        default=None,
        help="Camera turn per action in degrees. Auto-filled from checkpoint.",
    )
    parser.add_argument(
        "--minecraft-textures",
        action="store_true",
        help="Render Diamond using user-supplied Minecraft block texture slots.",
    )
    return ViewerLaunchConfig(**vars(parser.parse_args()))


def check_listener_available(host: str, port: int) -> None:
    # Ports belong to their current listener. A conflicting viewer must choose
    # another port or explicitly stop its owned process before launching again.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((host, port))
    except OSError as exc:
        raise RuntimeError(f"viewer TCP endpoint {host}:{port} is unavailable: {exc}") from exc


def preflight_runtime_imports() -> None:
    missing = [name for name in LOCAL_VIEWER_RUNTIME_DEPS
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(
            f"viewer dependencies missing from {sys.executable}: {', '.join(missing)}; "
            "run `uv sync --frozen`, then launch with `uv run python`."
        )


# The viewer leads its own process group, so stopping it stops the group.
def stop_owned_viewer(process: subprocess.Popen) -> int:
    _signal_viewer_group(process, signal.SIGTERM)
    try:
        return process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        _signal_viewer_group(process, signal.SIGKILL)
        return process.wait(timeout=10)


def _signal_viewer_group(process: subprocess.Popen, signum: int) -> None:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass  # the whole group already exited


# Run from REPO_ROOT as a module, so the probe imports warpcraft from the
# checkout even where the package is not installed.
def viewer_probe_command(config: ViewerLaunchConfig) -> list[str]:
    return [
        sys.executable,
        "-m",
        "warpcraft.utils.ai_viewer",
        "--host",
        config.connect_host,
        "--port",
        str(config.ws_port),
        "do",
        "noop",
    ]


def launch_viewer(config: ViewerLaunchConfig) -> subprocess.Popen[bytes]:
    viewer_script = REPO_ROOT / "warpcraft" / "utils" / "web_viewer.py"
    cmd = [
        sys.executable, "-u", str(viewer_script),
        "--env", config.env_name,
        "--exec-mode", str(config.exec_mode),
        "--gpu-id", str(config.gpu_id),
        "--host", config.host,
        "--port", str(config.http_port),
        "--ws-port", str(config.ws_port),
        "--render-width", str(config.render_width),
        "--render-height", str(config.render_height),
        "--target-fps", str(config.target_fps),
    ]
    if config.policy_checkpoint:
        cmd.extend(["--policy-checkpoint", config.policy_checkpoint])
    if config.diamond_world_seed is not None:
        cmd.extend(["--diamond-world-seed", str(config.diamond_world_seed)])
    if config.diamond_move_speed is not None:
        cmd.extend(["--diamond-move-speed", str(config.diamond_move_speed)])
    if config.diamond_look_delta_deg is not None:
        cmd.extend(["--diamond-look-delta-deg", str(config.diamond_look_delta_deg)])
    if config.minecraft_textures:
        cmd.append("--minecraft-textures")
    env = os.environ.copy()
    log_timing(f"starting viewer: {' '.join(cmd)}")
    with open(local_log_path(), "w") as log_fh:
        return subprocess.Popen(cmd, env=env, cwd=str(REPO_ROOT), stdout=log_fh, stderr=log_fh,
                                start_new_session=True)


def _check_subprocess_alive(proc: subprocess.Popen | None, label: str) -> None:
    if proc is None:
        return
    rc = proc.poll()
    if rc is None:
        return
    raise RuntimeError(
        f"viewer subprocess died with exit code {rc} during {label} — see log tail:\n"
        f"{local_log_tail()}"
    )


def wait_for_http(
    url: str,
    *,
    attempts: int = 3600,
    sleep_s: float = 1.0,
    proc: subprocess.Popen | None = None,
) -> None:
    last_error: str | None = None
    start_s = time.perf_counter()
    for attempt in range(1, attempts + 1):
        _check_subprocess_alive(proc, "http wait")
        try:
            request = urllib.request.Request(url, method="HEAD")
            # This probes our owned listener directly, regardless of shell
            # proxy settings. No external curl executable is required.
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=3) as response:
                if response.status == 200:
                    log_timing(
                        f"http check ok url={url} attempts={attempt}/{attempts} "
                        f"elapsed_ms={elapsed_ms(start_s):.1f}"
                    )
                    return
                last_error = f"HTTP status {response.status}"
        except (urllib.error.URLError, OSError) as exc:
            last_error = str(exc)
        time.sleep(sleep_s)
    raise RuntimeError(f"http check failed for {url}: {last_error or 'unknown error'}")


def wait_for_ws(
    config: ViewerLaunchConfig,
    *,
    attempts: int = 3600,
    sleep_s: float = 1.0,
    proc: subprocess.Popen | None = None,
) -> None:
    last_error: str | None = None
    probe_command = viewer_probe_command(config)
    ws_url = f"ws://{config.connect_host}:{config.ws_port}"
    start_s = time.perf_counter()
    for attempt in range(1, attempts + 1):
        _check_subprocess_alive(proc, "ws wait")
        result = subprocess.run(probe_command, cwd=REPO_ROOT, check=False,
                                text=True, capture_output=True)
        if result.returncode == 0:
            log_timing(
                f"ws check ok url={ws_url} "
                f"attempts={attempt}/{attempts} elapsed_ms={elapsed_ms(start_s):.1f}"
            )
            return
        last_error = result.stderr or result.stdout
        if "viewer busy" in (last_error or ""):
            log_timing(
                f"ws check accepted busy viewer url={ws_url} "
                f"attempts={attempt}/{attempts} elapsed_ms={elapsed_ms(start_s):.1f}"
            )
            return
        time.sleep(sleep_s)
    raise RuntimeError(f"ws check failed for {ws_url}: {last_error or 'unknown error'}")


def print_summary(config: ViewerLaunchConfig, *, pid: int) -> None:
    print(f"env={config.env_name}")
    print(f"gpu_id={config.gpu_id}")
    print(f"exec_mode={config.exec_mode}")
    print(f"http=http://{config.connect_host}:{config.http_port}")
    print(f"ws=ws://{config.connect_host}:{config.ws_port}")
    print(f"pid={pid}")
    print(f"log={local_log_path()}")


# The viewer log lives in the user's private ~/.cache/warpcraft, not under a
# shared /tmp name another account could pre-create or link elsewhere.
def local_log_path() -> Path:
    return private_state_dir() / "local_viewer.log"


def local_log_tail(*, lines: int = 80) -> str:
    log_path = local_log_path()
    if not log_path.exists():
        return ""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    tail = "\n".join(text.splitlines()[-lines:])
    return tail


def main() -> int:
    config = parse_args()
    launch_start_s = time.perf_counter()
    proc: subprocess.Popen | None = None
    # The child has its own session. The launcher forwards one stop request,
    # rather than racing a terminal's group interrupt with a second signal.
    # Closing the terminal or losing SSH sends SIGHUP, which never reaches the
    # child's session, so the launcher stops the child then too.
    previous_handlers = {signum: signal.signal(signum, signal.default_int_handler)
                         for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        try:
            run_timed_step("preflight_runtime_imports", preflight_runtime_imports)
            run_timed_step("check_http_port", check_listener_available, config.host, config.http_port)
            run_timed_step("check_ws_port", check_listener_available, config.host, config.ws_port)
            proc = run_timed_step("launch_viewer", launch_viewer, config)
            run_timed_step(
                "verify_http", wait_for_http,
                f"http://{config.connect_host}:{config.http_port}", proc=proc,
            )
            run_timed_step("verify_ws", wait_for_ws, config, proc=proc)
        except Exception as exc:
            print(f"viewer launch failed: {exc}", file=sys.stderr)
            if proc is not None:
                print(local_log_tail(), file=sys.stderr)
            return 1

        log_timing(f"launch workflow completed in {elapsed_ms(launch_start_s):.1f} ms")
        print_summary(config, pid=proc.pid)
        exit_code = proc.wait()
        return exit_code if exit_code >= 0 else 128 - exit_code
    except KeyboardInterrupt:
        log_timing("interrupted — terminating viewer")
        return 0
    finally:
        # Cleanup remains bounded even if another interrupt arrives while the
        # viewer drains its connection tasks and closes the CUDA context.
        for signum in previous_handlers:
            signal.signal(signum, signal.SIG_IGN)
        try:
            if proc is not None and proc.poll() is None:
                stop_owned_viewer(proc)
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
