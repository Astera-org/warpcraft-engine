#!/usr/bin/env python3
from __future__ import annotations

# Robust remote H100 web-viewer launcher.
#
# File map:
#   CLI parsing and typed launch config
#   local/remote command builders
#   sync / restart / tunnel orchestration
#   endpoint verification and failure diagnostics
#
# This script exists so the viewer launch path is one explicit, repeatable
# workflow instead of a fragile sequence of ad hoc shell commands.
import argparse
import datetime as dt
import hashlib
import json
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from warpcraft.utils.private_state import PRIVATE_STATE_RELATIVE_DIR
from warpcraft.utils.viewer_constants import DEFAULT_TARGET_FPS


DEFAULT_ENV = "many_rooms"
DEFAULT_VIEWER_GPU = 0
DEFAULT_EXEC_MODE = 1
DEFAULT_HTTP_PORT = 8084
DEFAULT_WS_PORT = 8085
DEFAULT_RENDER_WIDTH = 512
DEFAULT_RENDER_HEIGHT = 512
# The viewer log, the sync marker and PID records live in the remote user's
# private ~/.cache/warpcraft (0700), not under shared /tmp names another
# account could pre-create or link elsewhere. Shell commands name them through
# "$HOME", which the remote shell expands; scp paths are relative to home.
REMOTE_STATE_DIR = '"$HOME"/' + PRIVATE_STATE_RELATIVE_DIR
REMOTE_STATE_SETUP = f"(umask 077 && mkdir -p {REMOTE_STATE_DIR}) && chmod 700 {REMOTE_STATE_DIR}"
REMOTE_LOG_NAME = "viewer.log"
REMOTE_SYNC_INFO_NAME = "viewer_sync_info.json"


def remote_state_path(name: str) -> str:
    # A shell word naming a file in the remote private state directory.
    return f"{REMOTE_STATE_DIR}/{shlex.quote(name)}"
LOCAL_SYNC_EXCLUDES = (".git", "__pycache__", ".pytest_cache", ".venv")
REMOTE_VIEWER_RUNTIME_DEPS = ("warp", "torch")
REMOTE_VIEWER_DEAD_MARKERS = ("[launcher] viewer exited", "[launcher] viewer died by signal")


@dataclass(frozen=True)
class ViewerLaunchConfig:
    remote_host: str
    remote_run_dir: str
    env_name: str = DEFAULT_ENV
    viewer_gpu: int = DEFAULT_VIEWER_GPU
    exec_mode: int = DEFAULT_EXEC_MODE
    remote_host_bind: str | None = None
    http_port: int = DEFAULT_HTTP_PORT
    ws_port: int = DEFAULT_WS_PORT
    render_width: int = DEFAULT_RENDER_WIDTH
    render_height: int = DEFAULT_RENDER_HEIGHT
    target_fps: float = DEFAULT_TARGET_FPS
    world_seed: int | None = None
    new_memory_maze_bank: str = ""
    policy_checkpoint: str = ""
    stop: bool = False

    def __post_init__(self) -> None:
        # rsync --delete must target a dedicated run directory.
        path = PurePosixPath(self.remote_run_dir)
        forbidden = {"/", "/home", "/root", "/tmp", "/var", "/usr", "/etc", "/opt", "/Users"}
        if (not path.parts or ".." in path.parts or "~" in path.parts or str(path) in forbidden
                or (len(path.parts) == 3 and path.parts[1] in {"home", "Users"})):
            raise ValueError("remote_run_dir must be a dedicated project run directory")
        if not (1 <= self.http_port <= 65535 and 1 <= self.ws_port <= 65535) or self.http_port == self.ws_port:
            raise ValueError("HTTP and WebSocket ports must be distinct values in 1..65535")


@dataclass(frozen=True)
class RemoteIdentity:
    public_ip: str
    user: str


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote-host", required=True, help="SSH target: user@host or configured alias.")
    parser.add_argument("--remote-run-dir", required=True, help="Dedicated project directory on the remote host.")
    parser.add_argument("--env", dest="env_name", default=DEFAULT_ENV)
    parser.add_argument("--viewer-gpu", type=int, default=DEFAULT_VIEWER_GPU, help="Physical GPU index assigned to this viewer.")
    parser.add_argument("--exec-mode", type=int, default=DEFAULT_EXEC_MODE)
    parser.add_argument("--remote-host-bind")
    parser.add_argument("--http-port", type=int, default=DEFAULT_HTTP_PORT)
    parser.add_argument("--ws-port", type=int, default=DEFAULT_WS_PORT)
    parser.add_argument("--render-width", type=int, default=DEFAULT_RENDER_WIDTH)
    parser.add_argument("--render-height", type=int, default=DEFAULT_RENDER_HEIGHT)
    parser.add_argument("--target-fps", type=float, default=DEFAULT_TARGET_FPS)
    parser.add_argument("--world-seed", type=int, default=None, help="World seed forwarded to the viewer (--world-seed).")
    parser.add_argument("--new-memory-maze-bank", type=str, default="", help="Path to bank .npz for new_memory_maze.")
    parser.add_argument("--policy-checkpoint", type=str, default="", help="Path to a trained PPO checkpoint for policy-driven mode.")
    parser.add_argument("--stop", action="store_true", help="Stop only the viewer owned by this run directory and port pair.")
    return ViewerLaunchConfig(**vars(parser.parse_args()))


def run_checked(command: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=str(cwd) if cwd is not None else None,
        check=True,
        text=True,
        capture_output=True,
    )


def run_best_effort(command: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=str(cwd) if cwd is not None else None,
        check=False,
        text=True,
        capture_output=True,
    )


# Every ssh, scp and rsync call ends its options with `--`, so a remote host
# value that starts with "-" is a destination, never an option such as
# -oProxyCommand.
def ssh_command(config: ViewerLaunchConfig, remote_command: str) -> list[str]:
    return ["ssh", "--", config.remote_host, remote_command]


def rsync_command(config: ViewerLaunchConfig) -> list[str]:
    parts = ["rsync", "-a", "--delete"]
    for pattern in LOCAL_SYNC_EXCLUDES:
        parts.extend(["--exclude", pattern])
    parts.extend(["--", f"{REPO_ROOT}/", f"{config.remote_host}:{config.remote_run_dir}/"])
    return parts


def viewer_process_marker(config: ViewerLaunchConfig) -> str:
    directory = hashlib.sha256(config.remote_run_dir.encode()).hexdigest()[:12]
    return f"warpcraft-viewer-{directory}-{config.http_port}-{config.ws_port}"


# How long a stopped viewer gets to shut down before its process group is
# killed. A viewer stopped during cold CUDA compilation can take minutes.
VIEWER_STOP_GRACE_S = 120


def stop_owned_viewer_command(config: ViewerLaunchConfig) -> str:
    marker = viewer_process_marker(config)
    pid_path = remote_state_path(f"{marker}.pid")
    # Launchers before the private state directory recorded the PID under
    # /tmp; a viewer one of them started is stopped through that record too,
    # or it would keep the ports and block every later launch. Any account
    # can read the marker from ps and plant that name, so only a record this
    # user owns (not a link) is read, and one that names no viewer of ours is
    # dropped instead of failing the stop.
    legacy_pid_path = shlex.quote(f"/tmp/{marker}.pid")
    grace_polls = int(VIEWER_STOP_GRACE_S * 2)
    # The ownership marker can follow long paths; inspect the complete argv even
    # when the remote shell reports a narrow terminal width. A stopped viewer
    # keeps its PID record until its whole process group has exited: dropping
    # it at the SIGTERM orphaned a viewer still shutting down, which then held
    # the ports with nothing left to stop it. Past the grace period the group
    # is killed. The group counts as alive while any member is not a zombie:
    # Linux keeps an exited, unreaped child in its group.
    return (
        'viewer_group_alive() { ps -A -o pgid= -o stat= | '
        'awk -v group="$1" \'$1 == group && $2 !~ /^Z/ { alive = 1 } END { exit !alive }\'; }; '
        f"for pid_path in {pid_path} {legacy_pid_path}; do "
        f'legacy_record=0; [ "$pid_path" = {legacy_pid_path} ] && legacy_record=1; '
        'if [ "$legacy_record" = 1 ] && { [ ! -O "$pid_path" ] || [ -L "$pid_path" ]; }; then continue; fi; '
        'if [ -f "$pid_path" ]; then '
        'read -r owned_pid < "$pid_path"; '
        'case "$owned_pid" in ""|*[!0-9]*) '
        'if [ "$legacy_record" = 1 ]; then rm -f "$pid_path"; continue; fi; '
        'echo "invalid viewer PID" >&2; exit 1;; esac; '
        'command -v ps >/dev/null 2>&1 || { '
        'echo "ps is required to verify viewer ownership" >&2; exit 1; }; '
        'if owned_args=$(ps -ww -p "$owned_pid" -o args=); then :; else '
        'viewer_inspection_status=$?; '
        'if [ "$viewer_inspection_status" -ne 1 ] || kill -0 "$owned_pid" 2>/dev/null; then '
        'echo "could not inspect viewer PID" >&2; exit 1; fi; fi; '
        f'case "$owned_args" in *{marker}*) kill -TERM -- -"$owned_pid" 2>/dev/null || true; '
        f'polls=0; while viewer_group_alive "$owned_pid" && [ "$polls" -lt {grace_polls} ]; do '
        'sleep 0.5; polls=$((polls + 1)); done; '
        'if viewer_group_alive "$owned_pid"; then '
        'echo "viewer did not stop after SIGTERM; killing it" >&2; '
        'kill -KILL -- -"$owned_pid" 2>/dev/null || true; '
        'polls=0; while viewer_group_alive "$owned_pid" && [ "$polls" -lt 20 ]; do '
        'sleep 0.5; polls=$((polls + 1)); done; fi; '
        'if viewer_group_alive "$owned_pid"; then echo "viewer did not exit" >&2; exit 1; fi;; '
        '"") ;; *) if [ "$legacy_record" = 0 ]; then '
        'echo "viewer PID belongs to another process" >&2; exit 1; fi;; esac; '
        'rm -f "$pid_path"; fi; done'
    )


# Wait up to 5 s for the viewer's ports to free; fail if they stay taken.
# Without lsof the check passed silently, so lsof is required.
def viewer_ports_free_command(config: ViewerLaunchConfig) -> str:
    return (
        'command -v lsof >/dev/null 2>&1 || { echo "lsof is required to check the viewer ports" >&2; exit 1; }; '
        "for attempt in $(seq 1 50); do "
        f"listeners=$(lsof -tiTCP:{config.http_port} -sTCP:LISTEN; lsof -tiTCP:{config.ws_port} -sTCP:LISTEN); "
        '[ -z "$listeners" ] && break; sleep 0.1; done; '
        '[ -z "$listeners" ] || { echo "viewer port is occupied by an unrelated service" >&2; exit 1; }'
    )


# The detached wrapper around the viewer. Its PID, the process group's, is
# the record the stop command reads; it logs how the viewer exited.
def viewer_wrapper_script(config: ViewerLaunchConfig, *, viewer_command: str, remote_log: str) -> str:
    pid_path = remote_state_path(f"{viewer_process_marker(config)}.pid")
    return (
        f"umask 077; echo $$ > {pid_path}; "
        # A TERM handler (not an ignore, which the viewer would inherit)
        # keeps the wrapper, and so the PID record, until the viewer
        # exits; without it bash exits at once and its EXIT trap drops
        # the record while the viewer is still shutting down.
        "trap : TERM; "
        f"trap {shlex.quote(f'rm -f {pid_path}')} EXIT; "
        "echo \"[launcher] viewer wrapper starting $(date -Is)\"; "
        "echo \"[launcher] wrapper pid=$$ ppid=$PPID\"; "
        f"export CUDA_VISIBLE_DEVICES={config.viewer_gpu}; "
        "export PYTHONFAULTHANDLER=1; "
        f"{viewer_command} </dev/null >>{remote_log} 2>&1; "
        "status=$?; "
        "echo \"[launcher] viewer exited $(date -Is) status=$status\" >>"
        f"{remote_log}; "
        "if [ \"$status\" -ge 128 ]; then "
        "signal=$(($status - 128)); "
        "echo \"[launcher] viewer died by signal=$signal\" >>"
        f"{remote_log}; "
        "fi"
    )


def remote_viewer_command(
    config: ViewerLaunchConfig, *, remote_host_bind: str
) -> str:
    viewer_args = [
        "uv",
        "run",
        "--frozen",
        "python3",
        "-u",
        "warpcraft/utils/web_viewer.py",
        "--env",
        config.env_name,
        "--exec-mode",
        str(config.exec_mode),
        "--gpu-id",
        "0",
        "--host",
        remote_host_bind,
        "--port",
        str(config.http_port),
        "--ws-port",
        str(config.ws_port),
        "--render-width",
        str(config.render_width),
        "--render-height",
        str(config.render_height),
        "--target-fps",
        str(config.target_fps),
    ]
    if config.world_seed is not None:
        viewer_args.extend(["--world-seed", str(config.world_seed)])
    if config.new_memory_maze_bank:
        viewer_args.extend(["--new-memory-maze-bank", config.new_memory_maze_bank])
    if config.policy_checkpoint:
        viewer_args.extend(["--policy-checkpoint", config.policy_checkpoint])
    viewer_cmd = shlex.join(viewer_args)
    marker = viewer_process_marker(config)
    remote_log = remote_state_path(REMOTE_LOG_NAME)
    launch = (
        f"cd {shlex.quote(config.remote_run_dir)} && "
        f"rm -f {remote_log} && "
        "setsid -f bash -lc "
        + shlex.quote(viewer_wrapper_script(config, viewer_command=viewer_cmd, remote_log=remote_log))
        + f" {shlex.quote(marker)} >{remote_log} 2>&1 && echo launched"
    )
    return (
        "bash -lc "
        + shlex.quote(
            f"{REMOTE_STATE_SETUP} && "
            f"{stop_owned_viewer_command(config)} && "
            f"{viewer_ports_free_command(config)} && "
            f"{launch}"
        )
    )


def resolve_remote_identity(config: ViewerLaunchConfig) -> RemoteIdentity:
    result = run_checked(["ssh", "-G", "--", config.remote_host])
    public_ip: str | None = None
    user: str | None = None
    for line in result.stdout.splitlines():
        if line.startswith("hostname "):
            public_ip = line.split(None, 1)[1]
        elif line.startswith("user "):
            user = line.split(None, 1)[1]
    if not public_ip:
        raise RuntimeError(f"cannot resolve public IP for {config.remote_host}")
    if not user:
        raise RuntimeError(f"cannot resolve user for {config.remote_host}")
    return RemoteIdentity(public_ip=public_ip, user=user)


def resolve_remote_host_bind(config: ViewerLaunchConfig) -> str:
    return config.remote_host_bind or "0.0.0.0"


def resolve_browser_host(identity: RemoteIdentity) -> str:
    return identity.public_ip


def browser_http_url(config: ViewerLaunchConfig, *, browser_host: str) -> str:
    return f"http://{browser_host}:{config.http_port}"


def browser_ws_url(config: ViewerLaunchConfig, *, browser_host: str) -> str:
    return f"ws://{browser_host}:{config.ws_port}"


def preflight_remote_imports(config: ViewerLaunchConfig) -> None:
    import_stmt = ", ".join(REMOTE_VIEWER_RUNTIME_DEPS)
    probe = (
        f"cd {shlex.quote(config.remote_run_dir)} && "
        f"uv run --frozen python3 -c {shlex.quote(f'import {import_stmt}')}"
    )
    result = run_best_effort(ssh_command(config, f"bash -lc {shlex.quote(probe)}"))
    if result.returncode == 0:
        return
    detail = (result.stderr or result.stdout or "").strip()
    raise RuntimeError(
        "remote viewer runtime imports failed — the uv venv at "
        f"{config.remote_run_dir} cannot import "
        f"{', '.join(REMOTE_VIEWER_RUNTIME_DEPS)}.\n"
        "the viewer subprocess would die on first import, then this launcher "
        "would hang polling http on a dead child.  fix: ssh in and run "
        f"`cd {config.remote_run_dir} && uv sync`, or check pyproject.toml "
        "/ uv.lock drift between local and remote.\n"
        f"(ssh said: {detail})"
    )


def _remote_viewer_dead(config: ViewerLaunchConfig) -> str | None:
    quoted_log = remote_state_path(REMOTE_LOG_NAME)
    inner = (
        f"pid=$(grep -E '\\[launcher\\] wrapper pid=' {quoted_log} 2>/dev/null "
        f"| tail -1 | sed -E 's/.*wrapper pid=([0-9]+).*/\\1/'); "
        "if [ -z \"$pid\" ]; then echo NO_WRAPPER_YET; exit 0; fi; "
        "if kill -0 \"$pid\" 2>/dev/null; then echo ALIVE; exit 0; fi; "
        "echo DEAD; "
        f"tail -40 {quoted_log}"
    )
    result = run_best_effort(ssh_command(config, "bash -c " + shlex.quote(inner)))
    if result.returncode != 0:
        return None
    out = result.stdout or ""
    first_line, _, rest = out.partition("\n")
    if first_line.strip() != "DEAD":
        return None
    return rest.strip() or "wrapper PID is dead but log is empty"


# Run from REPO_ROOT as a module, so the probe imports warpcraft from the
# checkout even where the package is not installed.
def viewer_probe_command(config: ViewerLaunchConfig, *, browser_host: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "warpcraft.utils.ai_viewer",
        "--host",
        browser_host,
        "--port",
        str(config.ws_port),
        "do",
        "noop",
    ]


def _check_remote_viewer_alive(
    config: ViewerLaunchConfig,
    remote_identity: RemoteIdentity | None,
    label: str,
) -> None:
    if remote_identity is None:
        return
    marker = _remote_viewer_dead(config)
    if marker is None:
        return
    raise RuntimeError(
        f"remote viewer subprocess died during {label} (saw log marker "
        f"{marker!r}) — see log tail:\n"
        f"{remote_log_tail(config)}"
    )


def wait_for_http(
    url: str,
    *,
    attempts: int = 20,
    sleep_s: float = 0.5,
    config: ViewerLaunchConfig | None = None,
    remote_identity: RemoteIdentity | None = None,
) -> None:
    last_error: str | None = None
    start_s = time.perf_counter()
    for attempt in range(1, attempts + 1):
        if config is not None:
            _check_remote_viewer_alive(config, remote_identity, "http wait")
        result = run_best_effort(["curl", "-I", "--max-time", "3", url])
        if result.returncode == 0:
            log_timing(
                f"http check ok url={url} attempts={attempt}/{attempts} "
                f"elapsed_ms={elapsed_ms(start_s):.1f}"
            )
            return
        last_error = result.stderr or result.stdout
        time.sleep(sleep_s)
    raise RuntimeError(f"http check failed for {url}: {last_error or 'unknown error'}")


def wait_for_browser_ws(
    config: ViewerLaunchConfig,
    *,
    browser_host: str,
    attempts: int = 20,
    sleep_s: float = 0.5,
    remote_identity: RemoteIdentity | None = None,
) -> None:
    last_error: str | None = None
    probe_command = viewer_probe_command(config, browser_host=browser_host)
    start_s = time.perf_counter()
    for attempt in range(1, attempts + 1):
        _check_remote_viewer_alive(config, remote_identity, "browser ws wait")
        result = run_best_effort(probe_command, cwd=REPO_ROOT)
        if result.returncode == 0:
            log_timing(
                f"browser ws check ok url={browser_ws_url(config, browser_host=browser_host)} "
                f"attempts={attempt}/{attempts} elapsed_ms={elapsed_ms(start_s):.1f}"
            )
            return
        last_error = result.stderr or result.stdout
        if "viewer busy" in (last_error or ""):
            log_timing(
                f"browser ws check accepted busy viewer url={browser_ws_url(config, browser_host=browser_host)} "
                f"attempts={attempt}/{attempts} elapsed_ms={elapsed_ms(start_s):.1f}"
            )
            return
        time.sleep(sleep_s)
    raise RuntimeError(
        "browser ws check failed for "
        f"{browser_ws_url(config, browser_host=browser_host)}: {last_error or 'unknown error'}"
    )


def wait_for_remote_http(
    config: ViewerLaunchConfig,
    *,
    remote_host_bind: str,
    remote_identity: RemoteIdentity | None = None,
    # Globo at 1024×1024×256 finishes world-gen + texture atlas + warp
    # kernel cache priming in ~30–60 s on a cold cache.  10 s was too
    # short — the launcher gave up while the viewer was still
    # constructing.  120 attempts × 0.5 s = 60 s ceiling, plenty of
    # headroom for the cold path while still failing fast on a real
    # bind error.
    attempts: int = 120,
    sleep_s: float = 0.5,
) -> None:
    last_error: str | None = None
    check_host = "localhost" if remote_host_bind == "0.0.0.0" else remote_host_bind
    remote_url = f"http://{check_host}:{config.http_port}"
    start_s = time.perf_counter()
    for attempt in range(1, attempts + 1):
        _check_remote_viewer_alive(config, remote_identity, "remote http wait")
        result = run_best_effort(
            ssh_command(
                config,
                f"curl -I --max-time 3 {shlex.quote(remote_url)}",
            )
        )
        if result.returncode == 0:
            log_timing(
                f"remote http check ok url={remote_url} attempts={attempt}/{attempts} "
                f"elapsed_ms={elapsed_ms(start_s):.1f}"
            )
            return
        last_error = result.stderr or result.stdout
        time.sleep(sleep_s)
    raise RuntimeError(f"remote http check failed for {remote_url}: {last_error or 'unknown error'}")


def current_commit() -> str:
    return run_checked(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).stdout.strip()


def working_tree_dirty() -> bool:
    return bool(run_checked(["git", "status", "--short"], cwd=REPO_ROOT).stdout.strip())


def sync_metadata_payload(config: ViewerLaunchConfig) -> dict[str, object]:
    return {
        "commit": current_commit(),
        "dirty": working_tree_dirty(),
        "env": config.env_name,
        "viewer_gpu": config.viewer_gpu,
        "http_port": config.http_port,
        "ws_port": config.ws_port,
        "remote_run_dir": config.remote_run_dir,
        "timestamp_epoch_s": time.time(),
    }


def ensure_remote_uv(config: ViewerLaunchConfig) -> None:
    # Fail fast if `uv` is not on the remote's PATH. The viewer entrypoint is
    # `uv run python3 warpcraft/utils/web_viewer.py ...` (see remote_viewer_command), so
    # a missing uv would otherwise blow up deep in the pipeline, after we've
    # already rsync'd the full source tree and killed the old viewer.
    check = run_best_effort(
        ssh_command(config, "bash -lc 'command -v uv >/dev/null 2>&1'"),
    )
    if check.returncode == 0:
        return
    detail = (check.stderr or check.stdout or "").strip()
    message = (
        f"uv is not available on {config.remote_host}. "
        "The viewer entrypoint uses `uv run python3`.\n"
        "Install uv on the remote host and add it to PATH before launching the viewer."
    )
    if detail:
        message += f"\n(ssh said: {detail})"
    raise RuntimeError(message)


def ensure_remote_run_dir(config: ViewerLaunchConfig) -> None:
    run_checked(ssh_command(config, f"mkdir -p {shlex.quote(config.remote_run_dir)}"))


def sync_current_tree(config: ViewerLaunchConfig) -> None:
    rsync_start_s = time.perf_counter()
    run_checked(rsync_command(config))
    log_timing(f"rsync tree completed in {elapsed_ms(rsync_start_s):.1f} ms")
    payload = json.dumps(sync_metadata_payload(config), indent=2, sort_keys=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
        handle.write(payload)
        temp_path = Path(handle.name)
    try:
        scp_start_s = time.perf_counter()
        run_checked(ssh_command(config, REMOTE_STATE_SETUP))
        run_checked(
            [
                "scp",
                "--",
                str(temp_path),
                f"{config.remote_host}:{PRIVATE_STATE_RELATIVE_DIR}/{REMOTE_SYNC_INFO_NAME}",
            ]
        )
        log_timing(f"scp sync marker completed in {elapsed_ms(scp_start_s):.1f} ms")
    finally:
        temp_path.unlink(missing_ok=True)


def restart_remote_viewer(config: ViewerLaunchConfig, *, remote_host_bind: str) -> None:
    result = run_checked(ssh_command(config, remote_viewer_command(config, remote_host_bind=remote_host_bind)))
    if "launched" not in result.stdout:
        raise RuntimeError("remote viewer launch did not confirm start")


def verify_remote_http(
    config: ViewerLaunchConfig,
    *,
    remote_host_bind: str,
    remote_identity: RemoteIdentity | None = None,
) -> None:
    wait_for_remote_http(
        config, remote_host_bind=remote_host_bind, remote_identity=remote_identity,
    )


def verify_browser_http(
    config: ViewerLaunchConfig,
    *,
    browser_host: str,
    remote_identity: RemoteIdentity | None = None,
) -> None:
    wait_for_http(
        browser_http_url(config, browser_host=browser_host),
        config=config,
        remote_identity=remote_identity,
    )


def verify_browser_ws(
    config: ViewerLaunchConfig,
    *,
    browser_host: str,
    remote_identity: RemoteIdentity | None = None,
) -> None:
    wait_for_browser_ws(
        config, browser_host=browser_host, remote_identity=remote_identity,
    )


def remote_log_tail(config: ViewerLaunchConfig, *, lines: int = 80) -> str:
    result = run_best_effort(ssh_command(config, f"tail -n {lines} {remote_state_path(REMOTE_LOG_NAME)} || true"))
    return (result.stdout or "") + (result.stderr or "")


def verify_sync_marker(config: ViewerLaunchConfig) -> None:
    expected_commit = current_commit()
    marker_command = (
        "python3 - <<'PY'\n"
        "import json\n"
        "from pathlib import Path\n"
        f"path = Path.home() / {PRIVATE_STATE_RELATIVE_DIR!r} / {REMOTE_SYNC_INFO_NAME!r}\n"
        "if not path.exists():\n"
        "    print('STALE')\n"
        "    raise SystemExit(0)\n"
        "data = json.loads(path.read_text(encoding='utf-8'))\n"
        f"print('SYNCED' if data.get('commit') == {expected_commit!r} else 'STALE')\n"
        "PY"
    )
    result = run_checked(ssh_command(config, marker_command))
    if "SYNCED" not in result.stdout:
        raise RuntimeError("remote run dir is stale after sync")


def print_summary(
    config: ViewerLaunchConfig,
    *,
    remote_host_bind: str,
    browser_host: str,
    remote_identity: RemoteIdentity,
) -> None:
    print(f"remote_host={config.remote_host}")
    print(f"remote_run_dir={config.remote_run_dir}")
    print(f"env={config.env_name}")
    print(f"world_seed={config.world_seed}")
    print(f"viewer_gpu={config.viewer_gpu}")
    print(f"remote_bind={remote_host_bind}")
    print(f"remote_http=http://{remote_host_bind}:{config.http_port}")
    print(f"browser_http={browser_http_url(config, browser_host=browser_host)}")
    print(f"browser_ws={browser_ws_url(config, browser_host=browser_host)}")
    print(f"public_ip={remote_identity.public_ip}")
    print(f"remote_log=~/{PRIVATE_STATE_RELATIVE_DIR}/{REMOTE_LOG_NAME}")
    print(f"sync_info=~/{PRIVATE_STATE_RELATIVE_DIR}/{REMOTE_SYNC_INFO_NAME}")


def main() -> int:
    config = parse_args()
    if config.stop:
        run_checked(ssh_command(config, "bash -lc " + shlex.quote(stop_owned_viewer_command(config))))
        print("Stopped the owned viewer, if running")
        return 0
    launch_start_s = time.perf_counter()
    remote_identity: RemoteIdentity | None = None
    try:
        run_timed_step("ensure_remote_uv", ensure_remote_uv, config)
        run_timed_step("ensure_remote_run_dir", ensure_remote_run_dir, config)
        remote_identity = run_timed_step(
            "resolve_remote_identity",
            resolve_remote_identity,
            config,
        )
        remote_host_bind = resolve_remote_host_bind(config)
        browser_host = resolve_browser_host(remote_identity)
        run_timed_step("sync_current_tree", sync_current_tree, config)
        run_timed_step("verify_sync_marker", verify_sync_marker, config)
        run_timed_step("preflight_remote_imports", preflight_remote_imports, config)
        run_timed_step(
            "restart_remote_viewer",
            restart_remote_viewer,
            config,
            remote_host_bind=remote_host_bind,
        )
        run_timed_step(
            "verify_remote_http",
            verify_remote_http,
            config,
            remote_host_bind=remote_host_bind,
            remote_identity=remote_identity,
        )
        run_timed_step(
            "verify_browser_http",
            verify_browser_http,
            config,
            browser_host=browser_host,
            remote_identity=remote_identity,
        )
        run_timed_step(
            "verify_browser_ws",
            verify_browser_ws,
            config,
            browser_host=browser_host,
            remote_identity=remote_identity,
        )
    except Exception as exc:
        print(f"viewer launch failed: {exc}", file=sys.stderr)
        if remote_identity is not None:
            print(remote_log_tail(config), file=sys.stderr)
        return 1

    log_timing(f"launch workflow completed in {elapsed_ms(launch_start_s):.1f} ms")
    print_summary(
        config,
        remote_host_bind=remote_host_bind,
        browser_host=browser_host,
        remote_identity=remote_identity,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
