from __future__ import annotations

import subprocess
import pytest
pytestmark = pytest.mark.slow

import importlib.util
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_web_viewer_server_on_h100.py"


def load_launcher_module():
    spec = importlib.util.spec_from_file_location("run_web_viewer_server_on_h100", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_h100_viewer_launcher_explicit_target_and_default_render_settings() -> None:
    launcher = load_launcher_module()
    config = launcher.ViewerLaunchConfig(remote_host="viewer.example.test", remote_run_dir="/srv/warpcraft", viewer_gpu=5)
    identity = launcher.RemoteIdentity(public_ip="203.0.113.10", user="ubuntu")

    assert config.remote_host == "viewer.example.test"
    assert config.remote_run_dir == "/srv/warpcraft"
    assert config.viewer_gpu == 5
    assert config.http_port == 8084
    assert config.ws_port == 8085
    assert config.env_name == "many_rooms"
    assert config.render_width == 512
    assert config.render_height == 512
    assert config.target_fps == 128.0
    assert config.remote_host_bind is None
    assert launcher.resolve_remote_host_bind(config) == "0.0.0.0"
    assert launcher.resolve_browser_host(identity) == "203.0.113.10"


def test_h100_viewer_launcher_remote_bind_override() -> None:
    launcher = load_launcher_module()
    identity = launcher.RemoteIdentity(public_ip="203.0.113.10", user="ubuntu")
    config = launcher.ViewerLaunchConfig(
        remote_host="viewer.example.test", remote_run_dir="/srv/warpcraft", viewer_gpu=5,
        remote_host_bind="10.0.0.1",
    )

    assert launcher.resolve_remote_host_bind(config) == "10.0.0.1"
    assert launcher.resolve_browser_host(identity) == "203.0.113.10"


def test_h100_viewer_launcher_parse_args_use_direct_browser_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = load_launcher_module()
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_web_viewer_server_on_h100.py", "--remote-host", "viewer.example.test",
         "--remote-run-dir", "/srv/warpcraft", "--viewer-gpu", "5"],
    )

    config = launcher.parse_args()

    assert config.http_port == 8084
    assert config.ws_port == 8085


def test_h100_viewer_launcher_cli_help_boots_without_import_errors() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        cwd=str(SCRIPT_PATH.parents[1]),
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    assert "usage:" in result.stdout.lower()


def test_h100_viewer_launcher_commands_keep_sync_and_process_restart_guards() -> None:
    launcher = load_launcher_module()
    config = launcher.ViewerLaunchConfig(remote_host="viewer.example.test", remote_run_dir="/srv/warpcraft", viewer_gpu=5)
    identity = launcher.RemoteIdentity(public_ip="203.0.113.10", user="ubuntu")

    rsync_command = launcher.rsync_command(config)
    remote_command = launcher.remote_viewer_command(
        config, remote_host_bind="0.0.0.0"
    )
    browser_url = launcher.browser_http_url(config, browser_host=launcher.resolve_browser_host(identity))

    assert "--exclude" in rsync_command
    assert ".git" in rsync_command
    assert "uv.lock" not in rsync_command
    assert "--delete" in rsync_command

    assert "CUDA_VISIBLE_DEVICES=5" in remote_command
    assert "setsid -f bash -lc" in remote_command
    assert "viewer wrapper starting" in remote_command
    assert "python3 -u warpcraft/utils/web_viewer.py --env many_rooms" in remote_command
    assert '"$HOME"/.cache/warpcraft/viewer.log' in remote_command
    assert "8084" in remote_command
    assert "8085" in remote_command
    assert "--render-width 512" in remote_command
    assert "--render-height 512" in remote_command
    assert browser_url == "http://203.0.113.10:8084"


def test_h100_viewer_launcher_browser_url_uses_public_ip() -> None:
    launcher = load_launcher_module()
    identity = launcher.RemoteIdentity(public_ip="203.0.113.10", user="ubuntu")
    config = launcher.ViewerLaunchConfig(
        remote_host="viewer.example.test", remote_run_dir="/srv/warpcraft", viewer_gpu=5,
        http_port=8084,
        ws_port=8085,
    )

    remote_command = launcher.remote_viewer_command(
        config, remote_host_bind="0.0.0.0"
    )
    browser_url = launcher.browser_http_url(
        config,
        browser_host=launcher.resolve_browser_host(identity),
    )

    assert "--host 0.0.0.0" in remote_command
    assert "8084" in remote_command
    assert "8085" in remote_command
    assert browser_url == "http://203.0.113.10:8084"


def test_h100_viewer_launcher_keeps_its_state_in_a_private_directory(tmp_path) -> None:
    # The log, the sync marker and the PID record used fixed /tmp names that
    # any account on the GPU host could create first or link elsewhere. They
    # now live in the remote user's ~/.cache/warpcraft, created 0700 before
    # the stop and the launch touch it.
    import os
    import stat

    launcher = load_launcher_module()
    config = launcher.ViewerLaunchConfig(remote_host="viewer.example.test", remote_run_dir="/srv/warpcraft", viewer_gpu=5)
    remote_command = launcher.remote_viewer_command(config, remote_host_bind="0.0.0.0")
    # The one /tmp name left is the PID record older launchers wrote, which
    # the stop still reads (with the ownership check) so it can end their viewer.
    legacy_record = f"/tmp/{launcher.viewer_process_marker(config)}.pid"
    assert "/tmp" not in remote_command.replace(legacy_record, "")
    assert '"$HOME"/.cache/warpcraft/viewer.log' in remote_command
    state_dir = tmp_path / ".cache/warpcraft"
    state_dir.mkdir(parents=True, mode=0o755)
    state_dir.chmod(0o755)
    subprocess.run(["bash", "-c", f"{launcher.REMOTE_STATE_SETUP} && {launcher.stop_owned_viewer_command(config)}"],
                   env=dict(os.environ, HOME=str(tmp_path)), check=True)
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700


def test_h100_viewer_launcher_waits_for_real_ws_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = load_launcher_module()
    config = launcher.ViewerLaunchConfig(remote_host="viewer.example.test", remote_run_dir="/srv/warpcraft", viewer_gpu=5, ws_port=8087)
    commands: list[list[str]] = []
    results = iter(
        [
            subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="connection refused"),
            subprocess.CompletedProcess(args=[], returncode=0, stdout="noop x1 -> /tmp/ai_viewer/do_00_noop_1.jpg\n", stderr=""),
        ]
    )

    def fake_run_best_effort(command: list[str], *, cwd=None):
        commands.append(command)
        return next(results)

    monkeypatch.setattr(launcher, "run_best_effort", fake_run_best_effort)
    monkeypatch.setattr(launcher.time, "sleep", lambda _seconds: None)

    launcher.wait_for_browser_ws(config, browser_host="203.0.113.10", attempts=2, sleep_s=0.0)

    expected = [
        launcher.sys.executable,
        "-m",
        "warpcraft.utils.ai_viewer",
        "--host",
        "203.0.113.10",
        "--port",
        "8087",
        "do",
        "noop",
    ]
    assert commands == [expected, expected]


def test_h100_viewer_launcher_accepts_busy_ws_as_live_server(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = load_launcher_module()
    config = launcher.ViewerLaunchConfig(remote_host="viewer.example.test", remote_run_dir="/srv/warpcraft", viewer_gpu=5, ws_port=8087)
    commands: list[list[str]] = []

    def fake_run_best_effort(command: list[str], *, cwd=None):
        commands.append(command)
        return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="viewer busy")

    monkeypatch.setattr(launcher, "run_best_effort", fake_run_best_effort)
    monkeypatch.setattr(launcher.time, "sleep", lambda _seconds: None)

    launcher.wait_for_browser_ws(config, browser_host="203.0.113.10", attempts=2, sleep_s=0.0)

    expected = [
        launcher.sys.executable,
        "-m",
        "warpcraft.utils.ai_viewer",
        "--host",
        "203.0.113.10",
        "--port",
        "8087",
        "do",
        "noop",
    ]
    assert commands == [expected]
