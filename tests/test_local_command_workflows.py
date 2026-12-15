from __future__ import annotations

# Execute Make through a local SSH transport that runs the real trainer.
# Process cleanup is checked against live, headless simulation children; none
# of these checks starts a browser viewer or measures CPU performance.
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

import pytest

from scripts.run_web_viewer_server_on_h100 import (
    ViewerLaunchConfig, stop_owned_viewer_command, viewer_process_marker,
)

ROOT = Path(__file__).resolve().parents[1]

# These drive bash, make and POSIX process groups and signals.
pytestmark = pytest.mark.skipif(os.name == "nt", reason="needs bash, make and POSIX process groups")


def test_make_runs_real_training_and_reports_transport_failure(tmp_path):
    executable = tmp_path / "bin/ssh"
    executable.parent.mkdir()
    executable.write_text(f"#!{sys.executable}\n" + '''import os, subprocess, sys
if "local-fixture" not in sys.argv:
    print("fixture transport refused connection", file=sys.stderr)
    sys.exit(74)
sys.exit(subprocess.run(["bash", "-c", sys.argv[-1]]).returncode)
''')
    executable.chmod(0o755)
    directory = tmp_path / "training checkout's path"
    directory.symlink_to(ROOT, target_is_directory=True)
    environment = dict(os.environ, PATH=str(executable.parent) + os.pathsep + os.environ["PATH"])
    result = subprocess.run(["make", "train", "host=local-fixture", "gpu=0", f"folder={directory}",
                             "env=escape_room", "num_envs=2", "num_steps_per_env=8",
                             "max_iterations=1", "exec_mode=0"], cwd=ROOT, env=environment,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "'iterations_completed': 1.0" in result.stdout
    for target, extra in (("train-ppo", "ppo_extra=--help"), ("train-dreamer", "dreamer_extra=--help")):
        result = subprocess.run(["make", target, "host=local-fixture", "gpu=0", f"folder={directory}", extra],
                                cwd=ROOT, env=environment, capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "usage:" in result.stdout
    for target in ("train", "run"):
        result = subprocess.run(["make", target, "host=unreachable-fixture", "gpu=0", f"folder={directory}",
                                 "HTTP_PORT=18123", "WS_PORT=18124"], cwd=ROOT, env=environment,
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
        assert result.returncode != 0
        assert "Viewer is up" not in result.stdout
        assert "fixture transport refused connection" in result.stderr
    result = subprocess.run(["make", "run", "host=local-fixture", "gpu=0", "folder=/"],
                            cwd=ROOT, env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert "dedicated project run directory" in result.stderr


@pytest.mark.parametrize("terminal_columns", [80, 4096], ids=["narrow", "wide"])
def test_owned_stop_preserves_an_unrelated_simulation_process(tmp_path, monkeypatch, terminal_columns):
    # Ownership markers must survive narrow CI process listings as well as long
    # checkout/test paths. Both children run real simulations before stopping.
    monkeypatch.setenv("COLUMNS", str(terminal_columns))
    child_script = tmp_path / "headless_process.py"
    child_script.write_text('''import json, socket, sys, time
from pathlib import Path
import numpy as np
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.source_world import SourceWorld, SpawnPose
voxels = np.zeros((16,16,16), dtype=np.uint8)
voxels[:,:,:2] = 3
env = create_world(source_world=SourceWorld(voxels,spawn=SpawnPose(8.5,8.5,2.)),
    world_shape=voxels.shape,num_worlds=1,exec_mode=0,auto_reset=False,render_width=8,render_height=8)
for _ in range(10):
    env.step()
    env.render(force=True)
listener = socket.socket()
listener.bind(("127.0.0.1",0))
listener.listen()
Path(sys.argv[1]).write_text(json.dumps({"port":listener.getsockname()[1]}))
while True: time.sleep(1)
''')
    config = ViewerLaunchConfig(remote_host="viewer.example.test", remote_run_dir=str(tmp_path), viewer_gpu=5, http_port=18123, ws_port=18124)
    marker = viewer_process_marker(config)
    # The PID record lives in the private ~/.cache/warpcraft; the bash side
    # runs with a scratch HOME so the test never touches the real one.
    home_env = dict(os.environ, HOME=str(tmp_path))
    pid_path = tmp_path / ".cache/warpcraft" / f"{marker}.pid"
    pid_path.parent.mkdir(parents=True)
    processes = []
    try:
        for name in (marker, "unrelated-simulation"):
            ready = tmp_path / f"{name}.ready"
            process = subprocess.Popen([sys.executable, str(child_script), str(ready), name],
                                       cwd=ROOT, start_new_session=True, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.PIPE, text=True)
            processes.append(process)
            deadline = time.monotonic() + 30
            while not ready.exists() and time.monotonic() < deadline:
                assert process.poll() is None, process.stderr.read()
                time.sleep(0.05)
            assert ready.exists()
            assert json.loads(ready.read_text())["port"] > 0
        owned, unrelated = processes
        # A minimal remote image may lack ps. Failing ownership inspection
        # must preserve the PID record and both live simulations.
        pid_path.write_text(str(owned.pid))
        empty_path = tmp_path / "empty-command-path"
        empty_path.mkdir()
        unavailable_ps = dict(home_env, PATH=str(empty_path))
        bash_executable = shutil.which("bash")
        assert bash_executable is not None
        result = subprocess.run([bash_executable, "-c", stop_owned_viewer_command(config)],
                                env=unavailable_ps, capture_output=True, text=True)
        assert result.returncode != 0
        assert "ps is required" in result.stderr
        assert pid_path.read_text() == str(owned.pid)
        assert owned.poll() is None and unrelated.poll() is None
        failing_ps = empty_path / "ps"
        for inspection_status in (1, 2):
            failing_ps.write_text(f"#!{bash_executable}\nexit {inspection_status}\n")
            failing_ps.chmod(0o755)
            result = subprocess.run([bash_executable, "-c", stop_owned_viewer_command(config)],
                                    env=unavailable_ps, capture_output=True, text=True)
            assert result.returncode != 0
            assert "could not inspect viewer PID" in result.stderr
            assert pid_path.read_text() == str(owned.pid)
            assert owned.poll() is None and unrelated.poll() is None
        pid_path.write_text(str(unrelated.pid))
        for _ in range(10):
            result = subprocess.run(["bash", "-c", stop_owned_viewer_command(config)], env=home_env, capture_output=True, text=True)
            assert result.returncode != 0
            assert unrelated.poll() is None
        pid_path.write_text(str(owned.pid))
        subprocess.run(["bash", "-c", stop_owned_viewer_command(config)], env=home_env, check=True)
        owned.wait(timeout=5)
        assert unrelated.poll() is None
        assert not pid_path.exists()
    finally:
        pid_path.unlink(missing_ok=True)
        for process in processes:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)


def test_stop_also_ends_a_viewer_recorded_by_an_older_launcher(tmp_path):
    # Launchers before the private state directory recorded the viewer's PID
    # at /tmp/<marker>.pid. After an upgrade the stop read only the new
    # record, reported success and left that viewer holding the ports.
    config = ViewerLaunchConfig(remote_host="viewer.example.test", remote_run_dir=str(tmp_path), viewer_gpu=5,
                                http_port=18125, ws_port=18126)
    marker = viewer_process_marker(config)
    legacy_record = Path("/tmp") / f"{marker}.pid"
    viewer = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)", marker],
                              start_new_session=True)
    try:
        legacy_record.write_text(str(viewer.pid))
        subprocess.run(["bash", "-c", stop_owned_viewer_command(config)],
                       env=dict(os.environ, HOME=str(tmp_path)), check=True, timeout=60)
        viewer.wait(timeout=5)
        assert not legacy_record.exists()
    finally:
        legacy_record.unlink(missing_ok=True)
        if viewer.poll() is None:
            viewer.kill()
        viewer.wait(timeout=5)


def test_a_planted_legacy_record_neither_blocks_the_stop_nor_kills_its_process(tmp_path):
    # Any account can read the marker from ps and plant /tmp/<marker>.pid.
    # A record naming some other process made every stop fail ("belongs to
    # another process") and so blocked launches; a link there was followed.
    config = ViewerLaunchConfig(remote_host="viewer.example.test", remote_run_dir=str(tmp_path), viewer_gpu=5,
                                http_port=18127, ws_port=18128)
    legacy_record = Path("/tmp") / f"{viewer_process_marker(config)}.pid"
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], start_new_session=True)
    target = tmp_path / "planted-target"
    target.write_text(str(unrelated.pid))
    environment = dict(os.environ, HOME=str(tmp_path))
    try:
        legacy_record.write_text(str(unrelated.pid))
        subprocess.run(["bash", "-c", stop_owned_viewer_command(config)], env=environment, check=True, timeout=60)
        assert unrelated.poll() is None
        assert not legacy_record.exists()
        legacy_record.symlink_to(target)
        subprocess.run(["bash", "-c", stop_owned_viewer_command(config)], env=environment, check=True, timeout=60)
        assert unrelated.poll() is None
        assert target.read_text() == str(unrelated.pid)
    finally:
        legacy_record.unlink(missing_ok=True)
        unrelated.kill()
        unrelated.wait(timeout=5)


def test_local_launcher_stops_the_viewer_when_its_terminal_hangs_up(tmp_path):
    # The local launcher starts the viewer in its own session, so a terminal
    # hangup reaches only the launcher. The launcher must stop the viewer
    # then, or the viewer keeps the GPU and both ports. A sleeping stand-in
    # takes the viewer's place; nothing renders.
    driver = tmp_path / "launcher_driver.py"
    child_pid_path = tmp_path / "child.pid"
    driver.write_text(f"""import importlib.util, subprocess, sys
spec = importlib.util.spec_from_file_location("launcher", {str(ROOT / "scripts" / "run_web_viewer_server_local.py")!r})
launcher = importlib.util.module_from_spec(spec)
sys.modules["launcher"] = launcher
spec.loader.exec_module(launcher)

def launch_stand_in(config):
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    open({str(child_pid_path)!r}, "w").write(str(process.pid))
    return process

launcher.launch_viewer = launch_stand_in
launcher.preflight_runtime_imports = lambda: None
launcher.check_listener_available = lambda *args, **kwargs: None
launcher.wait_for_http = lambda *args, **kwargs: None
launcher.wait_for_ws = lambda *args, **kwargs: None
sys.argv = ["launcher", "--env", "diamond", "--http-port", "18184", "--ws-port", "18185"]
raise SystemExit(launcher.main())
""")
    launcher = subprocess.Popen([sys.executable, str(driver)], cwd=ROOT, start_new_session=True,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    child_pid = None
    try:
        deadline = time.monotonic() + 60
        while not child_pid_path.exists() and time.monotonic() < deadline:
            assert launcher.poll() is None, launcher.stderr.read()
            time.sleep(0.05)
        child_pid = int(child_pid_path.read_text())
        time.sleep(0.5)  # the launcher waits on the child
        os.killpg(launcher.pid, signal.SIGHUP)
        launcher.wait(timeout=60)
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
    finally:
        if launcher.poll() is None:
            os.killpg(launcher.pid, signal.SIGKILL)
        if child_pid is not None:
            try:
                os.killpg(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass



def _owned_viewer_group(marker: str, on_term: str) -> subprocess.Popen:
    # A stand-in viewer: a bash process group whose argv carries the marker
    # and which handles SIGTERM as `on_term` says.
    return subprocess.Popen(["bash", "-c", f"trap '{on_term}' TERM; while :; do sleep 0.1; done", marker],
                            start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_stopping_a_slow_viewer_waits_for_it_and_kills_one_that_ignores_sigterm(tmp_path, monkeypatch):
    # The stop sent SIGTERM and dropped the PID record at once, so a viewer
    # still shutting down (cold compilation) kept its ports with no record
    # left to stop it; the next launch then refused the "occupied" port.
    import scripts.run_web_viewer_server_on_h100 as launcher

    config = ViewerLaunchConfig(remote_host="viewer.example.test", remote_run_dir=str(tmp_path), viewer_gpu=5,
                                http_port=18133, ws_port=18134)
    marker = viewer_process_marker(config)
    # The PID record lives in the private ~/.cache/warpcraft; the bash side
    # runs with a scratch HOME so the test never touches the real one.
    home_env = dict(os.environ, HOME=str(tmp_path))
    pid_path = tmp_path / ".cache/warpcraft" / f"{marker}.pid"
    pid_path.parent.mkdir(parents=True)
    slow = _owned_viewer_group(marker, "sleep 1; exit 0")
    try:
        time.sleep(0.2)
        pid_path.write_text(str(slow.pid))
        started = time.monotonic()
        subprocess.run(["bash", "-c", stop_owned_viewer_command(config)], env=home_env, check=True)
        assert time.monotonic() - started >= 0.9, "the stop returned before the viewer exited"
        assert slow.poll() is not None
        assert not pid_path.exists()

        monkeypatch.setattr(launcher, "VIEWER_STOP_GRACE_S", 1)
        stubborn = _owned_viewer_group(marker, "")
        time.sleep(0.2)
        pid_path.write_text(str(stubborn.pid))
        result = subprocess.run(["bash", "-c", launcher.stop_owned_viewer_command(config)],
                                env=home_env, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert "killing it" in result.stderr
        assert stubborn.wait(timeout=5) == -signal.SIGKILL
        assert not pid_path.exists()
    finally:
        pid_path.unlink(missing_ok=True)
        for process in (slow,):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)


def test_the_viewer_wrapper_keeps_its_pid_record_until_the_viewer_has_exited(tmp_path):
    # A stop sends SIGTERM to the whole group, wrapper included. Bash used to
    # exit at once and its EXIT trap dropped the PID record while the viewer
    # was still shutting down, so a stop interrupted after the SIGTERM (or
    # one that gave up) left a retry nothing to find. The stand-in viewer
    # takes 2 s to exit after SIGTERM.
    from scripts.run_web_viewer_server_on_h100 import viewer_wrapper_script

    config = ViewerLaunchConfig(remote_host="viewer.example.test", remote_run_dir=str(tmp_path), viewer_gpu=5,
                                http_port=18135, ws_port=18136)
    marker = viewer_process_marker(config)
    # The PID record lives in the private ~/.cache/warpcraft; the bash side
    # runs with a scratch HOME so the test never touches the real one.
    home_env = dict(os.environ, HOME=str(tmp_path))
    pid_path = tmp_path / ".cache/warpcraft" / f"{marker}.pid"
    pid_path.parent.mkdir(parents=True)
    slow_viewer = (f"{sys.executable} -c 'import signal, sys, time; "
                   "signal.signal(signal.SIGTERM, lambda *_: (time.sleep(2), sys.exit(0))); time.sleep(60)'")
    script = viewer_wrapper_script(config, viewer_command=slow_viewer, remote_log=shlex.quote(str(tmp_path / "viewer.log")))
    wrapper = subprocess.Popen(["bash", "-c", script, marker], start_new_session=True, env=home_env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 10
        while not pid_path.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)
        assert pid_path.read_text().strip() == str(wrapper.pid)
        os.killpg(wrapper.pid, signal.SIGTERM)          # the stop's SIGTERM, then the stop is lost
        time.sleep(0.5)
        assert wrapper.poll() is None
        assert pid_path.read_text().strip() == str(wrapper.pid)
        started = time.monotonic()
        subprocess.run(["bash", "-c", stop_owned_viewer_command(config)], env=home_env, check=True)   # the retry
        assert time.monotonic() - started >= 0.5, "the retry returned before the viewer exited"
        assert wrapper.wait(timeout=5) == 0
        assert not pid_path.exists()
    finally:
        pid_path.unlink(missing_ok=True)
        if wrapper.poll() is None:
            os.killpg(wrapper.pid, signal.SIGKILL)
            wrapper.wait(timeout=5)


def test_the_viewer_port_check_refuses_to_pass_without_lsof(tmp_path):
    # Without lsof every port looked free.
    import scripts.run_web_viewer_server_on_h100 as launcher

    config = ViewerLaunchConfig(remote_host="viewer.example.test", remote_run_dir=str(tmp_path), viewer_gpu=5)
    empty_path = tmp_path / "empty-command-path"
    empty_path.mkdir()
    bash = shutil.which("bash")
    result = subprocess.run([bash, "-c", launcher.viewer_ports_free_command(config)],
                            env=dict(os.environ, PATH=str(empty_path)), capture_output=True, text=True)
    assert result.returncode != 0
    assert "lsof is required" in result.stderr


def test_the_dreamer_curriculum_launcher_trains_the_model_size_it_declares(tmp_path):
    # The launcher's SSH transport is replaced by a recorder; every stage must
    # hand MODEL_SIZE to the trainer it starts on the remote host.
    calls = tmp_path/'ssh_calls'
    fake_ssh = tmp_path/'bin'/'ssh'
    fake_ssh.parent.mkdir()
    fake_ssh.write_text('#!/bin/sh\n'
                        'printf "%s\\n" "$*" >> "$SSH_CALLS"\n'
                        'case "$*" in *"test -f"*) exit 1;; *"bash -s"*) cat >/dev/null;; esac\n')
    fake_ssh.chmod(0o755)
    environment = dict(os.environ, PATH=f"{fake_ssh.parent}{os.pathsep}{os.environ['PATH']}",
                       SSH_CALLS=str(calls), REMOTE='gpu.example', GPU='0',
                       WARPCRAFT_ROOT='/srv/warpcraft', RUNS_ROOT='/srv/runs',
                       MODEL_SIZE='size25M', STAGES='level_1 level_2')
    subprocess.run(['bash', str(ROOT/'scripts'/'train_diamond_dreamerv3.sh')], env=environment,
                   stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
    launches = [line for line in calls.read_text().splitlines() if 'bash -s --' in line]
    assert len(launches) == 2
    assert all('--model-size size25M' in line for line in launches)


def test_the_motor_curriculum_reruns_a_stage_that_left_only_a_best_checkpoint(tmp_path):
    # A stage writes level_N_best.pt while it trains and level_N_final.pt when
    # it finishes. The launcher skipped a stage once its best checkpoint
    # existed, so a run interrupted mid-stage was never resumed. The fake
    # transport reports every best checkpoint present and no final one.
    calls = tmp_path/'ssh_calls'
    fake_ssh = tmp_path/'bin'/'ssh'
    fake_ssh.parent.mkdir()
    fake_ssh.write_text('#!/bin/sh\n'
                        'printf "%s\\n" "$*" >> "$SSH_CALLS"\n'
                        'case "$*" in *"test -f"*_best.pt*) exit 0;; *"test -f"*) exit 1;; '
                        '*"bash -s"*) cat >/dev/null;; esac\n')
    fake_ssh.chmod(0o755)
    environment = dict(os.environ, PATH=f"{fake_ssh.parent}{os.pathsep}{os.environ['PATH']}",
                       SSH_CALLS=str(calls), REMOTE='gpu.example', GPU='0',
                       WARPCRAFT_ROOT='/srv/warpcraft', RUNS_ROOT='/srv/runs', STAGES='level_1')
    result = subprocess.run(['bash', str(ROOT/'scripts'/'train_diamond_torch_ppo_motor.sh')], env=environment,
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
    assert '[skip]' not in result.stdout
    assert any('bash -s --' in line for line in calls.read_text().splitlines())
