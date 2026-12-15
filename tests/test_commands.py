#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys
import math

import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from warpcraft.engine.commands import run_command
from warpcraft.engine.player_position import PITCH_LIMIT_RAD
from warpcraft.env.escape_room import create_escape_room


def _make_env():
    environment = create_escape_room(num_worlds=1, auto_reset=False, exec_mode=0)
    environment.step()
    return environment


def _pos(environment):
    return environment.player.pos[0]


def test_tp_absolute() -> None:
    environment = _make_env()
    result = run_command(environment, 0, "tp 10 20 8")
    assert result.ok
    assert torch.allclose(_pos(environment), torch.tensor([10.0, 20.0, 8.0], device=environment.torch_device), atol=1e-4)


def test_tp_slash_prefix_and_teleport_alias() -> None:
    environment = _make_env()
    assert run_command(environment, 0, "/teleport 12 14 8").ok
    assert torch.allclose(_pos(environment), torch.tensor([12.0, 14.0, 8.0], device=environment.torch_device), atol=1e-4)


def test_tp_relative_per_axis() -> None:
    environment = _make_env()
    run_command(environment, 0, "tp 30 30 8")
    result = run_command(environment, 0, "tp ~ ~5 ~-2")
    assert result.ok
    assert torch.allclose(_pos(environment), torch.tensor([30.0, 35.0, 6.0], device=environment.torch_device), atol=1e-4)


def test_tp_local_forward_uses_facing() -> None:
    environment = _make_env()
    run_command(environment, 0, "tp 30 20 8 0 0")
    before = _pos(environment).clone()
    result = run_command(environment, 0, "tp ^ ^ ^3")
    assert result.ok
    delta = _pos(environment) - before
    assert torch.allclose(delta, torch.tensor([0.0, 3.0, 0.0], device=environment.torch_device), atol=1e-4)


def test_tp_rejects_mixed_local_and_world_coords() -> None:
    environment = _make_env()
    result = run_command(environment, 0, "tp ^1 ~2 3")
    assert not result.ok
    assert "local" in result.message.lower()


def test_tp_rotation_degrees() -> None:
    environment = _make_env()
    result = run_command(environment, 0, "tp 10 10 8 90 -45")
    assert result.ok
    assert environment.player.yaw[0].item() == pytest.approx(math.radians(90.0), abs=1e-5)
    assert environment.player.pitch[0].item() == pytest.approx(math.radians(-45.0), abs=1e-5)


def test_tp_rotation_relative_degrees() -> None:
    environment = _make_env()
    run_command(environment, 0, "tp 10 10 8 30 0")
    run_command(environment, 0, "tp 10 10 8 ~15 ~10")
    assert environment.player.yaw[0].item() == pytest.approx(math.radians(45.0), abs=1e-5)
    assert environment.player.pitch[0].item() == pytest.approx(math.radians(10.0), abs=1e-5)


def test_tp_facing_point_looks_along_plus_y() -> None:
    environment = _make_env()
    result = run_command(environment, 0, "tp 20 20 8 facing 20 30 8")
    assert result.ok
    assert environment.player.yaw[0].item() == pytest.approx(0.0, abs=1e-5)
    assert environment.player.pitch[0].item() == pytest.approx(0.0, abs=1e-5)


def test_tp_facing_point_looks_up() -> None:
    environment = _make_env()
    result = run_command(environment, 0, "tp 20 20 8 facing 20 20 40")
    assert result.ok
    assert environment.player.pitch[0].item() == pytest.approx(PITCH_LIMIT_RAD, abs=1e-4)


def test_unknown_command_reports_error() -> None:
    environment = _make_env()
    result = run_command(environment, 0, "fly 1 2 3")
    assert not result.ok
    assert "unknown" in result.message.lower()


def test_tp_too_few_args_reports_usage() -> None:
    environment = _make_env()
    result = run_command(environment, 0, "tp 10 20")
    assert not result.ok
    assert "usage" in result.message.lower()
