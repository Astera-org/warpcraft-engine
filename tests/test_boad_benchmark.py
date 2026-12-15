#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_boad
from warpcraft.engine.contracts import ActionChannel


class _FakeEnvironment:
    def __init__(self, num_worlds: int) -> None:
        self.episode = SimpleNamespace(
            action=torch.zeros((num_worlds, 8), dtype=torch.int32),
            reset=torch.zeros((num_worlds,), dtype=torch.int32),
        )
        self.recorded_actions: list[torch.Tensor] = []

    def step(self) -> None:
        self.recorded_actions.append(self.episode.action.clone())

    def render(self) -> None:
        return None


def test_boad_benchmark_writes_active_action_schedule_before_steps(monkeypatch) -> None:
    fake_environment = _FakeEnvironment(num_worlds=4)

    monkeypatch.setattr(benchmark_boad, "create_boad", lambda **kwargs: fake_environment)

    result = benchmark_boad.run_benchmark(
        num_worlds=4,
        num_steps=6,
        warmup_steps=2,
        exec_mode=0,
        gpu_id=0,
        rand_seed=123,
        render_width=8,
        render_height=8,
        render_every=1,
    )

    assert len(fake_environment.recorded_actions) == 8
    assert result["render_calls"] == 6.0

    locomotion_active = any(
        int(action[:, ActionChannel.LOCOMOTION].abs().sum().item()) > 0
        for action in fake_environment.recorded_actions
    )
    look_active = any(
        int(action[:, ActionChannel.LOOK].abs().sum().item()) > 0
        for action in fake_environment.recorded_actions
    )
    interact_active = any(
        int(action[:, ActionChannel.INTERACT].abs().sum().item()) > 0
        for action in fake_environment.recorded_actions
    )

    assert locomotion_active
    assert look_active
    assert interact_active
