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

pytest.importorskip("warp")

from benchmarks import benchmark_many_rooms_dirty
from warpcraft.utils.action_tensor_contract import ActionChannel, InteractAction, LocomotionAction, LookAction
from warpcraft.utils.debug_tensor_contract import RenderDirtyState


class _FakeEnvironment:
    def __init__(self, num_worlds: int) -> None:
        self.num_worlds = num_worlds
        self.episode = SimpleNamespace(
            action=torch.zeros((num_worlds, 8), dtype=torch.int32),
            reset=torch.zeros((num_worlds,), dtype=torch.int32),
            render_dirty=torch.zeros((num_worlds,), dtype=torch.int32),
        )
        self.player = SimpleNamespace(debug=torch.zeros((num_worlds, 22), dtype=torch.float32))
        self.recorded_actions: list[torch.Tensor] = []
        self.occupied = torch.zeros((num_worlds,), dtype=torch.bool)

    def step(self) -> None:
        action = self.episode.action.clone()
        self.recorded_actions.append(action)
        interact = action[:, ActionChannel.INTERACT]
        self.episode.render_dirty.zero_()
        place_mask = (interact == int(InteractAction.PLACE_BLOCK)) & (~self.occupied)
        break_mask = (interact == int(InteractAction.BREAK_BLOCK)) & self.occupied
        dirty_mask = place_mask | break_mask
        self.occupied[place_mask] = True
        self.occupied[break_mask] = False
        self.episode.render_dirty[dirty_mask] = int(RenderDirtyState.VISUALS_INVALIDATED)

    def render(self) -> None:
        self.episode.render_dirty.zero_()


def test_run_once_measures_requested_dirty_fraction(monkeypatch) -> None:
    fake_environment = _FakeEnvironment(num_worlds=4)
    monkeypatch.setattr(benchmark_many_rooms_dirty, "create_many_rooms", lambda **kwargs: fake_environment)

    env_sps, avg_dirty_worlds = benchmark_many_rooms_dirty.run_once(
        num_worlds=4,
        num_steps=4,
        warmup_steps=0,
        exec_mode=0,
        gpu_id=0,
        render_width=8,
        render_height=8,
        dirty_fraction=0.5,
    )

    assert env_sps > 0.0
    assert avg_dirty_worlds == pytest.approx(2.0)


def test_run_once_alternates_place_and_break_on_first_k_worlds(monkeypatch) -> None:
    fake_environment = _FakeEnvironment(num_worlds=4)
    monkeypatch.setattr(benchmark_many_rooms_dirty, "create_many_rooms", lambda **kwargs: fake_environment)

    benchmark_many_rooms_dirty.run_once(
        num_worlds=4,
        num_steps=4,
        warmup_steps=0,
        exec_mode=0,
        gpu_id=0,
        render_width=8,
        render_height=8,
        dirty_fraction=0.5,
    )

    timed_actions = fake_environment.recorded_actions[-4:]
    expected_interacts = (
        int(InteractAction.PLACE_BLOCK),
        int(InteractAction.BREAK_BLOCK),
        int(InteractAction.PLACE_BLOCK),
        int(InteractAction.BREAK_BLOCK),
    )
    for action_row, expected_interact in zip(timed_actions, expected_interacts):
        assert torch.all(action_row[:, ActionChannel.LOCOMOTION] == int(LocomotionAction.NOOP))
        assert torch.all(action_row[:, ActionChannel.LOOK] == int(LookAction.NOOP))
        assert torch.all(action_row[:2, ActionChannel.INTERACT] == expected_interact)
        assert torch.all(action_row[2:, ActionChannel.INTERACT] == int(InteractAction.NOOP))


def test_run_once_continues_phase_after_warmup(monkeypatch) -> None:
    fake_environment = _FakeEnvironment(num_worlds=4)
    monkeypatch.setattr(benchmark_many_rooms_dirty, "create_many_rooms", lambda **kwargs: fake_environment)

    env_sps, avg_dirty_worlds = benchmark_many_rooms_dirty.run_once(
        num_worlds=4,
        num_steps=2,
        warmup_steps=1,
        exec_mode=0,
        gpu_id=0,
        render_width=8,
        render_height=8,
        dirty_fraction=0.5,
    )

    assert env_sps > 0.0
    assert avg_dirty_worlds == pytest.approx(2.0)
    timed_actions = fake_environment.recorded_actions[-2:]
    assert torch.all(timed_actions[0][:2, ActionChannel.INTERACT] == int(InteractAction.BREAK_BLOCK))
    assert torch.all(timed_actions[1][:2, ActionChannel.INTERACT] == int(InteractAction.PLACE_BLOCK))
