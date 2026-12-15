#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
pytestmark = pytest.mark.slow
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from benchmarks import profile_many_rooms_hotpath


class _FakeSliding:
    def __init__(self, num_worlds: int) -> None:
        self.window_origin_x = torch.zeros((num_worlds,), dtype=torch.int32)
        self.window_origin_y = torch.zeros((num_worlds,), dtype=torch.int32)


class _FakeSim:
    def __init__(self, num_worlds: int) -> None:
        self.num_worlds = num_worlds
        self.episode = SimpleNamespace(
            action=torch.zeros((num_worlds, 8), dtype=torch.int32),
            reset=torch.zeros((num_worlds,), dtype=torch.int32),
        )
        self.sliding = _FakeSliding(num_worlds)

    def step(self) -> None:
        return None

    def render(self) -> None:
        return None


def test_run_profile_binds_requested_cuda_device_before_timing_events(monkeypatch) -> None:
    current_device = {"value": None}
    calls: list[tuple[str, int | None]] = []

    def fake_set_device(device: int) -> None:
        current_device["value"] = int(device)
        calls.append(("set_device", int(device)))

    class FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            assert enable_timing is True
            calls.append(("create", current_device["value"]))

        def record(self) -> None:
            calls.append(("record", current_device["value"]))

        def elapsed_time(self, _other: object) -> float:
            calls.append(("elapsed", current_device["value"]))
            return 0.5

    monkeypatch.setattr(profile_many_rooms_hotpath, "create_many_rooms", lambda **kwargs: _FakeSim(kwargs["num_worlds"]))
    monkeypatch.setattr(profile_many_rooms_hotpath.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(profile_many_rooms_hotpath.torch.cuda, "set_device", fake_set_device)
    monkeypatch.setattr(profile_many_rooms_hotpath.torch.cuda, "synchronize", lambda gpu_id: calls.append(("sync", int(gpu_id))))
    monkeypatch.setattr(profile_many_rooms_hotpath.torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(profile_many_rooms_hotpath.torch.cuda.nvtx, "range_push", lambda name: None)
    monkeypatch.setattr(profile_many_rooms_hotpath.torch.cuda.nvtx, "range_pop", lambda: None)

    result = profile_many_rooms_hotpath.run_profile(
        num_worlds=2,
        num_steps=1,
        warmup_steps=0,
        gpu_id=4,
        rand_seed=123,
        render_width=8,
        render_height=8,
        track_shifts=False,
    )

    assert result["step_gpu_ms"] == 0.5
    assert ("set_device", 4) in calls
    set_device_index = calls.index(("set_device", 4))
    first_event_index = next(idx for idx, call in enumerate(calls) if call[0] == "create")
    assert set_device_index < first_event_index
    assert all(device == 4 for kind, device in calls if kind in {"create", "record", "elapsed"})
