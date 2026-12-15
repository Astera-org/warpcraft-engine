#!/usr/bin/env python3
from __future__ import annotations

# Globo benchmark and day/night cycle tests.
#
# Three categories:
#   1. Benchmark smoke test (monkeypatched, no GPU)
#   2. Day/night config validation
#   3. Day/night time progression logic (CPU pure-math checks)

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_globo
from warpcraft.engine.constants import SIMULATION_DT
from warpcraft.engine.contracts import ActionChannel
from warpcraft.env.globo import GloboConfig


# ---------------------------------------------------------------------------
# 1. Benchmark smoke test — fake environment, no GPU.
# ---------------------------------------------------------------------------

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


def test_globo_benchmark_writes_active_action_schedule_before_steps(monkeypatch) -> None:
    fake_environment = _FakeEnvironment(num_worlds=4)
    captured_config = None

    def create_fake_globo(**kwargs):
        nonlocal captured_config
        captured_config = kwargs["config"]
        return fake_environment

    monkeypatch.setattr(benchmark_globo, "create_globo", create_fake_globo)

    result = benchmark_globo.run_benchmark(
        num_worlds=4,
        num_steps=6,
        warmup_steps=2,
        exec_mode=0,
        gpu_id=0,
        rand_seed=123,
        world_seed=17,
        render_width=8,
        render_height=8,
        render_every=1,
        day_length_seconds=120.0,
        day_night_render_interval=4,
    )

    assert len(fake_environment.recorded_actions) == 8  # warmup + measured
    assert result["render_calls"] == 6.0
    assert captured_config.world_seed == 17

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


def test_globo_benchmark_render_every_zero_skips_render(monkeypatch) -> None:
    fake_environment = _FakeEnvironment(num_worlds=2)

    monkeypatch.setattr(benchmark_globo, "create_globo", lambda **kwargs: fake_environment)

    result = benchmark_globo.run_benchmark(
        num_worlds=2,
        num_steps=4,
        warmup_steps=1,
        exec_mode=0,
        gpu_id=0,
        rand_seed=42,
        world_seed=17,
        render_width=8,
        render_height=8,
        render_every=0,
        day_length_seconds=120.0,
        day_night_render_interval=4,
    )

    assert result["render_calls"] == 0.0


# ---------------------------------------------------------------------------
# 2. GloboConfig day/night validation.
# ---------------------------------------------------------------------------

def test_config_default_day_night_values() -> None:
    config = GloboConfig()
    assert config.day_length_seconds == 120.0
    assert config.day_start_time == 0.35


def test_config_day_length_must_be_positive() -> None:
    with pytest.raises(ValueError, match="day_length_seconds must be positive"):
        GloboConfig(day_length_seconds=0.0)
    with pytest.raises(ValueError, match="day_length_seconds must be positive"):
        GloboConfig(day_length_seconds=-1.0)


def test_config_day_start_time_must_be_in_range() -> None:
    with pytest.raises(ValueError, match="day_start_time must be in"):
        GloboConfig(day_start_time=-0.1)
    with pytest.raises(ValueError, match="day_start_time must be in"):
        GloboConfig(day_start_time=1.0)
    # Edge: 0.0 is valid
    config = GloboConfig(day_start_time=0.0)
    assert config.day_start_time == 0.0
    # Just under 1.0 is valid
    config = GloboConfig(day_start_time=0.999)
    assert config.day_start_time == 0.999


def test_config_custom_day_length() -> None:
    config = GloboConfig(day_length_seconds=60.0)
    assert config.day_length_seconds == 60.0


# ---------------------------------------------------------------------------
# 3. Day/night time progression (pure math, no GPU).
# ---------------------------------------------------------------------------

def test_day_length_steps_calculation() -> None:
    # 120 seconds / (1/60) = 7200 steps per full day.
    config = GloboConfig(day_length_seconds=120.0)
    day_length_steps = int(config.day_length_seconds / SIMULATION_DT)
    assert day_length_steps == 7200


def test_day_length_steps_for_short_cycle() -> None:
    config = GloboConfig(day_length_seconds=10.0)
    day_length_steps = int(config.day_length_seconds / SIMULATION_DT)
    assert day_length_steps == 600


def test_time_advances_by_correct_increment() -> None:
    # Simulate the advance_time_of_day logic in pure Python.
    day_length_seconds = 120.0
    day_length_steps = int(day_length_seconds / SIMULATION_DT)
    increment = 1.0 / day_length_steps
    # Starting at 0.35 (default), after 1 step:
    t = 0.35 + increment
    assert t < 1.0
    assert abs(t - (0.35 + 1.0 / 7200)) < 1e-12


def test_time_wraps_at_one() -> None:
    # Simulate N steps until wrap-around from day_start_time.
    day_length_steps = 7200
    increment = 1.0 / day_length_steps
    t = 0.0
    for _ in range(day_length_steps):
        t += increment
        if t >= 1.0:
            t -= 1.0
    # After one full cycle, should be back near 0.0.
    assert abs(t) < 1e-6


def test_time_wraps_from_nonzero_start() -> None:
    day_length_steps = 7200
    increment = 1.0 / day_length_steps
    start = 0.35
    t = start
    for _ in range(day_length_steps):
        t += increment
        if t >= 1.0:
            t -= 1.0
    # After a full cycle, should be back to start.
    assert abs(t - start) < 1e-4


def test_time_monotonically_increases_within_cycle() -> None:
    # From start=0.35, time should increase until it wraps past 1.0.
    day_length_steps = 7200
    increment = 1.0 / day_length_steps
    t = 0.35
    steps_until_wrap = int((1.0 - 0.35) / increment)
    prev = t
    for i in range(steps_until_wrap - 1):
        t += increment
        if t >= 1.0:
            t -= 1.0
        assert t > prev, f"Not monotonic at step {i}: {prev} -> {t}"
        prev = t


def test_time_reaches_all_phases() -> None:
    # Verify that time passes through midnight (0.0), sunrise (0.25),
    # noon (0.5), and sunset (0.75) regions within one cycle.
    day_length_steps = 7200
    increment = 1.0 / day_length_steps
    t = 0.0
    saw_morning = False    # [0.2, 0.3)
    saw_noon = False       # [0.45, 0.55)
    saw_evening = False    # [0.7, 0.8)
    saw_midnight = False   # [0.95, 1.0) or [0.0, 0.05)
    for _ in range(day_length_steps):
        if 0.2 <= t < 0.3:
            saw_morning = True
        if 0.45 <= t < 0.55:
            saw_noon = True
        if 0.7 <= t < 0.8:
            saw_evening = True
        if t >= 0.95 or t < 0.05:
            saw_midnight = True
        t += increment
        if t >= 1.0:
            t -= 1.0
    assert saw_morning, "Time never passed through morning phase"
    assert saw_noon, "Time never passed through noon phase"
    assert saw_evening, "Time never passed through evening phase"
    assert saw_midnight, "Time never passed through midnight phase"


# ---------------------------------------------------------------------------
# 4. Day/night brightness math (pure Python mirror of GPU functions).
# ---------------------------------------------------------------------------

import math

TWO_PI = 2.0 * math.pi


def _day_night_brightness(tod: float) -> float:
    phase = math.cos(TWO_PI * tod)
    factor = 0.5 - 0.5 * phase
    return factor  # min=0.0, max=1.0


def _day_night_ambient(tod: float) -> float:
    phase = math.cos(TWO_PI * tod)
    factor = 0.5 - 0.5 * phase
    return factor * 0.05  # max=0.05


def test_brightness_noon_is_max() -> None:
    assert abs(_day_night_brightness(0.5) - 1.0) < 1e-9


def test_brightness_midnight_is_zero() -> None:
    assert abs(_day_night_brightness(0.0)) < 1e-9


def test_brightness_sunrise_sunset_are_half() -> None:
    assert abs(_day_night_brightness(0.25) - 0.5) < 1e-9
    assert abs(_day_night_brightness(0.75) - 0.5) < 1e-9


def test_brightness_is_symmetric() -> None:
    # Brightness at time t should equal brightness at time (1-t).
    for t in [0.1, 0.2, 0.3, 0.4]:
        assert abs(_day_night_brightness(t) - _day_night_brightness(1.0 - t)) < 1e-9


def test_ambient_noon_is_max() -> None:
    assert abs(_day_night_ambient(0.5) - 0.05) < 1e-9


def test_ambient_midnight_is_zero() -> None:
    assert abs(_day_night_ambient(0.0)) < 1e-9


def test_brightness_never_negative() -> None:
    for i in range(1000):
        tod = i / 1000.0
        b = _day_night_brightness(tod)
        assert b >= 0.0, f"Negative brightness at tod={tod}: {b}"


def test_brightness_never_exceeds_one() -> None:
    for i in range(1000):
        tod = i / 1000.0
        b = _day_night_brightness(tod)
        assert b <= 1.0 + 1e-9, f"Brightness > 1 at tod={tod}: {b}"
