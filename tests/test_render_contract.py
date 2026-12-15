#!/usr/bin/env python3
from __future__ import annotations

# Basic render tensor contract test.
#
# This is the smallest end-to-end render smoke that still exercises the real
# simulation and observation surfaces.
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch

pytest.importorskip("warp")

from warpcraft.engine.contracts import RenderDirtyState
from warpcraft.env.escape_room import create_escape_room
from warpcraft.utils.debug_tensor_contract import read_render_dirty_state
from warpcraft.utils.action_tensor_contract import (
    ActionStep,
    LookAction,
    clear_actions,
    clear_resets,
    write_action,
)


def test_render_contract() -> None:
    environment = create_escape_room(
        num_worlds=1,
        auto_reset=True,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)
    environment.step()
    environment.render()
    baseline_rgba = environment.frame.rgba.clone()
    baseline_depth = environment.frame.depth.clone()
    assert tuple(baseline_rgba.shape) == (1, 32, 32, 4)
    assert tuple(baseline_depth.shape) == (1, 32, 32, 1)
    assert baseline_rgba.dtype == torch.uint8
    assert baseline_depth.dtype == torch.float32

    for _ in range(9):
        write_action(action, 0, ActionStep(look=LookAction.LOOK_DOWN))
        environment.step()
        clear_actions(action)
    environment.render()
    looked_down_rgba = environment.frame.rgba.clone()
    looked_down_depth = environment.frame.depth.clone()
    assert int(torch.isfinite(looked_down_depth).sum().item()) > 0
    assert int(looked_down_rgba[..., :3].sum().item()) > 0
    assert not torch.equal(baseline_rgba, looked_down_rgba)
    assert not torch.equal(baseline_depth, looked_down_depth)


def test_render_dirty_selectively_gates_render_work() -> None:
    assert hasattr(RenderDirtyState, "VISUALS_INVALIDATED")
    assert not hasattr(RenderDirtyState, "NEEDS_RENDER_PREP")

    environment = create_escape_room(
        num_worlds=1,
        auto_reset=True,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)
    environment.step()
    assert read_render_dirty_state(environment.episode.render_dirty, 0) == RenderDirtyState.VISUALS_INVALIDATED
    environment.render()
    assert read_render_dirty_state(environment.episode.render_dirty, 0) == RenderDirtyState.CLEAN
    baseline_rgba = environment.frame.rgba.clone()

    environment.player.yaw[0] = environment.player.yaw[0] + 0.3
    environment.render()
    still_clean_rgba = environment.frame.rgba.clone()
    assert int(environment.episode.render_dirty.sum().item()) == 0
    assert torch.equal(baseline_rgba, still_clean_rgba)

    environment.invalidate_render()
    environment.render()
    rerendered_rgba = environment.frame.rgba.clone()
    assert int(environment.episode.render_dirty.sum().item()) == 0
    assert not torch.equal(baseline_rgba, rerendered_rgba)

    environment.player.yaw[0] = environment.player.yaw[0] + 0.3
    environment.render(force=True)
    forced_rgba = environment.frame.rgba.clone()
    assert int(environment.episode.render_dirty.sum().item()) == 0
    assert not torch.equal(rerendered_rgba, forced_rgba)
