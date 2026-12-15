#!/usr/bin/env python3
from __future__ import annotations

# Frozen render regression tests.
#
# Goldens are the default correctness lane for visual regressions: exact RGBA
# plus depth tolerance checks against committed warpcraft captures.
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("warp")

from warpcraft.env.memory_maze import create_memory_maze
from tests.render_golden_utils import (
    DEPTH_ATOL,
    DEPTH_RTOL,
    build_escape_room_golden_environment,
    build_unlit_render_paths_environment,
    decode_array,
    load_render_goldens,
)


def _build_suite_sim(suite_name: str, suite: dict[str, object], execution_mode: int):
    render_height, render_width = (int(v) for v in suite["render_size"])
    if suite_name == "escape_room":
        return build_escape_room_golden_environment(
            render_width=render_width,
            render_height=render_height,
            exec_mode=execution_mode,
        )
    if suite_name == "unlit_render_paths":
        return build_unlit_render_paths_environment(exec_mode=execution_mode)
    return create_memory_maze(
        maze_size=int(suite["maze_size"]),
        num_worlds=1,
        auto_reset=False,
        exec_mode=execution_mode,
        rand_seed=int(suite["rand_seed"]),
        render_width=render_width,
        render_height=render_height,
    )


def _memory_maze_state(environment):
    return environment.env_state


def _assert_pose_sample(environment, sample: dict[str, object]) -> None:
    pose = sample["pose"]
    environment.player.pos[0] = environment.player.pos[0].new_tensor(
        [float(pose["x"]), float(pose["y"]), float(pose["z"])]
    )
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = float(pose["yaw"])
    environment.player.pitch[0] = float(pose["pitch"])
    environment.invalidate_render([0])
    environment.render()

    actual_rgba = environment.frame.rgba[0].cpu()
    actual_depth = environment.frame.depth[0].cpu()
    expected_rgba = torch.from_numpy(decode_array(sample["rgba"])).to(actual_rgba.dtype)
    expected_depth = torch.from_numpy(decode_array(sample["depth"])).to(actual_depth.dtype)

    assert torch.equal(actual_rgba, expected_rgba), f"RGBA mismatch for sample={sample['name']}"
    torch.testing.assert_close(
        actual_depth,
        expected_depth,
        atol=DEPTH_ATOL,
        rtol=DEPTH_RTOL,
        msg=lambda detail: f"depth mismatch for sample={sample['name']}\n{detail}",
    )


def _assert_combined_unlit_paths_rendered(environment, full_rgba: torch.Tensor) -> None:
    from warpcraft.engine.constants import BLOCK_SNOW_LAYER, BLOCK_STONE, BLOCK_WATER

    assert int(environment.sky_light_level.min().item()) == 15
    assert int(environment.point_light.level.min().item()) == 15

    hit_ids = environment.frame.hit_block[0, :, :, 0]
    assert int((hit_ids == BLOCK_STONE).sum().item()) > 100
    assert int((hit_ids == BLOCK_SNOW_LAYER).sum().item()) > 10
    assert int((hit_ids == BLOCK_WATER).sum().item()) > 10
    assert int((hit_ids == 0).sum().item()) > 100

    mob_runtime = environment._mob_runtime
    mob_runtime.projectiles.alive[0, 0] = 0
    environment.render(force=True)
    without_projectile = environment.frame.rgba[0].clone()
    assert int(torch.any(full_rgba != without_projectile, dim=-1).sum().item()) > 0

    mob_runtime.mobs.alive[0, 0] = 0
    environment.render(force=True)
    without_entities = environment.frame.rgba[0].clone()
    assert int(torch.any(without_projectile != without_entities, dim=-1).sum().item()) > 0


def test_render_goldens_match_current_outputs(execution_mode) -> None:
    manifest = load_render_goldens()
    suites = manifest["suites"]

    for suite_name, suite in suites.items():
        environment = _build_suite_sim(str(suite_name), suite, execution_mode)
        try:
            assert tuple(int(v) for v in environment.window_shape) == tuple(int(v) for v in suite["window_shape"])
            if str(suite_name).startswith("memory_maze_"):
                assert int(_memory_maze_state(environment).layout_seed[0].item()) == int(suite["layout_seed"])
            for sample in suite["samples"]:
                _assert_pose_sample(environment, sample)
                if suite_name == "unlit_render_paths":
                    _assert_combined_unlit_paths_rendered(environment, environment.frame.rgba[0].clone())
        finally:
            environment.close()
