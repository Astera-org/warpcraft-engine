from __future__ import annotations

# GPU integration test for draw_target_border.
#
# The colored HUD border is an overlay drawn after the main 3D render. With
# draw_target_border=False the overlay is skipped entirely, so:
#   - interior pixels are byte-identical to the border-on render (the overlay
#     never touches the interior), and
#   - the border ring differs (border-on paints the active-target color there,
#     border-off leaves the true 3D edge pixels).

import numpy as np
import pytest
import warp as wp

from warpcraft.env.new_memory_maze import create_new_memory_maze
from warpcraft.env.new_memory_maze.env import compute_maze_border_width

pytestmark = pytest.mark.skipif(
    not wp.is_cuda_available(),
    reason="requires CUDA warp runtime (exec_mode=1)",
)


def _make_bank(path) -> None:
    from warpcraft.utils.generate_new_memory_maze_bank import build_bank_array
    from warpcraft.env.new_memory_maze.bank import save_memory_maze_bank
    layouts = build_bank_array(16, seed=42, maze_size=9, n_targets=3)
    save_memory_maze_bank(str(path), layouts)


def _primed_frame(bank_path, *, draw_target_border: bool) -> np.ndarray:
    env = create_new_memory_maze(
        bank_path=str(bank_path),
        num_worlds=1, render_width=64, render_height=64, exec_mode=1,
        draw_target_border=draw_target_border,
    )
    try:
        env.step()
        env.render(force=True)
        return env.frame.rgba[0].detach().cpu().numpy().copy()
    finally:
        env.close()


def test_draw_target_border_toggles_only_the_border(tmp_path):
    bank_path = tmp_path / "bank.npz"
    _make_bank(bank_path)

    on = _primed_frame(bank_path, draw_target_border=True)     # [64, 64, 4] uint8
    off = _primed_frame(bank_path, draw_target_border=False)   # [64, 64, 4] uint8

    b = compute_maze_border_width(64)
    assert b > 0, "test assumes a nonzero border width at render_height=64"

    # Interior (rows/cols b..-b) is untouched by the overlay -> byte-identical.
    on_interior = on[b:-b, b:-b]     # [64-2b, 64-2b, 4]
    off_interior = off[b:-b, b:-b]   # [64-2b, 64-2b, 4]
    assert np.array_equal(on_interior, off_interior), "interior must not depend on the border flag"

    # The border region differs: border-on overlays the active-target color,
    # border-off keeps the raw 3D edge pixels.
    assert not np.array_equal(on, off), "border-on and border-off frames must differ in the border ring"
