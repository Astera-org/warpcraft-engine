from __future__ import annotations

# End-to-end coverage for the immutable unlit render policy.
#
# The test deliberately renders through the public environment surface.  It
# checks the actual frame buffer against material albedo rather than calling a
# shading helper in isolation, so raycasting, atlas completion, face lookup,
# and pixel packing all participate in the regression.

import pytest

wp = pytest.importorskip("warp")

from warpcraft.engine.runtime_policy import LightingMode
from warpcraft.env.memory_maze import create_memory_maze


def _packed_rgb(packed: int) -> tuple[int, int, int]:
    return ((packed >> 16) & 255, (packed >> 8) & 255, packed & 255)


def test_unlit_memory_maze_emits_material_albedo_without_changing_lit_default() -> None:
    lit = create_memory_maze(
        maze_size=9,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        rand_seed=123,
        render_width=32,
        render_height=32,
    )
    unlit = create_memory_maze(
        maze_size=9,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        rand_seed=123,
        render_width=32,
        render_height=32,
        lighting_mode=LightingMode.UNLIT,
    )

    lit.render(force=True)
    unlit.render(force=True)

    # Avoid the target-border overlay and background. Memory-maze materials
    # use one albedo on every face, so every interior voxel hit can be checked
    # directly from its block id without reconstructing the face normal.
    checked_pixels = 0
    for py in range(3, unlit.render_height - 3):
        for px in range(3, unlit.render_width - 3):
            block = int(unlit.frame.hit_block[0, py, px, 0])
            if block == 0:
                continue
            expected = _packed_rgb(int(unlit.material_tables.face_colors[block, 0]))
            actual = tuple(int(channel) for channel in unlit.frame.rgba[0, py, px, :3])
            assert actual == expected
            checked_pixels += 1

    assert checked_pixels > 100
    assert lit.lighting_mode == LightingMode.LIT
    assert unlit.lighting_mode == LightingMode.UNLIT
    assert not lit.frame.rgba.equal(unlit.frame.rgba)
