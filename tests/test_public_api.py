from __future__ import annotations

# Public API contract tests.
#
# `warpcraft.api` is the declared surface research code builds on. These tests
# pin its promises: world-description names import without Warp or Torch, the
# three name lists in the module agree, and a full build -> step -> render ->
# place loop works through public names only on CPU and CUDA, including
# NumPy inputs that select and offset individual world slots.
import ast
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

import warpcraft.api as api


ROOT = Path(__file__).resolve().parents[1]


def test_world_description_names_import_without_warp_or_torch() -> None:
    # A clean interpreter with nothing blocked: the engine wraps `import warp`
    # in try/except, so a blocking import hook would be swallowed. Checking
    # sys.modules afterwards catches any eager or fallback import.
    script = """
import sys
import warpcraft.api as api
for name in ("SourceWorld", "MaterialTables", "build_default_material_tables", "build_minecraft_texture_tables",
             "build_minecraft_xcross_tables", "MovementConfig",
             "StartingInventory", "LightingMode", "ActionStep", "ActionChannel", "LocomotionAction",
             "LookAction", "InteractAction", "RenderDirtyState", "System", "BLOCK_AIR", "BLOCK_STONE"):
    getattr(api, name)
loaded = sorted(m for m in ("warp", "torch") if m in sys.modules)
assert not loaded, loaded
print("ok")
"""
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_public_name_lists_agree_and_resolve() -> None:
    # __all__ (for type checkers), _PUBLIC_NAMES (for the lazy lookup) and the
    # TYPE_CHECKING imports (for types) are written by hand; they must match.
    tree = ast.parse((ROOT / "warpcraft" / "api.py").read_text())
    type_checking_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            for statement in node.body:
                if isinstance(statement, ast.ImportFrom):
                    type_checking_names.update(alias.asname or alias.name for alias in statement.names)
    assert set(api.__all__) == set(api._PUBLIC_NAMES) == type_checking_names
    for name in api.__all__:
        assert getattr(api, name) is not None, name


@pytest.mark.parametrize(
    "exec_mode",
    [0, pytest.param(1, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
    ids=["cpu", "cuda"],
)
def test_build_step_render_and_place_through_public_names_only(exec_mode: int) -> None:
    voxels = np.zeros((16, 16, 16), dtype=np.uint8)
    voxels[:, :, 0:2] = 1  # stone floor
    environment = api.create_world(
        source_world=api.SourceWorld(voxels=voxels),
        world_shape=(16, 16, 16),
        num_worlds=2,
        exec_mode=exec_mode,
        auto_reset=False,
        render_width=16,
        render_height=16,
        movement=api.MovementConfig(),
        material_tables=api.build_default_material_tables(),
        lighting_mode=api.LightingMode.UNLIT,
    )
    try:
        assert isinstance(environment, api.Environment)
        api.set_player_position(
            environment,
            world_indices=np.array([0, 1], dtype=np.int64),
            pos=np.array([[4.5, 4.5, 2.0], [4.5, 4.5, 2.0]], dtype=np.float32),
            yaw=np.zeros(2, dtype=np.float32),
            pitch=0.0,
        )
        initial_pose = api.read_player_pose(environment)
        assert torch.equal(initial_pose.pos, environment.player.pos)
        assert api.SystemPhase.AFTER_STEP > api.SystemPhase.STEP
        start_y = environment.player.pos[:, 1].clone()

        environment.episode.action.zero_()
        environment.episode.action[:, api.ActionChannel.LOCOMOTION] = api.LocomotionAction.FORWARD
        for _ in range(10):
            environment.step()
        assert bool((environment.player.pos[:, 1] > start_y + 0.5).all())

        before_offset = environment.player.pos.clone()
        api.offset_player_position(
            environment,
            world_indices=np.array([1], dtype=np.int64),
            d_pos=np.array([1.0, 0.0, 0.0], dtype=np.float32),
            d_yaw=np.zeros(1, dtype=np.float32),
        )
        assert torch.equal(environment.player.pos[0], before_offset[0])
        assert torch.allclose(environment.player.pos[1], before_offset[1] + before_offset.new_tensor([1.0, 0.0, 0.0]))
        environment.render()
        assert bool((environment.player.contact & int(api.ContactFlag.BELOW)).all())
        assert environment.frame.rgba.shape == (2, 16, 16, 4)
        assert int(environment.frame.rgba[..., :3].max()) > 0
        assert int(environment.episode.render_dirty.sum()) == 0
    finally:
        environment.close()


@pytest.mark.parametrize(
    "exec_mode",
    [0, pytest.param(1, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
    ids=["cpu", "cuda"],
)
def test_render_overlay_draws_over_player_renders_and_camera_views(exec_mode: int) -> None:
    # A world built with create_world has no scene overlay; research code
    # gives it one through the public API. The overlay runs last in every
    # player render and camera view, with the drawn worlds' indices, and an
    # environment that draws its own overlay keeps it.
    voxels = np.zeros((16, 16, 16), dtype=np.uint8)
    voxels[:, :, 0:2] = api.BLOCK_STONE
    environment = api.create_world(
        source_world=api.SourceWorld(voxels=voxels),
        world_shape=(16, 16, 16),
        num_worlds=2,
        exec_mode=exec_mode,
        auto_reset=False,
        render_width=16,
        render_height=16,
        movement=api.MovementConfig(),
        material_tables=api.build_default_material_tables(),
        lighting_mode=api.LightingMode.UNLIT,
    )
    try:
        marker = environment.frame.rgba.new_tensor([255, 0, 255, 255])
        drawn: list[list[int]] = []

        def overlay(world_indices: torch.Tensor) -> None:
            worlds = world_indices[world_indices >= 0].long()
            drawn.append(sorted(worlds.tolist()))
            environment.frame.rgba[worlds, 0, 0] = marker

        api.set_render_overlay(environment, overlay)
        environment.render(force=True)
        assert drawn == [[0, 1]]
        assert bool((environment.frame.rgba[:, 0, 0] == marker).all())
        assert int(environment.frame.rgba[:, 8, 8, :3].max()) > 0  # the scene is drawn underneath

        environment.frame.rgba.zero_()
        environment.render_views(
            api.CameraPoses(eye=torch.tensor([[4.5, 4.5, 4.0]]), yaw=torch.tensor([0.0]), pitch=torch.tensor([-0.3])),
            world_indices=[1],
        )
        assert drawn[-1] == [1]
        assert torch.equal(environment.frame.rgba[1, 0, 0], marker)
        assert int(environment.frame.rgba[0].max()) == 0  # world 0 was not viewed

        with pytest.raises(ValueError, match="already has a render overlay"):
            environment.set_render_overlay(overlay)
    finally:
        environment.close()

    from warpcraft.env.diamond import create_diamond_env

    diamond = create_diamond_env(world_seed=42, world_size=(128, 128, 256), world_shape=(64, 64, 256),
                                 num_worlds=1, exec_mode=exec_mode, render_width=16, render_height=16)
    try:
        with pytest.raises(ValueError, match="already draws its own render overlay"):
            api.set_render_overlay(diamond, overlay)
        diamond.step()
        diamond.render(force=True)
        assert int(diamond.frame.rgba[..., :3].max()) > 0
    finally:
        diamond.close()


@pytest.mark.parametrize(
    "exec_mode",
    [0, pytest.param(1, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
    ids=["cpu", "cuda"],
)
def test_player_render_position_draws_the_view_from_another_room(exec_mode: int) -> None:
    # Two rooms side by side, a red wall ahead in room A and a yellow one in
    # room B. With the player in room B, a render position that maps room B
    # onto room A must draw exactly the frame the player sees from room A,
    # while physics keeps the player in room B.
    voxels = np.zeros((32, 16, 16), dtype=np.uint8)
    voxels[:, :, 0:2] = api.BLOCK_STONE
    voxels[0:16, 12, 2:10] = api.BLOCK_STAINED_CLAY_RED
    voxels[16:32, 12, 2:10] = api.BLOCK_STAINED_CLAY_YELLOW
    environment = api.create_world(
        source_world=api.SourceWorld(voxels=voxels),
        world_shape=(32, 16, 16),
        num_worlds=2,
        exec_mode=exec_mode,
        auto_reset=False,
        render_width=16,
        render_height=16,
        movement=api.MovementConfig(),
        material_tables=api.build_default_material_tables(),
        lighting_mode=api.LightingMode.UNLIT,
    )
    try:
        def place(x: float) -> None:
            api.set_player_position(
                environment,
                world_indices=np.array([0, 1], dtype=np.int64),
                pos=np.array([[x, 4.5, 2.0], [x, 4.5, 2.0]], dtype=np.float32),
                yaw=np.zeros(2, dtype=np.float32),
                pitch=0.0,
            )

        place(8.5)
        environment.render(force=True)
        from_room_a = environment.frame.rgba.clone()
        place(24.5)
        environment.render(force=True)
        from_room_b = environment.frame.rgba.clone()
        assert not torch.equal(from_room_a, from_room_b)

        room_shift = environment.player.pos.new_tensor([16.0, 0.0, 0.0])
        selections: list[torch.Tensor] = []

        def position(world_indices: torch.Tensor) -> torch.Tensor:
            selections.append(world_indices.clone())
            pos = environment.player.pos
            return torch.where(pos[:, :1] >= 16.0, pos - room_shift, pos)

        api.set_player_render_position(environment, position)
        environment.render(force=True)
        assert torch.equal(environment.frame.rgba, from_room_a)
        assert torch.equal(environment.player.pos[:, 0], environment.player.pos.new_full((2,), 24.5))
        assert sorted(selections[-1].tolist()) == [0, 1]

        environment.episode.action.zero_()
        environment.step()
        environment.render()
        assert torch.equal(environment.frame.rgba, from_room_a)  # the step keeps the player still

        with pytest.raises(ValueError, match="already has a player render position"):
            environment.set_player_render_position(position)
    finally:
        environment.close()

    from warpcraft.env.diamond import create_diamond_env

    diamond = create_diamond_env(world_seed=42, world_size=(128, 128, 256), world_shape=(64, 64, 256),
                                 num_worlds=1, exec_mode=exec_mode, render_width=16, render_height=16)
    try:
        with pytest.raises(ValueError, match="renders with its own passes"):
            api.set_player_render_position(diamond, position)
    finally:
        diamond.close()
