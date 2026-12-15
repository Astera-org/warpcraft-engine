from __future__ import annotations

# Original tree prototypes must remain usable geometry, not just resource
# metadata: stamp them into a live world, collide with their trunks, render,
# and repeat full/partial resets with the external asset directory empty.
import numpy as np
import pytest
import struct
import torch
import zlib

from warpcraft.engine.contracts import ActionChannel, LocomotionAction
from warpcraft.engine.mts_schematic import stamp_schematic
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.runtime_policy import LightingMode
from warpcraft.engine.source_world import SourceWorld, SpawnPose
from warpcraft.env.globo.blocks import BLOCK_LIMESTONE
from warpcraft.env.globo.decorations import _load_tree_schematic
from warpcraft.env.globo.generated_trees import TREE_SHAPES
from warpcraft.env.globo.materials import build_globo_material_tables


def _create_tree_scene(tree, execution_mode):
    voxels = np.zeros((64, 64, 48), dtype=np.uint8)
    voxels[:, :, :2] = BLOCK_LIMESTONE
    stamp_schematic(voxels, tree.blocks, anchor_x=32, anchor_y=32, anchor_z=2)
    environment = create_world(
        name="generated_tree_test", source_world=SourceWorld(voxels, spawn=SpawnPose(32.5, 29.5, 2.0)),
        world_shape=voxels.shape, num_worlds=2, auto_reset=False, exec_mode=execution_mode,
        render_width=24, render_height=24, lighting_mode=LightingMode.UNLIT,
        material_tables=build_globo_material_tables(),
    )
    return environment, voxels


@pytest.mark.parametrize("tree_name", tuple(TREE_SHAPES))
def test_generated_tree_collision_render_and_reset_without_asset_files(tree_name, execution_mode, tmp_path, monkeypatch):
    monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(tmp_path))
    environment, voxels = _create_tree_scene(_load_tree_schematic(tree_name), execution_mode)
    first_pixels = first_depth = first_positions = None
    try:
        expected_voxels = torch.as_tensor(voxels, device=environment.torch_device)
        for _ in range(10):
            environment.reset()
            environment.episode.action.zero_()
            environment.episode.action[0, int(ActionChannel.LOCOMOTION)] = int(LocomotionAction.FORWARD)
            for _ in range(20):
                environment.step()
            environment.render(force=True)
            assert 29.5 < float(environment.player.pos[0, 1]) < 32.0
            assert torch.equal(environment.world.voxels[0], expected_voxels)
            assert torch.equal(environment.world.voxels[1], expected_voxels)
            assert bool((environment.frame.rgba[..., :3] > 0).any())
            assert not bool(torch.isnan(environment.frame.depth).any())
            assert bool(torch.isfinite(environment.frame.depth).any())
            if first_pixels is None:
                first_pixels = environment.frame.rgba.clone()
                first_depth = environment.frame.depth.clone()
                first_positions = environment.player.pos.clone()
            else:
                assert torch.equal(environment.frame.rgba, first_pixels)
                torch.testing.assert_close(environment.frame.depth, first_depth)
                assert torch.equal(environment.player.pos, first_positions)
            unreset_position = environment.player.pos[0].clone()
            environment.reset([1])
            environment.render(force=True)
            assert torch.equal(environment.player.pos[0], unreset_position)
            assert int(environment.player.step_count[1]) == 0
            assert torch.equal(environment.frame.rgba[0], first_pixels[0])
    finally:
        environment.close()


def test_tree_pack_reloads_authored_geometry_for_new_simulations(execution_mode, tmp_path, monkeypatch):
    monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(tmp_path))
    path = tmp_path / "env/globo/main/schematics/maraka_tree.mts"
    path.parent.mkdir(parents=True)
    images = []
    for width in (3, 5):
        # An original solid-wood prototype exercises the MTS override without
        # requiring any retained third-party schematic or binary fixture.
        height = 8
        name = b"nodes_nature:maraka_tree"
        volume = width * width * height
        payload = bytes(volume * 2) + bytes([127]) * volume + bytes(volume)
        path.write_bytes(struct.pack(">4s4H", b"MTSM", 4, width, height, width)
                         + bytes([127]) * height + struct.pack(">HH", 1, len(name))
                         + name + zlib.compress(payload))
        environment, voxels = _create_tree_scene(_load_tree_schematic("maraka_tree"), execution_mode)
        expected_position = expected_pixels = None
        try:
            for _ in range(10):
                environment.reset()
                environment.episode.action.zero_()
                environment.episode.action[:, int(ActionChannel.LOCOMOTION)] = int(LocomotionAction.FORWARD)
                for _ in range(20):
                    environment.step()
                environment.render(force=True)
                assert torch.equal(environment.world.voxels[0], torch.as_tensor(voxels, device=environment.torch_device))
                assert float(environment.player.pos[0, 1]) < 32.0
                if expected_position is None:
                    expected_position = environment.player.pos.clone()
                    expected_pixels = environment.frame.rgba.clone()
                else:
                    assert torch.equal(environment.player.pos, expected_position)
                    assert torch.equal(environment.frame.rgba, expected_pixels)
            images.append(expected_pixels)
        finally:
            environment.close()
    assert not torch.equal(images[0], images[1])
    path.write_bytes(b"invalid schematic")
    with pytest.raises(ValueError, match="maraka_tree.mts"):
        _load_tree_schematic("maraka_tree")
