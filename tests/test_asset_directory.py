from __future__ import annotations

# User packs are exercised through live simulation, model upload and rendering.
# Geometry/task state must stay independent of a visual override, and exported
# generated art must be usable as an ordinary pack outside the package tree.
import importlib.util
import subprocess
import struct
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from warpcraft.engine.constants import BLOCK_STONE
from warpcraft.engine.contracts import ActionStep, LocomotionAction
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.runtime_policy import LightingMode
from warpcraft.engine.source_world import SourceWorld, SpawnPose
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.blocks import BLOCK_MARAKA_TREE
from tests.render_golden_utils import build_unlit_render_paths_environment

# B3D and OBJ model overrides load through the optional `mesh` extra
# (assimp-py), which has no Windows build.
requires_mesh_extra = pytest.mark.skipif(
    importlib.util.find_spec("assimp_py") is None,
    reason="model overrides need the mesh extra (assimp-py)",
)


def _create_block_scene():
    voxels = np.zeros((16, 16, 16), dtype=np.uint8)
    voxels[:, :, :2] = BLOCK_STONE
    voxels[5:12, 12, 2:8] = BLOCK_STONE
    return create_world(name="asset_test", source_world=SourceWorld(
        voxels, spawn=SpawnPose(8.5, 8.5, 2.0)), world_shape=voxels.shape,
        num_worlds=1, exec_mode=0, auto_reset=False,
        render_width=24, render_height=24, lighting_mode=LightingMode.UNLIT)


def test_an_empty_asset_directory_setting_is_refused_rather_than_using_the_working_directory(tmp_path, monkeypatch):
    # WARPCRAFT_ASSET_DIR="" resolved to the working directory, so a block
    # texture that happened to sit there reskinned the world.
    monkeypatch.chdir(tmp_path)
    decoy = tmp_path / "blocks/asset_test"
    decoy.mkdir(parents=True)
    Image.fromarray(np.full((16, 16, 4), (230, 15, 220, 255), np.uint8)).save(decoy / f"{BLOCK_STONE}.png")
    monkeypatch.setenv("WARPCRAFT_ASSET_DIR", "")
    with pytest.raises(ValueError, match="WARPCRAFT_ASSET_DIR is empty"):
        _create_block_scene().close()


def test_partial_block_pack_changes_pixels_and_preserves_simulation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WARPCRAFT_ASSET_DIR", raising=False)
    original = _create_block_scene()
    root = tmp_path / "assets/blocks/asset_test"
    root.mkdir(parents=True)
    Image.fromarray(np.full((16, 16, 4), (230, 15, 220, 255), np.uint8)).save(root / f"{BLOCK_STONE}.png")
    face = root / str(BLOCK_STONE) / "neg_y.png"
    face.parent.mkdir()
    Image.fromarray(np.full((16, 16, 4), (0, 255, 255, 255), np.uint8)).save(face)
    override = _create_block_scene()
    try:
        for _ in range(10):
            for env in (original, override):
                env.episode.action.zero_()
                env.step(ActionStep(locomotion=LocomotionAction.FORWARD))
                env.render(force=True)
            assert torch.equal(original.player.pos, override.player.pos)
            assert torch.equal(original.world.voxels, override.world.voxels)
            torch.testing.assert_close(original.frame.depth, override.frame.depth, atol=1e-6, rtol=1e-6)
            assert torch.any(original.frame.rgba != override.frame.rgba)
            cyan = override.frame.rgba[0, :, :, :3] == override.frame.rgba.new_tensor([0, 255, 255])
            assert torch.any(cyan.all(dim=-1))
        original.reset()
        override.reset()
        assert torch.equal(original.world.voxels, override.world.voxels)
    finally:
        original.close()
        override.close()


@requires_mesh_extra
def test_exported_pack_models_and_skins_render_and_bad_override_fails(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(empty))
    baseline = build_unlit_render_paths_environment()
    pack = tmp_path / "pack"
    subprocess.run([sys.executable, "-m", "warpcraft.resources", "export-generated", "--output", str(pack)], check=True)
    monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(pack))
    imported = build_unlit_render_paths_environment()
    skin = pack / "resources/textures/mobs_mc_zombie.png"
    Image.fromarray(np.full((16, 16, 4), (255, 0, 255, 255), np.uint8)).save(skin)
    reskinned = build_unlit_render_paths_environment()
    try:
        for _ in range(10):
            for env in (baseline, imported, reskinned):
                env.episode.action.zero_()
                env.step()
                env.render(force=True)
            assert torch.equal(baseline.frame.rgba, imported.frame.rgba)
            assert torch.any(imported.frame.rgba != reskinned.frame.rgba)
            assert torch.equal(baseline.world.voxels, reskinned.world.voxels)
        skin.write_bytes(b"invalid PNG")
        with pytest.raises(ValueError, match="invalid texture override"):
            build_unlit_render_paths_environment()
    finally:
        baseline.close()
        imported.close()
        reskinned.close()


@requires_mesh_extra
def test_invalid_model_override_reports_path_instead_of_hiding_species(tmp_path, monkeypatch):
    monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(tmp_path))
    env = build_unlit_render_paths_environment()
    try:
        env.step()
        env.render(force=True)
        assert int(env.frame.rgba[..., :3].max()) > 0
    finally:
        env.close()
    model = tmp_path / "resources/models/mobs_mc_zombie.obj"
    model.parent.mkdir(parents=True)
    model.write_text("This is not a mesh.\n")
    with pytest.raises(ValueError, match="invalid model override.*mobs_mc_zombie.obj"):
        build_unlit_render_paths_environment()


@requires_mesh_extra
def test_obj_parts_preserve_geometry_uvs_and_render_like_one_object(tmp_path, monkeypatch):
    # The same body and head are exported once as one object and once as two.
    # Distinct UV regions make misplaced indices or lost UVs visible as well.
    vertices_and_uvs = """v -4 0 0
v 4 0 0
v 4 8 0
v -4 8 0
v -3 10 0
v 3 10 0
v 3 14 0
v -3 14 0
vt 0 0
vt 1 0
vt 1 0.5
vt 0 0.5
vt 0 0.5
vt 1 0.5
vt 1 1
vt 0 1
"""
    colors = ((231, 17, 213, 255), (17, 231, 213, 255))
    skin = np.empty((16, 16, 4), dtype=np.uint8)
    skin[:8], skin[8:] = colors
    environments = []
    try:
        for layout in ("single", "parts"):
            pack = tmp_path / layout
            model = pack / "resources/models/mobs_mc_zombie.obj"
            model.parent.mkdir(parents=True)
            head_object = "o head\n" if layout == "parts" else ""
            model.write_text(vertices_and_uvs + "o body\nf 1/1 2/2 3/3 4/4\n"
                             + head_object + "f 5/5 6/6 7/7 8/8\n")
            texture = pack / "resources/textures/mobs_mc_zombie.png"
            texture.parent.mkdir(parents=True)
            Image.fromarray(skin).save(texture)
            monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(pack))
            environments.append(build_unlit_render_paths_environment())
        reference, partitioned = environments
        for _ in range(10):
            for env in environments:
                env.episode.action.zero_()
                env.step()
                # Face the camera after AI so both planar parts stay visible.
                env._mob_runtime.mobs.yaw[0, 0] = 0.0
                env.render(force=True)
                assert int(env._mob_runtime._mob_mesh["num_tris_wp"].numpy()[0]) == 4
                for color in colors:
                    assert torch.any((env.frame.rgba[0] == env.frame.rgba.new_tensor(color)).all(dim=-1))
            assert torch.equal(reference.player.pos, partitioned.player.pos)
            assert torch.equal(reference.frame.rgba, partitioned.frame.rgba)
            torch.testing.assert_close(reference.frame.depth, partitioned.frame.depth, atol=1e-6, rtol=1e-6)
    finally:
        for env in environments:
            env.close()


@requires_mesh_extra
def test_export_rejects_existing_b3d_before_writing_and_preserves_pack(tmp_path, monkeypatch):
    # Author a minimal original B3D fixture in code. The smaller mesh is an
    # alternate form: B3D must retain its catalog-specific largest-mesh rule.
    def chunk(tag, payload):
        return tag + struct.pack("<I", len(payload)) + payload

    pose = struct.pack("<10f", 0, 0, 0, 1, 1, 1, 1, 0, 0, 0)

    def mesh_node(name, vertices, triangles):
        vertex_payload = struct.pack("<3i", 0, 1, 2)
        vertex_payload += b"".join(struct.pack("<5f", *vertex) for vertex in vertices)
        triangle_payload = struct.pack("<i", -1)
        triangle_payload += b"".join(struct.pack("<3i", *triangle) for triangle in triangles)
        mesh = struct.pack("<i", -1) + chunk(b"VRTS", vertex_payload) + chunk(b"TRIS", triangle_payload)
        return chunk(b"NODE", name + b"\0" + pose + chunk(b"MESH", mesh))

    body = mesh_node(b"body", [(-4, 0, 0, 0, 0), (4, 0, 0, 1, 0),
                               (4, 14, 0, 1, 1), (-4, 14, 0, 0, 1)], [(0, 1, 2), (0, 2, 3)])
    alternate = mesh_node(b"alternate", [(0, 0, 0, 0, 0), (1, 0, 0, 1, 0),
                                         (0, 1, 0, 0, 1)], [(0, 1, 2)])
    model = tmp_path / "resources/models/mobs_mc_zombie.b3d"
    model.parent.mkdir(parents=True)
    original = chunk(b"BB3D", struct.pack("<i", 1) + chunk(b"NODE", b"root\0" + pose + body + alternate))
    model.write_bytes(original)
    monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(tmp_path))
    before = build_unlit_render_paths_environment()
    try:
        before.episode.action.zero_()
        before.step()
        before.render(force=True)
        original_rgba, original_depth = before.frame.rgba.clone(), before.frame.depth.clone()
    finally:
        before.close()
    for _ in range(10):
        result = subprocess.run([sys.executable, "-m", "warpcraft.resources", "export-generated",
                                 "--output", str(tmp_path)], capture_output=True, text=True)
        assert result.returncode != 0
        assert str(model) in result.stderr
        assert list(tmp_path.rglob("*.*")) == [model]
        assert model.read_bytes() == original
        after = build_unlit_render_paths_environment()
        try:
            after.episode.action.zero_()
            after.step()
            after.render(force=True)
            assert int(after._mob_runtime._mob_mesh["num_tris_wp"].numpy()[0]) == 2
            assert torch.equal(original_rgba, after.frame.rgba)
            torch.testing.assert_close(original_depth, after.frame.depth, atol=1e-6, rtol=1e-6)
        finally:
            after.close()


def test_globo_resource_png_changes_are_loaded_for_each_new_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(tmp_path))
    images = []
    for color in (None, (255, 0, 255, 255), (0, 255, 255, 255)):
        if color is not None:
            path = tmp_path / "env/globo/nodes_nature/textures/nodes_nature_maraka_tree.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((16, 16, 4), color, np.uint8)).save(path)
        env = create_globo(GloboConfig(world_seed=0, world_size=(64,64,64),
                                      world_shape=(64,64,64), weather_dynamic=False),
                           num_worlds=1, auto_reset=False, exec_mode=0,
                           render_width=24, render_height=24, lighting_mode=LightingMode.UNLIT)
        try:
            env.world.voxels.zero_()
            env.world.voxels[0, :, :, :4] = BLOCK_STONE
            env.world.voxels[0, 28:37, 36, 4:10] = BLOCK_MARAKA_TREE
            env.player.pos[0] = env.player.pos.new_tensor([32.5,32.5,4.0])
            env.player.vel.zero_()
            env.player.yaw.zero_()
            env.player.pitch.zero_()
            env.episode.action.zero_()
            env.step()
            env.render(force=True)
            images.append(env.frame.rgba.clone())
        finally:
            env.close()
    assert torch.any(images[0] != images[1])
    assert torch.any(images[1] != images[2])


def test_weather_switches_use_uploaded_generated_art_without_filesystem_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(tmp_path))
    env = create_globo(GloboConfig(world_seed=0, world_size=(64,64,64),
                                  world_shape=(64,64,64), weather="clear", weather_dynamic=False),
                       num_worlds=1, auto_reset=False, exec_mode=0,
                       render_width=64, render_height=64)
    try:
        # A missing pack after construction cannot affect live simulation.
        monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(tmp_path / "removed-pack"))
        env.player.pitch[0] = 0.7
        for _ in range(10):
            env.episode.action.zero_()
            env.step()
            from warpcraft.env.globo.weather import get_weather
            for kind in ("snowstorm", "overcast_heavy_rain", "duststorm"):
                env._swap_active_weather(get_weather('clear'))
                env.render(force=True)
                before = env.frame.rgba.clone()
                env._swap_active_weather(get_weather(kind))
                env.render(force=True)
                assert torch.any(env.frame.rgba != before), kind
    finally:
        env.close()


def _create_minecraft_block_scene(asset_directory):
    from dataclasses import replace

    from warpcraft.api import (
        build_default_material_tables,
        build_minecraft_texture_tables,
        build_minecraft_xcross_tables,
    )

    atlas, face_index = build_minecraft_texture_tables(asset_directory)
    xcross_atlas, xcross_index = build_minecraft_xcross_tables(asset_directory)
    tables = replace(build_default_material_tables(), texture_atlas_rgba=atlas, face_texture_index=face_index,
                     xcross_texture_atlas_rgba=xcross_atlas, xcross_texture_index=xcross_index)
    voxels = np.zeros((16, 16, 16), dtype=np.uint8)
    voxels[:, :, :2] = BLOCK_STONE
    voxels[5:12, 12, 2:8] = BLOCK_STONE
    return create_world(name="caller_pack_test", source_world=SourceWorld(
        voxels, spawn=SpawnPose(8.5, 8.5, 2.0)), world_shape=voxels.shape,
        num_worlds=1, exec_mode=0, auto_reset=False, material_tables=tables,
        render_width=24, render_height=24, lighting_mode=LightingMode.UNLIT)


def test_caller_asset_directory_textures_only_the_worlds_built_from_it(tmp_path, monkeypatch):
    # A benchmark ships its own block art and builds one world's materials
    # from it. The process pack stays in force for every other world, and a
    # tile the caller's pack leaves out is generated, not read from the
    # process pack.
    from warpcraft.api import build_minecraft_texture_tables
    from warpcraft.resources.asset_directory import resolve_asset_directory

    process_pack = tmp_path / "process"
    process_blocks = process_pack / "env/diamond/mc_textures_assets/blocks"
    process_blocks.mkdir(parents=True)
    Image.fromarray(np.full((16, 16, 4), (0, 255, 255, 255), np.uint8)).save(process_blocks / "planks_oak.png")
    monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(process_pack))
    caller_pack = tmp_path / "caller"
    caller_blocks = caller_pack / "env/diamond/mc_textures_assets/blocks"
    caller_blocks.mkdir(parents=True)
    Image.fromarray(np.full((16, 16, 4), (230, 15, 220, 255), np.uint8)).save(caller_blocks / "stone.png")

    caller_atlas, _ = build_minecraft_texture_tables(caller_pack)
    generated_atlas, _ = build_minecraft_texture_tables(tmp_path / "no-pack")
    process_atlas, _ = build_minecraft_texture_tables(resolve_asset_directory())
    assert not np.array_equal(caller_atlas, generated_atlas)
    assert not np.array_equal(process_atlas, generated_atlas)
    cyan = np.all(caller_atlas[..., :3] == (0, 255, 255), axis=-1)
    assert not cyan.any()

    caller_world = _create_minecraft_block_scene(caller_pack)
    process_world = _create_minecraft_block_scene(resolve_asset_directory())
    try:
        for _ in range(10):
            for env in (caller_world, process_world):
                env.episode.action.zero_()
                env.step(ActionStep(locomotion=LocomotionAction.FORWARD))
                env.render(force=True)
            assert torch.equal(caller_world.player.pos, process_world.player.pos)
            torch.testing.assert_close(caller_world.frame.depth, process_world.frame.depth, atol=1e-6, rtol=1e-6)
            magenta = caller_world.frame.rgba.new_tensor([230, 15, 220])
            assert torch.any((caller_world.frame.rgba[0, :, :, :3] == magenta).all(dim=-1))
            assert not torch.any((process_world.frame.rgba[0, :, :, :3] == magenta).all(dim=-1))
    finally:
        caller_world.close()
        process_world.close()


def test_generated_sprite_slots_are_what_the_xcross_atlases_load(monkeypatch, tmp_path):
    # Generated art used to guess sprites from slot names: most Diamond
    # plants came out as opaque squares and some cubes got holes. The
    # declared sprite slots must be exactly what Diamond's X-cross atlas
    # loads (plus the firepuffin billboard), with a transparent margin around
    # opaque texels. Globo's generated plant tiles stay opaque by choice
    # (as sprites they cost Globo about 11% of its throughput).
    import numpy as np

    import warpcraft.env.diamond.mc_textures as mc_textures
    import warpcraft.env.globo.textures as globo_textures
    from warpcraft.engine.texture_atlas import TEXTURE_SIZE
    from warpcraft.resources import asset_directory
    from pathlib import PurePosixPath

    from warpcraft.resources.generated_globo_textures import GLOBO_TEXTURE_PAINTERS
    from warpcraft.resources.generated_visuals import GLOBO_MAIN_TEXTURE_PREFIX, SPRITE_TEXTURE_KEYS
    from warpcraft.resources.resource_id import ResourceId

    monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(tmp_path))
    load = asset_directory.load_visual_texture
    loaded = {"diamond": [], "globo": []}

    def recorder(atlas):
        def record(resource, directory, **options):
            loaded[atlas].append(f"{resource.anchor}/{resource.relative_path}")
            return load(resource, directory, **options)
        return record

    monkeypatch.setattr(mc_textures, "load_visual_texture", recorder("diamond"))
    monkeypatch.setattr(globo_textures, "load_visual_texture", recorder("globo"))
    diamond_atlas = mc_textures.build_minecraft_xcross_tables(tmp_path)[0]
    globo_textures.build_globo_xcross_tables()
    assert set(loaded["diamond"]) == SPRITE_TEXTURE_KEYS - {"warpcraft.resources/textures/firepuffin.png"}
    alpha = np.asarray(diamond_atlas)[..., 3].reshape(-1, TEXTURE_SIZE, TEXTURE_SIZE)
    assert ((alpha == 0).any(axis=(1, 2)) & (alpha == 255).any(axis=(1, 2))).all()
    globo_generated = [key for key in loaded["globo"] if not (key.startswith(GLOBO_MAIN_TEXTURE_PREFIX)
                       and PurePosixPath(key).stem in GLOBO_TEXTURE_PAINTERS)]
    assert globo_generated and not set(globo_generated) & SPRITE_TEXTURE_KEYS

    def generated(anchor, relative):
        return load(ResourceId(anchor, relative), tmp_path)[..., 3]

    for key in SPRITE_TEXTURE_KEYS:
        anchor, relative = key.split("/", 1)
        sprite = generated(anchor, relative)
        assert (sprite == 0).any() and (sprite == 255).any(), key

    assert (generated("warpcraft.env.globo", "nodes_nature/textures/nodes_nature_clay.png") == 255).all()
    for key in globo_generated:
        anchor, relative = key.split("/", 1)
        assert (generated(anchor, relative) == 255).all(), key
    overlay = generated("warpcraft.env.diamond", "mc_textures_assets/blocks/grass_side_overlay.png")
    assert (overlay[0] == 255).all() and (overlay[-1] == 0).all()
