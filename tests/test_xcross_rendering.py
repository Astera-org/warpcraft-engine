#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

wp = pytest.importorskip("warp")

import warpcraft.engine.runtime_api as engine
from warpcraft.env.many_rooms import ManyRoomsConfig, compute_room_side_door_coords, create_many_rooms, RoomSide
from warpcraft.engine.constants import BLOCK_AIR, BLOCK_APPLE, BLOCK_DIRT, BLOCK_GRASS, BLOCK_ROSE, BLOCK_STONE
from warpcraft.engine.material_tables import (
    DRAWTYPE_CUBE,
    DRAWTYPE_XCROSS,
    MaterialTables,
    build_default_collision_solid_table,
    build_default_material_tables,
    build_default_face_color_table,
    build_default_gravity_affected_table,
    build_default_pushable_table,
)
from warpcraft.engine.source_world import SourceWorld
from warpcraft.engine.texture_atlas import NO_TEXTURE, TEXTURE_SIZE, build_texture_atlas_rgba, solid_color_texture_rgba
from warpcraft.utils.action_tensor_contract import clear_actions, clear_resets

ALL_FACES = slice(None)
RENDER_SIZE = 17


def _make_test_material_tables(*, flower_texture: np.ndarray) -> MaterialTables:
    face_colors = build_default_face_color_table()
    face_colors[BLOCK_STONE, :] = 0x22CC44

    cube_atlas_rgba = build_texture_atlas_rgba((solid_color_texture_rgba(34, 204, 68, 255),))
    face_texture_index = np.full((256, 6), NO_TEXTURE, dtype=np.int32)
    face_texture_index[BLOCK_STONE, ALL_FACES] = 0

    drawtype = np.full((256,), DRAWTYPE_CUBE, dtype=np.uint8)
    drawtype[BLOCK_ROSE] = DRAWTYPE_XCROSS

    xcross_atlas_rgba = build_texture_atlas_rgba((flower_texture,))
    xcross_texture_index = np.full((256,), NO_TEXTURE, dtype=np.int32)
    xcross_texture_index[BLOCK_ROSE] = 0

    collision_solid = build_default_collision_solid_table()
    collision_solid[BLOCK_ROSE] = 0

    return MaterialTables(
        face_colors=face_colors,
        collision_solid=collision_solid,
        pushable=build_default_pushable_table(),
        gravity_affected=build_default_gravity_affected_table(),
        texture_atlas_rgba=cube_atlas_rgba,
        face_texture_index=face_texture_index,
        drawtype=drawtype,
        xcross_texture_atlas_rgba=xcross_atlas_rgba,
        xcross_texture_index=xcross_texture_index,
    )


def _set_test_camera(environment, *, x: float, y: float, z: float) -> None:
    environment.player.pos[0] = environment.player.pos[0].new_tensor([float(x), float(y), float(z)])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = 0.0
    environment.player.pitch[0] = 0.0
    environment.invalidate_render([0])


def _set_many_rooms_camera(environment, *, abs_x: float, abs_y: float, abs_z: float, yaw: float) -> None:
    origin_x, origin_y = environment.read_window_origin_xy_for(0)
    environment.player.pos[0] = environment.player.pos[0].new_tensor(
        [float(abs_x) - float(origin_x), float(abs_y) - float(origin_y), float(abs_z)]
    )
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = float(yaw)
    environment.player.pitch[0] = 0.0
    environment.invalidate_render([0])


def _center_pixel_rgb(environment) -> tuple[int, int, int]:
    center = RENDER_SIZE // 2
    pixel = environment.frame.rgba[0, center, center, :3].cpu().tolist()
    return (int(pixel[0]), int(pixel[1]), int(pixel[2]))


def _center_pixel_depth(environment) -> float:
    center = RENDER_SIZE // 2
    return float(environment.frame.depth[0, center, center, 0].item())


def _finite_depth_bbox(environment) -> tuple[int, int, int, int]:
    depth = environment.frame.depth[0, :, :, 0].cpu().numpy()
    ys, xs = np.where(np.isfinite(depth))
    assert xs.size > 0, "expected some rendered xcross pixels"
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _assert_red_dominant(rgb: tuple[int, int, int]) -> None:
    red, green, blue = rgb
    assert red > green + 30
    assert red > blue + 30


def _assert_green_dominant(rgb: tuple[int, int, int]) -> None:
    red, green, blue = rgb
    assert green > red + 30
    assert green > blue + 30


def _make_nearby_source_world() -> SourceWorld:
    voxels = np.zeros((9, 10, 10), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_DIRT
    voxels[4, 5, 5] = BLOCK_ROSE
    voxels[2:7, 7, 4:7] = BLOCK_STONE
    return SourceWorld(voxels=voxels, metadata={"scene": "xcross_nearby"})


def _make_far_source_world() -> SourceWorld:
    voxels = np.zeros((9, 96, 10), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_DIRT
    voxels[4, 80, 5] = BLOCK_ROSE
    voxels[2:7, 82, 4:7] = BLOCK_STONE
    return SourceWorld(voxels=voxels, metadata={"scene": "xcross_far"})


def _make_far_flower_only_source_world() -> SourceWorld:
    voxels = np.zeros((9, 256, 10), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_DIRT
    voxels[4, 180, 5] = BLOCK_ROSE
    return SourceWorld(voxels=voxels, metadata={"scene": "xcross_far_flower_only"})


def _make_isolated_source_world() -> SourceWorld:
    voxels = np.zeros((64, 64, 64), dtype=np.uint8)
    voxels[32, 32, 8] = BLOCK_ROSE
    return SourceWorld(voxels=voxels, metadata={"scene": "xcross_isolated"})


def _make_close_wall_source_world(*, with_flower: bool) -> SourceWorld:
    voxels = np.zeros((9, 12, 10), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_DIRT
    if with_flower:
        voxels[4, 5, 5] = BLOCK_ROSE
    voxels[2:7, 6, 4:7] = BLOCK_STONE
    return SourceWorld(voxels=voxels, metadata={"scene": "xcross_close_wall"})


def _make_default_apple_visibility_source_world() -> SourceWorld:
    voxels = np.zeros((16, 64, 16), dtype=np.uint8)
    voxels[:, :, :8] = BLOCK_GRASS
    voxels[8, 40, 8] = BLOCK_APPLE
    return SourceWorld(voxels=voxels, metadata={"scene": "default_apple_visibility"})


def _render_close_wall_scene_rgb(
    material_tables: MaterialTables,
    *,
    with_flower: bool,
    exec_mode: int,
) -> np.ndarray:
    environment = engine.create_world(
        source_world=_make_close_wall_source_world(with_flower=with_flower),
        material_tables=material_tables,
        num_worlds=1,
        auto_reset=False,
        exec_mode=exec_mode,
        world_shape=(9, 12, 10),
        render_width=192,
        render_height=192,
    )
    _set_test_camera(environment, x=4.5, y=4.6, z=4.1)
    environment.render(force=True)
    return environment.frame.rgba[0, :, :, :3].cpu().numpy().astype(np.int16)


def _assert_no_close_wall_grayscale_fringes(*, exec_mode: int) -> None:
    if exec_mode == 1 and not wp.is_cuda_available():
        pytest.skip("close-wall rose regression only runs on CUDA when Warp CUDA is available")

    materials = build_default_material_tables()
    if int(materials.xcross_texture_index[BLOCK_ROSE]) < 0:
        pytest.skip("default rose texture not available")

    flower_rgb = _render_close_wall_scene_rgb(
        material_tables=materials,
        with_flower=True,
        exec_mode=exec_mode,
    )
    wall_rgb = _render_close_wall_scene_rgb(
        material_tables=materials,
        with_flower=False,
        exec_mode=exec_mode,
    )

    wall_band = (slice(40, 140), slice(70, 122))
    diff = np.abs(flower_rgb[wall_band] - wall_rgb[wall_band]).sum(axis=2)
    channel_spread = np.max(flower_rgb[wall_band], axis=2) - np.min(flower_rgb[wall_band], axis=2)
    luma_shift = np.abs(flower_rgb[wall_band].sum(axis=2) - wall_rgb[wall_band].sum(axis=2))
    artifact_mask = (diff >= 180) & (channel_spread <= 4) & (luma_shift >= 150)

    assert int(artifact_mask.sum()) == 0


def _make_many_rooms_door_edits() -> tuple[ManyRoomsConfig, list[tuple[int, int, int]]]:
    config = ManyRoomsConfig()
    door_coords = compute_room_side_door_coords(config, 5, 5, RoomSide.POS_Y)
    return config, list(door_coords)


def test_nearby_xcross_opaque_texture_renders_flower() -> None:
    environment = engine.create_world(
        source_world=_make_nearby_source_world(),
        material_tables=_make_test_material_tables(
            flower_texture=np.full((TEXTURE_SIZE, TEXTURE_SIZE, 4), (220, 30, 30, 255), dtype=np.uint8),
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=RENDER_SIZE,
        render_height=RENDER_SIZE,
    )
    _set_test_camera(environment, x=4.5, y=2.5, z=4.1)

    environment.render(force=True)

    rgb = _center_pixel_rgb(environment)
    _assert_red_dominant(rgb)
    assert rgb[0] >= 180
    assert rgb[1] <= 60
    assert rgb[2] <= 60
    assert np.isfinite(_center_pixel_depth(environment))


def test_nearby_transparent_xcross_falls_back_to_cube_behind() -> None:
    environment = engine.create_world(
        source_world=_make_nearby_source_world(),
        material_tables=_make_test_material_tables(
            flower_texture=np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8),
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=RENDER_SIZE,
        render_height=RENDER_SIZE,
    )
    _set_test_camera(environment, x=4.5, y=2.5, z=4.1)

    environment.render(force=True)

    rgb = _center_pixel_rgb(environment)
    _assert_green_dominant(rgb)
    assert np.isfinite(_center_pixel_depth(environment))


def test_nearby_xcross_uses_main_parity_rotated_quad_silhouette() -> None:
    environment = engine.create_world(
        source_world=_make_isolated_source_world(),
        material_tables=_make_test_material_tables(
            flower_texture=np.full((TEXTURE_SIZE, TEXTURE_SIZE, 4), (220, 30, 30, 255), dtype=np.uint8),
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=192,
        render_height=192,
    )
    _set_test_camera(environment, x=32.5, y=25.0, z=8.0)

    environment.render(force=True)

    min_x, min_y, max_x, max_y = _finite_depth_bbox(environment)
    assert 13 <= (max_x - min_x + 1) <= 15
    assert 19 <= (max_y - min_y + 1) <= 21


@pytest.mark.legacy
def test_nearby_real_rose_does_not_draw_grayscale_fringes_on_wall_at_extreme_close_range() -> None:
    _assert_no_close_wall_grayscale_fringes(exec_mode=0)


@pytest.mark.legacy
def test_nearby_real_rose_does_not_draw_grayscale_fringes_on_wall_at_extreme_close_range_cuda() -> None:
    _assert_no_close_wall_grayscale_fringes(exec_mode=1)


@pytest.mark.slow
def test_far_source_retry_skips_transparent_xcross_and_hits_cube() -> None:
    if not wp.is_cuda_available():
        pytest.skip("far-source continuation test requires CUDA exec_mode=1")

    environment = engine.create_world(
        source_world=_make_far_source_world(),
        material_tables=_make_test_material_tables(
            flower_texture=np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8),
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=1,
        world_shape=(9, 64, 10),
        render_width=RENDER_SIZE,
        render_height=RENDER_SIZE,
    )
    _set_test_camera(environment, x=4.5, y=60.5, z=4.1)

    environment.render(force=True)

    rgb = _center_pixel_rgb(environment)
    _assert_green_dominant(rgb)
    assert np.isfinite(_center_pixel_depth(environment))


@pytest.mark.slow
def test_far_source_opaque_xcross_renders_flower_without_cube_behind() -> None:
    if not wp.is_cuda_available():
        pytest.skip("far-source continuation test requires CUDA exec_mode=1")

    environment = engine.create_world(
        source_world=_make_far_flower_only_source_world(),
        material_tables=_make_test_material_tables(
            flower_texture=np.full((TEXTURE_SIZE, TEXTURE_SIZE, 4), (220, 30, 30, 255), dtype=np.uint8),
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=1,
        world_shape=(9, 64, 10),
        render_width=RENDER_SIZE,
        render_height=RENDER_SIZE,
    )
    _set_test_camera(environment, x=4.5, y=60.5, z=4.1)
    environment.render(force=True)

    rgb = _center_pixel_rgb(environment)
    _assert_red_dominant(rgb)
    assert np.isfinite(_center_pixel_depth(environment))


@pytest.mark.slow
def test_many_rooms_far_xcross_miss_continues_to_wall_without_black_square() -> None:
    if not wp.is_cuda_available():
        pytest.skip("far-source continuation test requires CUDA exec_mode=1")

    config, door_coords = _make_many_rooms_door_edits()
    sliding = create_many_rooms(
        config=config,
        num_worlds=1,
        auto_reset=False,
        exec_mode=1,
        world_shape=(64, 64, 64),
        render_width=257,
        render_height=257,
    )
    full = create_many_rooms(
        config=config,
        num_worlds=1,
        auto_reset=False,
        exec_mode=1,
        world_shape=(300, 300, 64),
        render_width=257,
        render_height=257,
    )
    for environment in (sliding, full):
        for x, y, z in door_coords:
            environment.world.source_world[x, y, z] = BLOCK_AIR
        environment.episode.reset[:] = 1
        environment.reset_requested_worlds()
        clear_actions(environment.episode.action)
        clear_resets(environment.episode.reset)
        _set_many_rooms_camera(environment, abs_x=171.5, abs_y=182.0, abs_z=7.6, yaw=1.0)
        environment.render(force=True)

    sliding_rgb = sliding.frame.rgba[0].cpu().numpy().astype(np.int16)
    full_rgb = full.frame.rgba[0].cpu().numpy().astype(np.int16)
    ys = slice(108, 150)
    xs = slice(163, 214)
    sliding_luma = sliding_rgb[ys, xs, 0] + sliding_rgb[ys, xs, 1] + sliding_rgb[ys, xs, 2]
    full_luma = full_rgb[ys, xs, 0] + full_rgb[ys, xs, 1] + full_rgb[ys, xs, 2]
    blackout_mask = (full_luma >= 100) & (sliding_luma <= 12)

    assert int(blackout_mask.sum()) == 0
    np.testing.assert_allclose(sliding_rgb[129, 184, :3], full_rgb[129, 184, :3], atol=16)


@pytest.mark.slow
def test_default_apple_texture_stays_visible_at_mid_distance_with_scale1_xcross() -> None:
    materials = build_default_material_tables()
    if int(materials.xcross_texture_index[BLOCK_APPLE]) < 0:
        pytest.skip("default apple texture not available")

    environment = engine.create_world(
        source_world=_make_default_apple_visibility_source_world(),
        material_tables=materials,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        world_shape=(16, 64, 16),
        render_width=256,
        render_height=256,
    )
    _set_test_camera(environment, x=8.5, y=24.5, z=8.8)

    environment.render(force=True)

    rgb = environment.frame.rgba[0, :, :, :3].cpu().numpy().astype(np.int16)
    red_mask = (rgb[:, :, 0] > rgb[:, :, 1] + 20) & (rgb[:, :, 0] > rgb[:, :, 2] + 20) & (rgb[:, :, 0] > 40)
    assert int(red_mask.sum()) >= 12


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
def test_water_in_front_of_a_missed_nodebox_stays_water_against_the_sky(exec_mode) -> None:
    # The view runs through water, then a cell holding a thin plate the ray
    # misses, then out of the world. The deferred-shape pass wrote the water
    # with a miss depth, and the sky pass painted over it; with no plate the
    # same pixel is water at the water's distance.
    import torch
    from warpcraft.engine.constants import BLOCK_WATER
    from warpcraft.engine.material_tables import build_default_material_tables, set_block_nodebox

    plate = 121
    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[8, 6, 2] = BLOCK_WATER
    voxels[8, 7, 2] = plate
    tables = build_default_material_tables()
    set_block_nodebox(tables, plate, (0.0, 0.0, 0.0), (0.1, 1.0, 1.0))
    environment = engine.create_world(source_world=SourceWorld(voxels=voxels), world_shape=voxels.shape,
        material_tables=tables, num_worlds=2, exec_mode=exec_mode, auto_reset=False,
        render_width=RENDER_SIZE, render_height=RENDER_SIZE)
    try:
        environment.step()
        environment.edit_voxels([[8, 7, 2]], [BLOCK_AIR], world_indices=[1])
        environment.player.pos[:] = torch.tensor([8.5, 3.5, 1.0], device=environment.torch_device)
        environment.player.vel.zero_()
        environment.player.yaw.zero_()
        environment.player.pitch.zero_()
        environment.invalidate_render()
        environment.render()
        center = RENDER_SIZE // 2
        depth = environment.frame.depth[:, center, center, 0]
        assert bool(torch.isfinite(depth).all()), depth
        assert float(depth[0]) == pytest.approx(2.5, abs=0.05)
        torch.testing.assert_close(depth[0], depth[1])
        assert torch.equal(environment.frame.rgba[0, center, center], environment.frame.rgba[1, center, center])
        assert environment.frame.hit_block[0, center, center].tolist() == [BLOCK_WATER, 8, 6, 2]
        assert torch.equal(environment.frame.hit_block[0, center, center], environment.frame.hit_block[1, center, center])
    finally:
        environment.close()


@pytest.mark.parametrize("clip", [1.0e-5, 2.0e-7])
@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
def test_water_whose_corner_the_ray_clips_is_still_the_reported_surface(exec_mode, clip) -> None:
    # The centre ray enters water cell (8, 6, 2) `clip` from its +x edge, so it
    # spends a few times that in it before passing a plate it misses. Looking
    # up the water's cell 1e-4 past its entry found the air cell beyond
    # instead; at 2e-7, under float32 resolution at x = 8, no point along the
    # ray lands in the water cell at all.
    import math

    import torch
    from warpcraft.engine.constants import BLOCK_WATER
    from warpcraft.engine.material_tables import build_default_material_tables, set_block_nodebox

    plate = 121
    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    voxels[8, 6, 2] = BLOCK_WATER
    voxels[9, 7, 2] = plate
    tables = build_default_material_tables()
    set_block_nodebox(tables, plate, (0.9, 0.0, 0.0), (1.0, 1.0, 1.0))
    environment = engine.create_world(source_world=SourceWorld(voxels=voxels), world_shape=voxels.shape,
        material_tables=tables, num_worlds=2, exec_mode=exec_mode, auto_reset=False,
        render_width=RENDER_SIZE, render_height=RENDER_SIZE)
    try:
        environment.step()
        environment.edit_voxels([[9, 7, 2]], [BLOCK_AIR], world_indices=[1])
        environment.player.pos[:] = torch.tensor([8.5, 3.0, 1.0], device=environment.torch_device)
        environment.player.vel.zero_()
        yaw = math.atan2(0.5 - clip, 3.0)
        environment.player.yaw.fill_(yaw)
        environment.player.pitch.zero_()
        environment.invalidate_render()
        environment.render()
        center = RENDER_SIZE // 2
        assert environment.frame.hit_block[0, center, center].tolist() == [BLOCK_WATER, 8, 6, 2]
        assert torch.equal(environment.frame.hit_block[0, center, center], environment.frame.hit_block[1, center, center])
        assert torch.equal(environment.frame.rgba[0, center, center], environment.frame.rgba[1, center, center])
        assert float(environment.frame.depth[0, center, center, 0]) == pytest.approx(3.0 / math.cos(yaw), abs=1e-3)
    finally:
        environment.close()


def test_water_whose_corner_the_ray_clips_keeps_its_cave_lit_face(monkeypatch) -> None:
    # Diamond renders with cave lighting, which reads each pixel's hit cell
    # and face. The centre ray clips the +x edge of water cell (8, 20, 11)
    # and then misses a plate. Below float32 resolution the pixel reported
    # air at cell (0, 0, 0), and cave lighting, which skips air, drew it
    # brighter than the same water clipped a little wider.
    import math

    import torch
    from warpcraft.engine.constants import BLOCK_WATER
    from warpcraft.engine.material_tables import set_block_nodebox
    from warpcraft.engine.source_world import SpawnPose
    from warpcraft.engine.worldgen_noise import WorldGenMode
    from warpcraft.env.diamond import create_diamond_env
    import warpcraft.env.diamond.env as diamond_env_module

    plate, floor_z, water_y = 250, 10, 20
    diamond_tables = diamond_env_module._diamond_material_tables

    def tables_with_plate(*args, **kwargs):
        tables = diamond_tables(*args, **kwargs)
        set_block_nodebox(tables, plate, (0.0, 0.0, 0.0), (0.1, 1.0, 1.0))
        return tables

    monkeypatch.setattr(diamond_env_module, "_diamond_material_tables", tables_with_plate)
    voxels = np.zeros((32, 32, 32), dtype=np.uint8)
    voxels[:, :, :floor_z] = BLOCK_STONE
    voxels[8, water_y, floor_z:floor_z + 3] = BLOCK_WATER
    voxels[9, water_y + 1, floor_z:floor_z + 3] = plate
    environment = create_diamond_env(
        world_gen_mode=WorldGenMode.PROVIDED,
        source_world=SourceWorld(voxels, spawn=SpawnPose(16.5, 4.5, float(floor_z))),
        world_shape=voxels.shape, spawn_xy_jitter_radius=0, num_worlds=1, exec_mode=0, auto_reset=False,
        render_width=RENDER_SIZE, render_height=RENDER_SIZE)
    try:
        environment.step()
        assert environment.enable_cave_lighting
        center = RENDER_SIZE // 2
        pixels = []
        for clip in (1.0e-5, 2.0e-7):
            environment.player.pos[0] = torch.tensor([6.5, 16.0, float(floor_z) + 0.2])
            environment.player.vel.zero_()
            environment.player.yaw[0] = math.atan2(9.0 - clip - 6.5, water_y - 16.0)
            environment.player.pitch[0] = 0.0
            environment.invalidate_render()
            environment.render()
            frame = environment.frame
            pixels.append((frame.hit_block[0, center, center].tolist(), int(frame.hit_face[0, center, center, 0]),
                           frame.rgba[0, center, center].tolist()))
        assert pixels[0][0] == [BLOCK_WATER, 8, water_y, 11]
        assert pixels[1] == pixels[0]
    finally:
        environment.close()
