from __future__ import annotations

from warpcraft.engine.terrain_source import WindowRefillInputs

import numpy as np
import torch
import pytest

wp = pytest.importorskip("warp")

from warpcraft.engine.constants import BLOCK_AIR, BLOCK_LAVA, BLOCK_STONE, FACE_NEG_Y
from warpcraft.engine.contracts import RenderDirtyState
from warpcraft.engine.grid_types import make_grid_shape, make_window_voxel_view
from warpcraft.engine.kernel_components import make_frame_targets
from warpcraft.engine.raycast_dda import AXIS_X, AXIS_Y
from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
import warpcraft.env.diamond.env as diamond_mod
from warpcraft.env.diamond import create_diamond_env
from warpcraft.engine.light_propagation import CAVE_LIGHT_SMALL_EDIT_RADIUS, MAX_SKY_LIGHT
from warpcraft.env.diamond.kernels import step_diamond_cave_kernel


def _make_env():
    env = create_diamond_env(
        world_seed=7,
        world_size=(64, 64, 64),
        world_shape=(32, 32, 64),
        num_worlds=1,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )
    return env


def _paint_view_scene(env, *, sealed: bool, blocker: bool = False, lava: bool = False) -> None:
    voxels = env.world.voxels
    voxels[0].fill_(BLOCK_AIR)
    voxels[0, :, :, 0] = BLOCK_STONE

    eye_block_z = min(8, env.window_z - 4)
    feet_z = float(max(2, eye_block_z - 2))
    x = 16
    player_y = 14.5
    wall_y = 20

    voxels[0, x, wall_y, eye_block_z - 1 : eye_block_z + 2] = BLOCK_STONE

    ceiling_z = min(env.window_z - 1, eye_block_z + 4)
    ceiling_start_y = 0 if sealed else 13
    voxels[0, :, ceiling_start_y : env.window_y, ceiling_z] = BLOCK_STONE
    if blocker:
        voxels[0, :, 16, eye_block_z - 1] = BLOCK_STONE
    if lava:
        voxels[0, x + 1, wall_y - 1, eye_block_z] = BLOCK_LAVA

    env.player.pos[0, 0] = float(x) + 0.5
    env.player.pos[0, 1] = player_y
    env.player.pos[0, 2] = feet_z
    env.player.yaw[0] = 0.0
    env.player.pitch[0] = 0.0
    env.episode.render_dirty[0] = int(RenderDirtyState.VISUALS_INVALIDATED)
    env._recompute_cave_sky_for_worlds(torch.tensor([0], dtype=torch.int32, device=env.torch_device))
    env.point_light.dirty[0] = 1
    env.point_light.needs_update = True


def _render_center_brightness(env) -> int:
    env.render(force=True)
    rgb = env.frame.rgba[0, env.render_height // 2, env.render_width // 2, :3]
    return int(rgb.to(torch.int32).sum().item())


def _compose_center_brightness_from_cached_hit(env) -> int:
    px = env.render_width // 2
    py = env.render_height // 2
    wall_x = 16
    wall_y = 20
    hit_z = min(8, env.window_z - 4) - 1

    env.frame.rgba.zero_()
    env.frame.depth.fill_(float("inf"))
    env.frame.hit_block.zero_()
    env.frame.hit_face.zero_()
    env.frame.rgba[0, py, px] = torch.tensor([160, 160, 160, 255], dtype=torch.uint8, device=env.torch_device)
    env.frame.depth[0, py, px, 0] = 1.0
    env.frame.hit_block[0, py, px] = torch.tensor(
        [BLOCK_STONE, wall_x, wall_y, hit_z],
        dtype=torch.int32,
        device=env.torch_device,
    )
    env.frame.hit_face[0, py, px, 0] = FACE_NEG_Y

    window = make_window_voxel_view(
        voxels=env.bindings.world.voxels,
        sliding_enabled=env.bindings.sliding.sliding_enabled,
        ring_base_px=env.bindings.sliding.ring_base_px,
        ring_base_py=env.bindings.sliding.ring_base_py,
    )
    shape = make_grid_shape(env.window_x, env.window_y, env.window_z)
    frame = make_frame_targets(env.bindings.frame)
    dirty_worlds = torch.tensor([0], dtype=torch.int32, device=env.torch_device)
    env.apply_cave_lighting(window, shape, frame, dirty_worlds, wp.from_torch(dirty_worlds, dtype=wp.int32), True)
    rgb = env.frame.rgba[0, py, px, :3]
    return int(rgb.to(torch.int32).sum().item())


def test_render_hit_buffer_stores_face_direction_for_cave_lighting() -> None:
    env = _make_env()
    try:
        _paint_view_scene(env, sealed=False)
        _render_center_brightness(env)
        hit = env.frame.hit_block[0, env.render_height // 2, env.render_width // 2]
        face = env.frame.hit_face[0, env.render_height // 2, env.render_width // 2, 0]
        assert env.frame.hit_block.shape[-1] == 4
        assert env.frame.hit_face.shape[-1] == 1
        assert int(hit[0].item()) == BLOCK_STONE
        assert int(face.item()) == FACE_NEG_Y
    finally:
        env.close()


def test_cave_mouth_spread_lights_nearby_interior() -> None:
    env = _make_env()
    try:
        # The mouth's brightening is sky-light spread, so it scales with the
        # day/night `day_factor` and sits on an ambient floor (interiors never
        # go fully black). Measure at noon (day_factor = 1), the canonical
        # full-sky condition for "does opening a mouth let the sky in"; at the
        # default sunrise time day_factor = 0.5 only ~doubles it, and at night
        # there is no sky light to spread at all.
        env.time_of_day.fill_(0.5)
        _paint_view_scene(env, sealed=True)
        sealed = _render_center_brightness(env)
        _paint_view_scene(env, sealed=False)
        mouth = _render_center_brightness(env)
        assert mouth > sealed * 2
    finally:
        env.close()


def test_wall_blocks_cave_mouth_spread() -> None:
    env = _make_env()
    try:
        _paint_view_scene(env, sealed=False)
        open_mouth = _compose_center_brightness_from_cached_hit(env)
        _paint_view_scene(env, sealed=False, blocker=True)
        blocked = _compose_center_brightness_from_cached_hit(env)
        assert blocked < open_mouth
    finally:
        env.close()


def test_sliding_refill_launches_slab_only_cave_updates(monkeypatch) -> None:
    from warpcraft.engine.light_propagation import LIGHT_UPDATE_HEIGHT_TILE
    env = _make_env()
    names = {"recompute_sky_top_for_refill_kernel",
             "seed_sky_light_slab_dirty_worlds_kernel", "update_sky_slide_band_kernel"}
    calls = []
    real_launch = diamond_mod.wp.launch
    def observe_launch(kernel, *, dim, **kwargs):
        if kernel.key in names:
            if isinstance(dim,int):
                work = kwargs['inputs'][0]
                logical_dim = (work.worlds.shape[0],*tuple(work.shape))
            else:
                logical_dim = tuple(dim)
            calls.append((kernel.key,logical_dim))
        return real_launch(kernel,dim=dim,**kwargs)
    monkeypatch.setattr(diamond_mod.wp,"launch",observe_launch)
    try:
        for axis in (0,1):
            calls.clear()
            original = (env.sliding.window_origin_x if axis == 0 else env.sliding.window_origin_y).clone()
            env.player.pos[:,0:2] = env.window_x//2
            env.player.pos[:,axis] += 4
            env.player.pos[:,2] = env.window_z-3.
            env.episode.action.zero_()
            env.step()
            env.render(force=True)
            origin = env.sliding.window_origin_x if axis == 0 else env.sliding.window_origin_y
            assert torch.all(origin > original)
            # Each band sweep launches SLIDE_PREP + (MAX_SKY_LIGHT - 1) FLOOD + SHADE = MAX_SKY_LIGHT + 1.
            # The y pass also seeds and sweeps the x box of worlds sliding on both axes.
            band_launches = MAX_SKY_LIGHT + 1
            assert len(calls) == (2 + band_launches if axis == 0 else 4 + 2 * band_launches)
            sky_dims = calls[0][1]
            assert sky_dims[axis+1] == WINDOW_PAGE_SIZE_XY
            propagation = [dim for name,dim in calls if name == "update_sky_slide_band_kernel"]
            height_tile = min(env.window_z, LIGHT_UPDATE_HEIGHT_TILE)
            expected_dims = []
            for a in ([0] if axis == 0 else [0, 1]):
                band_w = min(env.window_shape[a], WINDOW_PAGE_SIZE_XY + MAX_SKY_LIGHT)
                shade_w = min(env.window_shape[a], WINDOW_PAGE_SIZE_XY + MAX_SKY_LIGHT + 1)
                band = (1, band_w, env.window_y, height_tile) if a == 0 else (1, env.window_x, band_w, height_tile)
                shade = (1, shade_w, env.window_y, height_tile) if a == 0 else (1, env.window_x, shade_w, height_tile)
                expected_dims.extend([band] * MAX_SKY_LIGHT + [shade])
            assert propagation == expected_dims
            assert not torch.isnan(env.frame.depth).any()
            assert torch.any(env.world.voxels != BLOCK_AIR)
    finally:
        env.close()


def test_dark_sealed_edit_uses_small_cave_light_box(monkeypatch) -> None:
    from warpcraft.engine.light_propagation import LIGHT_UPDATE_HEIGHT_TILE
    env = _make_env()
    try:
        _paint_view_scene(env, sealed=True)
        calls: list[tuple[int, ...]] = []

        real_launch = diamond_mod.wp.launch
        def observe_launch(kernel, *, dim, **kwargs):
            if kernel.key == "update_sky_local_box_kernel":
                work = kwargs['inputs'][0]
                calls.append((work.worlds.shape[0],*tuple(work.shape)))
            return real_launch(kernel,dim=dim,**kwargs)
        monkeypatch.setattr(diamond_mod.wp,"launch",observe_launch)
        env._sky_light_dirty_mask[0] = 1
        env._sky_edit_radius[0] = CAVE_LIGHT_SMALL_EDIT_RADIUS
        env._any_sky_light_dirty = True

        window = make_window_voxel_view(
            voxels=env.bindings.world.voxels,
            sliding_enabled=env.bindings.sliding.sliding_enabled,
            ring_base_px=env.bindings.sliding.ring_base_px,
            ring_base_py=env.bindings.sliding.ring_base_py,
        )
        shape = make_grid_shape(env.window_x, env.window_y, env.window_z)
        dirty_worlds = torch.tensor([0], dtype=torch.int32, device=env.torch_device)
        env._propagate_sky_light(window, shape, dirty_worlds, wp.from_torch(dirty_worlds, dtype=wp.int32))

        box = 2 * CAVE_LIGHT_SMALL_EDIT_RADIUS + 1
        border_box = box + 2
        height_tile = min(env.window_z, LIGHT_UPDATE_HEIGHT_TILE)
        expected = (
            [(1, box, box, min(box, height_tile))] * MAX_SKY_LIGHT
            + [(1, border_box, border_box, min(border_box, height_tile))]
        )
        assert calls == expected
        full_box = 2 * MAX_SKY_LIGHT + 1
        assert (1, full_box, full_box, min(full_box, height_tile)) not in calls
        env.step()
        env.render(force=True)
        assert torch.isfinite(env.frame.depth).any()

    finally:
        env.close()


def test_lava_glow_applies_after_cave_darkening() -> None:
    env = _make_env()
    try:
        _paint_view_scene(env, sealed=True)
        dark = _render_center_brightness(env)
        _paint_view_scene(env, sealed=True, lava=True)
        lava_lit = _render_center_brightness(env)
        assert lava_lit > dark + 10
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
def test_lava_edit_light_matches_a_full_recompute(exec_mode) -> None:
    # Diamond's point light spans 10 levels and lava emits 15. Every seed now
    # caps emission at the range: the incremental flood starts at the top
    # level, so a lava cell seeded at 15 passed no light to its neighbours,
    # and the full recompute spread a 15 that the 10-level range cannot hold.
    from warpcraft.engine.light_state import update_point_light, update_point_light_after_edits

    env = create_diamond_env(world_seed=7, world_size=(64, 64, 64), world_shape=(32, 32, 64), num_worlds=1,
                             exec_mode=exec_mode, render_width=16, render_height=16)
    try:
        reach = int(env.max_light_emission)
        assert int(env.material_tables.light_emission[BLOCK_LAVA]) > reach
        voxels = env.world.voxels
        voxels[0].fill_(BLOCK_AIR)
        voxels[0, :, :, 0] = BLOCK_STONE
        voxels[0, :, :, 20] = BLOCK_STONE           # roof: point light alone lights the room
        env.point_light.dirty.fill_(1)
        update_point_light(env)

        cell = (16, 16, 4)
        voxels[0, cell[0], cell[1], cell[2]] = BLOCK_LAVA
        env.point_light.edit_low[0] = torch.tensor(cell, dtype=torch.int32)
        env.point_light.edit_high[0] = torch.tensor(cell, dtype=torch.int32)
        update_point_light_after_edits(env)
        incremental = env.point_light.level.clone()
        assert int(incremental[0, cell[0], cell[1], cell[2]]) == reach
        assert int(incremental[0, cell[0] + 3, cell[1], cell[2]]) == reach - 3

        env.point_light.dirty.fill_(1)
        update_point_light(env)
        window = (slice(None), slice(0, env.window_x), slice(0, env.window_y))
        assert torch.equal(incremental[window], env.point_light.level[window])
    finally:
        env.close()


def _slide_scene_world(scene: str, axis: int, window: int):
    # A stone floor and open sky, with one feature on each side of the spawn
    # window so a slide either way brings in a new page beside it.
    #
    #   "sky_opening": a dark tunnel under a three-block roof runs from a
    #     two-block end wall to the window edge, where it opens to the sky just
    #     outside the window. The new page lights it.
    #   "lit_cave": a hill twenty-four blocks tall straddles the window edge,
    #     with a tunnel along its foot lit through a sky shaft inside the
    #     window. The tunnel runs on into the new page, whose own sky starts
    #     high up the hill, so only light from the old window reaches it.
    #   "dim_cave": lit_cave with the shaft nine cells inside the edge and the
    #     tunnel ending at the edge, which it reaches at light 1. That light
    #     goes no further, but the page's rock beside it takes it as surface
    #     fill.
    #   "thin_roof": a closed cave under a one-block roof straddles the window
    #     edge. Its roof carries the surface fill from the sky above, which
    #     must not pass into the dark cave below.
    from warpcraft.engine.source_world import SourceWorld, SpawnPose

    size, height = 96, 32
    origin = size // 2 - window // 2
    far, near = origin + window, origin
    voxels = np.zeros((size, size, height), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    if scene == "sky_opening":
        voxels[far - 12:far, :, 8:11] = BLOCK_STONE
        voxels[far - 12:far - 10, :, 4:8] = BLOCK_STONE
        voxels[near:near + 12, :, 8:11] = BLOCK_STONE
        voxels[near + 10:near + 12, :, 4:8] = BLOCK_STONE
    elif scene == "thin_roof":
        voxels[far - 12:far + 8, :, 8] = BLOCK_STONE
        voxels[far - 12, :, 4:8] = BLOCK_STONE
        voxels[far + 7, :, 4:8] = BLOCK_STONE
        voxels[near - 8:near + 12, :, 8] = BLOCK_STONE
        voxels[near - 8, :, 4:8] = BLOCK_STONE
        voxels[near + 11, :, 4:8] = BLOCK_STONE
    else:
        inset, reach = (4, 6) if scene == "lit_cave" else (9, 0)
        voxels[far - 14:far + 8, :, 4:28] = BLOCK_STONE
        voxels[far - 12:far + reach, :, 4:8] = BLOCK_AIR
        voxels[far - 2 - inset:far - inset, :, 8:28] = BLOCK_AIR
        voxels[near - 8:near + 14, :, 4:28] = BLOCK_STONE
        voxels[near - reach:near + 12, :, 4:8] = BLOCK_AIR
        voxels[near + inset:near + inset + 2, :, 8:28] = BLOCK_AIR
    if axis == 1:
        voxels = np.ascontiguousarray(voxels.transpose(1, 0, 2))
    center = size / 2 + 0.5
    return SourceWorld(voxels, origin_x=0, origin_y=0, origin_z=0,
                       spawn=SpawnPose(center, center, 14.0)), origin


def _in_window_order(env, values):
    # World 0's rows of a physical-layout array, read through the page ring
    # so index (x, y) is window cell (x, y).
    from warpcraft.engine.window_page_ring import page_ring_local_axis_to_physical_axis

    px = [page_ring_local_axis_to_physical_axis(x, ring_base_page=int(env.sliding.ring_base_px[0]),
                                                world_extent=int(values.shape[1])) for x in range(env.window_x)]
    py = [page_ring_local_axis_to_physical_axis(y, ring_base_page=int(env.sliding.ring_base_py[0]),
                                                world_extent=int(values.shape[2])) for y in range(env.window_y)]
    return values[0][px][:, py].clone()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
@pytest.mark.parametrize(("axis", "direction"), [(0, 1), (0, -1), (1, 1), (1, -1)],
                         ids=["east", "west", "north", "south"])
@pytest.mark.parametrize("scene", ["sky_opening", "lit_cave", "dim_cave", "thin_roof"])
def test_slide_sky_light_matches_a_full_recompute(scene, axis, direction, exec_mode) -> None:
    # A slide recomputes sky light in the new page and the MAX_SKY_LIGHT
    # interior cells beside it, over the levels light can reach there. West
    # and south slides used to shift that box out of the window, so the
    # sky_opening tunnel stayed dark; the lit_cave tunnel in the new page is
    # lit only through the old window, below the levels the page's own sky
    # reaches; and the thin_roof cave lit up through its roof, whose surface
    # fill the sweep passed on.
    from warpcraft.engine.worldgen_noise import WorldGenMode

    source, origin = _slide_scene_world(scene, axis, 32)
    env = create_diamond_env(source_world=source, world_gen_mode=WorldGenMode.PROVIDED, world_shape=(32, 32, 32),
                             num_worlds=1, auto_reset=False, exec_mode=exec_mode, spawn_xy_jitter_radius=0,
                             render_width=8, render_height=8)
    try:
        origins = (env.sliding.window_origin_x, env.sliding.window_origin_y)
        extent = (env.window_x, env.window_y)[axis]
        assert int(origins[axis][0]) == origin
        page = WINDOW_PAGE_SIZE_XY
        cell = [extent // 2, extent // 2, 5]
        if scene == "sky_opening":
            # The tunnel cell beside the new page: dark before, one step from sky after.
            cell[axis] = extent - 1 if direction > 0 else 0
            assert int(_in_window_order(env, env.sky_light_level)[tuple(cell)]) == 0, "tunnel lit before the slide"
            cell[axis] = extent - page - 1 if direction > 0 else page
            expected = MAX_SKY_LIGHT - 1
        elif scene == "lit_cave":
            # The first new tunnel cell: the shaft is four cells inside the old
            # edge, so the light is MAX_SKY_LIGHT - 5 there.
            cell[axis] = extent - page if direction > 0 else page - 1
            expected = MAX_SKY_LIGHT - 5
        elif scene == "dim_cave":
            # The rock beside the tunnel's end takes the edge's light 1 as fill.
            cell[axis] = extent - page if direction > 0 else page - 1
            expected = 1
        else:
            # The cave cell beside the new page, under the roof.
            cell[axis] = extent - page - 1 if direction > 0 else page
            expected = 0

        env.player.pos[0, axis] = float(extent // 2 + direction * page)
        env.episode.action.zero_()
        env.step()
        assert int(origins[axis][0]) == origin + direction * page
        incremental = _in_window_order(env, env.sky_light_level)
        assert int(incremental[tuple(cell)]) == expected

        env._recompute_cave_sky_for_worlds(torch.zeros(1, dtype=torch.int32, device=env.sky_light_level.device))
        full = _in_window_order(env, env.sky_light_level)
        differ = incremental != full
        assert not bool(differ.any()), f"{int(differ.sum())} cells differ, first {torch.nonzero(differ)[:4].tolist()}"
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
@pytest.mark.parametrize(("x_direction", "y_direction"), [(1, 1), (1, -1), (-1, 1), (-1, -1)],
                         ids=["ne", "se", "nw", "sw"])
def test_diagonal_slide_sky_light_matches_a_full_recompute(x_direction, y_direction, exec_mode) -> None:
    # A closed cave under a roof straddles the window edge the slide moves
    # toward in y, and the rows that leave are open sky. Pages are refilled
    # x first, and the x box spans every row: it used to be swept while the
    # new y page still held the departed rows' sky light, which lit the cave
    # edge, and the later y sweep can only raise light.
    from warpcraft.engine.source_world import SourceWorld, SpawnPose
    from warpcraft.engine.worldgen_noise import WorldGenMode

    size, window = 96, 32
    origin = size // 2 - window // 2
    voxels = np.zeros((size, size, 32), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    if y_direction > 0:
        voxels[:, origin + window - 4:origin + window + 16, 8] = BLOCK_STONE
        voxels[:, origin + window - 4, 4:8] = BLOCK_STONE
        voxels[:, origin + window + 15, 4:8] = BLOCK_STONE
    else:
        voxels[:, origin - 16:origin + 4, 8] = BLOCK_STONE
        voxels[:, origin + 3, 4:8] = BLOCK_STONE
        voxels[:, origin - 16, 4:8] = BLOCK_STONE
    center = size / 2 + 0.5
    source = SourceWorld(voxels, origin_x=0, origin_y=0, origin_z=0, spawn=SpawnPose(center, center, 14.0))
    env = create_diamond_env(source_world=source, world_gen_mode=WorldGenMode.PROVIDED, world_shape=(32, 32, 32),
                             num_worlds=1, auto_reset=False, exec_mode=exec_mode, spawn_xy_jitter_radius=0,
                             render_width=8, render_height=8)
    try:
        page = WINDOW_PAGE_SIZE_XY
        assert (int(env.sliding.window_origin_x[0]), int(env.sliding.window_origin_y[0])) == (origin, origin)
        env.player.pos[0, 0] = float(env.window_x // 2 + x_direction * page)
        env.player.pos[0, 1] = float(env.window_y // 2 + y_direction * page)
        env.episode.action.zero_()
        env.step()
        assert int(env.sliding.window_origin_x[0]) == origin + x_direction * page
        assert int(env.sliding.window_origin_y[0]) == origin + y_direction * page
        incremental = _in_window_order(env, env.sky_light_level)

        env._recompute_cave_sky_for_worlds(torch.zeros(1, dtype=torch.int32, device=env.sky_light_level.device))
        full = _in_window_order(env, env.sky_light_level)
        differ = incremental != full
        assert not bool(differ.any()), f"{int(differ.sum())} cells differ, first {torch.nonzero(differ)[:4].tolist()}"
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
@pytest.mark.parametrize(("x_direction", "y_direction"), [(1, 0), (-1, 0), (0, 1), (0, -1)],
                         ids=["east", "west", "north", "south"])
def test_slide_sky_light_covers_a_window_narrower_than_the_sweep_box(x_direction, y_direction, exec_mode) -> None:
    # The sweep box is a page plus MAX_SKY_LIGHT cells. A positive slide
    # placed it to end at the far edge by starting it at window - box, which
    # in a 12-wide window starts before the window and stopped two cells
    # short: the new page's last columns kept their seeds.
    env = create_diamond_env(world_seed=11, world_size=(256, 256, 64), world_shape=(12, 12, 64), num_worlds=1,
                             auto_reset=False, exec_mode=exec_mode, spawn_xy_jitter_radius=0,
                             render_width=8, render_height=8)
    try:
        page = WINDOW_PAGE_SIZE_XY
        origin = (int(env.sliding.window_origin_x[0]), int(env.sliding.window_origin_y[0]))
        env.player.pos[0, 0] = float(env.window_x // 2 + x_direction * page) + 0.25
        env.player.pos[0, 1] = float(env.window_y // 2 + y_direction * page) + 0.25
        env.episode.action.zero_()
        env.step()
        assert int(env.sliding.window_origin_x[0]) == origin[0] + x_direction * page
        assert int(env.sliding.window_origin_y[0]) == origin[1] + y_direction * page
        incremental = _in_window_order(env, env.sky_light_level)
        env._recompute_cave_sky_for_worlds(torch.zeros(1, dtype=torch.int32, device=env.sky_light_level.device))
        full = _in_window_order(env, env.sky_light_level)
        differ = incremental != full
        assert not bool(differ.any()), f"{int(differ.sum())} cells differ, first {torch.nonzero(differ)[:4].tolist()}"
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
def test_a_block_broken_as_the_window_slides_lights_the_room_behind_it(exec_mode) -> None:
    # The player breaks the dirt wall of a sealed room, opening it to the sky,
    # on the same step the window slides. The slide used to clear the world's
    # sky dirty flag before the edit sweep ran, so the room stayed dark.
    import math

    from warpcraft.engine.constants import BLOCK_DIRT
    from warpcraft.engine.contracts import ActionChannel
    from warpcraft.engine.source_world import SourceWorld, SpawnPose
    from warpcraft.engine.worldgen_noise import WorldGenMode
    from warpcraft.utils.action_tensor_contract import InteractAction

    size, window = 96, 32
    origin = size // 2 - window // 2
    voxels = np.zeros((size, size, 32), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    voxels[origin + 13:origin + 21, origin + 11:origin + 21, 4:8] = BLOCK_STONE
    voxels[origin + 14:origin + 20, origin + 12:origin + 20, 4:7] = BLOCK_AIR
    voxels[origin + 20, origin + 12:origin + 20, 4:7] = BLOCK_DIRT
    center = size / 2 + 0.5
    source = SourceWorld(voxels, origin_x=0, origin_y=0, origin_z=0, spawn=SpawnPose(center, center, 14.0))
    env = create_diamond_env(source_world=source, world_gen_mode=WorldGenMode.PROVIDED, world_shape=(32, 32, 32),
                             num_worlds=1, auto_reset=False, exec_mode=exec_mode, spawn_xy_jitter_radius=0,
                             render_width=8, render_height=8)
    try:
        # Inside the room, facing its dirt wall, and past the slide threshold.
        env.player.pos[0] = env.player.pos.new_tensor([18.25, 16.5, 4.0])
        env.player.vel[0].zero_()
        env.player.yaw[0] = math.pi / 2.0
        env.player.pitch[0] = 0.0
        env.player.on_ground[0] = 1
        env.episode.action.zero_()
        env.episode.action[0, int(ActionChannel.INTERACT)] = int(InteractAction.BREAK_BLOCK)
        env.step()
        shift = int(env.sliding.window_origin_x[0]) - origin
        assert shift == WINDOW_PAGE_SIZE_XY
        wall = 20 - shift
        blocks = _in_window_order(env, env.world.voxels)
        holes = [z for z in range(4, 7) if int(blocks[wall, 16, z]) == BLOCK_AIR]
        assert holes, "the break missed the wall"
        incremental = _in_window_order(env, env.sky_light_level)
        assert int(incremental[wall - 1, 16, holes[0]]) > 0, "the room stayed dark"
        env._recompute_cave_sky_for_worlds(torch.zeros(1, dtype=torch.int32, device=env.sky_light_level.device))
        full = _in_window_order(env, env.sky_light_level)
        differ = incremental != full
        assert not bool(differ.any()), f"{int(differ.sum())} cells differ, first {torch.nonzero(differ)[:4].tolist()}"
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
def test_a_roof_opened_with_edit_voxels_lets_sky_light_into_the_cave(exec_mode) -> None:
    # edit_voxels records no gameplay edit position, so flagging its worlds
    # for the edit sweep re-lit a box around the last gameplay edit with stale
    # column tops, and a cave whose roof the edit removed stayed dark.
    from warpcraft.engine.source_world import SourceWorld, SpawnPose
    from warpcraft.engine.worldgen_noise import WorldGenMode

    size = 32
    voxels = np.zeros((size, size, 32), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    voxels[4:12, 4:12, 4:10] = BLOCK_STONE
    voxels[5:11, 5:11, 4:8] = BLOCK_AIR
    source = SourceWorld(voxels, origin_x=0, origin_y=0, origin_z=0, spawn=SpawnPose(20.5, 20.5, 5.0))
    env = create_diamond_env(source_world=source, world_gen_mode=WorldGenMode.PROVIDED, world_shape=(32, 32, 32),
                             num_worlds=1, auto_reset=False, exec_mode=exec_mode, spawn_xy_jitter_radius=0,
                             render_width=8, render_height=8)
    try:
        assert int(env.sky_light_level[0, 8, 8, 5]) == 0
        env.edit_voxels([[8, 8, 8], [8, 8, 9]], [BLOCK_AIR, BLOCK_AIR])
        env.episode.action.zero_()
        env.step()
        edited = env.sky_light_level.clone()
        assert int(edited[0, 8, 8, 5]) == MAX_SKY_LIGHT
        env._recompute_cave_sky_for_worlds(torch.zeros(1, dtype=torch.int32, device=env.sky_light_level.device))
        assert torch.equal(edited, env.sky_light_level)
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
def test_a_deferred_sky_edit_is_swept_where_it_happened_after_a_slide(exec_mode) -> None:
    # With sky light recomputed every second step, a wall broken on one step
    # is swept on the next. The pending edit used to keep its window cell, so
    # a slide in between swept a box one page away from the hole.
    import math

    from warpcraft.engine.constants import BLOCK_DIRT
    from warpcraft.engine.contracts import ActionChannel
    from warpcraft.engine.source_world import SourceWorld, SpawnPose
    from warpcraft.engine.worldgen_noise import WorldGenMode
    from warpcraft.utils.action_tensor_contract import InteractAction

    size, window = 96, 32
    origin = size // 2 - window // 2
    voxels = np.zeros((size, size, 32), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    voxels[origin + 2:origin + 21, origin + 11:origin + 21, 4:8] = BLOCK_STONE
    voxels[origin + 3:origin + 20, origin + 12:origin + 20, 4:7] = BLOCK_AIR
    voxels[origin + 20, origin + 12:origin + 20, 4:7] = BLOCK_DIRT
    center = size / 2 + 0.5
    source = SourceWorld(voxels, origin_x=0, origin_y=0, origin_z=0, spawn=SpawnPose(center, center, 14.0))
    env = create_diamond_env(source_world=source, world_gen_mode=WorldGenMode.PROVIDED, world_shape=(32, 32, 32),
                             num_worlds=1, auto_reset=False, exec_mode=exec_mode, spawn_xy_jitter_radius=0,
                             render_width=8, render_height=8, sky_light_recompute_interval=2)
    try:
        # Inside the room facing its dirt wall, short of the slide threshold.
        env.player.pos[0] = env.player.pos.new_tensor([17.25, 16.5, 4.0])
        env.player.vel[0].zero_()
        env.player.yaw[0] = math.pi / 2.0
        env.player.pitch[0] = 0.0
        env.player.on_ground[0] = 1
        env.episode.action.zero_()
        env.episode.action[0, int(ActionChannel.INTERACT)] = int(InteractAction.BREAK_BLOCK)
        env.step()
        assert int(env.sliding.window_origin_x[0]) == origin
        assert int(env._sky_light_dirty_mask[0]) == 1, "the edit was swept at once; nothing was deferred"
        blocks = _in_window_order(env, env.world.voxels)
        holes = [z for z in range(4, 7) if int(blocks[20, 16, z]) == BLOCK_AIR]
        assert holes, "the break missed the wall"

        env.player.pos[0, 0] = 18.25
        env.episode.action.zero_()
        env.step()
        assert int(env.sliding.window_origin_x[0]) == origin + WINDOW_PAGE_SIZE_XY
        assert int(env._sky_light_dirty_mask[0]) == 0
        incremental = _in_window_order(env, env.sky_light_level)
        env._recompute_cave_sky_for_worlds(torch.zeros(1, dtype=torch.int32, device=env.sky_light_level.device))
        full = _in_window_order(env, env.sky_light_level)
        differ = incremental != full
        assert not bool(differ.any()), f"{int(differ.sum())} cells differ, first {torch.nonzero(differ)[:4].tolist()}"
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
@pytest.mark.parametrize("enable_cave_lighting", [True, False], ids=["cave_lit", "flat_lit"])
def test_point_light_after_slides_matches_a_full_recompute(enable_cave_lighting, exec_mode) -> None:
    # A slide refilled a page of the window but left its point light alone:
    # lava that scrolled in stayed dark, and the light of lava that scrolled
    # out stayed on the cells that replaced it. The point light is composited
    # whether or not cave lighting is on. After every slide, including one
    # along both axes in the same step, the light inside the window must
    # equal a full recompute. Lava pools sunk into the floor sit on every side
    # of the spawn window and a page further out, so every slide brings one
    # in and takes one out.
    from warpcraft.engine.light_state import update_point_light
    from warpcraft.engine.source_world import SourceWorld, SpawnPose
    from warpcraft.engine.worldgen_noise import WorldGenMode

    size, window, page = 128, 32, WINDOW_PAGE_SIZE_XY
    origin = size // 2 - window // 2
    voxels = np.zeros((size, size, 32), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    for offset in (-page + 3, 2, window - 3, window + page - 4):
        for across in (5, 20):
            voxels[origin + offset, origin + across, 3] = BLOCK_LAVA
            voxels[origin + across, origin + offset, 3] = BLOCK_LAVA
    center = size / 2 + 0.5
    source = SourceWorld(voxels, origin_x=0, origin_y=0, origin_z=0, spawn=SpawnPose(center, center, 4.0))
    env = create_diamond_env(source_world=source, world_gen_mode=WorldGenMode.PROVIDED, world_shape=(32, 32, 32),
                             num_worlds=1, auto_reset=False, exec_mode=exec_mode, spawn_xy_jitter_radius=0,
                             render_width=8, render_height=8, enable_cave_lighting=enable_cave_lighting)
    try:
        update_point_light(env)
        lit_window = _in_window_order(env, env.point_light.level)
        assert int(lit_window.max()) > 0
        for dx, dy in [(1, 0), (-1, 0), (-1, 0), (0, 1), (0, -1), (0, -1), (1, 1), (-1, -1)]:
            origin_before = (int(env.sliding.window_origin_x[0]), int(env.sliding.window_origin_y[0]))
            env.player.pos[0, 0] = env.window_x / 2.0 + dx * (page / 2.0 + 1.0)
            env.player.pos[0, 1] = env.window_y / 2.0 + dy * (page / 2.0 + 1.0)
            env.player.pos[0, 2] = 4.0
            env.player.vel.zero_()
            env.episode.action.zero_()
            env.step()
            assert int(env.sliding.window_origin_x[0]) == origin_before[0] + dx * page
            assert int(env.sliding.window_origin_y[0]) == origin_before[1] + dy * page
            produced = _in_window_order(env, env.point_light.level)
            env.point_light.dirty.fill_(1)
            env.point_light.needs_update = True
            update_point_light(env)
            full = _in_window_order(env, env.point_light.level)
            differ = produced != full
            assert not bool(differ.any()), (
                f"slide {(dx, dy)}: {int(differ.sum())} cells differ, first {torch.nonzero(differ)[:4].tolist()}")
    finally:
        env.close()


@pytest.mark.parametrize("enabled", [True, False], ids=["cave_lit", "flat_lit"])
def test_cave_lighting_is_fixed_once_the_environment_is_built(enabled) -> None:
    # The hit-face buffer and Diamond's sky light are sized for the setting
    # the environment was built with. Switching cave lighting on afterwards
    # made every render write a full frame of hit faces into a one-element
    # placeholder; the switch is refused and the environment keeps working.
    env = create_diamond_env(world_size=(32, 32, 32), world_shape=(32, 32, 32), num_worlds=2, exec_mode=0,
                             auto_reset=False, render_width=8, render_height=8, enable_cave_lighting=enabled)
    try:
        with pytest.raises(AttributeError, match="fixed once the environment is built"):
            env.enable_cave_lighting = not enabled
        assert env.enable_cave_lighting is enabled
        env.step()
        env.render(force=True)
        assert tuple(env.frame.hit_face.shape) == ((2, 8, 8, 1) if enabled else (1, 1, 1, 1))
    finally:
        env.close()


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
def test_streaming_worldgen_underground_lighting_and_determinism(exec_mode) -> None:
    # End-to-end integration test for streaming Diamond worldgen, underground
    # skylight + lava point light after slides and edits, and bit-exact
    # determinism across repeated runs (voxels, lighting, renders, and mobs).
    from warpcraft.engine.light_state import update_point_light
    from warpcraft.engine.worldgen_noise import WorldGenMode

    def _run_scenario() -> dict[str, torch.Tensor]:
        env = create_diamond_env(
            world_seed=19,
            world_size=(128, 128, 64),
            world_shape=(32, 32, 64),
            num_worlds=2,
            world_gen_mode=WorldGenMode.RANDOM,
            auto_reset=False,
            exec_mode=exec_mode,
            spawn_xy_jitter_radius=0,
            render_width=16,
            render_height=16,
            enable_cave_lighting=True,
        )
        try:
            # Step and slide across X and Y so streaming refill + slide lighting run.
            for step_idx in range(6):
                env.player.pos[:, 0] = env.window_x / 2.0 + (4.5 if step_idx % 2 == 0 else 0.0)
                env.player.pos[:, 1] = env.window_y / 2.0 + (4.5 if step_idx % 2 == 1 else 0.0)
                env.player.vel.zero_()
                env.episode.action.zero_()
                env.step()

            # Carve a sealed underground chamber at z=8..11 in world 0 with a
            # lava block and a 1x1 skylight shaft, then step so lighting updates.
            ox = int(env.sliding.window_origin_x[0])
            oy = int(env.sliding.window_origin_y[0])
            cx, cy = ox + 16, oy + 16
            coords = []
            blocks = []
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    for z in range(7, 13):
                        is_border = abs(dx) == 3 or abs(dy) == 3 or z in (7, 12)
                        coords.append((cx + dx, cy + dy, z))
                        blocks.append(BLOCK_STONE if is_border else BLOCK_AIR)
            # Open a narrow skylight shaft to the top at (cx + 2, cy) and place lava at (cx - 2, cy, 8).
            for z in range(12, env.window_z):
                coords.append((cx + 2, cy, z))
                blocks.append(BLOCK_AIR)
            coords.append((cx - 2, cy, 8))
            blocks.append(BLOCK_LAVA)
            env.edit_voxels(coords, blocks, world_indices=[0])

            # Position world 0 camera inside the underground cave facing lava/shaft,
            # and world 1 camera on the surface looking at the horizon/sky.
            env.player.pos[0, 0] = 16.5
            env.player.pos[0, 1] = 16.5
            env.player.pos[0, 2] = 8.5
            env.player.yaw[0] = 0.0
            env.player.pitch[0] = 0.0
            env.player.pitch[1] = 0.35
            env.player.vel.zero_()
            env.episode.action.zero_()
            env.step()
            env.render(force=True)

            # Incremental sky and point light must match fresh full recomputes.
            inc_sky = _in_window_order(env, env.sky_light_level).clone()
            inc_point = _in_window_order(env, env.point_light.level).clone()
            assert int(inc_point[:, :, 8:12].max()) > 0
            assert int(inc_sky[14:19, 14:19, 8:12].max()) > 0
            assert int(inc_sky[14:19, 14:19, 8:12].min()) < MAX_SKY_LIGHT

            env._recompute_cave_sky_for_worlds(torch.arange(2, dtype=torch.int32, device=env.torch_device))
            full_sky = _in_window_order(env, env.sky_light_level).clone()
            assert torch.equal(inc_sky, full_sky)

            env.point_light.dirty.fill_(1)
            env.point_light.needs_update = True
            update_point_light(env)
            full_point = _in_window_order(env, env.point_light.level).clone()
            assert torch.equal(inc_point, full_point)

            env.render(force=True)
            mr = env._mob_runtime
            return {
                "voxels": _in_window_order(env, env.world.voxels).cpu(),
                "sky_top_z": _in_window_order(env, env.sky_top_z.unsqueeze(-1)).cpu(),
                "sky_light": _in_window_order(env, env.sky_light_level).cpu(),
                "point_light": _in_window_order(env, env.point_light.level).cpu(),
                "rgba": env.frame.rgba.cpu().clone(),
                "mob_pos": mr.mobs.pos.cpu().clone(),
                "mob_species": mr.mobs.species_id.cpu().clone(),
            }
        finally:
            env.close()

    run_a = _run_scenario()
    run_b = _run_scenario()
    for key in run_a:
        assert torch.equal(run_a[key], run_b[key]), f"non-deterministic {key} across identical runs"


@pytest.mark.parametrize("exec_mode", [0, pytest.param(1, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))], ids=["cpu", "cuda"])
def test_point_light_frontier_and_mob_seed_queue_overflow_match_fast_path(exec_mode: int) -> None:
    """Verify compacted passive mob seeding and point-light frontier BFS produce
    bit-exact results against their inline/column-scan overflow fallback paths
    across resets, multi-axis slides, underground lava, and rendering."""
    from warpcraft.engine.light_propagation import MAX_LIGHT_LEVEL
    from warpcraft.engine.light_state import update_point_light
    from warpcraft.engine.worldgen_noise import WorldGenMode

    def _run_with_capacity(*, force_overflow: bool) -> dict[str, torch.Tensor]:
        env = create_diamond_env(
            world_seed=19,
            world_size=(128, 128, 64),
            world_shape=(32, 32, 64),
            num_worlds=2,
            exec_mode=exec_mode,
            render_width=16,
            render_height=16,
            world_gen_mode=WorldGenMode.STABLE_PER_AGENT,
        )
        try:
            if force_overflow:
                # Force both the passive mob seed queue and point-light frontier
                # to overflow immediately so their fallback paths execute.
                env._mob_runtime._mob_seed_queue.capacity = 1
                tiny_cells = torch.zeros((MAX_LIGHT_LEVEL + 1, 1), dtype=torch.int64, device=env.torch_device)
                env.point_light.frontier_cells = tiny_cells
                env.point_light.frontier_cells_wp = wp.from_torch(tiny_cells, dtype=wp.int64)
            env.reset()

            # Trigger full point-light propagation on initial worlds, then slide
            # diagonally across both axes and place underground lava.
            env.point_light.dirty.fill_(1)
            update_point_light(env)
            for dx, dy in ((4.5, 0.0), (0.0, 4.5), (-4.5, 4.5)):
                env.player.pos[:, 0] = env.window_x // 2 + dx
                env.player.pos[:, 1] = env.window_y // 2 + dy
                env.player.vel.zero_()
                env.episode.action.zero_()
                env.step()

            ox = int(env.sliding.window_origin_x[0].item())
            oy = int(env.sliding.window_origin_y[0].item())
            cx, cy = ox + 16, oy + 16
            coords, blocks = [], []
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    for z in range(6, 12):
                        is_border = abs(dx) == 3 or abs(dy) == 3 or z in (6, 11)
                        coords.append((cx + dx, cy + dy, z))
                        blocks.append(BLOCK_STONE if is_border else BLOCK_AIR)
            coords.append((cx - 1, cy, 8))
            blocks.append(BLOCK_LAVA)
            env.edit_voxels(coords, blocks, world_indices=[0])
            env.step()
            # Trigger another slide after lava placement so slide-band point light runs.
            env.player.pos[0, 0] = env.window_x // 2 + 4.5
            env.player.vel.zero_()
            env.episode.action.zero_()
            env.step()
            env.render(force=True)

            mr = env._mob_runtime
            return {
                "voxels": _in_window_order(env, env.world.voxels).cpu(),
                "sky_top_z": _in_window_order(env, env.sky_top_z.unsqueeze(-1)).cpu(),
                "sky_light": _in_window_order(env, env.sky_light_level).cpu(),
                "point_light": _in_window_order(env, env.point_light.level).cpu(),
                "rgba": env.frame.rgba.cpu().clone(),
                "depth": env.frame.depth.cpu().clone(),
                "mob_pos": mr.mobs.pos.cpu().clone(),
                "mob_species": mr.mobs.species_id.cpu().clone(),
                "mob_hp": mr.mobs.hp.cpu().clone(),
            }
        finally:
            env.close()

    fast = _run_with_capacity(force_overflow=False)
    fallback = _run_with_capacity(force_overflow=True)
    for key in fast:
        assert torch.equal(fast[key], fallback[key]), f"fast path vs overflow fallback differed on {key}"
