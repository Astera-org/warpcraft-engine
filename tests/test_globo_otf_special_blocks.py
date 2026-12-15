from __future__ import annotations

import numpy as np

from warpcraft.engine.constants import (
    BLOCK_ICE,
    BLOCK_LAVA,
    BLOCK_PACKED_ICE,
    BLOCK_SNOW,
    BLOCK_SNOW_LAYER,
)
from warpcraft.engine.worldgen_noise import WorldGenMode
from warpcraft.env.globo import GloboConfig, create_globo

_HEAT_IDS = {int(b) for b in (BLOCK_LAVA, BLOCK_SNOW, BLOCK_SNOW_LAYER, BLOCK_ICE, BLOCK_PACKED_ICE)}


def _make(num_worlds=3):
    return create_globo(
        config=GloboConfig(world_seed=7, world_size=(64, 64, 256), world_shape=(64, 64, 256),
                           seed_mode=WorldGenMode.STABLE_PER_AGENT),
        num_worlds=num_worlds, auto_reset=False, exec_mode=0,
        render_width=16, render_height=16,
    )


def test_otf_heat_sources_match_each_window():
    env = _make()
    try:
        cap = int(env._MAX_HEAT_SOURCES_PER_WORLD)
        any_heat = False
        for w in range(env.num_worlds):
            vox = env.world.voxels[w, :env.window_x, :env.window_y, :].cpu().numpy()
            cnt = int(env._heat_source_count[w].item())
            assert cnt <= cap, f"world {w} heat count {cnt} exceeds cap {cap}"
            lx = env._heat_source_local_x[w].cpu().numpy()
            ly = env._heat_source_local_y[w].cpu().numpy()
            lz = env._heat_source_local_z[w].cpu().numpy()
            for i in range(cnt):
                any_heat = True
                assert int(vox[int(lx[i]), int(ly[i]), int(lz[i])]) in _HEAT_IDS, (
                    f"world {w} heat slot {i} points at a non-heat block"
                )
            # If the window has heat blocks at all, at least one must register.
            if np.isin(vox, list(_HEAT_IDS)).any():
                assert cnt > 0, f"world {w} has heat blocks but registered none"
        assert any_heat, "no heat sources registered in any world (seed too cold?)"
    finally:
        env.close()


def test_otf_stateless_special_blocks_match_each_window():
    from warpcraft.engine.constants import BLOCK_AIR, BLOCK_CLAY, BLOCK_GRAVEL, BLOCK_LAVA, BLOCK_SAND
    from warpcraft.env.globo.blocks import (
        BLOCK_DUNELAND_SOIL,
        BLOCK_GRASSLAND_BARREN_SOIL,
        BLOCK_GRASSLAND_SOIL,
        BLOCK_HIGHLAND_SOIL,
        BLOCK_LOAM,
        BLOCK_MARSHLAND_SOIL,
        BLOCK_SILT,
        BLOCK_WOODLAND_SOIL,
    )
    from warpcraft.env.globo.flora import BLOCK_THORNS

    barren_ids = {
        int(BLOCK_GRASSLAND_BARREN_SOIL), int(BLOCK_CLAY), int(BLOCK_LOAM),
        int(BLOCK_SILT), int(BLOCK_SAND), int(BLOCK_GRAVEL),
    }
    grass_ids = {
        int(BLOCK_GRASSLAND_SOIL), int(BLOCK_WOODLAND_SOIL), int(BLOCK_MARSHLAND_SOIL),
        int(BLOCK_DUNELAND_SOIL), int(BLOCK_HIGHLAND_SOIL),
    }

    env = _make()
    try:
        # name -> (valid block ids, air_above, count attr, local-x/y/z attrs, cap attr)
        systems = {
            "lava": ({int(BLOCK_LAVA)}, False, "_lava_count", "_lava_local_x", "_lava_local_y", "_lava_local_z", "_MAX_LAVA_PER_WORLD"),
            "thorns": ({int(BLOCK_THORNS)}, False, "_thorns_count", "_thorns_local_x", "_thorns_local_y", "_thorns_local_z", "_MAX_THORNS_PER_WORLD"),
            "barren": (barren_ids, True, "_barren_count", "_barren_local_x", "_barren_local_y", "_barren_local_z", "_MAX_BARREN_PER_WORLD"),
            "grass": (grass_ids, False, "_grass_count", "_grass_local_x", "_grass_local_y", "_grass_local_z", "_MAX_GRASS_PER_WORLD"),
            "flora_spread": ({int(b) for b in env._flora_spread_block_ids()}, False, "_flora_spread_count", "_flora_spread_local_x", "_flora_spread_local_y", "_flora_spread_local_z", "_MAX_FLORA_SPREAD_PER_WORLD"),
            "mushroom": ({int(b) for b in env._mushroom_spread_block_ids()}, False, "_mushroom_count", "_mushroom_local_x", "_mushroom_local_y", "_mushroom_local_z", "_MAX_MUSHROOMS_PER_WORLD"),
            "cane": ({int(b) for b in env._cane_spread_block_ids()}, False, "_cane_count", "_cane_local_x", "_cane_local_y", "_cane_local_z", "_MAX_CANES_PER_WORLD"),
        }
        grass_total = 0
        for w in range(env.num_worlds):
            vox = env.world.voxels[w, :env.window_x, :env.window_y, :].cpu().numpy()
            air_above = np.ones_like(vox, dtype=bool)
            air_above[:, :, :-1] = vox[:, :, 1:] == int(BLOCK_AIR)
            for name, (ids, needs_air_above, cnt_a, lx_a, ly_a, lz_a, cap_a) in systems.items():
                cnt = int(getattr(env, cnt_a)[w].item())
                lx = getattr(env, lx_a)[w].cpu().numpy()
                ly = getattr(env, ly_a)[w].cpu().numpy()
                lz = getattr(env, lz_a)[w].cpu().numpy()
                for i in range(cnt):
                    assert int(vox[int(lx[i]), int(ly[i]), int(lz[i])]) in ids, (
                        f"world {w} {name} slot {i} points at a wrong block"
                    )
                    if needs_air_above:
                        assert bool(air_above[int(lx[i]), int(ly[i]), int(lz[i])]), (
                            f"world {w} {name} slot {i} does not have air above"
                        )
                mask = np.isin(vox, list(ids))
                if needs_air_above:
                    mask = mask & air_above
                win = int(mask.sum())
                if win <= int(getattr(env, cap_a)):
                    assert cnt == win, f"world {w} {name}: window has {win} but registered {cnt}"
                if name == "grass":
                    grass_total += cnt
        assert grass_total > 0, "no grass registered in any world (terrain has soil, so this is a bug)"
    finally:
        env.close()


def test_otf_undersea_index_matches_submerged_overlay():
    env = _make()
    try:
        cap = int(env._MAX_UNDERSEA_PER_WORLD)
        saw = False
        for w in range(env.num_worlds):
            overlay = env._submerged_flora_window[w, :env.window_x, :env.window_y, :].cpu().numpy()
            cnt = int(env._undersea_count[w].item())
            ux = env._undersea_local_x[w].cpu().numpy()
            uy = env._undersea_local_y[w].cpu().numpy()
            uz = env._undersea_local_z[w].cpu().numpy()
            ublk = env._undersea_block[w].cpu().numpy()
            for i in range(cnt):
                saw = True
                ov = int(overlay[int(ux[i]), int(uy[i]), int(uz[i])])
                assert ov != 0 and ov == int(ublk[i]), (
                    f"world {w} undersea slot {i} does not match the overlay plant"
                )
            plants = int((overlay != 0).sum())
            if plants <= cap:
                assert cnt == plants, f"world {w}: overlay has {plants} plants but registered {cnt}"
        assert saw, "no submerged plants registered (seed has no shallow water?)"
    finally:
        env.close()


def test_otf_light_propagates_per_window():
    from warpcraft.engine.light_state import update_point_light

    env = _make(num_worlds=2)
    try:
        # Reset marks each world's point light dirty; the engine propagation
        # computes it on the next light update.
        update_point_light(env)
        any_emitter = False
        for w in range(env.num_worlds):
            vox = env.world.voxels[w, :env.window_x, :env.window_y, :].cpu().numpy()
            light = env.point_light.level[w, :env.window_x, :env.window_y, :].cpu().numpy()
            assert int((light > 0).sum()) > 0, f"world {w} has no point light at all"
            lava = np.argwhere(vox == int(BLOCK_LAVA))
            for x, y, z in lava[:50]:
                any_emitter = True
                assert int(light[x, y, z]) > 0, f"world {w} lava cell unlit"
        assert any_emitter, "no lava emitters to check"
        l0 = env.point_light.level[0, :env.window_x, :env.window_y, :].cpu().numpy()
        l1 = env.point_light.level[1, :env.window_x, :env.window_y, :].cpu().numpy()
        assert not np.array_equal(l0, l1), "per-world light identical (terrain should differ)"
    finally:
        env.close()


def test_window_slide_keeps_listed_cells_on_their_blocks():
    """Per-world cell lists follow the window when it slides by a page.

    Heat sources, lava and flora lists store window-local cells. A slide
    moves the window origin, so each stored cell must move the other way or
    it names a different block: phantom heat that follows the player, and
    flames and flora that stop ticking.
    """
    import torch

    from warpcraft.engine.constants import BLOCK_LAVA
    from warpcraft.engine.player_position import set_player_position
    from warpcraft.engine.window_page_ring import page_ring_local_xy_to_physical_xy
    from warpcraft.env.globo.flora import BLOCK_THORNS

    env = create_globo(GloboConfig(world_seed=7, world_size=(128, 64, 256), world_shape=(64, 64, 256),
                                   seed_mode=WorldGenMode.STABLE_PER_AGENT, weather_dynamic=False),
                       num_worlds=1, auto_reset=False, exec_mode=0, render_width=16, render_height=16)
    try:
        assert int(env.sliding.ring_base_px[0]) == 0
        lava, thorn = (40, 30, 200), (44, 34, 200)
        env.world.voxels[0, lava[0], lava[1], lava[2]] = BLOCK_LAVA
        env.world.voxels[0, thorn[0], thorn[1], thorn[2]] = BLOCK_THORNS
        env._inject_globo_heat_source(world=0, local_x=lava[0], local_y=lava[1], local_z=lava[2],
                                      temp_effect=1.0, temp_max=1.0)
        for name, cell in (("lava", lava), ("thorns", thorn)):
            slot = int(getattr(env, f"_{name}_count")[0])
            for axis, value in zip("xyz", cell):
                getattr(env, f"_{name}_local_{axis}")[0, slot] = value
            getattr(env, f"_{name}_count")[0] = slot + 1

        origin_x = int(env.sliding.window_origin_x[0])
        set_player_position(env, pos=[origin_x + 49.0, 32.0, 160.0], world_indices=[0])
        env.step()
        assert int(env.sliding.window_origin_x[0]) > origin_x

        def block_at(x, y, z):
            px, py = page_ring_local_xy_to_physical_xy(
                x, y, ring_base_px=int(env.sliding.ring_base_px[0]), ring_base_py=int(env.sliding.ring_base_py[0]),
                world_x=env.window_x, world_y=env.window_y)
            return int(env.world.voxels[0, px, py, z])

        for name, block in (("heat_source", BLOCK_LAVA), ("lava", BLOCK_LAVA), ("thorns", BLOCK_THORNS)):
            count = int(getattr(env, f"_{name}_count")[0])
            cells = [tuple(int(getattr(env, f"_{name}_local_{axis}")[0, slot]) for axis in "xyz") for slot in range(count)]
            assert any(block_at(*cell) == block for cell in cells if 0 <= cell[0] < env.window_x), (name, cells)
    finally:
        env.close()



def test_window_lists_after_slides_match_a_scan_of_the_window():
    """After a walk across pages, every block list holds the window's cells.

    A slide only shifted the stored cells: cells it brought in joined the
    lists at the next reset or recenter, so on a long walk flora, lava and
    heat stopped acting in new ground, while cells it carried out stayed
    listed. A list must hold only the window's matching cells (read through
    the page ring), each once, with the block (or heat effect) it carries.
    One that has not overflowed its cap since its last full scan holds all
    of them; one that has holds at least half its cap (appending pages cannot
    bring back the cells a cap cut off, so a slide that leaves it under half
    lists the whole window again).
    """
    import torch

    from warpcraft.engine.constants import BLOCK_AIR, BLOCK_CLAY, BLOCK_GRAVEL, BLOCK_SAND
    from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_axis_to_physical_axis
    from warpcraft.env.globo.blocks import (
        BLOCK_DUNELAND_SOIL,
        BLOCK_GRASSLAND_BARREN_SOIL,
        BLOCK_GRASSLAND_SOIL,
        BLOCK_HIGHLAND_SOIL,
        BLOCK_LOAM,
        BLOCK_MARSHLAND_SOIL,
        BLOCK_SILT,
        BLOCK_WOODLAND_SOIL,
    )
    from warpcraft.env.globo.flora import BLOCK_THORNS

    env = create_globo(GloboConfig(world_seed=9, world_size=(512, 512, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False),
                       num_worlds=2, auto_reset=False, exec_mode=0, render_width=8, render_height=8)
    page = int(WINDOW_PAGE_SIZE_XY)

    def in_window_order(values, world):
        px = [page_ring_local_axis_to_physical_axis(x, ring_base_page=int(env.sliding.ring_base_px[world]),
                                                    world_extent=int(values.shape[1])) for x in range(env.window_x)]
        py = [page_ring_local_axis_to_physical_axis(y, ring_base_page=int(env.sliding.ring_base_py[world]),
                                                    world_extent=int(values.shape[2])) for y in range(env.window_y)]
        return values[world][px][:, py].cpu().numpy()

    def lookup(block_ids):
        table = np.zeros(256, dtype=bool)
        table[list(block_ids)] = True
        return table

    # (name, blocks it holds, air_above, cap, carries the block) in BLOCK_LIST_* order.
    lists = [
        ("heat_source", lookup(_HEAT_IDS), False, env._MAX_HEAT_SOURCES_PER_WORLD, False),
        ("thorns", lookup([BLOCK_THORNS]), False, env._MAX_THORNS_PER_WORLD, False),
        ("barren", lookup([BLOCK_GRASSLAND_BARREN_SOIL, BLOCK_CLAY, BLOCK_LOAM, BLOCK_SILT, BLOCK_SAND, BLOCK_GRAVEL]),
         True, env._MAX_BARREN_PER_WORLD, False),
        ("grass", lookup([BLOCK_GRASSLAND_SOIL, BLOCK_WOODLAND_SOIL, BLOCK_MARSHLAND_SOIL,
                          BLOCK_DUNELAND_SOIL, BLOCK_HIGHLAND_SOIL]),
         False, env._MAX_GRASS_PER_WORLD, False),
        ("flora_spread", lookup(env._flora_spread_block_ids()), False, env._MAX_FLORA_SPREAD_PER_WORLD, True),
        ("mushroom", lookup(env._mushroom_spread_block_ids()), False, env._MAX_MUSHROOMS_PER_WORLD, True),
        ("cane", lookup(env._cane_spread_block_ids()), False, env._MAX_CANES_PER_WORLD, True),
        ("lava", lookup([BLOCK_LAVA]), False, env._MAX_LAVA_PER_WORLD, False),
    ]
    try:
        overflowed_before = int(env._block_list_overflowed.sum())
        walk = [(1, 0)] * 9 + [(0, 1)] * 4 + [(1, 1), (1, 1), (-1, -1), (-1, 0), (0, -1), (-1, 0), (0, -1)]
        listed_after_walk = 0
        for dx, dy in walk:
            origin = (env.sliding.window_origin_x.clone(), env.sliding.window_origin_y.clone())
            env.player.pos[:, 0] = env.window_x / 2.0 + dx * (page / 2.0 + 1.0)
            env.player.pos[:, 1] = env.window_y / 2.0 + dy * (page / 2.0 + 1.0)
            env.player.pos[:, 2] = float(env.window_z - 4)
            env.player.vel.zero_()
            env.episode.action.zero_()
            env.step()
            assert torch.equal(env.sliding.window_origin_x - origin[0], torch.full_like(origin[0], dx * page))
            assert torch.equal(env.sliding.window_origin_y - origin[1], torch.full_like(origin[1], dy * page))
        for world in range(env.num_worlds):
            window = in_window_order(env.world.voxels, world)
            overlay = in_window_order(env._submerged_flora_window, world)
            air_above = np.ones_like(window, dtype=bool)
            air_above[:, :, :-1] = window[:, :, 1:] == int(BLOCK_AIR)
            scans = [(name, window, table, needs_air, int(cap), carries)
                     for name, table, needs_air, cap, carries in lists]
            scans.append(("undersea", overlay, np.arange(256) != 0, False, int(env._MAX_UNDERSEA_PER_WORLD), True))
            for index, (name, field, table, needs_air, cap, carries) in enumerate(scans):
                count = int(getattr(env, f"_{name}_count")[world])
                listed = np.stack([getattr(env, f"_{name}_local_{axis}")[world, :count].cpu().numpy()
                                   for axis in "xyz"], axis=1) if count else np.zeros((0, 3), dtype=np.int64)
                mask = table[field]
                if needs_air:
                    mask = mask & air_above
                matches = {tuple(cell) for cell in np.argwhere(mask)}
                cells = [tuple(cell) for cell in listed]
                assert len(set(cells)) == count, (world, name, "listed twice")
                assert set(cells) <= matches, (world, name, sorted(set(cells) - matches)[:4])
                if int(env._block_list_overflowed[world, index]) == 0:
                    assert set(cells) == matches, (world, name, count, len(matches))
                else:
                    assert len(matches) > count >= cap // 2, (world, name, count, len(matches), cap)
                if carries:
                    blocks = getattr(env, f"_{name}_block")[world, :count].cpu().numpy()
                    assert np.array_equal(blocks, field[tuple(listed.T)]), (world, name)
                listed_after_walk += count
            heat_count = int(env._heat_source_count[world])
            heat_cells = tuple(np.stack([getattr(env, f"_heat_source_local_{axis}")[world, :heat_count].cpu().numpy()
                                         for axis in "xyz"], axis=0))
            effect = env._heat_eff_lut[window[heat_cells]]
            assert np.allclose(env._heat_source_temp_effect[world, :heat_count].cpu().numpy(), effect)
        assert listed_after_walk > 0
        assert overflowed_before > 0  # the walk starts with lists at their cap
    finally:
        env.close()
