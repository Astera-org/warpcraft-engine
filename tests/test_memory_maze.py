#!/usr/bin/env python3
from __future__ import annotations

# Memory Maze integration tests.
#
# These are end-to-end env tests for reset, reward schedule, render, and
# oracle-parity-derived geometry assumptions.
import math
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

wp = pytest.importorskip("warp")

from warpcraft.engine.contracts import RenderDirtyState
from warpcraft.engine.constants import BLOCK_DIRT, BLOCK_STONE, WORLD_X, WORLD_Y
from warpcraft.env import new_memory_maze
from warpcraft.env.memory_maze import (
    MEMORY_MAZE_TARGET_Z,
    VALID_MEMORY_MAZE_SIZES,
    VARIANTS,
    build_memory_maze_episode,
    create_memory_maze,
)
from warpcraft.resources import ResourceId
from warpcraft.utils.debug_tensor_contract import read_player_debug_row
from warpcraft.utils.action_tensor_contract import (
    MemoryMazeAction,
    clear_actions,
    clear_resets,
    request_reset,
    write_memory_maze_action,
)


def _make_sim(size: int, *, num_worlds: int = 1):
    return create_memory_maze(
        maze_size=size,
        num_worlds=num_worlds,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )


def _maze_state(environment):
    return environment.env_state


def _make_maze_family(family, **options):
    if family == "memory_maze":
        return create_memory_maze(maze_size=9, **options)
    with ResourceId("warpcraft.env.new_memory_maze", "bank.npz").path() as path:
        return new_memory_maze.create_new_memory_maze(bank_path=path, **options)


@pytest.mark.parametrize('family',['memory_maze','new_memory_maze'])
def test_pending_reset_dispatch_tracks_policy_changes_and_sparse_requests(family,execution_mode):
    common=dict(num_worlds=3,auto_reset=False,exec_mode=execution_mode,
                render_width=8,render_height=8)
    environment = _make_maze_family(family, **common)
    try:
        for _ in range(10):
            for auto_reset in (False,True,False):
                before=environment.env_state.episode_index.clone()
                environment.auto_reset=auto_reset
                environment.episode.done.zero_()
                environment.episode.reset.zero_()
                environment.episode.done[1]=1
                environment.episode.reset[2]=1
                environment.reset_pending_worlds()
                expected=before+before.new_tensor([0,int(auto_reset),1])
                assert torch.equal(environment.env_state.episode_index,expected)
                # Automatic reset preserves the terminal output for callers;
                # step normally consumes the explicit one-shot input afterwards.
                assert environment.episode.done.cpu().tolist()==[0,1,0]
                assert environment.episode.reset.cpu().tolist()==[0,0,1]
                environment.episode.reset.zero_()
                environment.step()
                environment.render(force=True)
                assert torch.isfinite(environment.player.pos).all()
                assert not torch.isnan(environment.frame.depth).any()
                assert torch.isfinite(environment.frame.depth).any()
    finally:
        environment.close()


def _assert_reset_episode(env, world, counter, permanent):
    seed = env.rand_seed + world
    if env.env_name == "memory_maze":
        expected = build_memory_maze_episode(env.maze_size, seed, counter, world_shape=env.window_shape)
    else:
        expected = new_memory_maze.build_memory_maze_episode(env.maze_bank, seed, counter, world_shape=env.window_shape)
    expected.voxels[permanent] = BLOCK_DIRT
    assert torch.equal(env.world.voxels[world].cpu(), torch.from_numpy(expected.voxels))
    assert not env.world.placed_mask[world].any()
    assert env.world.edit_count[world] == 0
    assert (env.world.edit_hash_slot[world] == -1).all()

    state = env.env_state
    assert state.layout_seed[world] == expected.maze_seed
    assert state.spawn_cell[world].tolist() == list(expected.spawn_cell)
    assert state.grid_origin[world].tolist() == [expected.grid_origin_x, expected.grid_origin_y]
    targets = torch.tensor(expected.target_positions, device=env.torch_device)
    assert torch.equal(state.target_pos[world, :len(targets)], targets)
    assert not state.target_pos[world, len(targets):].any()
    assert state.current_target[world] == expected.current_target
    assert state.targets_obtained[world] == 0
    assert env.player.pos[world].tolist() == list(expected.spawn_pos)
    assert env.player.yaw[world] == env.maze_reset.player_yaw[world]
    assert float(env.player.pitch[world]) == pytest.approx(math.radians(env.movement.fixed_pitch_deg))
    assert not env.player.vel[world].any()
    assert not env.player.inventory[world].any()


@pytest.mark.parametrize("family", ["memory_maze", "new_memory_maze"])
def test_maze_reset_replays_changing_selections(family, execution_mode):
    env = _make_maze_family(family, num_worlds=4, exec_mode=execution_mode, auto_reset=True,
                            world_shape=(32, 40, 16), rand_seed=13, edit_capacity=8,
                            max_episode_steps=100, render_width=16, render_height=16)
    try:
        state, world, player = env.env_state, env.world, env.player
        graph = env.reset_selection.graph
        if execution_mode == 1:
            assert graph is not None
        # Keep views of the original workspace across graph replays. Atomic appends can reorder IDs.
        count = wp.to_torch(env.maze_reset.cells.count)
        ids = wp.to_torch(env.maze_reset.cells.worlds)
        permanent = (1, 1, 8)
        env.edit_source_voxels([permanent], BLOCK_DIRT)
        # The temporary override and edits beside, below and above the maze must all disappear.
        edits = [permanent, (0, 0, 8), (16, 20, 0), (16, 20, 15)]
        preserved = (world.voxels, world.placed_mask, world.edit_count, world.edit_hash_slot,
                     state.layout_seed, state.spawn_cell, state.grid_origin, state.target_pos,
                     state.current_target, state.targets_obtained, player.pos, player.yaw,
                     player.inventory, env.frame.rgba)
        cases = [([], []), ([0], []), ([1], [3]), ([0, 1, 2, 3], []), ([], [2])]
        for explicit, automatic in cases * 10:
            selected = explicit + automatic
            untouched = [w for w in range(env.num_worlds) if w not in selected]
            env.edit_voxels(edits, BLOCK_STONE)
            assert (world.edit_count == len(edits)).all()
            world.placed_mask.fill_(1)
            player.inventory[:, 7] = 3
            state.targets_obtained.fill_(2)
            env.render()
            counters = state.episode_index.tolist()
            expected_steps = player.step_count + 1
            expected_steps[selected] = 0
            before = [tensor[untouched] for tensor in preserved]
            before_depth = env.frame.depth[untouched]

            env.episode.reset[explicit] = 1
            player.step_count[automatic] = env.max_episode_steps - 1
            env.step()

            assert env.reset_selection.graph is graph
            assert not env.episode.reset.any()
            assert torch.equal(player.step_count, expected_steps)
            terminal = [int(w in automatic) for w in range(env.num_worlds)]
            assert env.episode.done.tolist() == env.episode.time_limit.tolist() == terminal
            assert state.episode_index.tolist() == [n + int(w in selected) for w, n in enumerate(counters)]
            if selected:
                assert count.item() == len(selected)
                assert sorted(ids[:len(selected)].tolist()) == sorted(selected)
                assert (env.episode.render_dirty[selected] == int(RenderDirtyState.VISUALS_INVALIDATED)).all()
            for w in selected:
                _assert_reset_episode(env, w, counters[w], permanent)

            env.render()
            for tensor, snapshot in zip(preserved, before):
                assert torch.equal(tensor[untouched], snapshot)
            # A first idle step rounds fixed pitch slightly differently from reset.
            torch.testing.assert_close(env.frame.depth[untouched], before_depth, atol=1e-6, rtol=1e-6)
            rgba, depth = env.frame.rgba.clone(), env.frame.depth.clone()
            assert torch.equal(rgba[:, 0, 0, :3], state.target_border_colors[state.current_target.long()])
            assert torch.isfinite(depth).flatten(1).any(1).all()
            env.render(force=True)
            assert torch.equal(env.frame.rgba, rgba)
            assert torch.equal(env.frame.depth, depth)
    finally:
        env.close()


@pytest.mark.parametrize("family", ["memory_maze", "new_memory_maze"])
def test_maze_reset_clears_placement_halo_without_stamping_it(family, execution_mode, monkeypatch):
    monkeypatch.setattr(f"warpcraft.env.{family}.MemoryMaze.window_halo", 4)
    env = _make_maze_family(family, num_worlds=3, exec_mode=execution_mode, auto_reset=False,
                            world_shape=(32, 40, 16), render_width=8, render_height=8)
    try:
        voxels, placed = env.world.voxels, env.world.placed_mask
        assert placed.shape[1:] == (40, 48, 16)
        voxels.fill_(BLOCK_STONE)
        placed.fill_(1)
        env.reset([0, 2])
        assert not placed[[0, 2]].any()
        assert placed[1].all()
        assert (voxels[1] == BLOCK_STONE).all()
        assert (voxels[:, env.window_x:] == BLOCK_STONE).all()
        assert (voxels[:, :, env.window_y:] == BLOCK_STONE).all()
        assert not voxels[[0, 2], :env.window_x, :env.window_y, 0].any()
    finally:
        env.close()


def test_memory_maze_accepts_resized_runtime_window() -> None:
    world_shape = (40, 40, 16)
    episode = build_memory_maze_episode(15, 42, 0, world_shape=world_shape)
    assert episode.voxels.shape == world_shape
    environment = create_memory_maze(
        maze_size=15,
        world_shape=world_shape,
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=32,
        render_height=32,
    )
    assert environment.window_shape == world_shape
    assert tuple(int(v) for v in environment.world.source_world.shape) == world_shape


def test_memory_maze_public_surface_comes_before_import_plumbing() -> None:
    source = (ROOT / "warpcraft" / "env" / "memory_maze" / "env.py").read_text()

    assert source.index("def create_memory_maze(") < source.index("import warpcraft.engine.runtime_api as engine")
    assert 'environment_kwargs["source_world"] =' not in source
    assert "setdefault(" not in source


def test_memory_maze_variants_and_reset_progress() -> None:
    for size in VALID_MEMORY_MAZE_SIZES:
        environment = _make_sim(size)
        variant = VARIANTS[size]
        first_seed = int(_maze_state(environment).layout_seed[0].item())
        assert environment.max_episode_steps == variant.episode_steps
        assert int(_maze_state(environment).current_target[0].item()) in range(variant.n_targets)
        assert first_seed >= 0

        request_reset(environment.episode.reset, 0)
        environment.step()
        assert int(_maze_state(environment).layout_seed[0].item()) != first_seed


def test_memory_maze_multi_world_reset_and_step() -> None:
    environment = _make_sim(9, num_worlds=4)
    layout_seeds = [int(value) for value in _maze_state(environment).layout_seed.tolist()]
    assert all(seed >= 0 for seed in layout_seeds)
    assert len(set(layout_seeds)) >= 2

    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)
    for world_idx in range(environment.num_worlds):
        write_memory_maze_action(action, world_idx, MemoryMazeAction.FORWARD_LEFT)
    before_pos = environment.player.pos[:, :2].clone()
    environment.step()
    delta = (environment.player.pos[:, :2] - before_pos).abs().sum(dim=1)
    assert int((delta > 0.01).sum().item()) >= 2

    request_reset(reset, 1)
    request_reset(reset, 3)
    seed_before = int(_maze_state(environment).layout_seed[1].item()), int(_maze_state(environment).layout_seed[3].item())
    environment.step()
    seed_after = int(_maze_state(environment).layout_seed[1].item()), int(_maze_state(environment).layout_seed[3].item())
    assert seed_after[0] != seed_before[0]
    assert seed_after[1] != seed_before[1]


@pytest.mark.parametrize(("num_worlds", "reset_world"), [(1, 0), (4, 2)])
def test_memory_maze_reset_keeps_source_world_stable_across_world_counts(num_worlds: int, reset_world: int) -> None:
    environment = _make_sim(9, num_worlds=num_worlds)
    reset = environment.episode.reset
    clear_resets(reset)

    before_source_world = environment.world.source_world.clone()
    request_reset(reset, reset_world)
    environment.step()

    assert torch.equal(environment.world.source_world, before_source_world)


def test_memory_maze_subset_reset_preserves_unaffected_worlds() -> None:
    environment = _make_sim(11, num_worlds=4)
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    untouched_worlds = (0, 3)
    reset_worlds = (1, 2)

    before_layout_seed = _maze_state(environment).layout_seed.clone()
    before_episode_index = _maze_state(environment).episode_index.clone()
    before_spawn_cell = _maze_state(environment).spawn_cell.clone()
    before_grid_origin = _maze_state(environment).grid_origin.clone()
    before_target_pos = _maze_state(environment).target_pos.clone()
    before_voxels = environment.world.voxels.clone()

    for world_idx in reset_worlds:
        request_reset(reset, world_idx)
    environment.step()

    for world_idx in untouched_worlds:
        assert int(_maze_state(environment).layout_seed[world_idx].item()) == int(before_layout_seed[world_idx].item())
        assert int(_maze_state(environment).episode_index[world_idx].item()) == int(before_episode_index[world_idx].item())
        assert torch.equal(_maze_state(environment).spawn_cell[world_idx], before_spawn_cell[world_idx])
        assert torch.equal(_maze_state(environment).grid_origin[world_idx], before_grid_origin[world_idx])
        assert torch.equal(_maze_state(environment).target_pos[world_idx], before_target_pos[world_idx])
        assert torch.equal(environment.world.voxels[world_idx], before_voxels[world_idx])

    new_layout_seeds: list[int] = []
    for world_idx in reset_worlds:
        assert int(_maze_state(environment).episode_index[world_idx].item()) == int(before_episode_index[world_idx].item()) + 1
        assert int(_maze_state(environment).layout_seed[world_idx].item()) != int(before_layout_seed[world_idx].item())
        assert not torch.equal(environment.world.voxels[world_idx], before_voxels[world_idx])
        assert int(environment.world.edit_count[world_idx].item()) == 0
        assert int(environment.sliding.ring_base_px[world_idx].item()) == 0
        assert int(environment.sliding.ring_base_py[world_idx].item()) == 0
        assert int(environment.sliding.pending_shift_dx_page[world_idx].item()) == 0
        assert int(environment.sliding.pending_shift_dy_page[world_idx].item()) == 0
        assert int(_maze_state(environment).current_target[world_idx].item()) >= 0
        new_layout_seeds.append(int(_maze_state(environment).layout_seed[world_idx].item()))
    assert len(set(new_layout_seeds)) == len(reset_worlds)


def test_memory_maze_subset_reset_restores_standard_player_episode_inventory_and_debug_defaults() -> None:
    environment = _make_sim(11, num_worlds=4)
    reset = environment.episode.reset
    clear_resets(reset)

    environment.player.health[1] = 0.25
    environment.player.hunger[1] = 0.5
    environment.player.thirst[1] = 0.75
    environment.player.step_count[1] = 99
    environment.player.inventory[1, 7] = 3
    environment.player.selected_block[1] = 7
    environment.episode.reward[1] = 12.0
    environment.episode.done[1] = 1
    environment.episode.time_limit[1] = 1
    environment.episode.render_dirty[1] = 0
    environment.player.debug[1].fill_(123.0)

    request_reset(reset, 1)
    environment.step()

    assert float(environment.player.health[1].item()) == 1.0
    assert float(environment.player.hunger[1].item()) == 1.0
    assert float(environment.player.thirst[1].item()) == 1.0
    assert int(environment.player.step_count[1].item()) == 0
    assert int(environment.player.inventory[1].sum().item()) == 0
    assert int(environment.player.selected_block[1].item()) == 0
    assert float(environment.episode.reward[1].item()) == 0.0
    assert int(environment.episode.done[1].item()) == 0
    assert int(environment.episode.time_limit[1].item()) == 0
    assert int(environment.episode.render_dirty[1].item()) == int(RenderDirtyState.VISUALS_INVALIDATED)

    dbg = read_player_debug_row(environment.player.debug, 1)
    assert dbg.health == pytest.approx(1.0)
    assert dbg.hunger == pytest.approx(1.0)
    assert dbg.thirst == pytest.approx(1.0)
    assert dbg.step_count == pytest.approx(0.0)
    assert dbg.memory_maze_size == 11
    assert dbg.memory_maze_current_target >= 0


def test_memory_maze_action_semantics_and_rewards() -> None:
    environment = _make_sim(9)
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    before_pos = environment.player.pos[0].clone()
    before_yaw = float(environment.player.yaw[0].item())

    environment.step()
    assert float((environment.player.pos[0, :2] - before_pos[:2]).abs().sum().item()) < 1e-4
    assert abs(float(environment.player.yaw[0].item()) - before_yaw) < 1e-5

    write_memory_maze_action(action, 0, MemoryMazeAction.FORWARD_LEFT)
    environment.step()
    assert float((environment.player.pos[0, :2] - before_pos[:2]).abs().sum().item()) > 0.05
    assert float(environment.player.yaw[0].item()) < before_yaw - 1e-3

    current = int(_maze_state(environment).current_target[0].item())
    environment.player.pos[0, 0] = _maze_state(environment).target_pos[0, current, 0]
    environment.player.pos[0, 1] = _maze_state(environment).target_pos[0, current, 1]
    environment.player.vel[0].zero_()
    clear_actions(action)
    environment.step()
    assert float(environment.episode.reward[0].item()) == 1.0
    assert int(_maze_state(environment).targets_obtained[0].item()) == 1


def test_memory_maze_render_and_debug_exports() -> None:
    environment = _make_sim(9)
    action = environment.episode.action
    reset = environment.episode.reset
    clear_actions(action)
    clear_resets(reset)

    environment.render()
    rgba = environment.frame.rgba.clone()
    depth = environment.frame.depth.clone()
    assert tuple(rgba.shape) == (1, 32, 32, 4)
    assert tuple(depth.shape) == (1, 32, 32, 1)
    assert int(torch.isfinite(depth).sum().item()) > 0
    assert int(rgba[..., :3].sum().item()) > 0
    assert int(rgba[0, 0, 0, :3].sum().item()) > 0

    dbg = read_player_debug_row(environment.player.debug, 0)
    assert dbg.memory_maze_size == 9
    assert dbg.memory_maze_current_target >= 0
    assert dbg.memory_maze_targets_obtained >= 0
    assert dbg.memory_maze_layout_seed >= 0

    current = int(_maze_state(environment).current_target[0].item())
    tx = int(_maze_state(environment).target_pos[0, current, 0].item())
    ty = int(_maze_state(environment).target_pos[0, current, 1].item())
    assert int(environment.world.voxels[0, tx, ty, MEMORY_MAZE_TARGET_Z].item()) != 0


def test_memory_maze_constants_match_mujoco_reference() -> None:
    """Verify warpcraft memory maze constants match the MuJoCo reference
    implementation, jurgisp/memory-maze.

    MuJoCo reference values from tasks.py and maze.py:
        xy_scale = 2.0
        control_freq = 4.0 Hz
        9x9:  n_targets=3, time_limit=250  (250 * 4 = 1000 warpcraft steps)
        11x11: n_targets=4, time_limit=500  (500 * 4 = 2000)
        13x13: n_targets=5, time_limit=750  (750 * 4 = 3000)
        15x15: n_targets=6, time_limit=1000 (1000 * 4 = 4000)
        15x15: max_rooms=9, room_max_size=3 (others: max_rooms=6, room_max_size=5)
        target_radius = 0.6 (MuJoCo sphere radius)
        TARGET_COLORS = [(170,38,30)/220, (99,170,88)/220, (39,140,217)/220,
                         (93,105,199)/220, (220,193,59)/220, (220,128,107)/220]
        discrete_actions = [noop, forward, left, right, fwd+left, fwd+right]
    """
    from warpcraft.env.memory_maze import (
        MEMORY_MAZE_CELL_SCALE,
        TARGET_BORDER_RGB,
    )
    from warpcraft.utils.action_tensor_contract import MemoryMazeAction

    # Cell scale matches MuJoCo xy_scale
    assert MEMORY_MAZE_CELL_SCALE == 2, "must match MuJoCo xy_scale=2.0"

    # MuJoCo control_freq = 4 Hz, warpcraft steps = MuJoCo time_limit * 4
    MUJOCO_CONTROL_FREQ = 4
    mujoco_reference = {
        #  size: (n_targets, mujoco_time_limit, max_rooms, room_min, room_max)
        9:  (3, 250, 6, 3, 5),
        11: (4, 500, 6, 3, 5),
        13: (5, 750, 6, 3, 5),
        15: (6, 1000, 9, 3, 3),
    }
    for size, (ref_targets, ref_time_limit, ref_max_rooms, ref_room_min, ref_room_max) in mujoco_reference.items():
        variant = VARIANTS[size]
        assert variant.n_targets == ref_targets, (
            f"size={size}: n_targets={variant.n_targets}, MuJoCo has {ref_targets}"
        )
        expected_steps = ref_time_limit * MUJOCO_CONTROL_FREQ
        assert variant.episode_steps == expected_steps, (
            f"size={size}: episode_steps={variant.episode_steps}, "
            f"expected {ref_time_limit} * {MUJOCO_CONTROL_FREQ} = {expected_steps}"
        )
        assert variant.max_rooms == ref_max_rooms, (
            f"size={size}: max_rooms={variant.max_rooms}, MuJoCo has {ref_max_rooms}"
        )
        assert variant.room_min_size == ref_room_min, (
            f"size={size}: room_min_size={variant.room_min_size}, MuJoCo has {ref_room_min}"
        )
        assert variant.room_max_size == ref_room_max, (
            f"size={size}: room_max_size={variant.room_max_size}, MuJoCo has {ref_room_max}"
        )

    # Target border colors match MuJoCo TARGET_COLORS raw values
    mujoco_target_colors_raw = [
        (170, 38, 30),
        (99, 170, 88),
        (39, 140, 217),
        (93, 105, 199),
        (220, 193, 59),
        (220, 128, 107),
    ]
    assert len(TARGET_BORDER_RGB) == len(mujoco_target_colors_raw)
    for i, (wc, mj) in enumerate(zip(TARGET_BORDER_RGB, mujoco_target_colors_raw)):
        assert tuple(wc) == tuple(mj), (
            f"target color {i}: warpcraft={wc}, MuJoCo={mj}"
        )

    # 6 discrete actions matching MuJoCo: noop, forward, left, right, fwd+left, fwd+right
    assert len(MemoryMazeAction) == 6, (
        f"expected 6 discrete actions (matching MuJoCo), got {len(MemoryMazeAction)}"
    )


def test_memory_maze_grid_to_voxel_conversion() -> None:
    """Every wall cell in the oracle grid must produce wall blocks in voxels.
    Every open cell must have no wall blocks (floor only)."""
    import numpy as np
    from warpcraft.env.memory_maze import (
        MEMORY_MAZE_CELL_SCALE,
        MEMORY_MAZE_FLOOR_Z,
        MEMORY_MAZE_WALL_Z_MIN,
        MEMORY_MAZE_WALL_Z_MAX,
        WALL_TEXTURE_BLOCKS,
    )

    episode = build_memory_maze_episode(9, 42, 0)
    voxels = episode.voxels
    wall_set = set(WALL_TEXTURE_BLOCKS)
    gx, gy = episode.grid_origin_x, episode.grid_origin_y

    for row, line in enumerate(episode.layout.grid_lines):
        for col, ch in enumerate(line):
            x0 = gx + col * MEMORY_MAZE_CELL_SCALE
            y0 = gy + row * MEMORY_MAZE_CELL_SCALE
            cell_walls = voxels[
                x0:x0 + MEMORY_MAZE_CELL_SCALE,
                y0:y0 + MEMORY_MAZE_CELL_SCALE,
                MEMORY_MAZE_WALL_Z_MIN:MEMORY_MAZE_WALL_Z_MAX + 1,
            ]
            if ch == "*" or ch.isdigit():
                # wall cell: every voxel in the wall column must be a wall block
                assert np.all(np.isin(cell_walls, list(wall_set))), (
                    f"wall cell ({row},{col}) char='{ch}' has non-wall voxels"
                )
            else:
                # open cell: no wall blocks in the wall column
                assert not np.any(np.isin(cell_walls, list(wall_set))), (
                    f"open cell ({row},{col}) char='{ch}' has wall voxels"
                )
            # floor should exist everywhere within the grid
            floor_block = voxels[x0, y0, MEMORY_MAZE_FLOOR_Z]
            assert floor_block != 0, f"cell ({row},{col}) missing floor block"


def test_memory_maze_collision_stops_at_walls() -> None:
    """Walking into a wall must not let the player pass through it."""
    environment = _make_sim(9)
    action = environment.episode.action
    clear_actions(action)

    start_pos = environment.player.pos[0].clone()

    # Walk forward many steps — should eventually hit a wall and stop
    positions = [start_pos[:2].tolist()]
    for _ in range(200):
        write_memory_maze_action(action, 0, MemoryMazeAction.FORWARD)
        environment.step()
        positions.append(environment.player.pos[0, :2].tolist())

    # Player should have stopped moving at some point (hit a wall)
    final_pos = environment.player.pos[0].clone()
    # Check the last 20 positions are roughly the same (stuck at wall)
    last_positions = positions[-20:]
    x_vals = [p[0] for p in last_positions]
    y_vals = [p[1] for p in last_positions]
    x_range = max(x_vals) - min(x_vals)
    y_range = max(y_vals) - min(y_vals)
    assert x_range < 0.5 and y_range < 0.5, (
        f"player didn't stop at wall — still moving after 200 steps. "
        f"x_range={x_range:.3f} y_range={y_range:.3f}"
    )

    # Also verify player stayed within world bounds
    assert 0.0 < float(final_pos[0]) < float(WORLD_X)
    assert 0.0 < float(final_pos[1]) < float(WORLD_Y)


def test_memory_maze_all_targets_reachable() -> None:
    """Every target position must be in an open cell, not inside a wall."""
    from warpcraft.env.memory_maze import MEMORY_MAZE_CELL_SCALE, WALL_TEXTURE_BLOCKS

    episode = build_memory_maze_episode(9, 42, 0)
    voxels = episode.voxels
    wall_set = set(WALL_TEXTURE_BLOCKS)
    gx, gy = episode.grid_origin_x, episode.grid_origin_y

    for target_idx, (tx, ty) in enumerate(episode.target_positions):
        # Target voxel position should not be inside a wall block
        block_at_target = int(voxels[int(tx), int(ty), MEMORY_MAZE_TARGET_Z])
        assert block_at_target not in wall_set, (
            f"target {target_idx} at ({tx},{ty}) is inside a wall block {block_at_target}"
        )
        # The grid cell containing this target should be open
        col = int((tx - gx) / MEMORY_MAZE_CELL_SCALE)
        row = int((ty - gy) / MEMORY_MAZE_CELL_SCALE)
        ch = episode.layout.grid_lines[row][col]
        assert ch != "*", (
            f"target {target_idx} at grid ({row},{col}) is in a wall cell"
        )


def test_memory_maze_collect_all_targets_completes_round() -> None:
    """Teleporting to each target in sequence should collect them all
    and reset the collection state for a new round."""
    environment = _make_sim(9)
    action = environment.episode.action
    variant = VARIANTS[9]
    n_targets = variant.n_targets

    total_collected = 0
    for _ in range(n_targets):
        current = int(_maze_state(environment).current_target[0].item())
        assert current >= 0, "no active target"

        # Teleport player to the current target
        environment.player.pos[0, 0] = _maze_state(environment).target_pos[0, current, 0]
        environment.player.pos[0, 1] = _maze_state(environment).target_pos[0, current, 1]
        environment.player.vel[0].zero_()
        clear_actions(action)
        environment.step()

        new_obtained = int(_maze_state(environment).targets_obtained[0].item())
        total_collected += 1
        assert new_obtained == total_collected, (
            f"expected {total_collected} targets obtained, got {new_obtained}"
        )
        assert float(environment.episode.reward[0].item()) == 1.0, (
            f"expected reward 1.0 for collecting target, got {float(environment.episode.reward[0].item())}"
        )

    # After collecting all targets the random next-target logic is still active —
    # verify there's a valid next target
    next_target = int(_maze_state(environment).current_target[0].item())
    assert 0 <= next_target < n_targets, (
        f"after full round, next target {next_target} is out of range"
    )


def test_memory_maze_time_limit_triggers_done() -> None:
    """Running out of steps should set done=1 and time_limit=1."""
    environment = _make_sim(9)
    action = environment.episode.action
    variant = VARIANTS[9]

    # Fast-forward step_count to just before the limit
    environment.player.step_count[0] = variant.episode_steps - 1
    clear_actions(action)
    environment.step()

    assert int(environment.episode.done[0].item()) == 1, "episode should be done at time limit"
    assert int(environment.episode.time_limit[0].item()) == 1, "time_limit flag should be set"


def test_memory_maze_spawn_in_open_cell() -> None:
    """The spawn position must be in an open cell, not inside a wall."""
    from warpcraft.env.memory_maze import WALL_TEXTURE_BLOCKS

    for size in VALID_MEMORY_MAZE_SIZES:
        episode = build_memory_maze_episode(size, 42, 0)
        wall_set = set(WALL_TEXTURE_BLOCKS)
        sx, sy, sz = episode.spawn_pos
        block = int(episode.voxels[int(sx), int(sy), int(sz)])
        assert block not in wall_set, (
            f"size={size}: spawn at ({sx},{sy},{sz}) is inside wall block {block}"
        )
        # Spawn cell in the grid should be open
        row, col = episode.spawn_cell
        ch = episode.layout.grid_lines[row][col]
        assert ch != "*", f"size={size}: spawn cell ({row},{col}) is a wall"


@pytest.mark.parametrize('family',['memory_maze','new_memory_maze'])
def test_a_render_that_skips_a_world_leaves_its_target_border_alone(family,execution_mode):
    # A player render passes -1 for each world it skips. The overlay drew the
    # border on every world whenever it got one slot per world, so a skipped
    # world's cached frame took the new target's border colour.
    common=dict(num_worlds=2,auto_reset=False,exec_mode=execution_mode,render_width=16,render_height=16)
    environment = _make_maze_family(family, **common)
    try:
        environment.step()
        environment.render(force=True)
        before=environment.frame.rgba.clone()
        state=environment.env_state
        targets=state.current_target.clone()
        n_targets=int(state.target_border_colors_wp.shape[0])
        state.current_target.copy_((targets+1)%n_targets)
        environment.invalidate_render([0])
        environment.render()
        assert torch.equal(environment.frame.rgba[1],before[1])
        assert not torch.equal(environment.frame.rgba[0,0,0],before[0,0,0])
    finally:
        environment.close()


def test_collecting_a_target_redraws_the_frame_without_any_movement() -> None:
    # The frame shows which target to find next. Collecting one changed the
    # target but did not mark the world for re-rendering, so a player
    # standing still kept the old target on screen.
    environment = _make_sim(9)
    action = environment.episode.action
    clear_actions(action)
    clear_resets(environment.episode.reset)
    environment.step()
    current = int(_maze_state(environment).current_target[0].item())
    environment.player.pos[0, 0] = _maze_state(environment).target_pos[0, current, 0]
    environment.player.pos[0, 1] = _maze_state(environment).target_pos[0, current, 1]
    environment.player.vel[0].zero_()
    environment.render(force=True)
    environment.step()
    assert int(_maze_state(environment).current_target[0].item()) != current
    environment.render()
    shown = environment.frame.rgba.clone()
    environment.render(force=True)
    assert torch.equal(shown, environment.frame.rgba)


def test_an_unlimited_maze_episode_does_not_time_out(tmp_path) -> None:
    # max_episode_steps = 0 means no limit, but the maze step ended every
    # episode on its first step.
    environment = create_memory_maze(maze_size=9, num_worlds=1, exec_mode=0, auto_reset=False,
                                     render_width=32, render_height=32, max_episode_steps=0)
    try:
        clear_actions(environment.episode.action)
        clear_resets(environment.episode.reset)
        for _ in range(5):
            environment.step()
            assert int(environment.episode.done[0].item()) == 0
    finally:
        environment.close()


def test_a_maze_episode_starts_at_the_movement_s_fixed_pitch() -> None:
    # The maze reset wrote a hardcoded -5.712 deg pitch whatever movement the
    # environment had, and create_memory_maze refused a movement at all.
    from dataclasses import replace

    from warpcraft.env.memory_maze.env import MEMORY_MAZE_MOVEMENT

    movement = replace(MEMORY_MAZE_MOVEMENT, fixed_pitch_deg=-20.0, pitch_max_deg=30.0)
    environment = create_memory_maze(maze_size=9, num_worlds=2, auto_reset=False, exec_mode=0,
                                     render_width=16, render_height=16, movement=movement)
    try:
        for _ in range(3):
            environment.episode.reset[:] = 1
            environment.reset_requested_worlds()
            assert [round(math.degrees(float(v)), 4) for v in environment.player.pitch.cpu()] == [-20.0, -20.0]
    finally:
        environment.close()
