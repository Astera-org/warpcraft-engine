from __future__ import annotations

# Bank records are decoded once at construction. Episode selection, NumPy-
# compatible MT19937 draws, target permutation and voxel stamping then run on
# the execution device. The existing Python episode builders remain the oracle.
from dataclasses import dataclass

import numpy as np
import torch
import warp as wp

from warpcraft.engine.constants import BLOCK_AIR
from warpcraft.engine.contracts import PlayerDebugField, RenderDirtyState
from warpcraft.engine.device_random import Mt19937State, mt_interval
from warpcraft.engine.kernel_components import (
    EpisodeState, PlayerState, ResetPolicy, SlidingWindowState, WorldLayout, WorldStorage,
)
from warpcraft.engine.reset_kernels import reset_player_episode_state
from warpcraft.engine.selected_cells import SelectedCellWork, SelectedWorldCells, selected_cell, selected_cell_count
from warpcraft.engine.selected_reset_kernels import refresh_reset_player_debug


@wp.struct
class MazeBankView:
    walls: wp.array3d(dtype=wp.uint8)
    spawns: wp.array3d(dtype=wp.int32)
    spawn_count: wp.array(dtype=wp.int32)
    targets: wp.array3d(dtype=wp.int32)
    target_count: wp.array(dtype=wp.int32)
    seeds: wp.array(dtype=wp.int32)
    target_blocks: wp.array(dtype=wp.int32)
    maze_size: int
    num_targets: int
    shuffle_targets: int
    shared_episode: int
    origin_x: int
    origin_y: int
    floor_block: int


@wp.struct
class MazeEpisodeView:
    episode_index: wp.array(dtype=wp.int32)
    layout_index: wp.array(dtype=wp.int32)
    layout_seed: wp.array(dtype=wp.int32)
    target_pos: wp.array3d(dtype=wp.float32)
    current_target: wp.array(dtype=wp.int32)
    spawn_cell: wp.array2d(dtype=wp.int32)
    grid_origin: wp.array2d(dtype=wp.int32)
    player_pos: wp.array2d(dtype=wp.float32)
    player_yaw: wp.array(dtype=wp.float32)
    order: wp.array2d(dtype=wp.int32)
    random: Mt19937State


@wp.func
def maze_hash(value: wp.uint32) -> wp.uint32:
    value = value ^ (value >> wp.uint32(16))
    value = value * wp.uint32(0x7feb352d)
    value = value ^ (value >> wp.uint32(15))
    value = value * wp.uint32(0x846ca68b)
    return value ^ (value >> wp.uint32(16))


@wp.kernel
def prepare_episode(indices: wp.array(dtype=wp.int32), bank: MazeBankView,
                    state: MazeEpisodeView, seed: wp.int64):
    world = indices[wp.tid()]
    if world < 0:
        return
    world_seed = seed
    if bank.shared_episode == 0:
        world_seed += wp.int64(world)
    episode = state.episode_index[world]
    base_index = world_seed % wp.int64(bank.walls.shape[0])
    if base_index < wp.int64(0):
        base_index += wp.int64(bank.walls.shape[0])
    layout = int((base_index + wp.int64(episode)*wp.int64(977)
                  + wp.int64(bank.maze_size)*wp.int64(37)) % wp.int64(bank.walls.shape[0]))
    if layout < 0:
        layout += bank.walls.shape[0]
    state.layout_index[world] = layout
    state.layout_seed[world] = bank.seeds[layout]
    episode_seed = (wp.uint32(world_seed) ^ (wp.uint32(bank.maze_size)*wp.uint32(0x9e3779b9))
                    ^ (wp.uint32(episode)*wp.uint32(0x85ebca6b)))
    state.random.mt[world,0] = (episode_seed ^ wp.uint32(0x1234abcd)) & wp.uint32(0x7fffffff)
    for index in range(1,624):
        previous = state.random.mt[world,index-1]
        state.random.mt[world,index] = (wp.uint32(1812433253)
            * (previous ^ (previous >> wp.uint32(30))) + wp.uint32(index))
    state.random.cursor[world] = 624
    spawn_index = mt_interval(state.random,world,bank.spawn_count[layout]-1)
    row = bank.spawns[layout,spawn_index,0]
    col = bank.spawns[layout,spawn_index,1]
    state.spawn_cell[world,0] = row
    state.spawn_cell[world,1] = col
    state.grid_origin[world,0] = bank.origin_x
    state.grid_origin[world,1] = bank.origin_y
    state.player_pos[world,0] = float(bank.origin_x + col*2 + 1)
    state.player_pos[world,1] = float(bank.origin_y + row*2 + 1)
    state.player_pos[world,2] = 8.0
    count = bank.target_count[layout]
    for index in range(count):
        state.order[world,index] = index
    if bank.shuffle_targets != 0:
        for offset in range(count-1):
            index = count-1-offset
            other = mt_interval(state.random,world,index)
            temporary = state.order[world,index]
            state.order[world,index] = state.order[world,other]
            state.order[world,other] = temporary
    for index in range(state.target_pos.shape[1]):
        state.target_pos[world,index,0] = 0.0
        state.target_pos[world,index,1] = 0.0
        if index < bank.num_targets:
            target = state.order[world,index]
            state.target_pos[world,index,0] = float(bank.origin_x + bank.targets[layout,target,1]*2 + 1)
            state.target_pos[world,index,1] = float(bank.origin_y + bank.targets[layout,target,0]*2 + 1)
    state.current_target[world] = mt_interval(state.random,world,bank.num_targets-1)
    # The oracle computes yaw in float64, then rounds once into float32.
    yaw_seed = (episode_seed ^ wp.uint32(0x5f3759df)) & wp.uint32(0x7fffffff)
    state.player_yaw[world] = float(wp.float64(maze_hash(yaw_seed)) / wp.float64(4294967295.0)
                                  * wp.float64(6.283185307179586))
    state.episode_index[world] = wp.int32(wp.uint32(episode) + wp.uint32(1))


@wp.func
def _maze_block(bank: MazeBankView, state: MazeEpisodeView, world: int, x: int, y: int, z: int) -> wp.uint8:
    dx, dy = x - bank.origin_x, y - bank.origin_y
    if dx < 0 or dy < 0 or dx >= 2 * bank.walls.shape[2] or dy >= 2 * bank.walls.shape[1]:
        return wp.uint8(BLOCK_AIR)
    if z == 7:
        return wp.uint8(bank.floor_block)
    block = bank.walls[state.layout_index[world], dy // 2, dx // 2]
    if z == 8:
        for target in range(bank.num_targets):
            if x == int(state.target_pos[world, target, 0]) and y == int(state.target_pos[world, target, 1]):
                block = wp.uint8(bank.target_blocks[target])
    return block


@wp.kernel
def stamp_episode(work: SelectedCellWork, bank: MazeBankView, state: MazeEpisodeView,
                  layout: WorldLayout, voxels: wp.array4d(dtype=wp.uint8), placed: wp.array4d(dtype=wp.uint8)):
    index = wp.int64(wp.tid())
    count = selected_cell_count(work)
    while index < count:
        cell = selected_cell(work, index)
        world, x, y, z = cell[0], cell[1], cell[2], cell[3]
        # Placement covers physical storage. Only the logical window belongs to the maze.
        placed[world, x, y, z] = wp.uint8(0)
        if x < layout.window_x and y < layout.window_y and z < layout.window_z:
            # Skip passing the bank and episode structs by value on CPU for air-only layers.
            if z < 7 or z > 10:
                voxels[world, x, y, z] = wp.uint8(BLOCK_AIR)
            else:
                voxels[world, x, y, z] = _maze_block(bank, state, world, x, y, z)
        index += wp.int64(work.stride)


@dataclass
class MazeResetState:
    bank: MazeBankView
    episode: MazeEpisodeView
    player_pos: torch.Tensor
    player_yaw: torch.Tensor
    cells: SelectedWorldCells


def allocate_maze_reset(environment, maze_state, entries, *, maze_size: int,
                        num_targets: int, shuffle_targets: bool, shared_episode: bool,
                        letter_walls: bool, wall_blocks, target_blocks, floor_block: int) -> MazeResetState:
    if not entries or not 1 <= num_targets <= maze_state.target_pos.shape[1]:
        raise ValueError('maze bank must be nonempty and fit the target storage capacity')
    side = entries[0].grid_side
    spawns = np.zeros((len(entries),max(len(e.spawn_cells) for e in entries),2),dtype=np.int32)
    targets = np.zeros((len(entries),max(len(e.target_cells) for e in entries),2),dtype=np.int32)
    walls = np.zeros((len(entries),side,side),dtype=np.uint8)
    for index,entry in enumerate(entries):
        if entry.grid_side != side or any(len(line) != side for line in entry.grid_lines):
            raise ValueError('maze bank layouts must have the same square grid shape')
        if not entry.spawn_cells or len(entry.target_cells) < num_targets:
            raise ValueError('maze bank must provide spawn cells and enough target cells')
        spawns[index,:len(entry.spawn_cells)] = entry.spawn_cells
        targets[index,:len(entry.target_cells)] = entry.target_cells
        for row,line in enumerate(entry.grid_lines):
            for col,char in enumerate(line):
                if letter_walls:
                    if 'a' <= char <= 'z':
                        walls[index,row,col] = wall_blocks[(ord(char)-ord('a')) % len(wall_blocks)]
                elif char == '*' or char.isdigit():
                    walls[index,row,col] = wall_blocks[(7 if char == '*' else int(char)) % len(wall_blocks)]
    def view(value,dtype):
        if dtype == wp.uint32:
            value = value.view(np.int32)
        return wp.from_torch(torch.as_tensor(value,device=environment.torch_device),dtype=dtype)
    bank = MazeBankView()
    bank.walls = view(walls,wp.uint8)
    bank.spawns,bank.targets = view(spawns,wp.int32),view(targets,wp.int32)
    bank.spawn_count = view(np.array([len(e.spawn_cells) for e in entries],dtype=np.int32),wp.int32)
    bank.target_count = view(np.array([len(e.target_cells) for e in entries],dtype=np.int32),wp.int32)
    bank.seeds = view(np.array([e.maze_seed for e in entries],dtype=np.int32),wp.int32)
    bank.target_blocks = view(np.array(target_blocks[:num_targets],dtype=np.int32),wp.int32)
    bank.maze_size,bank.num_targets = maze_size,num_targets
    bank.shuffle_targets,bank.shared_episode = int(shuffle_targets),int(shared_episode)
    bank.origin_x = (environment.window_x-side*2)//2
    bank.origin_y = (environment.window_y-side*2)//2
    bank.floor_block = floor_block
    state = MazeEpisodeView()
    for name in ('episode_index','layout_seed','target_pos','current_target','spawn_cell','grid_origin'):
        setattr(state,name,wp.from_torch(getattr(maze_state,name)))
    n,device = environment.num_worlds,environment.torch_device
    positions = torch.zeros((n,3),dtype=torch.float32,device=device)
    yaw = torch.zeros(n,dtype=torch.float32,device=device)
    state.player_pos,state.player_yaw = wp.from_torch(positions),wp.from_torch(yaw)
    state.layout_index = view(np.zeros(n,dtype=np.int32),wp.int32)
    state.random = Mt19937State()
    state.random.mt = view(np.zeros((n,624),dtype=np.uint32),wp.uint32)
    state.random.cursor = view(np.zeros(n,dtype=np.int32),wp.int32)
    state.order = view(np.zeros((n,targets.shape[1]),dtype=np.int32),wp.int32)
    return MazeResetState(bank, state, positions, yaw, SelectedWorldCells.allocate(n, environment.device))


@wp.kernel
def clear_maze_hash_kernel(indices: wp.array(dtype=wp.int32), slots: wp.array2d(dtype=wp.int32)):
    slot,entry = wp.tid()
    world = indices[slot]
    if world >= 0:
        slots[world,entry] = -1


@wp.kernel
def finalize_maze_episode_kernel(indices: wp.array(dtype=wp.int32), bank: MazeBankView,
        state: MazeEpisodeView, player: PlayerState, episode: EpisodeState,
        sliding: SlidingWindowState, storage: WorldStorage, policy: ResetPolicy,
        targets_obtained: wp.array(dtype=wp.int32), pitch: float):
    world = indices[wp.tid()]
    if world < 0:
        return
    storage.edits.count[world] = 0
    sliding.ring_base_px[world] = 0
    sliding.ring_base_py[world] = 0
    sliding.pending_shift_dx_page[world] = 0
    sliding.pending_shift_dy_page[world] = 0
    for axis in range(3):
        player.pos[world,axis] = state.player_pos[world,axis]
    player.yaw[world] = state.player_yaw[world]
    player.pitch[world] = pitch
    player.on_ground[world] = 1
    reset_player_episode_state(player, world)
    for item in range(player.inventory.shape[1]):
        player.inventory[world,item] = 0
    player.selected_block[world] = policy.starting_inventory_block
    if policy.starting_inventory_count > 0:
        player.inventory[world,policy.starting_inventory_block] = policy.starting_inventory_count
    targets_obtained[world] = 0
    if episode.reset[world] != 0:
        episode.reward[world] = 0.0
        episode.done[world] = 0
        episode.time_limit[world] = 0
    episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)
    refresh_reset_player_debug(player,sliding,world)
    player.player_debug[world,int(PlayerDebugField.TASK_DEBUG_0)] = float(bank.maze_size)
    player.player_debug[world,int(PlayerDebugField.TASK_DEBUG_1)] = float(state.current_target[world])
    player.player_debug[world,int(PlayerDebugField.TASK_DEBUG_2)] = 0.0
    player.player_debug[world,int(PlayerDebugField.TASK_DEBUG_3)] = float(state.layout_seed[world])


def reset_maze_worlds(environment, world_indices: torch.Tensor) -> None:
    from warpcraft.engine.runtime_packets import build_standard_reset_inputs
    indices = world_indices.to(dtype=torch.int32,device=environment.torch_device)
    runtime = environment.maze_reset
    context = build_standard_reset_inputs(environment)
    storage = context.world_storage
    views = wp.from_torch(indices)
    wp.launch(prepare_episode,dim=indices.numel(),
        inputs=[views,runtime.bank,runtime.episode,environment.rand_seed],device=environment.device)
    # Compact only the cell work. The per-world passes keep their padded selection.
    runtime.cells.select(views)
    runtime.cells.launch(stamp_episode, storage.placed_mask.shape[1:],
        [runtime.bank, runtime.episode, context.world_layout, storage.voxels, storage.placed_mask])
    wp.launch(clear_maze_hash_kernel,dim=(indices.numel(),environment.edit_hash_capacity),
        inputs=[views,storage.edits.hash_slot],device=environment.device)
    wp.launch(finalize_maze_episode_kernel,dim=indices.numel(),
        inputs=[views,runtime.bank,runtime.episode,context.player_state,context.episode_state,
                context.sliding_window,storage,context.reset_policy,
                wp.from_torch(environment.env_state.targets_obtained),
                # Episodes start at the movement's fixed pitch (-5.712 deg
                # for the memory mazes' own movement), not a hardcoded one.
                float(np.deg2rad(environment.movement.fixed_pitch_deg))],device=environment.device)
