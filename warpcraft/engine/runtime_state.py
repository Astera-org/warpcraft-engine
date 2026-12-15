from __future__ import annotations

# Canonical Torch tensor layout for live simulation state.
#
# Big picture:
#   This file answers "what state actually exists while the environment is running?"
#   These are the authoritative Python-owned tensor families. Later files turn
#   them into Warp views, but this is where the engine chooses how the live
#   state is grouped.
#
# The state this file cares about:
#   WorldState          = terrain plus persistent edit overlay
#   SlidingWindowState  = x/y remap bookkeeping for active windows
#   EpisodeState        = public input/output tensors
#   PlayerState         = dynamic agent state and debug mirror
#
# Lecture outline:
#   live runtime state
#         |
#         +-- world storage
#         +-- sliding bookkeeping
#         +-- episode I/O
#         '-- player dynamics + inventory + debug
from dataclasses import dataclass

import numpy as np
import torch
import warp as wp
from .body_command_state import CommandState
from .topology_state import TopologyState

from .constants import INVENTORY_SIZE, MAX_MOBS, PLAYER_DEBUG_WIDTH, PLAYER_START_BODY_TEMP
from .contracts import ACTION_TENSOR_WIDTH


#
# Authoritative terrain storage and the per-world edit overlay.
#
# Dense terrain uses one shared source tensor; generated terrain can retain
# only a bootstrap source while its provider reconstructs logical coordinates.
# Each world owns an active voxel window and a parallel placed-mask sidecar.
# Gameplay records edits in source coordinates so page refill and recenter can
# restore changes after a cell leaves the window. Explicit permanent authoring
# edits are handled separately by world_content.py.
#
#   shared source / generator + per-world overlay
#                      |
#                      v
#   voxels [N, storage_x, storage_y, WZ] + placed_mask
#
# The overlay combines contiguous edit slots with an open-addressed hash table:
#
#   source coordinate -> hash probe -> edit slot -> block value + provenance
#
# Existing cells update their slot. New cells append until capacity, then
# replace the oldest slot through a bounded FIFO cursor. Refill performs hash
# lookups; recenter replay scans occupied edit slots. Episode reset clears the
# overlay so reconstruction returns to the task's fresh-episode terrain.
@dataclass(frozen=True)
class WorldState:
    topology: TopologyState
    # All tensors live on GPU (or CPU in exec_mode=0 for local debugging).
    source_world: torch.Tensor      # [SX, SY, SZ] uint8 — execution-device copy of CPU SourceWorld
    voxels: torch.Tensor            # [N, storage_x, storage_y, WZ] uint8 — live window including any halo
    placed_mask: torch.Tensor       # [N, storage_x, storage_y, WZ] uint8 — 0=natural, 1=player-placed
    edit_count: torch.Tensor        # [N] int32
    edit_source_x: torch.Tensor     # [N, K] int32
    edit_source_y: torch.Tensor     # [N, K] int32
    edit_source_z: torch.Tensor     # [N, K] int32
    edit_value: torch.Tensor        # [N, K] uint8
    edit_placed: torch.Tensor       # [N, K] uint8
    edit_hash_slot: torch.Tensor    # [N, H] int32

    # Allocate terrain storage and, when needed, the persistent edit tables.
    #
    # The base world is stored once, the live active world is batched per
    # environment instance, and the overlay uses a fixed append array plus a
    # power-of-two hash sidecar so refill can look edits up cheaply.
    @classmethod
    def allocate(
        cls,
        *,
        source_world_np: np.ndarray,
        active_window_shape: tuple[int, int, int],
        edit_capacity: int,
        num_worlds: int,
        device: torch.device,
        halo: int = 0,
    ) -> "WorldState":
        source_world = torch.from_numpy(source_world_np.copy()).to(device)
        wx, wy, wz = active_window_shape
        storage_shape = (int(wx) + 2 * int(halo), int(wy) + 2 * int(halo), int(wz))
        active_world = torch.zeros(storage_shape, dtype=torch.uint8, device=device)
        voxels = active_world.unsqueeze(0).repeat(num_worlds, 1, 1, 1).contiguous()
        overlay_width = max(1, int(edit_capacity))
        hash_width = 1
        if edit_capacity > 0:
            target_hash_width = max(1, int(edit_capacity) * 2)
            while hash_width < target_hash_width:
                hash_width *= 2
        return cls(
            topology=TopologyState.allocate(device),
            source_world=source_world,
            voxels=voxels,
            placed_mask=torch.zeros_like(voxels),
            edit_count=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
            edit_source_x=torch.full((num_worlds, overlay_width), -1, dtype=torch.int32, device=device),
            edit_source_y=torch.full((num_worlds, overlay_width), -1, dtype=torch.int32, device=device),
            edit_source_z=torch.full((num_worlds, overlay_width), -1, dtype=torch.int32, device=device),
            edit_value=torch.zeros((num_worlds, overlay_width), dtype=torch.uint8, device=device),
            edit_placed=torch.zeros((num_worlds, overlay_width), dtype=torch.uint8, device=device),
            edit_hash_slot=torch.full((num_worlds, hash_width), -1, dtype=torch.int32, device=device),
        )

    def to_warp(self):
        return dict(
            topology=self.topology.to_warp(),
            source_world=wp.from_torch(self.source_world, dtype=wp.uint8),
            voxels=wp.from_torch(self.voxels, dtype=wp.uint8),
            placed_mask=wp.from_torch(self.placed_mask, dtype=wp.uint8),
            edit_count=wp.from_torch(self.edit_count, dtype=wp.int32),
            edit_source_x=wp.from_torch(self.edit_source_x, dtype=wp.int32),
            edit_source_y=wp.from_torch(self.edit_source_y, dtype=wp.int32),
            edit_source_z=wp.from_torch(self.edit_source_z, dtype=wp.int32),
            edit_value=wp.from_torch(self.edit_value, dtype=wp.uint8),
            edit_placed=wp.from_torch(self.edit_placed, dtype=wp.uint8),
            edit_hash_slot=wp.from_torch(self.edit_hash_slot, dtype=wp.int32),
        )


#
# Sliding-window bookkeeping for batched worlds.
#
# The active world may be smaller than the source world, so this family tracks
# where each world's window sits in source space and how the page ring has
# rotated under that logical view.
@dataclass(frozen=True)
class SlidingWindowState:
    # A small active volume (64x64x64) moves through a large source (300x300x64).
    #
    #   source world (300 x 300):
    #   +--------------------------------------------------+
    #   |                                                  |
    #   |        +------------+                            |
    #   |        | 64x64      |  <-- active window         |
    #   |        | voxels[]   |      window_origin = (118,118)
    #   |        +------------+                            |
    #   |             player walks right...                |
    #   |             +------------+                       |
    #   |             | shifted    |  window_origin = (122,118)
    #   |             +------------+                       |
    #   +--------------------------------------------------+
    #
    # Instead of copying the whole tensor on shift, we rotate a page ring:
    #
    #   before shift right:    [page A][page B][page C][page D]
    #                           ^base                          ring_base_px=0
    #
    #   after shift right:     [page A][page B][page C][page D]
    #                                   ^base                  ring_base_px=1
    #                           ^^^^^^^ this page wraps to the right end
    #                                   and gets refilled from source
    #
    # sliding_enabled        0 = world fits in the active volume, no remapping
    #                        1 = logical x/y go through the page ring
    # window_origin_x/y      where the window's (0,0) sits in source space
    # ring_base_px/py        page-ring rotation offset (pages, not voxels)
    # pending_shift_dx/dy    step kernel writes +/-1 here when player crosses
    #                        a page boundary; refill pass reads, advances ring,
    #                        refills exposed page, then clears the flag
    # All tensors live on GPU (or CPU in exec_mode=0).
    sliding_enabled: torch.Tensor       # [N] int32
    window_origin_x: torch.Tensor       # [N] int32
    window_origin_y: torch.Tensor       # [N] int32
    ring_base_px: torch.Tensor          # [N] int32
    ring_base_py: torch.Tensor          # [N] int32
    pending_shift_dx_page: torch.Tensor # [N] int32
    pending_shift_dy_page: torch.Tensor # [N] int32

    # Allocate one clean sliding-bookkeeping row per world.
    #
    # New runtimes start with a chosen logical origin but with no page-ring
    # rotation or pending shift requests yet.
    @classmethod
    def allocate(
        cls,
        *,
        num_worlds: int,
        device: torch.device,
        window_origin_x: int,
        window_origin_y: int,
        sliding_enabled: int = 0,
    ) -> "SlidingWindowState":
        return cls(
            sliding_enabled=torch.full((num_worlds,), int(sliding_enabled), dtype=torch.int32, device=device),
            window_origin_x=torch.full((num_worlds,), int(window_origin_x), dtype=torch.int32, device=device),
            window_origin_y=torch.full((num_worlds,), int(window_origin_y), dtype=torch.int32, device=device),
            ring_base_px=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
            ring_base_py=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
            pending_shift_dx_page=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
            pending_shift_dy_page=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
        )

    def to_warp(self):
        return dict(
            sliding_enabled=wp.from_torch(self.sliding_enabled, dtype=wp.int32),
            window_origin_x=wp.from_torch(self.window_origin_x, dtype=wp.int32),
            window_origin_y=wp.from_torch(self.window_origin_y, dtype=wp.int32),
            ring_base_px=wp.from_torch(self.ring_base_px, dtype=wp.int32),
            ring_base_py=wp.from_torch(self.ring_base_py, dtype=wp.int32),
            pending_shift_dx_page=wp.from_torch(self.pending_shift_dx_page, dtype=wp.int32),
            pending_shift_dy_page=wp.from_torch(self.pending_shift_dy_page, dtype=wp.int32),
        )


#
# Public episode input/output contract between caller and simulator.
#
# RL code, viewers, and tests mostly interact with this state family: actions
# and reset requests come in; reward, done, time-limit, and render-dirty come
# out.
@dataclass(frozen=True)
class EpisodeState:
    # The public input/output contract between the environment and its caller.
    #
    #   caller (RL agent / viewer / benchmark)
    #     |                                  ^
    #     |  writes before step:             |  reads after step:
    #     |    action[N, 4]                  |    reward[N]
    #     |      ch0: locomotion             |    done[N]
    #     |      ch1: look                   |    time_limit[N]
    #     |      ch2: interact               |
    #     |      ch3: craft / task inventory |
    #     |    reset[N]  (one-shot)          |
    #     v                                  |
    #   +------------------------------------+---+
    #   |          environment.step()            |
    #   +----------------------------------------+
    #
    # time_limit: why RL needs it separately from done:
    #   done=1, time_limit=0  ->  real terminal (goal/death), bootstrap V=0
    #   done=1, time_limit=1  ->  timeout, bootstrap V at the final pre-reset state
    #
    # render_dirty: RenderDirtyState.VISUALS_INVALIDATED means cached pixels
    #   need refreshing: camera motion, terrain edits, task visuals or reset.
    #   Clean worlds retain their cached voxel frame.
    # All tensors live on GPU (or CPU in exec_mode=0).
    action: torch.Tensor        # [N, ACTION_TENSOR_WIDTH] int32
    reset: torch.Tensor         # [N] int32
    reward: torch.Tensor        # [N] float32
    done: torch.Tensor          # [N] int32
    time_limit: torch.Tensor    # [N] int32
    render_dirty: torch.Tensor  # [N] int32

    # Allocate neutral episode I/O for every world.
    #
    # Inputs start empty, outputs start cleared, and render dirtiness starts
    # dirty so the very first frame is guaranteed to render.
    @classmethod
    def allocate(
        cls,
        *,
        num_worlds: int,
        device: torch.device,
        render_dirty_value: int,
    ) -> "EpisodeState":
        return cls(
            action=torch.zeros((num_worlds, ACTION_TENSOR_WIDTH), dtype=torch.int32, device=device),
            reset=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
            reward=torch.zeros((num_worlds,), dtype=torch.float32, device=device),
            done=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
            time_limit=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
            render_dirty=torch.full((num_worlds,), render_dirty_value, dtype=torch.int32, device=device),
        )

    def to_warp(self):
        return dict(
            action=wp.from_torch(self.action, dtype=wp.int32),
            reset=wp.from_torch(self.reset, dtype=wp.int32),
            reward=wp.from_torch(self.reward, dtype=wp.float32),
            done=wp.from_torch(self.done, dtype=wp.int32),
            time_limit=wp.from_torch(self.time_limit, dtype=wp.int32),
            render_dirty=wp.from_torch(self.render_dirty, dtype=wp.int32),
        )


#
# Per-world player dynamics, inventory, survival state, and debug mirror.
#
# This family is the runtime story of the agent:
#
#   pose + velocity
#         |
#         +-- orientation and jump/grace timers
#         +-- survival/inventory bookkeeping
#         '-- public debug snapshot for tests and viewers
@dataclass(frozen=True)
class PlayerState:
    # Per-world agent dynamics, updated every tick by the movement kernel.
    #
    #   POSITION + VELOCITY
    #
    #       pos[N, 3]   window-local feet position (x, y, z), in blocks
    #       vel[N, 3]   velocity; gravity pulls z down, collision zeroes on impact
    #
    #   ORIENTATION
    #
    #       yaw[N]      horizontal facing (radians). yaw=0 means facing +Y.
    #       pitch[N]    vertical look (radians). Each step clamps it to
    #                   +/-MovementConfig.pitch_max_deg; host pose writes
    #                   clamp to +/-89 deg.
    #
    #           +Y                        looking up (+pitch)
    #            ^                              /
    #            |                             /
    #       -X <-*-> +X              *------> forward
    #            |                             \
    #                                          looking down (-pitch)
    #
    #   GROUND + JUMP TIMERS
    #
    #       on_ground[N]     1 = standing on solid block (can jump)
    #       jump_buffer[N]   "pressed jump early" grace (movement policy)
    #       coyote[N]        "just left ground" grace (movement policy)
    #
    #       timeline:
    #         [...on ground...][leave edge]---coyote grace---[too late]
    #                          [jump pressed]---buffer grace---[too late]
    #         if coyote AND buffer overlap -> jump fires
    #
    #   CONTROL NOISE IDENTITY
    #
    #       noise_identity[N]  caller-owned identity; defaults to the world slot
    #                          and survives engine resets. Batched callers replace
    #                          it when assigning a new logical trajectory and must
    #                          also zero step_count[N]; the stream is keyed by both.
    #
    #   EPISODE BOOKKEEPING
    #
    #       step_count[N]      logical steps this episode; triggers time_limit at max
    #       health/hunger/thirst/energy[N]   universal survival meters
    #       score[N]           universal task score/currency meter
    #
    #   INVENTORY
    #
    #       inventory[N, INVENTORY_SIZE]   count per block type. break adds, place subtracts
    #       selected_block[N]  equipped block type for placement
    #
    #   DEBUG MIRROR
    #
    #       debug[N, PLAYER_DEBUG_WIDTH]  public snapshot of key state, written each step.
    #                     External code reads this for parity/viewer/tests
    #                     without reaching into internal tensors.
    # All tensors live on GPU (or CPU in exec_mode=0).
    command: CommandState           # device command clocks and actuation
    pos: torch.Tensor               # [N, 3] float32
    vel: torch.Tensor               # [N, 3] float32
    yaw: torch.Tensor               # [N] float32
    pitch: torch.Tensor             # [N] float32
    yaw_vel: torch.Tensor           # [N] float32  yaw angular velocity; advanced only under camera inertia
    pitch_vel: torch.Tensor         # [N] float32  pitch angular velocity; advanced only under camera inertia
    move_intent: torch.Tensor       # [N, 2] float32 body-frame (forward, strafe); 0 = discrete action
    health: torch.Tensor            # [N] float32
    hunger: torch.Tensor            # [N] float32
    thirst: torch.Tensor            # [N] float32
    energy: torch.Tensor            # [N] float32
    air: torch.Tensor               # [N] float32
    body_temp: torch.Tensor         # [N] float32
    score: torch.Tensor             # [N] float32
    on_ground: torch.Tensor         # [N] int32
    jump_buffer: torch.Tensor       # [N] float32
    coyote: torch.Tensor            # [N] float32
    fall_distance: torch.Tensor     # [N] float32  blocks fallen since last ground-contact
    contact: torch.Tensor           # [N] int32  ContactFlag bits from this step's collision resolve
    noise_identity: torch.Tensor    # [N] int32  stable identity used to key control noise
    step_count: torch.Tensor        # [N] int32 logical steps; a command advances once
    inventory: torch.Tensor         # [N, INVENTORY_SIZE] int32
    selected_block: torch.Tensor    # [N] int32
    debug: torch.Tensor             # [N, PLAYER_DEBUG_WIDTH] float32

    @classmethod
    def allocate(
        cls,
        *,
        num_worlds: int,
        device: torch.device,
    ) -> "PlayerState":
        return cls(
            command=CommandState.allocate(num_worlds, device),
            pos=torch.zeros((num_worlds, 3), dtype=torch.float32, device=device),
            vel=torch.zeros((num_worlds, 3), dtype=torch.float32, device=device),
            yaw=torch.zeros((num_worlds,), dtype=torch.float32, device=device),
            pitch=torch.zeros((num_worlds,), dtype=torch.float32, device=device),
            yaw_vel=torch.zeros((num_worlds,), dtype=torch.float32, device=device),
            pitch_vel=torch.zeros((num_worlds,), dtype=torch.float32, device=device),
            move_intent=torch.zeros((num_worlds, 2), dtype=torch.float32, device=device),
            health=torch.ones((num_worlds,), dtype=torch.float32, device=device),
            hunger=torch.ones((num_worlds,), dtype=torch.float32, device=device),
            thirst=torch.ones((num_worlds,), dtype=torch.float32, device=device),
            energy=torch.ones((num_worlds,), dtype=torch.float32, device=device),
            air=torch.ones((num_worlds,), dtype=torch.float32, device=device),
            body_temp=torch.full(
                (num_worlds,), PLAYER_START_BODY_TEMP, dtype=torch.float32, device=device
            ),
            score=torch.zeros((num_worlds,), dtype=torch.float32, device=device),
            on_ground=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
            jump_buffer=torch.zeros((num_worlds,), dtype=torch.float32, device=device),
            coyote=torch.zeros((num_worlds,), dtype=torch.float32, device=device),
            fall_distance=torch.zeros((num_worlds,), dtype=torch.float32, device=device),
            contact=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
            noise_identity=torch.arange(num_worlds, dtype=torch.int32, device=device),
            step_count=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
            inventory=torch.zeros((num_worlds, INVENTORY_SIZE), dtype=torch.int32, device=device),
            selected_block=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
            debug=torch.zeros((num_worlds, PLAYER_DEBUG_WIDTH), dtype=torch.float32, device=device),
        )

    def to_warp(self):
        return dict(
            command=self.command.to_warp(),
            pos=wp.from_torch(self.pos, dtype=wp.float32),
            vel=wp.from_torch(self.vel, dtype=wp.float32),
            yaw=wp.from_torch(self.yaw, dtype=wp.float32),
            pitch=wp.from_torch(self.pitch, dtype=wp.float32),
            yaw_vel=wp.from_torch(self.yaw_vel, dtype=wp.float32),
            pitch_vel=wp.from_torch(self.pitch_vel, dtype=wp.float32),
            move_intent=wp.from_torch(self.move_intent, dtype=wp.vec2),
            health=wp.from_torch(self.health, dtype=wp.float32),
            hunger=wp.from_torch(self.hunger, dtype=wp.float32),
            thirst=wp.from_torch(self.thirst, dtype=wp.float32),
            energy=wp.from_torch(self.energy, dtype=wp.float32),
            air=wp.from_torch(self.air, dtype=wp.float32),
            body_temp=wp.from_torch(self.body_temp, dtype=wp.float32),
            score=wp.from_torch(self.score, dtype=wp.float32),
            on_ground=wp.from_torch(self.on_ground, dtype=wp.int32),
            jump_buffer=wp.from_torch(self.jump_buffer, dtype=wp.float32),
            coyote=wp.from_torch(self.coyote, dtype=wp.float32),
            fall_distance=wp.from_torch(self.fall_distance, dtype=wp.float32),
            contact=wp.from_torch(self.contact, dtype=wp.int32),
            noise_identity=wp.from_torch(self.noise_identity, dtype=wp.int32),
            step_count=wp.from_torch(self.step_count, dtype=wp.int32),
            inventory=wp.from_torch(self.inventory, dtype=wp.int32),
            selected_block=wp.from_torch(self.selected_block, dtype=wp.int32),
            player_debug=wp.from_torch(self.debug, dtype=wp.float32),
        )

    @property
    def hp(self) -> torch.Tensor:
        return self.health

    @property
    def food(self) -> torch.Tensor:
        return self.hunger

    @property
    def water(self) -> torch.Tensor:
        return self.thirst


@dataclass(frozen=True)
class MobState:
    pos: torch.Tensor               # [N, MAX_MOBS, 3] float32
    vel: torch.Tensor               # [N, MAX_MOBS, 3] float32
    yaw: torch.Tensor               # [N, MAX_MOBS] float32  current heading
    target_yaw: torch.Tensor        # [N, MAX_MOBS] float32  AI-chosen heading
    alive: torch.Tensor             # [N, MAX_MOBS] int32
    on_ground: torch.Tensor         # [N, MAX_MOBS] int32
    ai_state: torch.Tensor          # [N, MAX_MOBS] int32  (IDLE/WALK/TURN/ATTACK)
    ai_timer: torch.Tensor          # [N, MAX_MOBS] float32 (seconds until next decision)
    species_id: torch.Tensor        # [N, MAX_MOBS] int32
    hp: torch.Tensor                # [N, MAX_MOBS] float32
    attack_timer: torch.Tensor      # [N, MAX_MOBS] float32
    energy: torch.Tensor            # [N, MAX_MOBS] float32
    age: torch.Tensor               # [N, MAX_MOBS] float32
    fuse_timer: torch.Tensor        # [N, MAX_MOBS] float32

    @classmethod
    def allocate(
        cls,
        *,
        num_worlds: int,
        max_mobs: int = MAX_MOBS,
        device: torch.device,
    ) -> "MobState":
        return cls(
            pos=torch.zeros((num_worlds, max_mobs, 3), dtype=torch.float32, device=device),
            vel=torch.zeros((num_worlds, max_mobs, 3), dtype=torch.float32, device=device),
            yaw=torch.zeros((num_worlds, max_mobs), dtype=torch.float32, device=device),
            target_yaw=torch.zeros((num_worlds, max_mobs), dtype=torch.float32, device=device),
            alive=torch.zeros((num_worlds, max_mobs), dtype=torch.int32, device=device),
            on_ground=torch.zeros((num_worlds, max_mobs), dtype=torch.int32, device=device),
            ai_state=torch.zeros((num_worlds, max_mobs), dtype=torch.int32, device=device),
            ai_timer=torch.zeros((num_worlds, max_mobs), dtype=torch.float32, device=device),
            species_id=torch.zeros((num_worlds, max_mobs), dtype=torch.int32, device=device),
            hp=torch.zeros((num_worlds, max_mobs), dtype=torch.float32, device=device),
            attack_timer=torch.zeros((num_worlds, max_mobs), dtype=torch.float32, device=device),
            energy=torch.zeros((num_worlds, max_mobs), dtype=torch.float32, device=device),
            age=torch.zeros((num_worlds, max_mobs), dtype=torch.float32, device=device),
            fuse_timer=torch.zeros((num_worlds, max_mobs), dtype=torch.float32, device=device),
        )

    def to_warp(self):
        return dict(
            pos=wp.from_torch(self.pos, dtype=wp.float32),
            vel=wp.from_torch(self.vel, dtype=wp.float32),
            yaw=wp.from_torch(self.yaw, dtype=wp.float32),
            target_yaw=wp.from_torch(self.target_yaw, dtype=wp.float32),
            alive=wp.from_torch(self.alive, dtype=wp.int32),
            on_ground=wp.from_torch(self.on_ground, dtype=wp.int32),
            ai_state=wp.from_torch(self.ai_state, dtype=wp.int32),
            ai_timer=wp.from_torch(self.ai_timer, dtype=wp.float32),
            species_id=wp.from_torch(self.species_id, dtype=wp.int32),
            hp=wp.from_torch(self.hp, dtype=wp.float32),
            attack_timer=wp.from_torch(self.attack_timer, dtype=wp.float32),
            energy=wp.from_torch(self.energy, dtype=wp.float32),
            age=wp.from_torch(self.age, dtype=wp.float32),
            fuse_timer=wp.from_torch(self.fuse_timer, dtype=wp.float32),
        )


@dataclass(frozen=True)
class ProjectileState:
    """Per-world projectile pool for ranged mob attacks (skeleton arrows).

    Mirrors `MobState`'s SoA + `to_warp()` contract but is a far thinner
    entity: a projectile only needs a position, a velocity, a remaining
    lifetime and the damage it carries.  `spawn_head` is the per-world
    atomic ring cursor advanced by the fire kernel. It selects the next
    slot and overwrites its previous contents when the ring wraps.
    """

    pos: torch.Tensor               # [N, MAX_PROJECTILES, 3] float32
    vel: torch.Tensor               # [N, MAX_PROJECTILES, 3] float32
    alive: torch.Tensor             # [N, MAX_PROJECTILES] int32
    life: torch.Tensor              # [N, MAX_PROJECTILES] float32
    damage: torch.Tensor            # [N, MAX_PROJECTILES] float32 (MC HP units)
    spawn_head: torch.Tensor        # [N] int32 ring cursor

    @classmethod
    def allocate(
        cls,
        *,
        num_worlds: int,
        max_projectiles: int,
        device: torch.device,
    ) -> "ProjectileState":
        return cls(
            pos=torch.zeros((num_worlds, max_projectiles, 3), dtype=torch.float32, device=device),
            vel=torch.zeros((num_worlds, max_projectiles, 3), dtype=torch.float32, device=device),
            alive=torch.zeros((num_worlds, max_projectiles), dtype=torch.int32, device=device),
            life=torch.zeros((num_worlds, max_projectiles), dtype=torch.float32, device=device),
            damage=torch.zeros((num_worlds, max_projectiles), dtype=torch.float32, device=device),
            spawn_head=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
        )

    def to_warp(self):
        return dict(
            pos=wp.from_torch(self.pos, dtype=wp.float32),
            vel=wp.from_torch(self.vel, dtype=wp.float32),
            alive=wp.from_torch(self.alive, dtype=wp.int32),
            life=wp.from_torch(self.life, dtype=wp.float32),
            damage=wp.from_torch(self.damage, dtype=wp.float32),
            spawn_head=wp.from_torch(self.spawn_head, dtype=wp.int32),
        )
