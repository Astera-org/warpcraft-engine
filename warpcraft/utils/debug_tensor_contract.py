#!/usr/bin/env python3
from __future__ import annotations

# Debug tensor decoder.
#
# File map:
#   raw debug tensor row -> PlayerDebugSnapshot
#   raw render-dirty scalar -> visual invalidation hint enum
#
# This keeps scripts from hard-coding numeric debug column indices.
from dataclasses import dataclass

from warpcraft.engine.contracts import PlayerDebugField, RenderDirtyState


PLAYER_DEBUG_WIDTH = int(PlayerDebugField.NUM_FIELDS)


@dataclass(frozen=True)
class PlayerDebugSnapshot:
    
    # This is the friendly Python-side view of one packed debug row.
    #
    # The engine stores debug data as a flat numeric tensor for efficiency.
    # This dataclass turns that flat row back into named fields so scripts and
    # tests can talk about:
    #
    #   pos_x
    #   yaw
    #   on_ground
    #
    # instead of hard-coded column numbers.
    pos_x: float
    pos_y: float
    pos_z: float
    vel_x: float
    vel_y: float
    vel_z: float
    yaw: float
    pitch: float
    health: float
    hunger: float
    thirst: float
    energy: float
    air: float
    score: float
    on_ground: bool
    step_count: int
    window_origin_x: int
    window_origin_y: int
    total_faces: int
    total_face_entities: int
    task_debug_0: int
    task_debug_1: int
    task_debug_2: int
    task_debug_3: int

    @property
    def memory_maze_size(self) -> int:
        return self.task_debug_0

    @property
    def hp(self) -> float:
        return self.health

    @property
    def food(self) -> float:
        return self.hunger

    @property
    def water(self) -> float:
        return self.thirst

    @property
    def memory_maze_current_target(self) -> int:
        return self.task_debug_1

    @property
    def memory_maze_targets_obtained(self) -> int:
        return self.task_debug_2

    @property
    def memory_maze_layout_seed(self) -> int:
        return self.task_debug_3


def read_player_debug_row(player_debug_tensor, world_idx: int) -> PlayerDebugSnapshot:
    
    # The debug tensor is a packed row of scalar columns. This helper is the
    # decoder that maps:
    #
    #   tensor row + column enum
    #       -> named Python dataclass
    #
    # That makes debug consumers readable and less error-prone.
    row = player_debug_tensor[world_idx]
    return PlayerDebugSnapshot(
        pos_x=float(row[PlayerDebugField.POS_X].item()),
        pos_y=float(row[PlayerDebugField.POS_Y].item()),
        pos_z=float(row[PlayerDebugField.POS_Z].item()),
        vel_x=float(row[PlayerDebugField.VEL_X].item()),
        vel_y=float(row[PlayerDebugField.VEL_Y].item()),
        vel_z=float(row[PlayerDebugField.VEL_Z].item()),
        yaw=float(row[PlayerDebugField.YAW].item()),
        pitch=float(row[PlayerDebugField.PITCH].item()),
        health=float(row[PlayerDebugField.HEALTH].item()),
        hunger=float(row[PlayerDebugField.HUNGER].item()),
        thirst=float(row[PlayerDebugField.THIRST].item()),
        energy=float(row[PlayerDebugField.ENERGY].item()),
        air=float(row[PlayerDebugField.AIR].item()),
        score=float(row[PlayerDebugField.SCORE].item()),
        on_ground=bool(int(row[PlayerDebugField.ON_GROUND].item())),
        step_count=int(row[PlayerDebugField.STEP_COUNT].item()),
        window_origin_x=int(row[PlayerDebugField.WORLD_ORIGIN_X].item()),
        window_origin_y=int(row[PlayerDebugField.WORLD_ORIGIN_Y].item()),
        total_faces=int(row[PlayerDebugField.TOTAL_FACES].item()),
        total_face_entities=int(row[PlayerDebugField.TOTAL_FACE_ENTITIES].item()),
        task_debug_0=int(row[PlayerDebugField.TASK_DEBUG_0].item()),
        task_debug_1=int(row[PlayerDebugField.TASK_DEBUG_1].item()),
        task_debug_2=int(row[PlayerDebugField.TASK_DEBUG_2].item()),
        task_debug_3=int(row[PlayerDebugField.TASK_DEBUG_3].item()),
    )


def read_render_dirty_state(render_dirty_tensor, world_idx: int) -> RenderDirtyState:
    
    # `render_dirty` is stored in the tensor as a raw integer code.
    # This helper rewraps that integer as the `RenderDirtyState` enum so callers
    # can use descriptive names instead of magic numbers.
    #
    # Current contract:
    # this is a write-side visual invalidation hint, not a selective-render
    # mask the renderer consumes.
    return RenderDirtyState(int(render_dirty_tensor[world_idx].item()))
