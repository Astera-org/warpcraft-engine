# Author immutable movement, interaction and starting-inventory policies.
# Runtime kernels consume device-friendly packets built from these records.

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from .constants import (
    CAMERA_PITCH_MAX,
    COYOTE_TIME,
    GRAVITY,
    JUMP_BUFFER_TIME,
    JUMP_SPEED,
    LOOK_DELTA_DEG,
    MAX_EPISODE_STEPS,
    MAX_INTERACT_DISTANCE,
    PLAYER_EYE_HEIGHT,
    PLAYER_HEIGHT,
    PLAYER_HALF_WIDTH,
    PLAYER_SPEED,
)


@dataclass(frozen=True)
class MovementConfig:
    player_half_width: float = PLAYER_HALF_WIDTH
    player_height: float = PLAYER_HEIGHT
    eye_height: float = PLAYER_EYE_HEIGHT
    move_speed: float = PLAYER_SPEED
    swim_speed: float = PLAYER_SPEED * 0.5
    lava_speed: float = PLAYER_SPEED * 0.12
    sprint_speed_multiplier: float = 1.6
    jump_speed: float = JUMP_SPEED
    gravity: float = GRAVITY
    water_swim_up_speed: float = 0.0
    climb_speed: float = 0.0
    climbable_grab_margin: float = 0.0
    jump_buffer_time: float = JUMP_BUFFER_TIME
    coyote_time: float = COYOTE_TIME
    look_delta_deg: float = LOOK_DELTA_DEG
    pitch_look_delta_deg: float | None = None
    pitch_max_deg: float = CAMERA_PITCH_MAX
    allow_pitch: bool = True
    fixed_pitch_deg: float = 0.0
    allow_backward: bool = True
    allow_strafe: bool = True
    allow_jump: bool = True
    fall_damage_hp_scale: float = 1.0
    max_interact_distance: float = MAX_INTERACT_DISTANCE
    auto_step_height: float = 0.0
    camera_fov_deg: float = 70.0
    camera_forward_offset: float = 0.0
    # ==== Control modes ====
    move_inertia_enabled: bool = False
    move_inertia_retain: float = 0.0
    camera_inertia_enabled: bool = False
    camera_inertia_retain: float = 0.0
    move_noise_enabled: bool = False
    move_noise_min: float = 1.0
    move_noise_max: float = 1.0
    camera_noise_enabled: bool = False
    camera_noise_min: float = 1.0
    camera_noise_max: float = 1.0
    noise_seed: int = 0
    # ==== Collision protocol ====
    # False = legacy resolve: a blocked axis cancels that axis's whole move and
    # a long move can pass through a thin wall. True = swept resolve: each axis
    # tests the path and travels until contact. Trajectories differ, so this is
    # a recorded protocol choice, not a silent upgrade.
    swept_collision: bool = False
    # False = landing and auto-step stand the body only on a nodebox whose own
    # xy extent reaches its footprint, and the step search scans every level a
    # step's top can sit in. True = the rule before warpcraft 0.2.0's audit
    # fix: a solid cell in the foot layer that the footprint meets supports
    # the body at its nodebox's top even where that nodebox (a post, a plate,
    # an inset chair) does not reach the body, so a body beside it is lifted
    # onto it. For benchmarks whose recorded trajectories used that rule.
    nodebox_support_by_cell: bool = False


@dataclass(frozen=True)
class StartingInventory:
    selected_block: int = 0
    selected_count: int = 0


class LightingMode(IntEnum):
    """Immutable lighting specialization selected when an env is built."""

    LIT = 0
    UNLIT = 1


@dataclass(frozen=True)
class SourceRenderContinuationPolicy:
    enabled: bool = False
    continue_on_xy_boundary_exit_only: bool = True
    far_render_max_distance: int = 0


__all__ = [
    "MAX_EPISODE_STEPS",
    "MovementConfig",
    "LightingMode",
    "SourceRenderContinuationPolicy",
    "StartingInventory",
]
