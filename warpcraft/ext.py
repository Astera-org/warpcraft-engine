from __future__ import annotations

# Supported Warp-side contracts for research systems.
#
# Extensions operate on the same typed packets as the engine. This module
# declares the kernel helpers and packet builders that callers may depend on;
# it adds no alternative storage or execution path. Import it when defining
# Warp kernels. World authoring without Warp belongs to warpcraft.api.
from .engine.collision_geometry import sweep_aabb_free_distance
from .engine.constants import SIMULATION_DT
from .engine.contracts import ContactFlag, PlayerDebugField, RenderDirtyState
from .engine.grid_access import get_block_by_window_coords
from .engine.grid_types import GridShape, WindowVoxelView, grid_shape, window_voxel_view, make_grid_shape, make_window_voxel_view
from .engine.kernel_components import (
    BlockRules, CameraBasis, FrameTargets, EpisodeState, MovementParams, PlayerState, SlidingWindowState,
    WorldLayout, WorldStorage, make_block_rules, make_episode_state,
    make_movement_params, make_player_state, make_sliding_window_state, make_camera_basis, make_frame_targets,
    make_world_layout, make_world_storage,
)
from .engine.player_pose_kernels import read_player_global_pos, write_player_global_pose
from .engine.runtime_packets import StepState, StandardStepInputs, build_standard_step_inputs
from .engine.movement_kernels import NOISE_CHANNEL_CAMERA, NOISE_CHANNEL_MOVE, apply_planar_velocity, control_noise_factor, initialize_step_state, resolve_movement_collisions
from .engine.render_kernels import compute_camera_ray_direction
from .engine.system_list import System, SystemPhase

__all__ = [
    "NOISE_CHANNEL_CAMERA", "NOISE_CHANNEL_MOVE", "apply_planar_velocity",
    "CameraBasis", "FrameTargets", "SIMULATION_DT", "StepState", "grid_shape", "window_voxel_view",
    "make_camera_basis", "make_frame_targets", "control_noise_factor", "initialize_step_state",
    "resolve_movement_collisions", "compute_camera_ray_direction",
    "BlockRules", "ContactFlag", "EpisodeState", "GridShape", "MovementParams",
    "PlayerDebugField", "PlayerState", "RenderDirtyState", "SlidingWindowState",
    "StandardStepInputs", "System", "SystemPhase", "WindowVoxelView", "WorldLayout",
    "WorldStorage", "build_standard_step_inputs", "get_block_by_window_coords",
    "make_block_rules", "make_episode_state", "make_grid_shape", "make_movement_params",
    "make_player_state", "make_sliding_window_state", "make_window_voxel_view",
    "make_world_layout", "make_world_storage", "read_player_global_pos",
    "sweep_aabb_free_distance", "write_player_global_pose",
]
