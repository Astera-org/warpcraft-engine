from __future__ import annotations

# Memory-maze's env-specific step and render additions.
#
# Big picture:
#   The engine already knows how to move the player, handle collisions, and
#   maintain the shared episode tensors. Memory-maze adds only the pieces that
#   make this env unique:
#   1. collect the currently active target when the player gets close enough
#   2. pick a new random target (different from the one just collected)
#   3. draw a colored border that reminds the policy which target is active
#
# Lecture outline:
#   standard engine mechanics
#         |
#         v
#   target proximity check + reward
#         |
#         v
#   random next-target selection
#         |
#         v
#   optional render border overlay
import warp as wp

from warpcraft.engine.contracts import RenderDirtyState
from warpcraft.engine.kernel_components import (
    EpisodeState,
    BlockRules,
    MovementParams,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from warpcraft.engine.debug_kernels import (
    make_env_debug_values,
)
from warpcraft.engine.runtime_kernels import (
    advance_standard_mechanics,
    episode_reset_requested,
    begin_standard_step,
    finalize_step_with_task_debug,
)


@wp.struct
class MemoryMazeComponent:
    # Compact packet of the memory-maze state the step kernel needs each frame.
    target_pos: wp.array3d(dtype=wp.float32)
    current_target: wp.array(dtype=wp.int32)
    targets_obtained: wp.array(dtype=wp.int32)
    layout_seed: wp.array(dtype=wp.int32)
    n_targets: int
    target_proximity_sq: float
    maze_size: int


def make_memory_maze_component(
    *,
    target_pos,
    current_target,
    targets_obtained,
    layout_seed,
    n_targets: int,
    target_proximity_sq: float,
    maze_size: int,
) -> MemoryMazeComponent:
    # Package the live memory-maze tensors into the one packet the step kernel reads.
    #
    # The kernel only needs the active target state and target positions.
    # Packing them once here keeps the actual kernel signature short enough to read.
    component = MemoryMazeComponent()
    component.target_pos = target_pos
    component.current_target = current_target
    component.targets_obtained = targets_obtained
    component.layout_seed = layout_seed
    component.n_targets = int(n_targets)
    component.target_proximity_sq = float(target_proximity_sq)
    component.maze_size = int(maze_size)
    return component


@wp.kernel(enable_backward=False)
def step_memory_maze_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    maze: MemoryMazeComponent,
    max_episode_steps: int,
):
    # Run one full memory-maze step on top of standard engine mechanics.
    #
    # The engine-owned part already handled movement, collisions, and generic
    # episode bookkeeping. This kernel only layers on the env-specific rule:
    # when the player reaches the currently active target, pay reward and pick
    # a random different target.
    world = wp.tid()

    begin_standard_step(episode, world)
    if episode_reset_requested(episode, world) != 0:
        return

    state = advance_standard_mechanics(
        storage,
        materials,
        episode,
        player,
        sliding,
        geometry,
        movement,
        world,
    )

    # Collect the active target when the player is close enough, then pick a
    # new random target that is different from the one just collected.
    active_target = maze.current_target[world]
    if active_target >= 0 and active_target < maze.n_targets:
        dx = state.pos_x - maze.target_pos[world, active_target, 0]
        dy = state.pos_y - maze.target_pos[world, active_target, 1]
        if dx * dx + dy * dy <= maze.target_proximity_sq:
            episode.reward[world] = 1.0
            maze.targets_obtained[world] = maze.targets_obtained[world] + 1
            if maze.n_targets > 1:
                rng = wp.rand_init(maze.layout_seed[world] + state.step_count * wp.int32(83492791))
                offset = wp.int32(wp.randf(rng) * wp.float(maze.n_targets - 1)) + wp.int32(1)
                maze.current_target[world] = (active_target + offset) % maze.n_targets
                # The new target's colour is drawn into the frame, so the
                # world must render again even if nothing else moved.
                episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)
    # max_episode_steps = 0 means no limit (it used to end every episode on
    # its first step).
    if max_episode_steps > 0 and state.step_count >= max_episode_steps:
        episode.done[world] = 1
        episode.time_limit[world] = 1
    finalize_step_with_task_debug(
        player,
        sliding,
        world,
        state,
        make_env_debug_values(
            wp.float(maze.maze_size),
            wp.float(maze.current_target[world]),
            wp.float(maze.targets_obtained[world]),
            wp.float(maze.layout_seed[world]),
        ),
    )


@wp.kernel
def draw_memory_maze_target_border_kernel(
    current_target: wp.array(dtype=wp.int32),
    target_border_rgb: wp.array2d(dtype=wp.uint8),
    rgba: wp.array4d(dtype=wp.uint8),
    render_width: int,
    render_height: int,
    border_width: int,
):
    # Draw the active-target border for every rendered world in the batch.
    #
    # This is the simple full-batch path used when every world in the render
    # batch needs the border overlay refreshed.
    world, py, px = wp.tid()
    draw_memory_maze_target_border_pixel(
        world,
        py,
        px,
        current_target,
        target_border_rgb,
        rgba,
        render_width,
        render_height,
        border_width,
    )


@wp.kernel
def draw_memory_maze_target_border_for_worlds_kernel(
    world_indices: wp.array(dtype=wp.int32),
    current_target: wp.array(dtype=wp.int32),
    target_border_rgb: wp.array2d(dtype=wp.uint8),
    rgba: wp.array4d(dtype=wp.uint8),
    render_width: int,
    render_height: int,
    border_width: int,
):
    # Draw the active-target border only for the selected subset of worlds.
    #
    # Rendering often wants to rerender only a subset of worlds. This kernel
    # keeps the border overlay consistent with that selective render path:
    # a player render passes one slot per world, -1 for a world it skipped,
    # whose cached frame keeps the border it was drawn with.
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return
    draw_memory_maze_target_border_pixel(
        world,
        py,
        px,
        current_target,
        target_border_rgb,
        rgba,
        render_width,
        render_height,
        border_width,
    )


@wp.func
def draw_memory_maze_target_border_pixel(
    world: int,
    py: int,
    px: int,
    current_target: wp.array(dtype=wp.int32),
    target_border_rgb: wp.array2d(dtype=wp.uint8),
    rgba: wp.array4d(dtype=wp.uint8),
    render_width: int,
    render_height: int,
    border_width: int,
):
    # Paint the image frame with the active target color while leaving the center clear.
    #
    # The border is the env's lightweight HUD: it reminds the policy which
    # target is active without covering the actual 3D world view in the middle
    # of the frame.
    if border_width <= 0:
        return
    if (
        px >= border_width
        and px < render_width - border_width
        and py >= border_width
        and py < render_height - border_width
    ):
        return

    target_index = current_target[world]
    if target_index < 0:
        return
    rgba[world, py, px, 0] = target_border_rgb[target_index, 0]
    rgba[world, py, px, 1] = target_border_rgb[target_index, 1]
    rgba[world, py, px, 2] = target_border_rgb[target_index, 2]
    rgba[world, py, px, 3] = wp.uint8(255)

__all__ = [
    "draw_memory_maze_target_border_kernel",
    "step_memory_maze_kernel",
]
