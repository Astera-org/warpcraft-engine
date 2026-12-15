from __future__ import annotations

# The default engine step/reset shell.
#
# Big picture:
#   This file is the simplest general episode loop the engine offers.
#   It wires together movement, interaction, generic done/reward rules, reset,
#   and debug export without adding puzzle-specific behavior.
#
# The state this file cares about:
#   episode tensors        = reward, done, action, render_dirty, reset
#   player runtime         = authoritative per-world agent state
#   storage / sliding      = mutable world state and window placement
#   StepState              = one-frame derived state before writeback
#
# Why this file exists:
#   Most of the interesting mechanics live elsewhere. This file is the glue that
#   enforces their order:
#
#   action + old state
#         |
#         v
#   derive next StepState
#         |
#         v
#   optional interaction
#         |
#         v
#   done/reward rules
#         |
#         v
#   persist + debug + maybe reset
#
#   Keeping that order explicit prevents subtle bugs from partially updated
#   tensors leaking into later decisions in the same frame.
import warp as wp

from .kernel_components import (
    EpisodeState,
    BlockRules,
    MovementParams,
    PlayerState,
    ResetPolicy,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from .constants import REWARD_SURVIVAL
from .contracts import (
    ActionChannel,
    RenderDirtyState,
)
from .debug_kernels import (
    EnvDebugValues,
    build_step_debug_snapshot,
    default_env_debug_values,
    write_player_debug,
    write_reset_player_debug,
)
from .interaction_kernels import (
    perform_block_interaction,
)
from .movement_kernels import (
    apply_standard_episode_rules,
    advance_standard_state,
    persist_step_state,
    step_visuals_invalidated,
)
from .reset_kernels import (
    _reset_prep_for_world,
    _reset_spawn_and_state_for_world,
    reset_common_world,
)
from .runtime_packets import StepState


@wp.func
def begin_standard_step(
    episode: EpisodeState,
    world: int,
) -> None:
    episode.reward[world] = 0.0
    episode.done[world] = 0
    episode.time_limit[world] = 0


# Advance a world's day/night clock by one simulation tick, wrapping at 1.0.
# `day_length_steps` is the host-side day length in ticks (seconds / dt); zero
# freezes the clock.
@wp.func
def advance_day_night_clock(
    time_of_day: wp.array(dtype=wp.float32),
    world: int,
    day_length_steps: int,
) -> None:
    if day_length_steps > 0:
        t = time_of_day[world] + 1.0 / wp.float(day_length_steps)
        if t >= 1.0:
            t = t - 1.0
        time_of_day[world] = t


# A world with a pending reset skips the rest of its step: the reset that
# follows rewrites its state, so simulating it would only waste work.
@wp.func
def episode_reset_requested(episode: EpisodeState, world: int) -> int:
    if episode.reset[world] != 0:
        return 1
    return 0


@wp.func
def advance_standard_mechanics(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    world: int,
) -> StepState:
    state = advance_standard_state(
        storage,
        materials,
        episode,
        player,
        sliding,
        geometry,
        movement,
        world,
    )
    if step_visuals_invalidated(player, sliding, world, state) != 0:
        episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)
    return state


@wp.func
def finalize_step_with_task_debug(
    player: PlayerState,
    sliding: SlidingWindowState,
    world: int,
    state: StepState,
    env_debug: EnvDebugValues,
) -> None:
    persist_step_state(player, world, state)
    write_player_debug(
        player.player_debug,
        world,
        build_step_debug_snapshot(state, player, sliding, world),
        env_debug,
    )


@wp.func
def finalize_step_with_standard_debug(
    player: PlayerState,
    sliding: SlidingWindowState,
    world: int,
    state: StepState,
) -> None:
    finalize_step_with_task_debug(
        player,
        sliding,
        world,
        state,
        default_env_debug_values(),
    )


@wp.func
def finalize_standard_step(
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    world: int,
    state: StepState,
    max_episode_steps: int,
    survival_reward: float = REWARD_SURVIVAL,
) -> None:
    apply_standard_episode_rules(
        episode.reward,
        episode.done,
        episode.time_limit,
        world,
        state.pos_z,
        state.step_count,
        max_episode_steps,
        survival_reward,
    )
    finalize_step_with_standard_debug(
        player,
        sliding,
        world,
        state,
    )


@wp.kernel(enable_backward=False)
def step_basic_world_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    allows_interaction: int,
    max_episode_steps: int,
):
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
    if allows_interaction != 0:
        interact = episode.action[world, int(ActionChannel.INTERACT)]
        interaction = perform_block_interaction(
            storage,
            materials,
            player,
            sliding,
            geometry,
            movement,
            world,
            interact,
            state,
            -1,
        )
        if interaction.dirty != 0:
            episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)

    finalize_standard_step(
        episode,
        player,
        sliding,
        world,
        state,
        max_episode_steps,
    )


@wp.kernel
def maybe_reset_basic_world_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    reset_policy: ResetPolicy,
):
    world = wp.tid()

    should_reset = wp.int32(0)
    if episode.reset[world] != 0:
        should_reset = 1
    elif reset_policy.auto_reset_enabled == 0 or episode.done[world] == 0:
        return

    spawn = reset_common_world(
        storage,
        materials,
        episode,
        player,
        sliding,
        geometry,
        reset_policy,
        world,
        should_reset,
    )
    write_reset_player_debug(
        player.player_debug,
        world,
        spawn,
        player.yaw[world],
        sliding.window_origin_x[world],
        sliding.window_origin_y[world],
    )


@wp.kernel
def maybe_reset_prep_kernel(
    storage: WorldStorage,
    episode: EpisodeState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    reset_policy: ResetPolicy,
):
    world = wp.tid()
    if episode.reset[world] != 0:
        pass
    elif reset_policy.auto_reset_enabled == 0 or episode.done[world] == 0:
        return
    _reset_prep_for_world(storage, sliding, geometry, reset_policy, world)


@wp.kernel
def maybe_reset_finalize_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    reset_policy: ResetPolicy,
):
    world = wp.tid()
    should_reset = wp.int32(0)
    if episode.reset[world] != 0:
        should_reset = 1
    elif reset_policy.auto_reset_enabled == 0 or episode.done[world] == 0:
        return
    spawn = _reset_spawn_and_state_for_world(
        storage, materials, episode, player, sliding, geometry,
        reset_policy, world, should_reset,
    )
    write_reset_player_debug(
        player.player_debug,
        world,
        spawn,
        player.yaw[world],
        sliding.window_origin_x[world],
        sliding.window_origin_y[world],
    )
