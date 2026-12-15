from __future__ import annotations

# Engine-agnostic FPV RL wrapper + JAX bridge + back-compat re-exports.
#
# Per-env adapters (state builders, reward functions, action tables,
# custom subclasses, `make_*_env` factories) live next to each env in
# `warpcraft/env/<name>/rl.py`.  This module hosts only:
#
#   * `FPVEnvConfig`            — shared Genesis-style FPV defaults
#   * `WarpCraftFPVEnv`         — base wrapper every env subclasses
#   * `_fpv_default_state_builder` — default state composition (vel +
#                                    sin/cos yaw + last actions)
#   * `_default_env_reward`     — passthrough reward (env.reward → reward)
#   * JAX bridges via `wp.from_torch` / `wp.from_jax`
#
# Backward-compatible re-exports at the bottom keep existing imports
# (`from warpcraft.train.envs import make_diamond_env, DiamondEnvConfig, …`)
# working.
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Callable

import torch

from warpcraft.engine.contracts import ActionChannel, LocomotionAction, LookAction
from .step_transition import StepTransition, finalize_step

if TYPE_CHECKING:
    # Type checkers read the lazy exports through these imports; at run
    # time __getattr__ below imports each module on first use.
    from warpcraft.env.diamond.rl import (
        DIAMOND_ACTIONS,
        DIAMOND_NUM_ACTIONS,
        DIAMOND_PITCH_MAX_DEG,
        DIAMOND_STICKY_JUMP_LENGTH,
        DiamondEnvConfig,
        WarpCraftDiamondEnv,
        _diamond_curriculum_done_mask,
        _diamond_workstation_done_mask,
        make_diamond_env,
    )
    from warpcraft.env.escape_room.rl import make_escape_room_env
    from warpcraft.env.globo.rl import (
        GLOBO_ACTIONS,
        GLOBO_CHANNEL_SIZES,
        GLOBO_LOOK_DELTA_DEG,
        GLOBO_NUM_ACTIONS,
        GloboEnvConfig,
        WarpCraftGloboEnv,
        make_globo_env,
    )
    from warpcraft.env.legacy_escape_room.rl import make_legacy_escape_room_env
    from warpcraft.env.many_rooms.rl import make_many_rooms_env
    from warpcraft.env.memory_maze.rl import make_memory_maze_env
    from warpcraft.env.new_memory_maze.rl import make_new_memory_maze_env
    from warpcraft.train.observation_manifest import ObservationManifest


def _torch_to_jax_via_warp(tensor: torch.Tensor):
    import warp as wp

    wp.init()
    return wp.to_jax(wp.from_torch(tensor))


def _jax_to_torch_via_warp(array):
    import warp as wp

    wp.init()
    return wp.to_torch(wp.from_jax(array))


def _obs_packet_to_jax(obs: dict[str, torch.Tensor]) -> dict[str, object]:
    return {name: _torch_to_jax_via_warp(tensor) for name, tensor in obs.items()}


def _extras_to_jax(extras: dict[str, object]) -> dict[str, object]:
    converted: dict[str, object] = {}
    for name, value in extras.items():
        if isinstance(value, torch.Tensor):
            converted[name] = _torch_to_jax_via_warp(value)
        elif name == "timeout_bootstrap_obs" and isinstance(value, dict):
            converted[name] = _obs_packet_to_jax(value)
        else:
            converted[name] = value
    return converted


@dataclass(frozen=True)
class FPVEnvConfig:
    # Observation and reward contract copied from Genesis escape-fpv.
    cam_res: tuple[int, int] = (32, 32)
    vel_scale: float = 1.0 / 5.0
    action_history_len: int = 20
    action_threshold: float = 0.25
    max_episode_length: int = 500
    reward_scales: dict[str, float] = field(
        default_factory=lambda: {
            "door_opened": 1.0,
            "escape": 500.0,
            "action_rate": -0.05,
            "energy": -0.01,
            "alive": -0.01,
        }
    )


class WarpCraftFPVEnv:
    # Batched RL-facing adapter around one env-owned world object.
    def __init__(
        self,
        env_factory: "Callable[..., object] | object",
        *,
        num_envs: int,
        exec_mode: int = 0,
        env_cfg: FPVEnvConfig,
        reward_fn: Callable[["WarpCraftFPVEnv"], tuple[torch.Tensor, dict[str, torch.Tensor]]],
        reward_component_names: tuple[str, ...],
        environment_kwargs: dict[str, object] | None = None,
        observation_manifest: "ObservationManifest | None" = None,
    ) -> None:
        from .observation_manifest import ObservationManifest

        # Config values may be reused by factories; each adapter owns its
        # mutable reward scales so tuning one environment cannot affect another.
        self.cfg = replace(env_cfg, reward_scales=dict(env_cfg.reward_scales))
        self.num_envs = int(num_envs)
        self.reward_fn = reward_fn
        self.observation_manifest = (
            observation_manifest
            if observation_manifest is not None
            else ObservationManifest(state_builder=_fpv_default_state_builder)
        )
        if callable(env_factory):
            self.environment = env_factory(
                num_worlds=self.num_envs,
                auto_reset=False,
                exec_mode=int(exec_mode),
                render_width=self.cfg.cam_res[0],
                render_height=self.cfg.cam_res[1],
                max_episode_steps=self.cfg.max_episode_length,
                **(environment_kwargs or {}),
            )
        else:
            self.environment = env_factory
        self.device = self.environment.torch_device
        self.actions = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.action_history = torch.zeros(
            (self.num_envs, self.cfg.action_history_len, 2),
            dtype=torch.float32,
            device=self.device,
        )
        self.episode_sums = {
            name: torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
            for name in reward_component_names
        }

    def reset(self) -> dict[str, torch.Tensor]:
        # Force a reset of every world and return the freshly rendered Genesis-
        # style observation packet.
        world_indices = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._reset_worlds(world_indices)
        self.actions.zero_()
        self.last_actions.zero_()
        self.action_history.zero_()
        for name in self.episode_sums:
            self.episode_sums[name].zero_()
        self.environment.render(force=True)
        return self._build_obs()

    def reset_jax(self) -> dict[str, object]:
        # JAX clients get the same live observation tensors through Warp's
        # zero-copy bridge instead of staging through NumPy.
        return _obs_packet_to_jax(self.reset())

    def step(self, actions: torch.Tensor):
        # Mirror Genesis BaseEnv.step():
        #
        #   clip actions
        #   update action history
        #   step environment
        #   compute reward components
        #   reset terminal worlds immediately
        #   render and return post-reset observations
        # as_tensor returns the caller's own tensor when dtype and device
        # already match, so the clamp must not be in place: it rewrote the
        # actions a policy had sampled (and computes log-probs from).
        actions_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        self.actions.copy_(actions_t.clamp(-1.0, 1.0))
        self._update_action_history(self.actions)
        self._write_engine_actions(self.actions)

        pre_step = self._capture_pre_step()
        self.environment.step()
        reward, reward_components = self.reward_fn(self)
        done = self.environment.episode.done.to(torch.bool).clone()
        time_outs = self.environment.episode.time_limit.to(torch.float32).clone()

        transition = StepTransition(reward, done, time_outs, {})
        return finalize_step(self, transition, reward_components, pre_step)

    def step_jax(self, actions):
        # Keep the engine logic in the Torch/world path, then expose the
        # resulting tensors to JAX through Warp without host copies.
        obs, reward, done, extras = self.step(_jax_to_torch_via_warp(actions))
        return (
            _obs_packet_to_jax(obs),
            _torch_to_jax_via_warp(reward),
            _torch_to_jax_via_warp(done),
            _extras_to_jax(extras),
        )

    @staticmethod
    def _clone_obs_packet(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Timeout bootstrapping needs the final pre-reset observation to stay
        # stable even after the selected worlds are reset and rerendered.
        return {name: tensor.clone() for name, tensor in obs.items()}

    def close(self) -> None:
        self.environment.close()

    def summarize_rollout(self, rollout: dict) -> dict[str, float]:
        # Per-env diagnostic summary for the training log line. Base class
        # returns nothing; concrete wrappers override to aggregate their
        # own `debug_*` tensors emitted through step()'s extras dict.
        # This is the contract the trainer calls against — it never
        # knows which env produced which fields.
        return {}

    def _build_obs(self) -> dict[str, torch.Tensor]:
        rgba = self.environment.frame.rgba[..., :3].permute(0, 3, 1, 2).contiguous().to(torch.float32) / 255.0
        manifest = self.observation_manifest
        obs: dict[str, torch.Tensor] = {
            "image": rgba,
            "state": manifest.state_builder(self),
        }
        for name, builder in manifest.extras_builders.items():
            obs[name] = builder(self)
        obs["action_history"] = self.action_history.reshape(self.num_envs, -1)
        return obs

    def _capture_pre_step(self) -> dict[str, object]:
        return self.observation_manifest.pre_step_capturer(self)

    def _build_step_telemetry(self, pre_step: dict[str, object]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for name, builder in self.observation_manifest.step_telemetry_builders.items():
            out[name] = builder(self, pre_step)
        return out

    def _terminal_extras(self, world_indices: torch.Tensor) -> dict[str, object]:
        return {}

    def _discrete_action_codes(self, actions: torch.Tensor, action_table: torch.Tensor, env_name: str) -> torch.Tensor:
        # Discrete-action adapters (Diamond, Globo) pass one action index per
        # world, shaped [N] or [N, 1]. Indices clamp to the table, whose rows
        # are the engine action vectors for each discrete action.
        flat = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        if flat.dim() == 2 and flat.shape[-1] == 1:
            flat = flat.squeeze(-1)
        if flat.shape != (self.num_envs,):
            raise ValueError(
                f"{env_name} actions must have shape ({self.num_envs},) or "
                f"({self.num_envs}, 1), got {tuple(flat.shape)}"
            )
        # Out of place: flat may be the caller's own tensor (see step).
        return action_table[flat.clamp(0, action_table.shape[0] - 1)]

    def _update_action_history(self, actions: torch.Tensor) -> None:
        # Same ring-buffer rule Genesis uses: shift left, append the newest
        # continuous (forward, turn) action pair.
        if self.cfg.action_history_len <= 0:
            return
        self.action_history[:, :-1] = self.action_history[:, 1:].clone()
        self.action_history[:, -1] = actions

    def _write_engine_actions(self, actions: torch.Tensor) -> None:
        # Convert the Genesis continuous 2D control into the engine's discrete
        # locomotion/look channels.
        action_tensor = self.environment.episode.action
        action_tensor.zero_()

        forward = actions[:, 0]
        turn = actions[:, 1]
        locomotion = torch.zeros((self.num_envs,), dtype=torch.int32, device=self.device)
        look = torch.zeros((self.num_envs,), dtype=torch.int32, device=self.device)

        locomotion = torch.where(
            forward > self.cfg.action_threshold,
            torch.full_like(locomotion, int(LocomotionAction.FORWARD)),
            locomotion,
        )
        locomotion = torch.where(
            forward < -self.cfg.action_threshold,
            torch.full_like(locomotion, int(LocomotionAction.BACKWARD)),
            locomotion,
        )
        look = torch.where(
            turn > self.cfg.action_threshold,
            torch.full_like(look, int(LookAction.LOOK_RIGHT)),
            look,
        )
        look = torch.where(
            turn < -self.cfg.action_threshold,
            torch.full_like(look, int(LookAction.LOOK_LEFT)),
            look,
        )

        action_tensor[:, ActionChannel.LOCOMOTION] = locomotion
        action_tensor[:, ActionChannel.LOOK] = look

    def _legacy_escaped_this_step(self) -> torch.Tensor:
        # Escape is the only successful terminal in the legacy room. Timeouts do
        # not count as escape even though they also set `done`.
        done = self.environment.episode.done.to(torch.bool)
        time_limit = self.environment.episode.time_limit.to(torch.bool)
        pos_x = self.environment.player.pos[:, 0]
        return (done & ~time_limit & (pos_x <= float(self.environment.world_metadata["escape_x"]))).to(torch.float32)

    def _reset_worlds(self, world_indices: torch.Tensor) -> None:
        if int(world_indices.numel()) == 0:
            return
        self.environment.reset(world_indices)


def _fpv_default_state_builder(wrapper: WarpCraftFPVEnv) -> torch.Tensor:
    # Genesis-style FPV state: planar velocity + yaw sin/cos + last actions.
    yaw = wrapper.environment.player.yaw.to(torch.float32)
    return torch.cat(
        [
            wrapper.environment.player.vel[:, :2].to(torch.float32) * float(wrapper.cfg.vel_scale),
            torch.sin(yaw).unsqueeze(1),
            torch.cos(yaw).unsqueeze(1),
            wrapper.last_actions,
        ],
        dim=1,
    )


def _default_env_reward(env: WarpCraftFPVEnv) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    reward = env.environment.episode.reward.to(torch.float32).clone()
    return reward, {"reward": reward}


# Resolve adapters lazily so importing an environment-owned RL adapter first
# never loops back through partially initialized re-exports here.
_ADAPTER_EXPORTS = {
    'DIAMOND_ACTIONS': 'warpcraft.env.diamond.rl',
    'DIAMOND_NUM_ACTIONS': 'warpcraft.env.diamond.rl',
    'DIAMOND_PITCH_MAX_DEG': 'warpcraft.env.diamond.rl',
    'DIAMOND_STICKY_JUMP_LENGTH': 'warpcraft.env.diamond.rl',
    'DiamondEnvConfig': 'warpcraft.env.diamond.rl',
    'WarpCraftDiamondEnv': 'warpcraft.env.diamond.rl',
    '_diamond_curriculum_done_mask': 'warpcraft.env.diamond.rl',
    '_diamond_workstation_done_mask': 'warpcraft.env.diamond.rl',
    'make_diamond_env': 'warpcraft.env.diamond.rl',
    'make_escape_room_env': 'warpcraft.env.escape_room.rl',
    'GLOBO_ACTIONS': 'warpcraft.env.globo.rl',
    'GLOBO_CHANNEL_SIZES': 'warpcraft.env.globo.rl',
    'GLOBO_LOOK_DELTA_DEG': 'warpcraft.env.globo.rl',
    'GLOBO_NUM_ACTIONS': 'warpcraft.env.globo.rl',
    'GloboEnvConfig': 'warpcraft.env.globo.rl',
    'WarpCraftGloboEnv': 'warpcraft.env.globo.rl',
    'make_globo_env': 'warpcraft.env.globo.rl',
    'make_legacy_escape_room_env': 'warpcraft.env.legacy_escape_room.rl',
    'make_many_rooms_env': 'warpcraft.env.many_rooms.rl',
    'make_memory_maze_env': 'warpcraft.env.memory_maze.rl',
    'make_new_memory_maze_env': 'warpcraft.env.new_memory_maze.rl',
}

def __getattr__(name):
    import importlib
    if name not in _ADAPTER_EXPORTS:
        raise AttributeError(name)
    value = getattr(importlib.import_module(_ADAPTER_EXPORTS[name]), name)
    globals()[name] = value
    return value


__all__ = [
    "DIAMOND_ACTIONS",
    "DIAMOND_NUM_ACTIONS",
    "DIAMOND_PITCH_MAX_DEG",
    "DIAMOND_STICKY_JUMP_LENGTH",
    "DiamondEnvConfig",
    "FPVEnvConfig",
    "GLOBO_ACTIONS",
    "GLOBO_CHANNEL_SIZES",
    "GLOBO_LOOK_DELTA_DEG",
    "GLOBO_NUM_ACTIONS",
    "GloboEnvConfig",
    "WarpCraftDiamondEnv",
    "WarpCraftFPVEnv",
    "WarpCraftGloboEnv",
    "_diamond_curriculum_done_mask",
    "_diamond_workstation_done_mask",
    "make_diamond_env",
    "make_escape_room_env",
    "make_globo_env",
    "make_many_rooms_env",
    "make_legacy_escape_room_env",
    "make_memory_maze_env",
    "make_new_memory_maze_env",
]
