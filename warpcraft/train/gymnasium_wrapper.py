from __future__ import annotations

# Standard Gymnasium boundary around the GPU-resident FPV adapter.
# Observations/rewards cross to owned NumPy arrays here. FPV remains the direct
# tensor interface for device-native training. Single environments expose the
# genuine terminal observation and require reset; vectors use same-step reset
# and carry final_obs/final_info with Gymnasium's per-world validity masks.
from pathlib import Path

import gymnasium as gym
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space
import numpy as np
import torch

from .envs import (
    DIAMOND_NUM_ACTIONS,
    GLOBO_NUM_ACTIONS,
    FPVEnvConfig,
    GloboEnvConfig,
    WarpCraftFPVEnv,
    make_diamond_env,
    make_globo_env,
    make_escape_room_env,
    make_legacy_escape_room_env,
    make_many_rooms_env,
    make_memory_maze_env,
    make_new_memory_maze_env,
)


def _make_fpv_env(
    env_name: str, *, num_envs: int, exec_mode: int, cam_res: tuple[int, int],
    max_episode_length: int, seed: int, bank_path: str | Path | None,
) -> WarpCraftFPVEnv:
    if num_envs < 1 or min(cam_res) < 1 or max_episode_length < 1:
        raise ValueError("num_envs, render dimensions and max_episode_steps must be positive")
    if env_name == "diamond":
        return make_diamond_env(num_envs=num_envs,exec_mode=exec_mode,cam_res=cam_res,
                                max_episode_length=max_episode_length,world_seed=seed,rand_seed=seed)
    if env_name == "globo":
        return make_globo_env(num_envs=num_envs,exec_mode=exec_mode,
            env_cfg=GloboEnvConfig(cam_res=cam_res,max_episode_length=max_episode_length),
            world_seed=seed,rand_seed=seed)
    if env_name == "new_memory_maze":
        if bank_path is None:
            raise ValueError("new_memory_maze requires bank_path")
        return make_new_memory_maze_env(num_envs=num_envs,exec_mode=exec_mode,
            bank_path=bank_path,cam_res=cam_res,max_episode_steps=max_episode_length,rand_seed=seed)
    makers = {
        "escape_room": make_escape_room_env,
        "many_rooms": make_many_rooms_env,
        "memory_maze": make_memory_maze_env,
        "legacy_escape_room": make_legacy_escape_room_env,
    }
    if env_name not in makers:
        raise ValueError(f"unknown env_name={env_name!r}")
    return makers[env_name](num_envs=num_envs,exec_mode=exec_mode,rand_seed=seed,
        env_cfg=FPVEnvConfig(cam_res=cam_res,max_episode_length=max_episode_length))


def _copy_observation_to_numpy(
    obs: dict[str, torch.Tensor], *, world: int | None = None,
) -> dict[str, np.ndarray]:
    return {
        key: (value if world is None else value[world]).detach().cpu().numpy().copy()
        for key, value in obs.items()
    }


def _build_observation_space(obs: dict[str, torch.Tensor]) -> gym.spaces.Dict:
    # Derive every stream from the selected adapter, including Diamond's
    # inventory/health streams and the actual action-history width.
    return gym.spaces.Dict({
        key: gym.spaces.Box(
            0.0 if key == "image" else -np.inf,
            1.0 if key == "image" else np.inf,
            shape=tuple(value.shape[1:]),
            dtype=value[:0].detach().cpu().numpy().dtype,
        )
        for key, value in obs.items()
    })


def _build_action_space(env_name: str) -> gym.Space:
    if env_name == "diamond":
        return gym.spaces.Discrete(DIAMOND_NUM_ACTIONS)
    if env_name == "globo":
        return gym.spaces.Discrete(GLOBO_NUM_ACTIONS)
    return gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)


class WarpCraftGymnasiumEnv(gym.Env):
    """One Gymnasium environment with NumPy observations and explicit reset.

    An explicit reset seed reconstructs the simulation with that seed, rather
    than seeding only Gymnasium's local RNG. The already-reset FPV observation
    is retained at done, so the following reset does not skip an episode.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self, env_name: str = "escape_room", *, exec_mode: int = 1,
        render_width: int = 32, render_height: int = 32, max_episode_steps: int = 500,
        render_mode: str | None = "rgb_array", bank_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"unsupported render_mode={render_mode!r}")
        self.render_mode = render_mode
        self._factory_options = dict(env_name=env_name,num_envs=1,exec_mode=exec_mode,
            cam_res=(render_width,render_height),max_episode_length=max_episode_steps,bank_path=bank_path)
        self._fpv = _make_fpv_env(**self._factory_options,seed=42)
        self._pending_reset_obs = self._fpv.reset()
        self._returned_image = self._pending_reset_obs["image"][0]
        self._needs_reset = True
        self.observation_space = _build_observation_space(self._pending_reset_obs)
        self.action_space = _build_action_space(env_name)

    @property
    def environment(self):
        return self._fpv.environment

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options:
            raise ValueError("reset options are not supported")
        if seed is not None:
            self._fpv.close()
            self._fpv = _make_fpv_env(**self._factory_options,seed=int(seed))
            obs = self._fpv.reset()
        elif self._pending_reset_obs is not None:
            obs = self._pending_reset_obs
        else:
            obs = self._fpv.reset()
        self._pending_reset_obs = None
        self._needs_reset = False
        self._returned_image = obs["image"][0]
        return _copy_observation_to_numpy(obs, world=0), {}

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset before stepping a new episode")
        if not self.action_space.contains(action):
            raise ValueError(f"action does not match {self.action_space}: {action!r}")
        action_t = torch.as_tensor(action, device=self._fpv.device).unsqueeze(0)
        obs, reward, done, extras = self._fpv.step(action_t)
        ended = bool(done[0])
        truncated = ended and bool(extras["time_outs"][0])
        info = {"episode": extras["episode"]} if "episode" in extras else {}
        if ended:
            self._pending_reset_obs = self._fpv._clone_obs_packet(obs)
            obs = extras["pre_reset_obs"]
            self._needs_reset = True
        self._returned_image = obs["image"][0]
        return (
            _copy_observation_to_numpy(obs, world=0), float(reward[0]),
            ended and not truncated, truncated, info,
        )

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._needs_reset:
                frame = (self._returned_image.permute(1, 2, 0) * 255).round().to(torch.uint8)
                return frame.cpu().numpy().copy()
            self._fpv.environment.render()
            return self._fpv.environment.frame.rgba[0, ..., :3].cpu().numpy().copy()
        return None

    def close(self) -> None:
        self._fpv.close()


class WarpCraftVectorEnv(VectorEnv):
    """Batched Gymnasium VectorEnv with NumPy outputs and same-step autoreset.

    Use WarpCraftFPVEnv directly when observations should remain on device.
    reset(seed=...) selects one deterministic simulation seed for the batch;
    the engine derives each world's stream from its world index. Gymnasium
    expands an int seed s to the per-world list [s, s+1, ..., s+n-1], so that
    list is accepted too and means the same simulation seed s.
    """

    metadata = {"render_modes": ["rgb_array"], "autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(
        self, env_name: str = "escape_room", *, num_envs: int = 4096, exec_mode: int = 1,
        render_width: int = 32, render_height: int = 32, max_episode_steps: int = 500,
        render_mode: str | None = None, bank_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"unsupported render_mode={render_mode!r}")
        self.render_mode = render_mode
        self.num_envs = int(num_envs)
        self._factory_options = dict(env_name=env_name,num_envs=self.num_envs,exec_mode=exec_mode,
            cam_res=(render_width,render_height),max_episode_length=max_episode_steps,bank_path=bank_path)
        self._fpv = _make_fpv_env(**self._factory_options,seed=42)
        sample = self._fpv.reset()
        self.device = self._fpv.device
        self.single_observation_space = _build_observation_space(sample)
        self.single_action_space = _build_action_space(env_name)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self.autoreset_mode = AutoresetMode.SAME_STEP
        self._needs_reset = True

    @property
    def environment(self):
        return self._fpv.environment

    def reset(self, *, seed: int | list[int | None] | None = None, options: dict | None = None):
        if isinstance(seed, (list, tuple)):
            seed = self._simulation_seed(seed)
        super().reset(seed=seed)
        if options:
            raise ValueError("reset options are not supported")
        if seed is not None:
            self._fpv.close()
            self._fpv = _make_fpv_env(**self._factory_options,seed=int(seed))
        self._needs_reset = False
        return _copy_observation_to_numpy(self._fpv.reset()), {}

    def _simulation_seed(self, seeds) -> int | None:
        # One simulation seed drives every world, so only the list an int
        # seed expands to can be honored, or a list of all None (no seed);
        # any other list is refused.
        if len(seeds) == self.num_envs and all(seed is None for seed in seeds):
            return None
        first = seeds[0] if len(seeds) else None
        if not isinstance(first, (int, np.integer)) or list(seeds) != list(range(first, first + self.num_envs)):
            raise ValueError(
                "WarpCraftVectorEnv runs every world from one simulation seed: pass an int s, "
                f"the per-world list [s, s+1, ..., s+{self.num_envs - 1}] it expands to, or all None"
            )
        return int(first)

    def step(self, actions):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset before stepping the vector environment")
        if not self.action_space.contains(actions):
            raise ValueError(f"actions do not match {self.action_space}")
        obs, reward, done, extras = self._fpv.step(torch.as_tensor(actions, device=self.device))
        done_bool = done.to(torch.bool)
        timeouts = extras["time_outs"].to(torch.bool)
        infos = {}
        if "pre_reset_obs" in extras:
            final = _copy_observation_to_numpy(extras["pre_reset_obs"])
            for world in np.flatnonzero(done_bool.cpu().numpy()):
                final_info = {}
                if "episode" in extras:
                    # FPV reports a mean across worlds ending on this tick.
                    final_info["fpv_episode_summary"] = extras["episode"]
                infos = self._add_info(infos, {
                    "final_obs": {key: value[world].copy() for key, value in final.items()},
                    "final_info": final_info,
                }, int(world))
        return (
            _copy_observation_to_numpy(obs), reward.detach().cpu().numpy().copy(),
            (done_bool & ~timeouts).cpu().numpy(), (done_bool & timeouts).cpu().numpy(), infos,
        )

    def render(self) -> tuple[np.ndarray, ...] | None:
        # VectorEnv.render returns one frame per world.
        if self.render_mode == "rgb_array":
            self._fpv.environment.render()
            return tuple(self._fpv.environment.frame.rgba[..., :3].cpu().numpy().copy())
        return None

    def close_extras(self, **kwargs) -> None:
        self._fpv.close()
