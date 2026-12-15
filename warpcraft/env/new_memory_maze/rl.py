from __future__ import annotations

from pathlib import Path

from warpcraft.env.new_memory_maze import create_new_memory_maze
from warpcraft.train.envs import FPVEnvConfig, WarpCraftFPVEnv, _default_env_reward


def make_new_memory_maze_env(
    *,
    num_envs: int,
    exec_mode: int,
    bank_path: str | Path,
    cam_res: tuple[int, int] = (32, 32),
    rand_seed: int | None = None,
    max_episode_steps: int | None = None,
) -> WarpCraftFPVEnv:
    environment_kwargs = {"bank_path": Path(bank_path)}
    if rand_seed is not None:
        environment_kwargs["rand_seed"] = int(rand_seed)
    env_cfg = (
        FPVEnvConfig(cam_res=cam_res, max_episode_length=int(max_episode_steps))
        if max_episode_steps is not None
        else FPVEnvConfig(cam_res=cam_res)
    )
    return WarpCraftFPVEnv(
        create_new_memory_maze,
        num_envs=num_envs,
        exec_mode=exec_mode,
        env_cfg=env_cfg,
        reward_fn=_default_env_reward,
        reward_component_names=("reward",),
        environment_kwargs=environment_kwargs,
    )


__all__ = ["make_new_memory_maze_env"]
