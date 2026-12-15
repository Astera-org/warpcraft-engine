from __future__ import annotations

from warpcraft.env.escape_room import create_escape_room
from warpcraft.train.envs import FPVEnvConfig, WarpCraftFPVEnv, _default_env_reward


def make_escape_room_env(
    *,
    num_envs: int,
    exec_mode: int,
    env_cfg: FPVEnvConfig = FPVEnvConfig(),
    rand_seed: int = 42,
) -> WarpCraftFPVEnv:
    return WarpCraftFPVEnv(
        create_escape_room,
        num_envs=num_envs,
        exec_mode=exec_mode,
        env_cfg=env_cfg,
        reward_fn=_default_env_reward,
        reward_component_names=("reward",),
        environment_kwargs={"rand_seed": int(rand_seed)},
    )


__all__ = ["make_escape_room_env"]
