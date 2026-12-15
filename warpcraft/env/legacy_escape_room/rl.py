from __future__ import annotations

import torch

from warpcraft.env.legacy_escape_room import create_legacy_escape_room
from warpcraft.train.envs import FPVEnvConfig, WarpCraftFPVEnv


def _legacy_escape_room_reward(env: WarpCraftFPVEnv) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    door_opened = env.environment.door_opened_this_step.to(torch.float32)
    escaped = env._legacy_escaped_this_step()
    action_rate = torch.sum(torch.square(env.actions - env.last_actions), dim=1)
    energy = torch.sum(torch.square(env.actions), dim=1)
    alive = torch.ones((env.num_envs,), dtype=torch.float32, device=env.device)

    components = {
        "door_opened": door_opened * env.cfg.reward_scales["door_opened"],
        "escape": escaped * env.cfg.reward_scales["escape"],
        "action_rate": action_rate * env.cfg.reward_scales["action_rate"],
        "energy": energy * env.cfg.reward_scales["energy"],
        "alive": alive * env.cfg.reward_scales["alive"],
    }
    reward = torch.zeros((env.num_envs,), dtype=torch.float32, device=env.device)
    for value in components.values():
        reward += value
    return reward, components


def make_legacy_escape_room_env(
    *,
    num_envs: int,
    exec_mode: int,
    env_cfg: FPVEnvConfig = FPVEnvConfig(),
    rand_seed: int = 42,
    spawn_noise: float = 1.0,
    random_yaw: bool = True,
) -> WarpCraftFPVEnv:
    return WarpCraftFPVEnv(
        create_legacy_escape_room,
        num_envs=num_envs,
        exec_mode=exec_mode,
        env_cfg=env_cfg,
        reward_fn=_legacy_escape_room_reward,
        reward_component_names=("door_opened", "escape", "action_rate", "energy", "alive"),
        environment_kwargs={
            "rand_seed": int(rand_seed),
            "spawn_noise": float(spawn_noise),
            "random_yaw": bool(random_yaw),
        },
    )


__all__ = ["make_legacy_escape_room_env"]
