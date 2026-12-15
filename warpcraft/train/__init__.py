from __future__ import annotations

# Lightweight package surface for the PPO training helpers.
#
# Keep `python -m warpcraft.train.torch_ppo` and
# `python -m warpcraft.train.jax_ppo` clean by
# avoiding eager imports of those submodules here.
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Type checkers read the lazy exports through these imports; at run
    # time __getattr__ below imports each module on first use.
    from warpcraft.train.configs import (
        PPOTrainConfig,
        make_diamond_env,
        make_escape_room_env,
        make_globo_env,
        make_legacy_escape_room_env,
        make_many_rooms_env,
        make_memory_maze_env,
        make_ppo_train_config,
    )
    from warpcraft.train.jax_ppo import train_jax_ppo
    from warpcraft.train.torch_ppo import train_torch_ppo

__all__ = [
    "PPOTrainConfig",
    "make_diamond_env",
    "make_escape_room_env",
    "make_globo_env",
    "make_legacy_escape_room_env",
    "make_many_rooms_env",
    "make_memory_maze_env",
    "make_ppo_train_config",
    "train_jax_ppo",
    "train_torch_ppo",
]

_EXPORTS = {
    "PPOTrainConfig": ("warpcraft.train.configs", "PPOTrainConfig"),
    "make_diamond_env": ("warpcraft.train.configs", "make_diamond_env"),
    "make_escape_room_env": ("warpcraft.train.configs", "make_escape_room_env"),
    "make_globo_env": ("warpcraft.train.configs", "make_globo_env"),
    "make_legacy_escape_room_env": ("warpcraft.train.configs", "make_legacy_escape_room_env"),
    "make_many_rooms_env": ("warpcraft.train.configs", "make_many_rooms_env"),
    "make_memory_maze_env": ("warpcraft.train.configs", "make_memory_maze_env"),
    "make_ppo_train_config": ("warpcraft.train.configs", "make_ppo_train_config"),
    "train_jax_ppo": ("warpcraft.train.jax_ppo", "train_jax_ppo"),
    "train_torch_ppo": ("warpcraft.train.torch_ppo", "train_torch_ppo"),
}


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
