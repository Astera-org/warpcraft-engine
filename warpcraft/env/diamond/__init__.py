from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Type checkers read the lazy exports through these imports; at run
    # time __getattr__ below imports each module on first use.
    from warpcraft.env.diamond.env import DiamondEnvironment, create_diamond_env
    from warpcraft.env.diamond.mc_textures import (
        build_minecraft_texture_tables,
        build_minecraft_xcross_tables,
    )


__all__ = [
    "DiamondEnvironment",
    "build_minecraft_texture_tables",
    "build_minecraft_xcross_tables",
    "create_diamond_env",
]

_EXPORTS = {
    "DiamondEnvironment":  ("warpcraft.env.diamond.env", "DiamondEnvironment"),
    "create_diamond_env":  ("warpcraft.env.diamond.env", "create_diamond_env"),
    "build_minecraft_texture_tables": ("warpcraft.env.diamond.mc_textures", "build_minecraft_texture_tables"),
    "build_minecraft_xcross_tables":  ("warpcraft.env.diamond.mc_textures", "build_minecraft_xcross_tables"),
}


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
