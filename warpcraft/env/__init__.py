from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Type checkers read the lazy exports through these imports; at run
    # time __getattr__ below imports each module on first use.
    from warpcraft.env.boad import create_boad
    from warpcraft.env.diamond import create_diamond_env
    from warpcraft.env.escape_room import create_escape_room
    from warpcraft.env.globo import create_globo
    from warpcraft.env.legacy_escape_room import create_legacy_escape_room
    from warpcraft.env.many_rooms import create_many_rooms
    from warpcraft.env.memory_maze import create_memory_maze
    from warpcraft.env.new_memory_maze import create_new_memory_maze


__all__ = [
    "create_boad",
    "create_diamond_env",
    "create_escape_room",
    "create_globo",
    "create_legacy_escape_room",
    "create_many_rooms",
    "create_memory_maze",
    "create_new_memory_maze",
]

_EXPORT_MODULES = {
    "create_boad": ("warpcraft.env.boad", "create_boad"),
    "create_diamond_env": ("warpcraft.env.diamond", "create_diamond_env"),
    "create_escape_room": ("warpcraft.env.escape_room", "create_escape_room"),
    "create_globo": ("warpcraft.env.globo", "create_globo"),
    "create_legacy_escape_room": ("warpcraft.env.legacy_escape_room", "create_legacy_escape_room"),
    "create_many_rooms": ("warpcraft.env.many_rooms", "create_many_rooms"),
    "create_memory_maze": ("warpcraft.env.memory_maze", "create_memory_maze"),
    "create_new_memory_maze": ("warpcraft.env.new_memory_maze", "create_new_memory_maze"),
}


def __getattr__(name: str):
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORT_MODULES[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
