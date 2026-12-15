# Globo survival environment package.
#
# Public surface.  External code (`from warpcraft.env.globo import create_globo`)
# imports through this re-export so the internal module layout can
# evolve without breaking callers.  Exports are resolved lazily so
# importing a sibling module (e.g. warpcraft.env.globo.textures from a
# CPU-only context) does not eagerly pull in torch/warp via env.py.
from __future__ import annotations
from importlib import import_module
from typing import TYPE_CHECKING

import warpcraft.engine as _engine

if TYPE_CHECKING:
    # Type checkers read the lazy exports through these imports; at run
    # time __getattr__ below imports each module on first use.
    from warpcraft.env.globo.actions import GloboInventoryAction
    from warpcraft.env.globo.env import Globo, GloboConfig, create_globo


__all__ = [
    "Globo",
    "GloboConfig",
    "GloboInventoryAction",
    "create_globo",
]

_EXPORTS = {
    "Globo":        ("warpcraft.env.globo.env", "Globo"),
    "GloboConfig":  ("warpcraft.env.globo.env", "GloboConfig"),
    "GloboInventoryAction": ("warpcraft.env.globo.actions", "GloboInventoryAction"),
    "create_globo": ("warpcraft.env.globo.env", "create_globo"),
}


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
