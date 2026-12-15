# Bind non-owning Warp views over the environment's Torch storage.
# The environment retains ownership and controls each buffer's lifetime.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EnvironmentWarpBindings:
    world: Any
    sliding: Any
    episode: Any
    player: Any
    camera: Any
    view_camera: Any
    materials: Any
    frame: Any


def build_environment_warp_bindings(owner) -> EnvironmentWarpBindings:
    return EnvironmentWarpBindings(
        world=_namespace(owner.world.to_warp()),
        sliding=_namespace(owner.sliding.to_warp()),
        episode=_namespace(owner.episode.to_warp()),
        player=_namespace(owner.player.to_warp()),
        camera=_namespace(owner.camera.to_warp()),
        view_camera=_namespace(owner.view_camera.to_warp()),
        materials=_namespace(owner.materials.to_warp()),
        frame=_namespace(owner.frame.to_warp()),
    )


class _namespace:
    def __init__(self, d: dict):
        self.__dict__.update(d)
