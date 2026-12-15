from __future__ import annotations

# Each `WarpCraftFPVEnv` (or its subclass) exposes its observation
# packet AND its post-step telemetry by declaring an
# `ObservationManifest` instead of overriding `_build_obs` / writing
# `extras[...]` lines inline.  The base wrapper consumes the manifest
# and stops being a switch yard for per-env keys.
#
#   env-side responsibilities (declarative — lives in the env's
#   wrapper subclass or its make_*_env factory):
#
#       ObservationManifest(
#           state_builder=lambda env: torch.cat([...], dim=1),
#           extras_builders={
#               # Observation-side extras (added to the obs dict the
#               # agent sees).
#               "inventory": lambda env: env.environment.player.inventory.float(),
#               "rnd_state": lambda env: ...,
#           },
#           pre_step_capturer=lambda env: {
#               # Captured before `environment.step()` runs.  The
#               # returned dict is passed to every telemetry builder
#               # below so post-step diffs are possible (e.g. egg
#               # placed = timer went 0 -> positive).
#               "egg_timer": env.environment._egg_timer.clone(),
#           },
#           step_telemetry_builders={
#               # Training-side telemetry (added to the `extras` dict
#               # the trainer logs, NOT the obs dict).
#               "debug_egg_placed_per_world": lambda env, pre:
#                   ((pre["egg_timer"] == 0) & (env.environment._egg_timer > 0))
#                   .float().sum(dim=1),
#               ...
#           },
#       )
#
#   wrapper-side responsibilities (uniform across all envs):
#
#       - image:           env.environment.frame.rgba → N×3×H×W float in [0, 1]
#       - state:           manifest.state_builder(env)
#       - <extras_builders>: added to the obs packet (agent observation)
#       - <step_telemetry>: added to the extras dict (trainer logging)
#       - action_history:  the wrapper's own ring buffer, flattened
from dataclasses import dataclass, field
from typing import Any, Callable

import torch


ObservationBuilder = Callable[[Any], torch.Tensor]
# Telemetry builders see the wrapper and the pre-step snapshot dict.
TelemetryBuilder = Callable[[Any, dict[str, Any]], torch.Tensor]
PreStepCapturer = Callable[[Any], dict[str, Any]]


def _no_pre_step(env: Any) -> dict[str, Any]:
    return {}


@dataclass(frozen=True)
class ObservationManifest:
    """Declarative observation packet + post-step telemetry for one env.

    The wrapper always emits `image` (env.frame.rgba) and
    `action_history` (its own ring buffer) into the observation dict,
    plus `time_outs` / `episode` into the extras dict.  Everything
    else comes from this manifest:

    Observation side (fed to the agent):
      - `state_builder` returns the `state` tensor — typically the
        env's hand-picked concat of per-world scalar/vector
        features (vel, yaw, inventory, survival meters, …).
      - `extras_builders` adds named extra channels (`inventory`,
        `rnd_state`, …).  Each callable returns a tensor with
        leading dim `num_envs`.

    Telemetry side (fed to the trainer for logging):
      - `pre_step_capturer` runs before `environment.step()` and
        returns a dict of frozen tensors the post-step builders can
        diff against (e.g. egg-timer to detect placements/hatches).
        Defaults to capturing nothing — telemetry that doesn't need
        a pre-step snapshot can leave it alone.
      - `step_telemetry_builders` runs after `environment.step()`
        and each builder receives `(wrapper, pre_step_dict)`.
        Returned tensors are merged into the trainer extras dict
        under the builder's name.

    Manifests are dataclasses-frozen so they can be stored on the
    wrapper and read once per `_build_obs` / step call without copy.
    """

    state_builder: ObservationBuilder
    extras_builders: dict[str, ObservationBuilder] = field(default_factory=dict)
    pre_step_capturer: PreStepCapturer = _no_pre_step
    step_telemetry_builders: dict[str, TelemetryBuilder] = field(default_factory=dict)


__all__ = [
    "ObservationBuilder",
    "ObservationManifest",
    "PreStepCapturer",
    "TelemetryBuilder",
]
