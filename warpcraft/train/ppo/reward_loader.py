from __future__ import annotations

# Auto MC-Reward: hot-loadable user reward script.
#
# The operator selects a trusted local Python module exposing `compute_reward(state,
# memory) -> torch.Tensor[N]`.  We exec it on disk and call the function
# each env-step with a state dict.  The script gets a persistent
# `memory` dict to stash per-env counters / running stats.
#
# Contract (state dict keys, all GPU tensors of length N unless noted):
#
#   num_envs           int
#   device             torch.device
#   step               int   — global env-step counter for diagnostics
#   inventory          (N, INVENTORY_SIZE) int32
#   inventory_prev     (N, INVENTORY_SIZE) int32
#   equipped           (N,) int32
#   equipped_prev      (N,) int32
#   position           (N, 3) float32 — global block coordinates
#   position_prev      (N, 3) float32 — global block coordinates
#   velocity           (N, 3) float32
#   yaw                (N,) float32
#   pitch              (N,) float32
#   health             (N,) float32
#   health_prev        (N,) float32
#   hunger             (N,) float32
#   milestones         (N, 12) uint8
#   milestones_prev    (N, 12) uint8
#   done               (N,) bool  — true for envs that finished this step
#   constants          dict — engine.constants module attrs (ITEM_*, BLOCK_*)
#
# The returned tensor (N,) float32 is ADDED to env reward.
#
# Design notes:
#   * The module executes with the operator's privileges; there is no sandbox.
#     Source generation does not establish trust. Only load reviewed scripts.
#   * The first three errors in the user script are logged per run; we
#     continue with zero bonus rather than crashing a multi-hour training
#     job.  The user can disable this with `--strict-reward-script`.

import importlib.util
import pathlib
import sys
from dataclasses import dataclass, fields
from typing import Any, Callable, Optional, TYPE_CHECKING

import torch
from warpcraft.engine import constants as constants_module
from warpcraft.engine.player_position import read_player_pose

if TYPE_CHECKING:
    from warpcraft.env.diamond.rl import DiamondTerminalState


# Script constants are invariant for a run; assembling them is not step work.
REWARD_CONSTANTS = {name: getattr(constants_module, name) for name in dir(constants_module)
                    if not name.startswith("_")}


@dataclass(frozen=True)
class RewardPreviousState:
    inventory: torch.Tensor
    equipped: torch.Tensor
    position: torch.Tensor
    health: torch.Tensor
    milestones: torch.Tensor

    @classmethod
    def capture(cls, environment):
        player = environment.player
        return cls(player.inventory.clone(), player.selected_block.clone(),
                   read_player_pose(environment).pos, player.health.clone(),
                   environment.milestones.clone())


def build_reward_state(env, step_count: int, previous: RewardPreviousState,
                       done: torch.Tensor, terminal: DiamondTerminalState | None) -> dict:
    """Semantic outgoing transition, including final state of completed rows."""
    player = env.environment.player
    state = {
        "num_envs": int(env.num_envs), "device": env.device, "step": int(step_count),
        "inventory": player.inventory, "equipped": player.selected_block,
        "position": read_player_pose(env.environment).pos, "velocity": player.vel,
        "yaw": player.yaw, "pitch": player.pitch, "health": player.health,
        "hunger": player.hunger, "milestones": env.environment.milestones,
        "done": done, "constants": REWARD_CONSTANTS,
    }
    for field in fields(previous):
        state[field.name + "_prev"] = getattr(previous, field.name)
    if terminal is not None:
        # Live tensors already describe the next episode for these rows.
        # Merge owned final values on device without changing live storage.
        for field in fields(terminal):
            if field.name != "world_indices":
                values = state[field.name].clone()
                values.index_copy_(0, terminal.world_indices, getattr(terminal, field.name))
                state[field.name] = values
    return state


RewardFn = Callable[[dict, dict], torch.Tensor]


class RewardScript:
    """Wraps a loaded user reward script with its persistent memory."""

    def __init__(
        self,
        path: pathlib.Path,
        num_envs: int,
        device: torch.device,
        strict: bool = False,
    ) -> None:
        self.path = pathlib.Path(path)
        self.num_envs = int(num_envs)
        self.device = device
        self.strict = bool(strict)
        self.memory: dict[str, Any] = {}
        self.error_count = 0
        self.max_error_log = 3

        spec = importlib.util.spec_from_file_location("auto_mc_reward_user", str(self.path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load reward script {self.path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["auto_mc_reward_user"] = module
        spec.loader.exec_module(module)
        if not hasattr(module, "compute_reward"):
            raise RuntimeError(
                f"reward script {self.path} must export `compute_reward(state, memory)`"
            )
        self.compute_reward: RewardFn = module.compute_reward
        self.label = getattr(module, "REWARD_LABEL", self.path.stem)

    def reset_done(self, done_idx: torch.Tensor) -> None:
        """Hook called by the trainer when envs reset.  Default behavior:
        if the user script defines `reset_done(done_idx, memory)`, invoke it."""
        spec_module = sys.modules.get("auto_mc_reward_user")
        if spec_module is not None and hasattr(spec_module, "reset_done"):
            try:
                spec_module.reset_done(done_idx, self.memory)
            except Exception as exc:
                self._handle_error("reset_done", exc)

    def __call__(self, state: dict) -> torch.Tensor:
        try:
            r = self.compute_reward(state, self.memory)
        except Exception as exc:
            self._handle_error("compute_reward", exc)
            return torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        if not isinstance(r, torch.Tensor):
            return torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        if r.shape != (self.num_envs,):
            self._handle_error(
                "compute_reward",
                ValueError(f"expected shape ({self.num_envs},), got {tuple(r.shape)}"),
            )
            return torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        return r.to(device=self.device, dtype=torch.float32)

    def _handle_error(self, where: str, exc: Exception) -> None:
        self.error_count += 1
        if self.strict:
            raise exc
        if self.error_count <= self.max_error_log:
            import traceback
            print(
                f"[auto-mc-reward] {where} error #{self.error_count} in {self.path}: "
                f"{exc!r}\n{traceback.format_exc()}",
                flush=True,
            )


def maybe_load_reward_script(
    path: Optional[pathlib.Path],
    num_envs: int,
    device: torch.device,
    strict: bool = False,
) -> Optional[RewardScript]:
    if path is None:
        return None
    return RewardScript(path, num_envs=num_envs, device=device, strict=strict)
