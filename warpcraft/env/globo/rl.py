from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch

from warpcraft.engine.contracts import (
    ActionChannel,
    InteractAction,
    LocomotionAction,
    LookAction,
)

from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.actions import GloboInventoryAction
from warpcraft.train.envs import FPVEnvConfig, WarpCraftFPVEnv, _default_env_reward
from warpcraft.train.observation_manifest import ObservationManifest
from warpcraft.train.step_transition import StepTransition, finalize_step


GLOBO_CHANNEL_SIZES: tuple[int, int, int, int] = (
    int(LocomotionAction.NUM_ACTIONS),
    int(LookAction.NUM_ACTIONS),
    int(InteractAction.NUM_ACTIONS),
    int(GloboInventoryAction.NUM_ACTIONS),
)

GLOBO_ACTIONS: tuple[tuple[str, tuple[int, int, int, int]], ...] = (
    ("noop",            (int(LocomotionAction.NOOP),                 int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.NOOP))),
    ("forward",         (int(LocomotionAction.FORWARD),              int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.NOOP))),
    ("back",            (int(LocomotionAction.BACKWARD),             int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.NOOP))),
    ("left",            (int(LocomotionAction.STRAFE_LEFT),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.NOOP))),
    ("right",           (int(LocomotionAction.STRAFE_RIGHT),         int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.NOOP))),
    ("jump",            (int(LocomotionAction.JUMP_FORWARD),         int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.NOOP))),
    ("sprint",          (int(LocomotionAction.SPRINT_FORWARD),       int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.NOOP))),
    ("sprint_jump",     (int(LocomotionAction.SPRINT_JUMP_FORWARD),  int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.NOOP))),
    ("turn_up",         (int(LocomotionAction.NOOP),                 int(LookAction.LOOK_UP),    int(InteractAction.NOOP),        int(GloboInventoryAction.NOOP))),
    ("turn_down",       (int(LocomotionAction.NOOP),                 int(LookAction.LOOK_DOWN),  int(InteractAction.NOOP),        int(GloboInventoryAction.NOOP))),
    ("turn_left",       (int(LocomotionAction.NOOP),                 int(LookAction.LOOK_LEFT),  int(InteractAction.NOOP),        int(GloboInventoryAction.NOOP))),
    ("turn_right",      (int(LocomotionAction.NOOP),                 int(LookAction.LOOK_RIGHT), int(InteractAction.NOOP),        int(GloboInventoryAction.NOOP))),
    ("attack",          (int(LocomotionAction.NOOP),                 int(LookAction.NOOP),       int(InteractAction.BREAK_BLOCK), int(GloboInventoryAction.NOOP))),
    # PLACE_BLOCK uses the selected hotbar slot: loot slots place their stored
    # block, the egg slot lays an egg, and the sleep slot toggles sleep.
    # Matches Lua's "wield item + RMB" pattern — agent has to commit a
    # SELECT_* tick before placing the egg/sleep-pad.
    ("place_block",     (int(LocomotionAction.NOOP),                 int(LookAction.NOOP),       int(InteractAction.PLACE_BLOCK), int(GloboInventoryAction.NOOP))),
    ("select_egg",      (int(LocomotionAction.NOOP),                 int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.SELECT_EGG))),
    ("select_loot_0",   (int(LocomotionAction.NOOP),                 int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.SELECT_LOOT_SLOT_0))),
    ("select_loot_1",   (int(LocomotionAction.NOOP),                 int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.SELECT_LOOT_SLOT_1))),
    ("select_sleep",    (int(LocomotionAction.NOOP),                 int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.SELECT_SLEEP))),
    ("drop_loot_0",     (int(LocomotionAction.NOOP),                 int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.DROP_LOOT_SLOT_0))),
    ("drop_loot_1",     (int(LocomotionAction.NOOP),                 int(LookAction.NOOP),       int(InteractAction.NOOP),        int(GloboInventoryAction.DROP_LOOT_SLOT_1))),
)
GLOBO_NUM_ACTIONS = len(GLOBO_ACTIONS)

GLOBO_LOOK_DELTA_DEG: float = 15.0


def _build_globo_action_table(device: torch.device) -> torch.Tensor:
    codes = [channels for _, channels in GLOBO_ACTIONS]
    return torch.tensor(codes, dtype=torch.int32, device=device)


@dataclass(frozen=True)
class GloboEnvConfig(FPVEnvConfig):
    max_episode_length: int = 5_000
    action_dim: int = 4
    look_delta_deg: float = GLOBO_LOOK_DELTA_DEG
    reward_scales: dict[str, float] = field(
        default_factory=lambda: {"reward": 1.0}
    )


def _globo_state_builder(w: WarpCraftFPVEnv) -> torch.Tensor:
    env = w.environment
    player = env.player
    cfg = env.config
    return torch.cat(
        [
            player.score.to(torch.float32).unsqueeze(1),                          # 1: score
            player.air.to(torch.float32).unsqueeze(1) / float(cfg.air_max),       # 2: air
            player.health.to(torch.float32).unsqueeze(1) / float(cfg.health_max), # 3: health
            player.hunger.to(torch.float32).unsqueeze(1) / float(cfg.hunger_max), # 4: hunger
            player.thirst.to(torch.float32).unsqueeze(1) / float(cfg.thirst_max), # 5: thirst
            player.energy.to(torch.float32).unsqueeze(1) / float(cfg.energy_max), # 6: energy
            player.body_temp.to(torch.float32).unsqueeze(1),                      # 7: temp_internal (°C)
            env.external_temp.to(torch.float32).unsqueeze(1),                     # 8: temp_external (°C)
            env.heal_rate.to(torch.float32).unsqueeze(1),                         # 9: heal_rate (HP/min)
            env.hunger_rate.to(torch.float32).unsqueeze(1),                       # 10: hunger_rate (signed, /min)
            env.thirst_rate.to(torch.float32).unsqueeze(1),                       # 11: thirst_rate (signed, /min)
            env.energy_rate.to(torch.float32).unsqueeze(1),                       # 12: recovery_rate (energy/min)
        ],
        dim=1,
    )


def _globo_pre_step_capturer(w: WarpCraftFPVEnv) -> dict[str, object]:
    return {"egg_timer": w.environment._egg_timer.clone()}


def _globo_debug_egg_placed(w: WarpCraftFPVEnv, pre: dict[str, object]) -> torch.Tensor:
    prev = pre["egg_timer"]
    return ((prev == 0) & (w.environment._egg_timer > 0)).to(torch.float32).sum(dim=1)


def _globo_debug_egg_hatched(w: WarpCraftFPVEnv, pre: dict[str, object]) -> torch.Tensor:
    prev = pre["egg_timer"]
    return ((prev == 1) & (w.environment._egg_timer == 0)).to(torch.float32).sum(dim=1)


def _globo_debug_active_eggs(w: WarpCraftFPVEnv, pre: dict[str, object]) -> torch.Tensor:
    return (w.environment._egg_timer > 0).to(torch.float32).sum(dim=1)


def _globo_debug_died(w: WarpCraftFPVEnv, pre: dict[str, object]) -> torch.Tensor:
    done = w.environment.episode.done.to(torch.bool)
    time_outs = w.environment.episode.time_limit.to(torch.float32)
    return (done & ~time_outs.bool()).to(torch.float32)


def _globo_debug_hunger(w: WarpCraftFPVEnv, pre: dict[str, object]) -> torch.Tensor:
    return w.environment.player.hunger.to(torch.float32).clone()


def _globo_debug_energy(w: WarpCraftFPVEnv, pre: dict[str, object]) -> torch.Tensor:
    return w.environment.player.energy.to(torch.float32).clone()


def _globo_debug_health(w: WarpCraftFPVEnv, pre: dict[str, object]) -> torch.Tensor:
    return w.environment.player.health.to(torch.float32).clone()


def _create_globo_for_fpv(*, globo_config: GloboConfig, max_episode_steps: int, **environment_kwargs):
    # Globo owns its episode length in GloboConfig, so the adapter's
    # max_episode_length goes there rather than into the world options.
    return create_globo(
        config=replace(globo_config, max_episode_steps=int(max_episode_steps)),
        **environment_kwargs,
    )


class WarpCraftGloboEnv(WarpCraftFPVEnv):
    NUM_LOCOMOTION = int(LocomotionAction.NUM_ACTIONS)
    NUM_LOOK = int(LookAction.NUM_ACTIONS)
    NUM_INTERACT = int(InteractAction.NUM_ACTIONS)
    NUM_INVENTORY = int(GloboInventoryAction.NUM_ACTIONS)

    def __init__(
        self,
        *,
        num_envs: int,
        exec_mode: int,
        env_cfg: GloboEnvConfig,
        globo_config: GloboConfig,
        rand_seed: int,
    ) -> None:
        environment_kwargs: dict[str, object] = {
            "globo_config": globo_config,
            "look_delta_deg": float(env_cfg.look_delta_deg),
            "rand_seed": int(rand_seed),
        }
        super().__init__(
            _create_globo_for_fpv,
            num_envs=num_envs,
            exec_mode=exec_mode,
            env_cfg=env_cfg,
            reward_fn=_default_env_reward,
            reward_component_names=("reward",),
            environment_kwargs=environment_kwargs,
            observation_manifest=ObservationManifest(
                state_builder=_globo_state_builder,
                pre_step_capturer=_globo_pre_step_capturer,
                step_telemetry_builders={
                    "debug_egg_placed_per_world":  _globo_debug_egg_placed,
                    "debug_egg_hatched_per_world": _globo_debug_egg_hatched,
                    "debug_active_eggs":           _globo_debug_active_eggs,
                    "debug_died":                  _globo_debug_died,
                    "debug_hunger":                _globo_debug_hunger,
                    "debug_energy":                _globo_debug_energy,
                    "debug_health":                _globo_debug_health,
                },
            ),
        )
        self.actions = torch.zeros((self.num_envs, 4), dtype=torch.int32, device=self.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.action_history = torch.zeros(
            (self.num_envs, self.cfg.action_history_len, 4),
            dtype=torch.float32,
            device=self.device,
        )
        self._action_table = _build_globo_action_table(self.device)

    def step(self, actions: torch.Tensor):
        action_codes = self._discrete_action_codes(actions, self._action_table, "globo")
        self.actions.copy_(action_codes)
        self._update_action_history(self.actions.to(torch.float32))
        self._write_engine_actions(self.actions)

        pre_step = self._capture_pre_step()

        self.environment.step()

        reward, reward_components = self.reward_fn(self)
        done = self.environment.episode.done.to(torch.bool).clone()
        time_outs = self.environment.episode.time_limit.to(torch.float32).clone()

        transition = StepTransition(reward, done, time_outs, {})
        return finalize_step(self, transition, reward_components, pre_step)

    def _write_engine_actions(self, actions: torch.Tensor) -> None:
        action_tensor = self.environment.episode.action
        action_tensor.zero_()
        action_tensor[:, ActionChannel.LOCOMOTION] = actions[:, 0].clamp(0, self.NUM_LOCOMOTION - 1).to(torch.int32)
        action_tensor[:, ActionChannel.LOOK] = actions[:, 1].clamp(0, self.NUM_LOOK - 1).to(torch.int32)
        action_tensor[:, ActionChannel.INTERACT] = actions[:, 2].clamp(0, self.NUM_INTERACT - 1).to(torch.int32)
        action_tensor[:, ActionChannel.CRAFT] = actions[:, 3].clamp(0, self.NUM_INVENTORY - 1).to(torch.int32)

    def summarize_rollout(self, rollout: dict) -> dict[str, float]:
        placed = rollout.get("debug_egg_placed_per_world")
        if placed is None:
            return {}
        hatched = rollout["debug_egg_hatched_per_world"]
        died = rollout["debug_died"]
        active_eggs = rollout["debug_active_eggs"]
        hunger = rollout["debug_hunger"]
        energy = rollout["debug_energy"]
        health = rollout["debug_health"]
        time_out = rollout["time_out"]

        total_world_steps = float(placed.numel())
        return {
            "egg_placements": float(placed.sum().item()),
            "egg_placements_per_world_step": float(placed.sum().item()) / max(total_world_steps, 1.0),
            "egg_hatches": float(hatched.sum().item()),
            "active_eggs_end": float(active_eggs[-1].sum().item()),
            "active_eggs_worlds_end": float((active_eggs[-1] > 0).to(torch.float32).mean().item()),
            "deaths": float(died.sum().item()),
            "timeouts": float(time_out.sum().item()),
            "mean_hunger_end": float(hunger[-1].mean().item()),
            "mean_energy_end": float(energy[-1].mean().item()),
            "mean_health_end": float(health[-1].mean().item()),
            "min_hunger_end": float(hunger[-1].min().item()),
            "min_energy_end": float(energy[-1].min().item()),
            "min_health_end": float(health[-1].min().item()),
        }


def _training_globo_config(world_seed: int) -> GloboConfig:
    return GloboConfig(
        world_seed=int(world_seed),
        hunger_drain_per_second=100.0,
        thirst_drain_per_second=50.0,
        survival_damage_per_second=10.0,
        egg_hunger_cost=30.0,
        egg_despawn_seconds=10.0,
    )


def make_globo_env(
    *,
    num_envs: int,
    exec_mode: int,
    env_cfg: GloboEnvConfig = GloboEnvConfig(),
    world_seed: int = 42,
    rand_seed: int = 42,
) -> WarpCraftGloboEnv:
    # world_seed generates the terrain; rand_seed drives the per-world
    # runtime streams (spawns, weather, mobs).
    return WarpCraftGloboEnv(
        num_envs=num_envs,
        exec_mode=exec_mode,
        env_cfg=env_cfg,
        globo_config=_training_globo_config(world_seed),
        rand_seed=rand_seed,
    )


__all__ = [
    "GLOBO_ACTIONS",
    "GLOBO_CHANNEL_SIZES",
    "GLOBO_LOOK_DELTA_DEG",
    "GLOBO_NUM_ACTIONS",
    "GloboEnvConfig",
    "WarpCraftGloboEnv",
    "make_globo_env",
]
