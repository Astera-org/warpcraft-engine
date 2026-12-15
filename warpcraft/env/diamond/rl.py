from __future__ import annotations
from dataclasses import dataclass, field

import torch

from warpcraft.engine.constants import INVENTORY_SIZE
from warpcraft.engine.contracts import (
    ActionChannel,
    InteractAction,
    LocomotionAction,
    LookAction,
)

from warpcraft.env.diamond import create_diamond_env
from warpcraft.env.diamond.kernels import HEALTH_REWARD_SCALE
from warpcraft.env.diamond.actions import CraftAction
from warpcraft.train.envs import FPVEnvConfig, WarpCraftFPVEnv
from warpcraft.train.observation_manifest import ObservationManifest
from warpcraft.train.step_transition import StepTransition, finalize_step
from warpcraft.engine.player_position import read_player_pose


@dataclass(frozen=True)
class DiamondTerminalState:
    """Owned semantic state for completed rows, captured before auto-reset."""

    world_indices: torch.Tensor
    inventory: torch.Tensor
    equipped: torch.Tensor
    position: torch.Tensor
    velocity: torch.Tensor
    yaw: torch.Tensor
    pitch: torch.Tensor
    health: torch.Tensor
    hunger: torch.Tensor
    milestones: torch.Tensor

    @classmethod
    def capture(cls, environment, indices: torch.Tensor):
        player = environment.player
        return cls(indices.clone(), player.inventory.index_select(0, indices),
                   player.selected_block.index_select(0, indices),
                   read_player_pose(environment, world_indices=indices).pos,
                   player.vel.index_select(0, indices), player.yaw.index_select(0, indices),
                   player.pitch.index_select(0, indices), player.health.index_select(0, indices),
                   player.hunger.index_select(0, indices), environment.milestones.index_select(0, indices))


def _diamond_curriculum_done_mask(
    milestones: torch.Tensor,
    target_milestone: int | None,
) -> torch.Tensor:
    if target_milestone is None:
        return torch.zeros((milestones.shape[0],), dtype=torch.bool, device=milestones.device)
    return milestones[:, int(target_milestone)].to(torch.bool)


def _diamond_workstation_done_mask(
    workstations: torch.Tensor,
    target_workstation_block: int | None,
) -> torch.Tensor:
    if target_workstation_block is None:
        return torch.zeros((workstations.shape[0],), dtype=torch.bool, device=workstations.device)
    workstation_block_ids = workstations[:, :, 3]
    return (workstation_block_ids == int(target_workstation_block)).any(dim=1)


def _diamond_inventory_builder(w: WarpCraftFPVEnv) -> torch.Tensor:
    return w.environment.player.inventory.to(torch.float32)


def _diamond_equipped_one_hot_builder(w: WarpCraftFPVEnv) -> torch.Tensor:
    return torch.nn.functional.one_hot(
        w.environment.player.selected_block.to(torch.long).clamp_(0, INVENTORY_SIZE - 1),
        num_classes=INVENTORY_SIZE,
    ).to(torch.float32)


def _diamond_inventory_max_builder(w: WarpCraftFPVEnv) -> torch.Tensor:
    return w._max_inventory.clone()


def _diamond_health_builder(w: WarpCraftFPVEnv) -> torch.Tensor:
    return w.environment.player.health.to(torch.float32).unsqueeze(1)


def _diamond_hunger_builder(w: WarpCraftFPVEnv) -> torch.Tensor:
    return w.environment.player.hunger.to(torch.float32).unsqueeze(1)


def _diamond_breath_builder(w: WarpCraftFPVEnv) -> torch.Tensor:
    return w.environment.player.air.to(torch.float32).unsqueeze(1)


def _diamond_state_builder(w: WarpCraftFPVEnv) -> torch.Tensor:
    return torch.cat(
        [
            _diamond_inventory_builder(w),
            _diamond_equipped_one_hot_builder(w),
            _diamond_inventory_max_builder(w),
            _diamond_health_builder(w),
            _diamond_hunger_builder(w),
            _diamond_breath_builder(w),
        ],
        dim=1,
    )


def _diamond_rnd_state_builder(w: WarpCraftFPVEnv) -> torch.Tensor:
    player = w.environment.player
    return torch.cat(
        [
            player.inventory.to(torch.float32),
            w.environment.milestones.to(torch.float32),
            player.selected_block.to(torch.float32).unsqueeze(1),
            read_player_pose(w.environment).pos,
        ],
        dim=1,
    )


def _diamond_reward(env: WarpCraftFPVEnv) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    reward = env.environment.episode.reward.to(torch.float32).clone()
    return reward, {"milestone": reward}


DIAMOND_NUM_ACTIONS = 25
DIAMOND_PITCH_MAX_DEG: float = 60.0
DIAMOND_STICKY_JUMP_LENGTH: int = 10

DIAMOND_ACTIONS: tuple[tuple[str, tuple[int, int, int, int]], ...] = (
    ("noop",                   (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.NOOP))),
    ("attack",                 (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.BREAK_BLOCK), int(CraftAction.NOOP))),
    ("turn_up",                (int(LocomotionAction.NOOP),          int(LookAction.LOOK_UP),    int(InteractAction.NOOP),        int(CraftAction.NOOP))),
    ("turn_down",              (int(LocomotionAction.NOOP),          int(LookAction.LOOK_DOWN),  int(InteractAction.NOOP),        int(CraftAction.NOOP))),
    ("turn_left",              (int(LocomotionAction.NOOP),          int(LookAction.LOOK_LEFT),  int(InteractAction.NOOP),        int(CraftAction.NOOP))),
    ("turn_right",             (int(LocomotionAction.NOOP),          int(LookAction.LOOK_RIGHT), int(InteractAction.NOOP),        int(CraftAction.NOOP))),
    ("forward",                (int(LocomotionAction.FORWARD),       int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.NOOP))),
    ("back",                   (int(LocomotionAction.BACKWARD),      int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.NOOP))),
    ("left",                   (int(LocomotionAction.STRAFE_LEFT),   int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.NOOP))),
    ("right",                  (int(LocomotionAction.STRAFE_RIGHT),  int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.NOOP))),
    ("jump",                   (int(LocomotionAction.JUMP_FORWARD),  int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.NOOP))),
    ("place_dirt",             (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.PLACE_BLOCK), int(CraftAction.PLACE_DIRT))),
    ("craft_planks",           (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.CRAFT_PLANKS))),
    ("craft_stick",            (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.CRAFT_STICK))),
    ("craft_crafting_table",   (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.CRAFT_CRAFTING_TABLE))),
    ("place_crafting_table",   (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.PLACE_BLOCK), int(CraftAction.PLACE_CRAFTING_TABLE))),
    ("craft_wooden_pickaxe",   (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.CRAFT_WOODEN_PICKAXE))),
    ("craft_stone_pickaxe",    (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.CRAFT_STONE_PICKAXE))),
    ("craft_iron_pickaxe",     (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.CRAFT_IRON_PICKAXE))),
    ("equip_wooden_pickaxe",   (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.EQUIP_WOODEN_PICKAXE))),
    ("equip_stone_pickaxe",    (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.EQUIP_STONE_PICKAXE))),
    ("equip_iron_pickaxe",     (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.EQUIP_IRON_PICKAXE))),
    ("craft_furnace",          (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.CRAFT_FURNACE))),
    ("place_furnace",          (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.PLACE_BLOCK), int(CraftAction.PLACE_FURNACE))),
    ("smelt_iron_ingot",       (int(LocomotionAction.NOOP),          int(LookAction.NOOP),       int(InteractAction.NOOP),        int(CraftAction.SMELT_IRON_INGOT))),
)
assert len(DIAMOND_ACTIONS) == DIAMOND_NUM_ACTIONS, (
    f"expected {DIAMOND_NUM_ACTIONS} diamond actions, got {len(DIAMOND_ACTIONS)}"
)


def _build_diamond_action_table(device: torch.device) -> torch.Tensor:
    codes = [channels for _, channels in DIAMOND_ACTIONS]
    return torch.tensor(codes, dtype=torch.int32, device=device)


@dataclass(frozen=True)
class DiamondEnvConfig(FPVEnvConfig):
    cam_res: tuple[int, int] = (64, 64)
    max_episode_length: int = 36_000
    action_dim: int = 4
    target_milestone: int | None = None
    target_workstation_block: int | None = None
    world_seed: int | None = None
    pitch_max_deg: float | None = None
    sticky_jump_length: int = 0
    move_speed: float | None = None
    look_delta_deg: float | None = None
    use_minecraft_textures: bool = False
    health_reward_scale: float = HEALTH_REWARD_SCALE
    reward_scales: dict[str, float] = field(
        default_factory=lambda: {"milestone": 1.0}
    )


class WarpCraftDiamondEnv(WarpCraftFPVEnv):
    NUM_LOCOMOTION = int(LocomotionAction.NUM_ACTIONS)
    NUM_LOOK = int(LookAction.NUM_ACTIONS)
    NUM_INTERACT = int(InteractAction.NUM_ACTIONS)
    NUM_CRAFT = int(CraftAction.NUM_ACTIONS)

    # `gpu_id` and `rand_seed` place and seed the simulation; the trainers pass
    # their --gpu-id and --seed.
    def __init__(self, *, num_envs: int, exec_mode: int, env_cfg: DiamondEnvConfig,
                 gpu_id: int = 0, rand_seed: int = 42) -> None:
        environment_kwargs: dict[str, object] = {
            "world_seed": env_cfg.world_seed,
            "health_reward_scale": float(env_cfg.health_reward_scale),
            "gpu_id": int(gpu_id),
            "rand_seed": int(rand_seed),
        }
        if env_cfg.pitch_max_deg is not None:
            environment_kwargs["pitch_max_deg"] = float(env_cfg.pitch_max_deg)
        if env_cfg.move_speed is not None:
            environment_kwargs["move_speed"] = float(env_cfg.move_speed)
        if env_cfg.look_delta_deg is not None:
            environment_kwargs["look_delta_deg"] = float(env_cfg.look_delta_deg)
        if env_cfg.use_minecraft_textures:
            environment_kwargs["use_minecraft_textures"] = True
        super().__init__(
            create_diamond_env,
            num_envs=num_envs,
            exec_mode=exec_mode,
            env_cfg=env_cfg,
            reward_fn=_diamond_reward,
            reward_component_names=("milestone",),
            environment_kwargs=environment_kwargs,
            observation_manifest=ObservationManifest(
                state_builder=_diamond_state_builder,
                extras_builders={
                    "inventory":     _diamond_inventory_builder,
                    "equipped":      _diamond_equipped_one_hot_builder,
                    "inventory_max": _diamond_inventory_max_builder,
                    "health":        _diamond_health_builder,
                    "hunger":        _diamond_hunger_builder,
                    "breath":        _diamond_breath_builder,
                    "rnd_state":     _diamond_rnd_state_builder,
                },
            ),
        )
        self.target_milestone = env_cfg.target_milestone
        self.target_workstation_block = env_cfg.target_workstation_block
        self.actions = torch.zeros((self.num_envs, 4), dtype=torch.int32, device=self.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.action_history = torch.zeros(
            (self.num_envs, self.cfg.action_history_len, 4),
            dtype=torch.float32,
            device=self.device,
        )
        self._sticky_jump_length = int(env_cfg.sticky_jump_length)
        self._sticky_jump_counter = torch.zeros(
            (self.num_envs,), dtype=torch.int32, device=self.device,
        )
        # `_max_inventory` is used by the inventory_max obs builder so the
        # policy can see the per-episode maximum item count even after a
        # craft consumes it.  Not a reward — purely an observation feature.
        self._max_inventory = torch.zeros(
            (self.num_envs, INVENTORY_SIZE), dtype=torch.float32, device=self.device,
        )
        self._action_table = _build_diamond_action_table(self.device)

    def step(self, actions: torch.Tensor):
        action_codes = self._discrete_action_codes(actions, self._action_table, "diamond")
        self.actions.copy_(action_codes)
        self._update_action_history(self.actions.to(torch.float32))
        self._write_engine_actions(self.actions)

        prev_selected = self.environment.player.selected_block.clone()
        _craft_channel = self.actions[:, int(ActionChannel.CRAFT)]
        _place_mask = (
            (_craft_channel == int(CraftAction.PLACE_DIRT))
            | (_craft_channel == int(CraftAction.PLACE_CRAFTING_TABLE))
            | (_craft_channel == int(CraftAction.PLACE_FURNACE))
        )

        pre_step = self._capture_pre_step()
        self.environment.step()

        if _place_mask.any():
            self.environment.player.selected_block[_place_mask] = prev_selected[_place_mask]
        self._max_inventory = torch.maximum(
            self._max_inventory,
            self.environment.player.inventory.to(torch.float32),
        )
        reward, reward_components = self.reward_fn(self)

        done = self.environment.episode.done.to(torch.bool).clone()
        target_milestone_reached = _diamond_curriculum_done_mask(
            self.environment.milestones,
            target_milestone=self.target_milestone,
        )
        target_workstation_reached = _diamond_workstation_done_mask(
            self.environment.workstations,
            target_workstation_block=self.target_workstation_block,
        )
        curriculum_target_reached = target_milestone_reached | target_workstation_reached
        done |= curriculum_target_reached
        # Reaching the target ends the episode as a success even on the step
        # that also hits the time limit; reported as a timeout, it was
        # bootstrapped like an unfinished episode.
        time_outs = (self.environment.episode.time_limit.to(torch.bool) & ~curriculum_target_reached).to(torch.float32)

        extras: dict[str, object] = {
            "time_outs": time_outs,
            "target_milestone_reached": target_milestone_reached.to(torch.float32),
            "target_workstation_reached": target_workstation_reached.to(torch.float32),
            "curriculum_target_reached": curriculum_target_reached.to(torch.float32),
        }
        transition = StepTransition(reward, done, time_outs, extras)
        return finalize_step(self, transition, reward_components, pre_step)

    def _terminal_extras(self, world_indices: torch.Tensor) -> dict[str, object]:
        state = DiamondTerminalState.capture(self.environment, world_indices)
        return {"episode_milestones": state.milestones, "terminal_state": state}

    def _reset_worlds(self, world_indices: torch.Tensor) -> None:
        super()._reset_worlds(world_indices)
        self._sticky_jump_counter[world_indices] = 0
        self._max_inventory[world_indices] = 0.0

    def _write_engine_actions(self, actions: torch.Tensor) -> None:
        action_tensor = self.environment.episode.action
        action_tensor.zero_()
        locomotion = actions[:, 0].clamp(0, self.NUM_LOCOMOTION - 1).to(torch.int32)
        if self._sticky_jump_length > 0:
            pressed_jump = locomotion == int(LocomotionAction.JUMP_FORWARD)
            self._sticky_jump_counter = torch.where(
                pressed_jump,
                torch.full_like(self._sticky_jump_counter, self._sticky_jump_length),
                self._sticky_jump_counter,
            )
            sticky_active = self._sticky_jump_counter > 0
            locomotion = torch.where(
                sticky_active,
                torch.full_like(locomotion, int(LocomotionAction.JUMP_FORWARD)),
                locomotion,
            )
            self._sticky_jump_counter = torch.where(
                sticky_active,
                self._sticky_jump_counter - 1,
                self._sticky_jump_counter,
            )
        action_tensor[:, ActionChannel.LOCOMOTION] = locomotion
        action_tensor[:, ActionChannel.LOOK] = actions[:, 1].clamp(0, self.NUM_LOOK - 1).to(torch.int32)
        action_tensor[:, ActionChannel.INTERACT] = actions[:, 2].clamp(0, self.NUM_INTERACT - 1).to(torch.int32)
        action_tensor[:, ActionChannel.CRAFT] = actions[:, 3].clamp(0, self.NUM_CRAFT - 1).to(torch.int32)


def make_diamond_env(
    *,
    num_envs: int,
    exec_mode: int,
    target_milestone: int | None = None,
    target_workstation_block: int | None = None,
    max_episode_length: int | None = None,
    world_seed: int | None = None,
    move_speed: float | None = None,
    look_delta_deg: float | None = None,
    use_minecraft_textures: bool = False,
    cam_res: tuple[int, int] | None = None,
    health_reward_scale: float = HEALTH_REWARD_SCALE,
    gpu_id: int = 0,
    rand_seed: int = 42,
) -> WarpCraftDiamondEnv:
    resolved_max_episode_length = DiamondEnvConfig.max_episode_length
    if max_episode_length is not None:
        resolved_max_episode_length = int(max_episode_length)
    cfg_kwargs: dict = dict(
        max_episode_length=resolved_max_episode_length,
        target_milestone=target_milestone,
        target_workstation_block=target_workstation_block,
        world_seed=world_seed,
        pitch_max_deg=DIAMOND_PITCH_MAX_DEG,
        sticky_jump_length=DIAMOND_STICKY_JUMP_LENGTH,
        move_speed=move_speed,
        look_delta_deg=look_delta_deg,
        use_minecraft_textures=use_minecraft_textures,
        health_reward_scale=health_reward_scale,
    )
    if cam_res is not None:
        cfg_kwargs["cam_res"] = (int(cam_res[0]), int(cam_res[1]))
    return WarpCraftDiamondEnv(
        num_envs=num_envs,
        exec_mode=exec_mode,
        env_cfg=DiamondEnvConfig(**cfg_kwargs),
        gpu_id=gpu_id,
        rand_seed=rand_seed,
    )


# The settings a Diamond policy trained under, saved with its checkpoint so
# the viewer replays it in the same world with the same walk speed, look
# step and pitch limit (it reads env_name for the last). None means the
# environment's default was used.
def diamond_checkpoint_metadata(env: WarpCraftDiamondEnv) -> dict:
    return {
        "env_name": "diamond",
        "diamond_world_seed": env.cfg.world_seed,
        "diamond_move_speed": env.cfg.move_speed,
        "diamond_look_delta_deg": env.cfg.look_delta_deg,
    }


__all__ = [
    "DIAMOND_ACTIONS",
    "DIAMOND_NUM_ACTIONS",
    "DIAMOND_PITCH_MAX_DEG",
    "DIAMOND_STICKY_JUMP_LENGTH",
    "DiamondEnvConfig",
    "WarpCraftDiamondEnv",
    "_diamond_curriculum_done_mask",
    "_diamond_workstation_done_mask",
    "diamond_checkpoint_metadata",
    "make_diamond_env",
]
