from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Annotations only; torch is imported where a policy is built.
    import torch

# Checkpoint formats own their observation building, recurrent memory and
# action expansion. The viewer server consumes the same policy interface
# independently of HTTP/WebSocket transport and environment construction.

class ViewerPolicy:
    # Auto-drive the diamond viewer from a trained PPO checkpoint. Keeps the
    # browser as a passive display; every server tick calls `sample_action`
    # to produce the 4-channel (locomotion, look, interact, craft) tuple the
    # diamond step kernel consumes.
    #
    # Current Diamond checkpoints observe inventory, equipment, the episode's
    # inventory maximum and survival state. Older checkpoints record the
    # inventory/milestones/selected-block layout in resolved_state_dim. Both
    # layouts keep their original model geometry and action expansion.
    #
    # Policy observations are resized to the checkpoint's configured camera
    # resolution while the browser keeps the display render resolution.
    def __init__(self, model, env_name: str, flat_table, *, state_dim: int,
                 image_size: int, sticky_jump_length: int = 0):
        import torch
        from warpcraft.engine.constants import INVENTORY_SIZE
        from warpcraft.env.diamond.kernels import NUM_MILESTONES
        if state_dim not in (INVENTORY_SIZE + NUM_MILESTONES + 1, 3 * INVENTORY_SIZE + 3):
            raise ValueError(f"unsupported Diamond policy state dimension: {state_dim}")
        self._torch = torch
        self.model = model
        self.env_name = env_name
        self._flat_table = flat_table
        self._sticky_jump_length = int(sticky_jump_length)
        self._sticky_jump_counter = 0
        device = next(model.parameters()).device
        self._device = device
        self._state_dim = int(state_dim)
        self._image_size = int(image_size)
        self._max_inventory = torch.zeros((1, INVENTORY_SIZE), device=device)

    def _build_obs(self, environment):
        torch = self._torch
        import torch.nn.functional as F
        from warpcraft.engine.constants import INVENTORY_SIZE
        rgba = environment.frame.rgba[..., :3].permute(0, 3, 1, 2).contiguous().to(torch.float32) / 255.0
        if rgba.shape[-1] != self._image_size or rgba.shape[-2] != self._image_size:
            rgba = F.interpolate(rgba, size=(self._image_size, self._image_size), mode="bilinear", align_corners=False)
        player = environment.player
        inventory = player.inventory.to(device=self._device, dtype=torch.float32)
        if self._state_dim == 3 * INVENTORY_SIZE + 3:
            # Current training observes inventory, equipped one-hot, running
            # inventory maximum, health, hunger and breath in this exact order.
            equipped = F.one_hot(player.selected_block.to(device=self._device, dtype=torch.long).clamp(0, INVENTORY_SIZE - 1),
                                 num_classes=INVENTORY_SIZE).to(torch.float32)
            torch.maximum(self._max_inventory, inventory, out=self._max_inventory)
            state = torch.cat([inventory, equipped, self._max_inventory,
                               player.health.to(device=self._device, dtype=torch.float32).unsqueeze(1),
                               player.hunger.to(device=self._device, dtype=torch.float32).unsqueeze(1),
                               player.air.to(device=self._device, dtype=torch.float32).unsqueeze(1)], dim=1)
        else:
            # Older checkpoints retain the inventory/milestones/selected-block
            # contract recorded by their smaller resolved_state_dim metadata.
            milestones = environment.milestones.to(device=self._device, dtype=torch.float32)
            equipped = player.selected_block.to(device=self._device, dtype=torch.float32).unsqueeze(1)
            state = torch.cat([inventory, milestones, equipped], dim=1)
        return {
            "image": rgba.to(self._device),
            "state": state.to(self._device),
        }

    def sample_action(self, environment) -> tuple[int, int, int, int]:
        # Returns (loco, look, interact, craft) ints.
        from warpcraft.engine.contracts import LocomotionAction
        torch = self._torch
        with torch.no_grad():
            obs = self._build_obs(environment)
            dist = self.model.policy(obs)
            sampled = dist.sample()
        if self._flat_table is not None:
            flat_id = int(sampled.item()) if sampled.dim() == 0 else int(sampled[0].item())
            codes = self._flat_table[flat_id].tolist()
            loco, look, interact, craft = int(codes[0]), int(codes[1]), int(codes[2]), int(codes[3])
        else:
            # Multi-discrete: shape (1, 4)
            row = sampled[0].tolist() if sampled.dim() == 2 else sampled.tolist()
            loco, look, interact, craft = int(row[0]), int(row[1]), int(row[2]), int(row[3])
        if self._sticky_jump_length > 0:
            # Matches WarpCraftDiamondEnv._write_engine_actions: refresh the
            # counter on a jump press, then if the counter is active, force
            # loco to JUMP and decrement. A press gets the full sticky window.
            if loco == int(LocomotionAction.JUMP_FORWARD):
                self._sticky_jump_counter = self._sticky_jump_length
            if self._sticky_jump_counter > 0:
                loco = int(LocomotionAction.JUMP_FORWARD)
                self._sticky_jump_counter -= 1
        return loco, look, interact, craft

    def to_action_step(self, codes: tuple[int, int, int, int]):
        # Build an ActionStep-compatible tuple for the viewer's existing
        # debug-logging plumbing (so `Pointing at: X` style logs still fire).
        from warpcraft.engine.contracts import ActionStep, InteractAction, LocomotionAction, LookAction
        loco, look, interact, _craft = codes
        return ActionStep(
            locomotion=LocomotionAction(loco),
            look=LookAction(look),
            interact=InteractAction(interact),
        )

    def reset_episode_state(self) -> None:
        # Called when the env resets (e.g., R key in browser) so per-episode
        # wrapper state doesn't leak across episodes.
        self._sticky_jump_counter = 0
        self._max_inventory.zero_()

    # Expand one flat Diamond action into the four engine channels, applying
    # the training wrapper's sticky jump: a jump press holds the jump for the
    # sticky window.
    def _expand_flat_action(self, flat_id: int) -> tuple[int, int, int, int]:
        from warpcraft.engine.contracts import LocomotionAction
        codes = self._flat_table[flat_id].tolist()
        loco, look, interact, craft = int(codes[0]), int(codes[1]), int(codes[2]), int(codes[3])
        if self._sticky_jump_length > 0:
            if loco == int(LocomotionAction.JUMP_FORWARD):
                self._sticky_jump_counter = self._sticky_jump_length
            if self._sticky_jump_counter > 0:
                loco = int(LocomotionAction.JUMP_FORWARD)
                self._sticky_jump_counter -= 1
        return loco, look, interact, craft

    def write_actions(self, action_t, codes: tuple[int, int, int, int]) -> None:
        # Write all four channels — diamond has the CRAFT channel (3); other
        # envs with fewer channels silently skip channels ≥ action_t.shape[1].
        loco, look, interact, craft = codes
        action_t[0, 0] = int(loco)
        if action_t.shape[1] > 1:
            action_t[0, 1] = int(look)
        if action_t.shape[1] > 2:
            action_t[0, 2] = int(interact)
        if action_t.shape[1] > 3:
            action_t[0, 3] = int(craft)


class ModernPPOViewerPolicy(ViewerPolicy):
    # Drives the diamond viewer from a modern `warpcraft.train.ppo` agent (shared IMPALA
    # encoder + trunk-based actor/critic — the network the live diamond runs
    # use), as opposed to the legacy `warpcraft.train.torch_ppo.DiamondActorCritic` the
    # base ViewerPolicy expects. Reuses the base class's action expansion,
    # sticky-jump rule, debug plumbing and 387-field observation:
    # obs the trainer fed — concat(inventory, equipped one-hot, running
    # inventory_max, health, hunger, breath) — and calls `agent.act()` instead
    # of a `.policy()` head. The wrapper tracks inventory_max as a per-episode
    # running maximum, which the shared observation path maintains on device.
    # Recurrent agents step through `act_recurrent()` and keep their LSTM
    # state until the episode resets.
    def __init__(self, agent, flat_table, sticky_jump_length: int = 0, image_size: int = 32):
        from warpcraft.engine.constants import INVENTORY_SIZE
        super().__init__(agent, "diamond", flat_table, state_dim=3 * INVENTORY_SIZE + 3,
                         image_size=image_size, sticky_jump_length=sticky_jump_length)
        self._hidden = agent.initial_hidden(1) if agent.recurrent else None

    def reset_episode_state(self) -> None:
        super().reset_episode_state()
        if self._hidden is not None:
            self._hidden = self.model.initial_hidden(1)

    def sample_action(self, environment) -> tuple[int, int, int, int]:
        torch = self._torch
        with torch.no_grad():
            obs = self._build_obs(environment)
            if self._hidden is not None:
                action, _logp, _value, self._hidden = self.model.act_recurrent(
                    obs["image"], obs["state"], self._hidden, deterministic=False,
                )
            else:
                action, _logp, _value = self.model.act(obs["image"], obs["state"], deterministic=False)
        return self._expand_flat_action(int(action.reshape(-1)[0].item()))


class FlashSACViewerPolicy(ViewerPolicy):
    # Drives the Diamond viewer from a `warpcraft.train.sac` agent. FlashSAC
    # trains on the same image and the same 387-field vector (inventory,
    # equipped one-hot, running inventory maximum, health, hunger, breath)
    # as modern PPO, so it shares that observation and the flat action
    # expansion; its categorical actor samples through `agent.act()`.
    def __init__(self, agent, flat_table, sticky_jump_length: int = 0, image_size: int = 64):
        from warpcraft.engine.constants import INVENTORY_SIZE
        super().__init__(agent, "diamond", flat_table, state_dim=3 * INVENTORY_SIZE + 3,
                         image_size=image_size, sticky_jump_length=sticky_jump_length)

    def sample_action(self, environment) -> tuple[int, int, int, int]:
        obs = self._build_obs(environment)
        action = self.model.act(obs["image"], obs["state"], deterministic=False)
        return self._expand_flat_action(int(action.reshape(-1)[0].item()))


class WarpCraftFPVEnvViewerPolicy:
    # Generic viewer policy for any WarpCraftFPVEnv-wrapped environment.
    # Delegates obs-building to wrapper._build_obs() and action-writing to
    # wrapper._write_engine_actions() so this class stays env-agnostic.
    # Supports both non-recurrent and LSTM (recurrent=True) models.
    def __init__(self, model, wrapper) -> None:
        import torch
        self._torch = torch
        self.model = model
        self._wrapper = wrapper
        self._device = next(model.parameters()).device
        self._hidden = model.initial_hidden(1) if getattr(model, "recurrent", False) else None
        self._last_raw_action: "torch.Tensor | None" = None

    def _get_obs(self) -> "dict[str, torch.Tensor]":
        import torch.nn.functional as F
        obs = self._wrapper._build_obs()
        # Viewer renders at display resolution; policy CNN expects training cam_res.
        cam_h, cam_w = self._wrapper.cfg.cam_res
        img = obs["image"]
        if img.shape[-2] != cam_h or img.shape[-1] != cam_w:
            img = F.interpolate(img, size=(cam_h, cam_w), mode="bilinear", align_corners=False)
        return {"image": img.to(self._device), "state": obs["state"].to(self._device)}

    def _get_dist(self, obs):
        # LSTM / non-recurrent step. Overridden by the transformer variant
        # below, which swaps in a KV-cache step instead of an LSTM hidden
        # state — everything else in sample_action is shared.
        if self._hidden is not None:
            dist, _value, self._hidden = self.model.step_recurrent(obs, self._hidden)
        else:
            dist = self.model.policy(obs)
        return dist

    def _before_obs(self) -> None:
        # Hook for subclasses that need to act before this step's
        # observation is built — e.g. the transformer variant resetting the
        # live environment in lockstep with its recurrent-state boundary.
        # No-op here: the LSTM/non-recurrent path has no such boundary.
        pass

    def sample_action(self, environment) -> tuple[int, int, int, int]:
        from warpcraft.engine.contracts import LocomotionAction, LookAction
        torch = self._torch
        self._before_obs()
        with torch.no_grad():
            obs = self._get_obs()
            dist = self._get_dist(obs)
            raw = dist.mean.clamp(-1.0, 1.0)  # (1, 2)
        self._last_raw_action = raw
        self._wrapper.last_actions.copy_(raw)
        self._wrapper._update_action_history(raw)
        threshold = self._wrapper.cfg.action_threshold
        fwd = float(raw[0, 0].item())
        turn = float(raw[0, 1].item())
        loco = 0
        look = 0
        if fwd > threshold:
            loco = int(LocomotionAction.FORWARD)
        elif fwd < -threshold:
            loco = int(LocomotionAction.BACKWARD)
        if turn > threshold:
            look = int(LookAction.LOOK_RIGHT)
        elif turn < -threshold:
            look = int(LookAction.LOOK_LEFT)
        return loco, look, 0, 0

    def to_action_step(self, codes: tuple[int, int, int, int]):
        from warpcraft.engine.contracts import ActionStep, InteractAction, LocomotionAction, LookAction
        loco, look, interact, _craft = codes
        return ActionStep(
            locomotion=LocomotionAction(loco),
            look=LookAction(look),
            interact=InteractAction(interact),
        )

    def write_actions(self, action_t, codes: tuple[int, int, int, int]) -> None:
        # action_t is environment.episode.action — the same tensor _write_engine_actions
        # targets — so calling it here (after clear_actions) writes the final values.
        if self._last_raw_action is not None:
            self._wrapper._write_engine_actions(self._last_raw_action)

    def reset_episode_state(self) -> None:
        if self._hidden is not None:
            self._hidden = self.model.initial_hidden(1)
        self._wrapper.last_actions.zero_()
        self._wrapper.action_history.zero_()


class WarpCraftFPVEnvTransformerViewerPolicy(WarpCraftFPVEnvViewerPolicy):
    # Transformer-policy variant (warpcraft.train.torch_ppo_transf's
    # TorchActorCriticTransformer): drives step_recurrent(obs, kv_cache,
    # step_count) with a locally tracked KV cache and step counter, instead
    # of the base class's LSTM hidden state.
    #
    # The engine's own step-count timeout is disabled for every policy-driven
    # viewer session (see viewer_tuned_movement's max_episode_steps
    # override), so unlike training's _collect_rollout this can't read
    # environment.player.step_count directly — it would grow past the
    # model's fixed episode_length with no natural reset. Instead this
    # tracks its own counter and, every episode_length steps, resets both
    # the model's recurrent state AND the live environment together
    # (_before_obs) — matching what the model was actually trained on (a
    # fresh episode starting exactly when its context resets), rather than
    # asking it to keep navigating a maze it's already fully explored with
    # zero memory of having done so.
    def __init__(self, model, wrapper) -> None:
        super().__init__(model, wrapper)
        self._episode_length = int(model.episode_length)
        self._step_count = 0
        self._kv_cache = model.initial_kv_cache(1)

    def _before_obs(self) -> None:
        if self._step_count > 0 and self._step_count % self._episode_length == 0:
            self._wrapper.reset()
            self._kv_cache = self.model.initial_kv_cache(1)

    def _get_dist(self, obs):
        torch = self._torch
        pos = self._step_count % self._episode_length
        step_count_t = torch.tensor([pos], dtype=torch.long, device=self._device)
        dist, _value, self._kv_cache = self.model.step_recurrent(obs, self._kv_cache, step_count_t)
        self._step_count += 1
        return dist

    def reset_episode_state(self) -> None:
        self._step_count = 0
        self._kv_cache = self.model.initial_kv_cache(1)
        self._wrapper.last_actions.zero_()
        self._wrapper.action_history.zero_()


def read_checkpoint_env_params(checkpoint_path: str) -> dict:
    # Lightweight peek at a training checkpoint's saved env-config metadata
    # (world seed, walk speed, look delta) so the viewer can rebuild its env
    # with exactly the settings the policy trained under. Weights are not
    # loaded here — that happens in `load_viewer_policy` after the env is up.
    #
    # Also merges in the sidecar JSON (`<checkpoint>.metadata.json`) so
    # checkpoints copied from the H100 that pre-date in-checkpoint metadata
    # still surface their env-config to the viewer. Sidecar wins on conflict
    # (matches `load_viewer_policy`'s precedence).
    import json
    import pathlib
    import torch

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    sidecar_path = pathlib.Path(str(checkpoint_path) + ".metadata.json")
    if sidecar_path.exists():
        ckpt = {**ckpt, **json.loads(sidecar_path.read_text())}
    return {
        "env_name": ckpt.get("env_name"),
        "diamond_world_seed": ckpt.get("diamond_world_seed"),
        "diamond_move_speed": ckpt.get("diamond_move_speed"),
        "diamond_look_delta_deg": ckpt.get("diamond_look_delta_deg"),
    }


def load_viewer_policy(checkpoint_path: str, environment):
    # Rebuild the matching actor-critic from the saved checkpoint metadata
    # and load its weights. Checkpoint families are dispatched by metadata and payload shape:
    #
    #   PPO             — `warpcraft.train.torch_ppo` saves `model_state_dict`
    #                     plus scalar metadata (env_name, resolved_state_dim,
    #                     …). No type marker; the legacy default.
    #   PPO transformer — `warpcraft.train.torch_ppo_transf` saves
    #                     `model_state_dict` plus a `model_kind="ppo_transformer"`
    #                     marker and transformer_dim/heads/layers, needed to
    #                     rebuild TorchActorCriticTransformer's shapes (no
    #                     single state_dict tensor recovers all three the way
    #                     the LSTM path recovers lstm_hidden from one weight).
    #   FlashSAC        — `warpcraft.train.sac` saves `agent` plus a
    #                     `model_kind="flashsac"` marker and its config.
    #   DreamerV3       — `warpcraft.train.dreamerv3` saves `agent_state_dict`
    #                     plus a `model_kind="dreamerv3"` marker and the
    #                     model_size preset needed to rebuild the agent
    #                     (state_dict shapes alone don't recover RSSM/encoder
    #                     dimensions cleanly).
    #
    # Detection precedence:
    #   1. Sidecar JSON next to the checkpoint (`<checkpoint>.metadata.json`)
    #      — write this when copying older checkpoints from the H100 that
    #      pre-date the in-checkpoint metadata. Schema:
    #          {"model_kind": "dreamerv3", "model_size": "size50M",
    #           "env_name": "diamond", "diamond_world_seed": 6,
    #           "diamond_move_speed": 12.951, "diamond_look_delta_deg": 15.0}
    #   2. `model_kind` key inside the checkpoint payload itself.
    #   3. Structural fallback: presence of `agent_state_dict` ⇒ DreamerV3,
    #      `model_state_dict` ⇒ PPO. Catches checkpoints that pre-date both
    #      mechanisms above without needing manual tagging. (torch_ppo_transf
    #      checkpoints always carry the model_kind marker — they're new
    #      enough that there's no pre-marker checkpoint to fall back for.)
    #
    # Returns a `ViewerPolicy`/`WarpCraftFPVEnvViewerPolicy`-family object or
    # `DreamerViewerPolicy`. All expose the same public surface so the rest
    # of the viewer is policy-class agnostic.
    import json
    import pathlib
    import torch

    # The policy runs where the environment does. Picking the first CUDA
    # device whenever one existed broke a CPU environment on a CUDA host and
    # an environment on any other GPU.
    device = environment.torch_device
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    sidecar_path = pathlib.Path(str(checkpoint_path) + ".metadata.json")
    sidecar = {}
    if sidecar_path.exists():
        sidecar = json.loads(sidecar_path.read_text())
        # Sidecar wins; layer it onto the in-checkpoint metadata so
        # downstream loaders see the merged view.
        ckpt = {**ckpt, **sidecar}

    if "model_kind" in ckpt:
        model_kind = str(ckpt["model_kind"])
    elif "agent_state_dict" in ckpt:
        model_kind = "dreamerv3"
    else:
        model_kind = "ppo"

    if model_kind == "dreamerv3":
        return _load_dreamerv3_viewer_policy(ckpt, device)
    if model_kind == "flashsac":
        return _load_flashsac_viewer_policy(ckpt, device, environment)
    if model_kind == "ppo_transformer":
        return _load_ppo_transformer_viewer_policy(ckpt, device, environment)
    return _load_ppo_viewer_policy(ckpt, device, environment)


def _load_modern_ppo_viewer_policy(ckpt, device, environment) -> "ModernPPOViewerPolicy":
    # Modern warpcraft.train.ppo stack (shared IMPALA encoder + trunk-based actor/critic).
    # Rebuild the net from the checkpoint's saved config, load ckpt["agent"]
    # (PPOAgent maps torch.compile key names itself), and drive the env with
    # agent.act() or, for recurrent agents, act_recurrent(). Action set + sticky-jump come from the diamond RL
    # wrapper so the 25→4-channel expansion matches training exactly.
    import torch
    from warpcraft.train.ppo.config import saved_ppo_config
    from warpcraft.train.ppo.agent import PPOAgent
    # Use the public training re-exports for the action table and sticky-jump
    # constant; their lazy resolution supports either module import order.
    from warpcraft.train.envs import DIAMOND_ACTIONS, DIAMOND_STICKY_JUMP_LENGTH

    cfg = saved_ppo_config(ckpt["config"])
    from warpcraft.train.diamond_options import configure_cave_light_gamma
    configure_cave_light_gamma(environment, cfg.render_gamma)
    cfg.device = str(device)
    cfg.compile_mode = ""        # single-step playback: no torch.compile
    cfg.use_amp = False          # deterministic eager forward in the viewer
    agent = PPOAgent(cfg)
    agent.load_state_dict(ckpt["agent"], strict=True)
    agent.eval()
    flat_table = torch.tensor(
        [channels for _, channels in DIAMOND_ACTIONS],
        dtype=torch.int32, device=device,
    )
    return ModernPPOViewerPolicy(
        agent, flat_table, sticky_jump_length=DIAMOND_STICKY_JUMP_LENGTH,
        image_size=int(cfg.image_size),
    )


def _load_flashsac_viewer_policy(ckpt, device, environment) -> "FlashSACViewerPolicy":
    # Rebuild the FlashSAC agent from the checkpoint's saved config and load
    # its weights; the training-only optimizer state stays unread.
    import dataclasses
    import torch
    from warpcraft.train.envs import DIAMOND_ACTIONS, DIAMOND_STICKY_JUMP_LENGTH
    from warpcraft.train.sac.agent import FlashSACAgent
    from warpcraft.train.sac.config import FlashSACConfig

    if getattr(environment, "env_name", None) != "diamond":
        raise ValueError("FlashSAC policy-play is wired for Diamond only")
    field_names = {f.name for f in dataclasses.fields(FlashSACConfig)}
    cfg = FlashSACConfig(**{k: v for k, v in dict(ckpt["config"]).items() if k in field_names})
    cfg.device = str(device)
    agent = FlashSACAgent(cfg)
    agent.load_state_dict(ckpt["agent"], strict=True)
    agent.eval()
    flat_table = torch.tensor([channels for _, channels in DIAMOND_ACTIONS], dtype=torch.int32, device=device)
    return FlashSACViewerPolicy(agent, flat_table, sticky_jump_length=DIAMOND_STICKY_JUMP_LENGTH,
                                image_size=int(cfg.image_size))


def _load_ppo_viewer_policy(ckpt, device, environment=None) -> "ViewerPolicy":
    import torch

    # Modern warpcraft.train.ppo checkpoints save {"model_kind":"ppo","agent":...,
    # "config":{"impala_channels",...}} — a different stack than the legacy
    # warpcraft.train.torch_ppo DiamondActorCritic handled below. Dispatch on format.
    cfg_dict = ckpt.get("config")
    if isinstance(cfg_dict, dict) and "impala_channels" in cfg_dict and "agent" in ckpt:
        return _load_modern_ppo_viewer_policy(ckpt, device, environment)

    from warpcraft.train.configs import PPOTrainConfig
    from warpcraft.train.envs import DIAMOND_ACTIONS, DIAMOND_STICKY_JUMP_LENGTH
    from warpcraft.train.torch_ppo import DiamondActorCritic

    env_name = str(ckpt.get("env_name", "diamond"))
    state_dim = int(ckpt.get("resolved_state_dim", 387))
    config = PPOTrainConfig(state_dim=state_dim)
    flat_table = None
    sticky_jump_length = 0
    if env_name in ("diamond", "diamond_flat", "diamond_level_1"):
        model = DiamondActorCritic(config).to(device)
        flat_table = torch.tensor(
            [channels for _, channels in DIAMOND_ACTIONS],
            dtype=torch.int32,
            device=device,
        )
        sticky_jump_length = DIAMOND_STICKY_JUMP_LENGTH
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict)
        model.eval()
        return ViewerPolicy(model, env_name, flat_table, state_dim=state_dim, image_size=32,
                            sticky_jump_length=sticky_jump_length)
    elif env_name == "new_memory_maze":
        from warpcraft.train.configs import PPOTrainConfig
        from warpcraft.train.envs import FPVEnvConfig, WarpCraftFPVEnv
        from warpcraft.train.torch_ppo import TorchActorCriticSingleTrunk
        state_dict = ckpt.get("model_state_dict", ckpt)
        # A recurrent run's weights carry its LSTM, whose size they also give;
        # a feed-forward run has none, and reading it raised KeyError.
        if "lstm.weight_hh_l0" in state_dict:
            config = PPOTrainConfig(state_dim=state_dim, recurrent=True,
                                    lstm_hidden=int(state_dict["lstm.weight_hh_l0"].shape[1]))
        else:
            config = PPOTrainConfig(state_dim=state_dim, recurrent=False)
        model = TorchActorCriticSingleTrunk(config).to(device)
        model.load_state_dict(state_dict)
        model.eval()
        wrapper = WarpCraftFPVEnv(
            environment,
            num_envs=1,
            env_cfg=FPVEnvConfig(),
            reward_fn=lambda _: (torch.zeros(1), {}),
            reward_component_names=(),
        )
        return WarpCraftFPVEnvViewerPolicy(model, wrapper)
    else:
        raise ValueError(
            f"policy-play not wired for env_name {env_name!r}; expected diamond or new_memory_maze"
        )


def _load_ppo_transformer_viewer_policy(ckpt, device, environment) -> "WarpCraftFPVEnvTransformerViewerPolicy":
    # warpcraft.train.torch_ppo_transf checkpoints (model_kind="ppo_transformer").
    # Only new_memory_maze is supported — that's the only env this training
    # lane targets (see torch_ppo_transf.py's module docstring on why its
    # design leans on fixed-length, non-early-terminating episodes).
    import torch

    from warpcraft.train.envs import FPVEnvConfig, WarpCraftFPVEnv
    from warpcraft.train.torch_ppo_transf import PPOTransformerTrainConfig, TorchActorCriticTransformer

    env_name = str(ckpt.get("env_name", "new_memory_maze"))
    if env_name != "new_memory_maze":
        raise ValueError(
            f"ppo_transformer policy-play not wired for env_name {env_name!r}; expected new_memory_maze"
        )
    state_dict = ckpt.get("model_state_dict", ckpt)
    config = PPOTransformerTrainConfig(
        state_dim=int(ckpt.get("resolved_state_dim", 6)),
        episode_length=int(ckpt["episode_length"]),
        transformer_dim=int(ckpt["transformer_dim"]),
        transformer_heads=int(ckpt["transformer_heads"]),
        transformer_layers=int(ckpt["transformer_layers"]),
    )
    model = TorchActorCriticTransformer(config).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    wrapper = WarpCraftFPVEnv(
        environment,
        num_envs=1,
        env_cfg=FPVEnvConfig(),
        reward_fn=lambda _: (torch.zeros(1), {}),
        reward_component_names=(),
    )
    return WarpCraftFPVEnvTransformerViewerPolicy(model, wrapper)


def _load_dreamerv3_viewer_policy(ckpt, device) -> "DreamerViewerPolicy":
    import gymnasium as gym
    import numpy as np
    import torch

    from warpcraft.engine.constants import INVENTORY_SIZE
    from warpcraft.train.dreamerv3 import DreamerV3Overrides, build_dreamerv3_config
    from warpcraft.train.dreamerv3._vendored import Dreamer
    from warpcraft.train.dreamerv3.batched_env import _OneHotDiscreteSpace
    from warpcraft.train.envs import DIAMOND_ACTIONS, DIAMOND_STICKY_JUMP_LENGTH

    model_size = str(ckpt.get("model_size", "size12M"))
    # Reconstruct the obs_space DreamerV3's MultiEncoder expects. Has to
    # match exactly the keys + shapes BatchedDiamondEnv published during
    # training, since the encoder built from this space defines tensor
    # shapes baked into the loaded state_dict.
    obs_space = gym.spaces.Dict({
        "image": gym.spaces.Box(0, 255, shape=(64, 64, 3), dtype=np.uint8),
        "is_first": gym.spaces.Box(0, 1, shape=(), dtype=bool),
        "is_last": gym.spaces.Box(0, 1, shape=(), dtype=bool),
        "is_terminal": gym.spaces.Box(0, 1, shape=(), dtype=bool),
        "inventory": gym.spaces.Box(-np.inf, np.inf, shape=(INVENTORY_SIZE,), dtype=np.float32),
        "equipped": gym.spaces.Box(-np.inf, np.inf, shape=(INVENTORY_SIZE,), dtype=np.float32),
        "inventory_max": gym.spaces.Box(-np.inf, np.inf, shape=(INVENTORY_SIZE,), dtype=np.float32),
        "health": gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32),
        "hunger": gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32),
        "breath": gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32),
    })
    act_space = _OneHotDiscreteSpace(len(DIAMOND_ACTIONS))

    # `compile=False` because the viewer ticks one step at a time; the
    # compile overhead dwarfs any per-step gain at batch_size=1.
    overrides = DreamerV3Overrides(
        device=str(device),
        model_size=model_size,
        compile=False,
    )
    config = build_dreamerv3_config(overrides)
    agent = Dreamer(config.model, obs_space, act_space).to(device)
    agent.load_state_dict(ckpt["agent_state_dict"], strict=False)
    agent.eval()

    flat_table = torch.tensor(
        [channels for _, channels in DIAMOND_ACTIONS],
        dtype=torch.int32,
        device=device,
    )
    return DreamerViewerPolicy(
        agent, flat_table, sticky_jump_length=DIAMOND_STICKY_JUMP_LENGTH,
    )


class DreamerViewerPolicy:
    # Auto-drive the diamond viewer from a trained DreamerV3 checkpoint.
    #
    # Same `sample_action` / `reset_episode_state` / `write_actions` /
    # `to_action_step` surface as `ViewerPolicy` (the PPO viewer) so the
    # rest of the viewer code is policy-class agnostic. Differences vs
    # PPO that drove this needing its own class:
    #   - DreamerV3 inference is *stateful*: `agent.act` returns a new
    #     latent state (stoch + deter) that has to be threaded into the
    #     next call. the legacy Diamond PPO actor is feedforward.
    #   - Different obs format: HWC uint8 image (vs CHW float), separate
    #     inventory / equipped / inventory_max / vitals keys (vs a single
    #     fused `state` vector), and an `is_first` flag the RSSM needs to
    #     hard-reset its prior on episode boundaries.
    def __init__(self, agent, flat_table, sticky_jump_length: int = 0):
        import torch
        from warpcraft.engine.constants import INVENTORY_SIZE
        self._torch = torch
        self.agent = agent
        self.env_name = "diamond"
        self._flat_table = flat_table
        self._sticky_jump_length = int(sticky_jump_length)
        self._sticky_jump_counter = 0
        self._device = next(agent.parameters()).device
        # Latent state carried across calls. RSSM resets internally when
        # the trans we hand it has `is_first=True` (see _build_trans).
        self._agent_state = agent.get_initial_state(1)
        self._is_first = True
        # Mirror WarpCraftDiamondEnv's per-episode running max — the
        # training-time obs path keeps it across crafting consumption,
        # so the viewer has to too or the policy receives obs out of its
        # training distribution.
        self._inventory_size = int(INVENTORY_SIZE)
        self._max_inventory = torch.zeros(
            (1, self._inventory_size), dtype=torch.float32, device=self._device,
        )

    def _build_trans(self, environment):
        torch = self._torch
        import torch.nn.functional as F
        from tensordict import TensorDict
        # Image: warpcraft frame is (1, H, W, 4) uint8. Take RGB, resize
        # to the 64×64 cam_res training used, keep uint8 + HWC layout
        # (DreamerV3 preprocess divides by 255 internally).
        rgba = environment.frame.rgba[..., :3]
        if rgba.shape[-3] != 64 or rgba.shape[-2] != 64:
            rgba_chw = rgba.permute(0, 3, 1, 2).to(torch.float32)
            rgba_chw = F.interpolate(rgba_chw, size=(64, 64), mode="nearest")
            rgba = rgba_chw.clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()
        image = rgba.to(self._device)

        player = environment.player
        inventory = player.inventory.to(torch.float32).to(self._device)
        # Update running max BEFORE building the obs so the policy sees
        # the inclusive max.
        self._max_inventory = torch.maximum(self._max_inventory, inventory)
        equipped_one_hot = torch.nn.functional.one_hot(
            player.selected_block.to(torch.long).clamp_(0, self._inventory_size - 1),
            num_classes=self._inventory_size,
        ).to(torch.float32).to(self._device)
        health = player.health.to(torch.float32).unsqueeze(1).to(self._device)
        hunger = player.hunger.to(torch.float32).unsqueeze(1).to(self._device)
        breath = player.air.to(torch.float32).unsqueeze(1).to(self._device)

        is_first = torch.tensor([[self._is_first]], dtype=torch.bool, device=self._device)
        is_last = torch.tensor([[False]], dtype=torch.bool, device=self._device)
        is_terminal = torch.tensor([[False]], dtype=torch.bool, device=self._device)
        reward = torch.zeros((1, 1), dtype=torch.float32, device=self._device)

        return TensorDict({
            "image": image,
            "inventory": inventory,
            "equipped": equipped_one_hot,
            "inventory_max": self._max_inventory.clone(),
            "health": health,
            "hunger": hunger,
            "breath": breath,
            "reward": reward,
            "is_first": is_first,
            "is_last": is_last,
            "is_terminal": is_terminal,
        }, batch_size=(1,), device=self._device)

    def sample_action(self, environment) -> tuple[int, int, int, int]:
        from warpcraft.engine.contracts import LocomotionAction
        torch = self._torch
        with torch.no_grad():
            trans = self._build_trans(environment)
            action, self._agent_state = self.agent.act(
                trans, self._agent_state, eval=False, temperature=0.2,
            )
        # `action` is a one-hot Categorical sample of shape (1, num_actions).
        flat_id = int(action[0].argmax().item())
        codes = self._flat_table[flat_id].tolist()
        loco, look, interact, craft = int(codes[0]), int(codes[1]), int(codes[2]), int(codes[3])
        # First call has is_first=True; subsequent calls in the same
        # episode are False until reset_episode_state() flips it back.
        self._is_first = False
        if self._sticky_jump_length > 0:
            if loco == int(LocomotionAction.JUMP_FORWARD):
                self._sticky_jump_counter = self._sticky_jump_length
            if self._sticky_jump_counter > 0:
                loco = int(LocomotionAction.JUMP_FORWARD)
                self._sticky_jump_counter -= 1
        return loco, look, interact, craft

    def to_action_step(self, codes: tuple[int, int, int, int]):
        from warpcraft.engine.contracts import ActionStep, InteractAction, LocomotionAction, LookAction
        loco, look, interact, _craft = codes
        return ActionStep(
            locomotion=LocomotionAction(loco),
            look=LookAction(look),
            interact=InteractAction(interact),
        )

    def reset_episode_state(self) -> None:
        # Triggered when the env resets (R key in browser). Clears RSSM
        # latent state, sticky-jump counter, and per-episode inventory max
        # so the next action is rolled out from a clean prior.
        self._sticky_jump_counter = 0
        self._is_first = True
        self._agent_state = self.agent.get_initial_state(1)
        self._max_inventory.zero_()

    def write_actions(self, action_t, codes: tuple[int, int, int, int]) -> None:
        loco, look, interact, craft = codes
        action_t[0, 0] = int(loco)
        if action_t.shape[1] > 1:
            action_t[0, 1] = int(look)
        if action_t.shape[1] > 2:
            action_t[0, 2] = int(interact)
        if action_t.shape[1] > 3:
            action_t[0, 3] = int(craft)
