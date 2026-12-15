from __future__ import annotations

# PyTorch PPO lane modeled after the Genesis escape-room setup.
#
#     FPV rollout collection
#         -> CNN actor/critic
#         -> clipped-surrogate PPO update
#         -> metrics dict / CLI entry point
import argparse
from warpcraft.train.diamond_options import MINECRAFT_TEXTURE_HELP
from dataclasses import asdict, replace
from pathlib import Path

import time

import torch
import torch.nn as nn

from warpcraft.engine.constants import BLOCK_CRAFTING_TABLE, BLOCK_FURNACE

from .configs import (
    LOG_STD_MAX,
    LOG_STD_MIN,
    PPOTrainConfig,
    make_diamond_env,
    make_escape_room_env,
    make_globo_env,
    make_legacy_escape_room_env,
    make_many_rooms_env,
    make_memory_maze_env,
    make_new_memory_maze_env,
)
from .envs import DIAMOND_NUM_ACTIONS, GLOBO_CHANNEL_SIZES, GLOBO_NUM_ACTIONS
from .rnd import RNDState


class TorchActorCritic(nn.Module):
    # Separate actor/critic towers with the same CNN geometry Genesis uses.
    def __init__(self, config: PPOTrainConfig) -> None:
        super().__init__()
        self.actor_cnn = self._make_cnn(config.image_channels)
        self.critic_cnn = self._make_cnn(config.image_channels)
        self.actor_mlp = self._make_mlp(512 + config.state_dim, config.action_dim)
        self.critic_mlp = self._make_critic(512 + config.state_dim)
        self.log_std = nn.Parameter(torch.full((config.action_dim,), float(torch.log(torch.tensor(config.init_noise_std)))))

    @staticmethod
    def _make_cnn(in_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Flatten(),
        )

    @staticmethod
    def _make_mlp(in_dim: int, out_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, out_dim),
        )

    @staticmethod
    def _make_critic(in_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def _actor_features(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        image = self.actor_cnn(obs["image"])
        return torch.cat([image, obs["state"]], dim=1)

    def _critic_features(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        image = self.critic_cnn(obs["image"])
        return torch.cat([image, obs["state"]], dim=1)

    def policy(self, obs: dict[str, torch.Tensor]):
        mean = self.actor_mlp(self._actor_features(obs))
        std = gaussian_policy_std(self.log_std).expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def value(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.critic_mlp(self._critic_features(obs)).squeeze(-1)


class TorchActorCriticSingleTrunk(nn.Module):
    # Shared CNN trunk with separate actor/critic MLP heads.
    # When config.recurrent=True an LSTM sits between the trunk and the heads.
    # Recurrent path: step_recurrent() for rollout collection, forward_sequence() for BPTT.
    # Non-recurrent path: policy() and value() as before.
    def __init__(self, config: PPOTrainConfig) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(config.image_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Flatten(),
        )
        feat_dim = 512 + config.state_dim
        self.recurrent = bool(config.recurrent)
        if self.recurrent:
            self.lstm = nn.LSTM(feat_dim, config.lstm_hidden)
            head_in = config.lstm_hidden
        else:
            self.lstm = None
            head_in = feat_dim
        self.actor_mlp = nn.Sequential(
            nn.Linear(head_in, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, config.action_dim),
        )
        self.critic_mlp = nn.Sequential(
            nn.Linear(head_in, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((config.action_dim,), float(torch.log(torch.tensor(config.init_noise_std)))))

    def _features(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([self.cnn(obs["image"]), obs["state"]], dim=1)

    def initial_hidden(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Returns zero (h, c) LSTM state for n environments.
        device = next(self.parameters()).device
        h = torch.zeros(1, n, self.lstm.hidden_size, device=device)
        return (h, h.clone())

    def step_recurrent(
        self,
        obs: dict[str, torch.Tensor],
        hidden: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.distributions.Normal, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # Single LSTM step for rollout collection: returns (dist, value, new_hidden).
        feat = self._features(obs)  # [N, feat_dim]
        out, new_hidden = self.lstm(feat.unsqueeze(0), hidden)  # out: [1, N, lstm_hidden]
        trunk = out.squeeze(0)  # [N, lstm_hidden]
        mean = self.actor_mlp(trunk)
        std = gaussian_policy_std(self.log_std).expand_as(mean)
        return torch.distributions.Normal(mean, std), self.critic_mlp(trunk).squeeze(-1), new_hidden

    def forward_sequence(
        self,
        obs_seq: dict[str, torch.Tensor],
        h0: tuple[torch.Tensor, torch.Tensor],
        done_seq: torch.Tensor,
        timeout_seq: torch.Tensor,
    ) -> torch.Tensor:
        # BPTT: CNN batched over all T*N, LSTM stepped with boundary zeroing.
        # Returns trunk outputs [T, N, lstm_hidden].
        T, N = done_seq.shape
        img_flat = obs_seq["image"].reshape(T * N, *obs_seq["image"].shape[2:])
        state_flat = obs_seq["state"].reshape(T * N, -1)
        feat_flat = torch.cat([self.cnn(img_flat), state_flat], dim=1)  # [T*N, feat_dim]
        feat_seq = feat_flat.reshape(T, N, -1)  # [T, N, feat_dim]
        h = h0
        outs = []
        for t in range(T):
            if t > 0:
                keep = (1.0 - (done_seq[t - 1] + timeout_seq[t - 1]).clamp(0.0, 1.0)).view(1, N, 1)
                h = (h[0] * keep, h[1] * keep)
            out, h = self.lstm(feat_seq[t : t + 1], h)  # [1, N, lstm_hidden]
            outs.append(out.squeeze(0))
        return torch.stack(outs, dim=0)  # [T, N, lstm_hidden]

    def policy(self, obs: dict[str, torch.Tensor]):
        mean = self.actor_mlp(self._features(obs))
        std = gaussian_policy_std(self.log_std).expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def value(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.critic_mlp(self._features(obs)).squeeze(-1)


def _clip_env_action(action: torch.Tensor) -> torch.Tensor:
    return action.clamp(-1.0, 1.0)


def _sample_policy_action(dist) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # PPO should score the raw Gaussian sample, while the env only sees the
    # clipped control actually supported by the runtime.
    raw_action = dist.sample()
    env_action = _clip_env_action(raw_action)
    log_prob = dist.log_prob(raw_action).sum(dim=-1)
    return raw_action, env_action, log_prob


# The Gaussian policy's std, from its log-std parameter clamped to
# configs.LOG_STD_MIN/MAX. The clamp covers an initial value out of range;
# after every optimizer step `keep_log_std_in_range` projects the parameter
# back, because past a bound the clamp passes no gradient and the std stayed
# pinned there for good.
def gaussian_policy_std(log_std: torch.Tensor) -> torch.Tensor:
    return torch.exp(log_std.clamp(LOG_STD_MIN, LOG_STD_MAX))


@torch.no_grad()
def keep_log_std_in_range(log_std: torch.Tensor) -> None:
    log_std.clamp_(LOG_STD_MIN, LOG_STD_MAX)


def _safe_probability_ratio(new_log_prob: torch.Tensor, old_log_prob: torch.Tensor) -> torch.Tensor:
    # Extreme log-prob deltas can overflow exp() before PPO clipping applies.
    return torch.exp(torch.clamp(new_log_prob - old_log_prob, min=-20.0, max=20.0))


# ---------------------------------------------------------------------------
# Multi-discrete actor-critic (currently only used by globo)
# ---------------------------------------------------------------------------
DIAMOND_WORKSTATION_TARGETS = {
    "crafting_table": BLOCK_CRAFTING_TABLE,
    "furnace": BLOCK_FURNACE,
}

# Per-action scale used for all diamond PPO training runs. Matches DreamerV3's
# diamond_env: 15°/action camera and 12.951 m/s walk (3× Minecraft's 4.317 m/s,
# which compensates for warpcraft's 60 Hz physics vs Minecraft's 20 TPS, so
# per-action travel matches the original). The viewer reads these from the
# checkpoint so replay matches training.
DIAMOND_MOVE_SPEED = 12.951
DIAMOND_LOOK_DELTA_DEG = 15.0


class MultiDiscreteDistribution:
    # Independent Categorical over one head per action channel.
    def __init__(
        self,
        logits: torch.Tensor,
        channel_sizes: tuple[int, ...],
    ) -> None:
        self.splits = list(channel_sizes)
        self.dists = [
            torch.distributions.Categorical(logits=chunk)
            for chunk in logits.split(self.splits, dim=-1)
        ]

    def sample(self) -> torch.Tensor:
        return torch.stack([d.sample() for d in self.dists], dim=-1)

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return sum(
            d.log_prob(actions[:, i]) for i, d in enumerate(self.dists)
        )

    def entropy(self) -> torch.Tensor:
        return sum(d.entropy() for d in self.dists)


class MultiDiscreteActorCritic(nn.Module):
    # Multi-discrete actor-critic: one Categorical head per action channel.
    # Currently used by the globo lane only; the diamond lane uses the flat
    # 25-action `DiamondActorCritic` below.
    def __init__(
        self,
        config: PPOTrainConfig,
        channel_sizes: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.channel_sizes = tuple(channel_sizes)
        total_logits = sum(self.channel_sizes)
        self.actor_cnn = TorchActorCritic._make_cnn(config.image_channels)
        self.critic_cnn = TorchActorCritic._make_cnn(config.image_channels)
        feature_dim = 512 + config.state_dim
        self.actor_mlp = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, total_logits),
        )
        self.critic_mlp = TorchActorCritic._make_critic(feature_dim)

    def _actor_features(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        image = self.actor_cnn(obs["image"])
        return torch.cat([image, obs["state"]], dim=1)

    def _critic_features(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        image = self.critic_cnn(obs["image"])
        return torch.cat([image, obs["state"]], dim=1)

    def policy(self, obs: dict[str, torch.Tensor]) -> MultiDiscreteDistribution:
        logits = self.actor_mlp(self._actor_features(obs))
        return MultiDiscreteDistribution(logits, channel_sizes=self.channel_sizes)

    def value(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.critic_mlp(self._critic_features(obs)).squeeze(-1)


def _sample_multi_discrete_action(dist: MultiDiscreteDistribution) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    actions = dist.sample()
    log_prob = dist.log_prob(actions)
    return actions, actions, log_prob


# ---------------------------------------------------------------------------
# Flat-discrete actor-critic for the 25-action diamond lane.
# ---------------------------------------------------------------------------


class DiamondActorCritic(nn.Module):
    # Single-head Categorical over DIAMOND_NUM_ACTIONS (25). Shares the
    # Genesis CNN geometry with TorchActorCritic / MultiDiscreteActorCritic.
    def __init__(
        self,
        config: PPOTrainConfig,
        num_actions: int = DIAMOND_NUM_ACTIONS,
    ) -> None:
        super().__init__()
        self.num_actions = int(num_actions)
        self.actor_cnn = TorchActorCritic._make_cnn(config.image_channels)
        self.critic_cnn = TorchActorCritic._make_cnn(config.image_channels)
        feature_dim = 512 + config.state_dim
        self.actor_mlp = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, self.num_actions),
        )
        self.critic_mlp = TorchActorCritic._make_critic(feature_dim)

    def _actor_features(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        image = self.actor_cnn(obs["image"])
        return torch.cat([image, obs["state"]], dim=1)

    def _critic_features(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        image = self.critic_cnn(obs["image"])
        return torch.cat([image, obs["state"]], dim=1)

    def policy(self, obs: dict[str, torch.Tensor]) -> torch.distributions.Categorical:
        logits = self.actor_mlp(self._actor_features(obs))
        return torch.distributions.Categorical(logits=logits)

    def value(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.critic_mlp(self._critic_features(obs)).squeeze(-1)


def _sample_diamond_action(dist: torch.distributions.Categorical) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The env takes flat ints in [0, 24]; PPO stores the same scalar so
    # log_prob / entropy line up naturally on replay.
    actions = dist.sample()
    log_prob = dist.log_prob(actions)
    # Keep a trailing singleton so _collect_rollout's `stack` and `_ppo_update`'s
    # reshape-to-(batch, action_dim) keep their 2-D invariant.
    return actions.unsqueeze(-1), actions.unsqueeze(-1), log_prob


def train_torch_ppo(
    *,
    env_name: str,
    config: PPOTrainConfig,
    exec_mode: int = 1,
    spawn_noise: float = 1.0,
    random_yaw: bool = True,
    log_every: int = 10,
    bank_path: str | Path | None = None,
    new_memory_maze_max_episode_steps: int | None = None,
    diamond_target_milestone: int | None = None,
    diamond_target_workstation: str | None = None,
    diamond_world_seed: int | None = None,
    diamond_max_episode_length: int | None = None,
    diamond_minecraft_textures: bool = False,
    rnd_enabled: bool = False,
    rnd_coef: float = 0.5,
    load_checkpoint_path: str | Path | None = None,
    save_checkpoint_path: str | Path | None = None,
    save_best_checkpoint_path: str | Path | None = None,
    save_best_checkpoint_by_reward_path: str | Path | None = None,
) -> dict[str, float]:
    # Run a small PPO training loop and return summary metrics for tests/scripts.
    # Only the single-trunk model has an LSTM path; diamond and globo train the
    # flat-discrete DiamondActorCritic, so refuse --recurrent before building
    # the environment instead of failing on the first rollout.
    if config.recurrent and env_name in ("diamond", "globo"):
        raise ValueError(
            f"--recurrent is not supported for {env_name}: its DiamondActorCritic policy has no LSTM path"
        )
    # A best checkpoint already at the path is replaced only by a better one.
    # Read before the environment is built, so refusing a damaged one leaves
    # nothing to close.
    from warpcraft.train.checkpoint_io import previous_best_curriculum_score
    best_curriculum_target_world_fraction, best_curriculum_target_events = (
        previous_best_curriculum_score(save_best_checkpoint_path))
    torch.manual_seed(config.seed)
    if env_name == "legacy_escape_room":
        env = make_legacy_escape_room_env(
            num_envs=config.num_envs,
            exec_mode=exec_mode,
            spawn_noise=spawn_noise,
            random_yaw=random_yaw,
        )
    elif env_name == "many_rooms":
        env = make_many_rooms_env(
            num_envs=config.num_envs,
            exec_mode=exec_mode,
        )
    elif env_name == "escape_room":
        env = make_escape_room_env(
            num_envs=config.num_envs,
            exec_mode=exec_mode,
        )
    elif env_name == "memory_maze":
        env = make_memory_maze_env(
            num_envs=config.num_envs,
            exec_mode=exec_mode,
        )
    elif env_name == "new_memory_maze":
        if bank_path is None:
            raise ValueError("bank_path is required for env_name='new_memory_maze'")
        env = make_new_memory_maze_env(
            num_envs=config.num_envs,
            exec_mode=exec_mode,
            bank_path=bank_path,
            rand_seed=config.seed,
            max_episode_steps=new_memory_maze_max_episode_steps,
        )
    elif env_name == "diamond":
        target_workstation_block = None
        if diamond_target_workstation is not None:
            try:
                target_workstation_block = DIAMOND_WORKSTATION_TARGETS[diamond_target_workstation]
            except KeyError as exc:
                raise ValueError(f"unsupported diamond_target_workstation={diamond_target_workstation!r}") from exc
        if diamond_max_episode_length is not None:
            resolved_episode_length = int(diamond_max_episode_length)
        elif diamond_target_milestone is not None or target_workstation_block is not None:
            resolved_episode_length = 1_024
        else:
            resolved_episode_length = None
        env = make_diamond_env(
            num_envs=config.num_envs,
            exec_mode=exec_mode,
            target_milestone=diamond_target_milestone,
            target_workstation_block=target_workstation_block,
            max_episode_length=resolved_episode_length,
            world_seed=diamond_world_seed,
            move_speed=DIAMOND_MOVE_SPEED,
            look_delta_deg=DIAMOND_LOOK_DELTA_DEG,
            use_minecraft_textures=diamond_minecraft_textures,
            # This legacy policy and its viewer checkpoint contract use a
            # fixed 32 x 32 CNN input; Diamond's general wrapper defaults to 64.
            cam_res=(32, 32),
        )
    elif env_name == "globo":
        env = make_globo_env(
            num_envs=config.num_envs,
            exec_mode=exec_mode,
        )
    else:
        raise ValueError(
            f"unsupported env_name={env_name!r}; expected one of "
            "'legacy_escape_room', 'many_rooms', 'escape_room', 'memory_maze', "
            "'new_memory_maze', 'diamond', 'globo'"
        )
    device = env.device
    is_flat_discrete = env_name in ("diamond", "globo")
    is_multidiscrete = False
    obs = env.reset()
    if env_name == "new_memory_maze":
        # Stagger episode boundaries across worlds so they don't all reset in
        # lockstep. env.reset() above forces every world's step_count back to
        # 0, so this must run after it, not before, or it's a no-op.
        env.environment.player.step_count.copy_(
            torch.randint(
                0,
                env.environment.max_episode_steps,
                (env.environment.num_worlds,),
                dtype=torch.int32,
                device=env.environment.player.step_count.device,
            )
        )
    config = replace(config, state_dim=int(obs["state"].shape[-1]))
    if is_flat_discrete:
        flat_num_actions = GLOBO_NUM_ACTIONS if env_name == "globo" else DIAMOND_NUM_ACTIONS
        model = DiamondActorCritic(config, num_actions=flat_num_actions).to(device)
    elif is_multidiscrete:
        model = MultiDiscreteActorCritic(config, channel_sizes=GLOBO_CHANNEL_SIZES).to(device)
    else:
        model = TorchActorCriticSingleTrunk(config).to(device)
    if is_flat_discrete:
        sample_fn = _sample_diamond_action
    elif is_multidiscrete:
        sample_fn = _sample_multi_discrete_action
    else:
        sample_fn = _sample_policy_action
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    if load_checkpoint_path is not None:
        checkpoint = torch.load(Path(load_checkpoint_path), map_location=device, weights_only=True)
        model_state_dict = checkpoint
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model_state_dict = checkpoint["model_state_dict"]
        if "env_name" in checkpoint and checkpoint["env_name"] != env_name:
            raise ValueError("checkpoint environment does not match the requested environment")
        model.load_state_dict(model_state_dict)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Optional RND intrinsic-reward module. Only activated when the caller
    # explicitly asks via `rnd_enabled=True`; when off, there is zero extra
    # compute or state and the rollout path is unchanged from before. The
    # input dim is read from the first-reset obs so envs can publish a
    # richer `rnd_state` (e.g. diamond adds player position) without
    # touching the policy's own state vector.
    rnd: RNDState | None = None
    if rnd_enabled:
        rnd_init_obs = obs.get("rnd_state", obs["state"])
        rnd = RNDState(
            input_dim=int(rnd_init_obs.shape[-1]),
            device=device,
            coef=float(rnd_coef),
        )
        # A checkpoint from an RND run resumes its RND state; one from a run
        # without RND (an earlier curriculum level) starts RND fresh.
        if load_checkpoint_path is not None and "rnd" in checkpoint:
            rnd.load_state_dict(checkpoint["rnd"])

    total_env_steps = 0
    last_loss = 0.0
    last_rollout_reward_mean = 0.0
    last_positive_reward_events = 0.0
    last_positive_reward_world_fraction = 0.0
    last_curriculum_target_events = 0.0
    last_curriculum_target_world_fraction = 0.0
    last_intrinsic_reward_mean = 0.0
    last_rnd_predictor_loss = 0.0
    best_rollout_reward_mean = -100000.0
    best_iteration = 0

    start_time = time.time()

    hidden = model.initial_hidden(config.num_envs) if config.recurrent else None

    for iteration in range(config.max_iterations):
        if hidden is not None:
            rollout, hidden = _collect_rollout(env, model, obs, config, sample_fn, rnd=rnd, hidden=hidden)
        else:
            rollout = _collect_rollout(env, model, obs, config, sample_fn, rnd=rnd)
        # RND per-iteration bookkeeping: update running stats with the rollout
        # just collected, fold the normalized intrinsic reward into the
        # extrinsic reward with a coefficient, and take one SGD step on the
        # predictor. Running stats must update *before* normalize_intrinsic so
        # the variance used for normalization reflects this rollout's samples
        # (matches the RND paper's per-rollout ordering).
        # Metrics and the best-by-reward checkpoint judge the task's own
        # reward; the RND bonus below only shapes the training targets.
        extrinsic_reward = rollout["reward"]
        if rnd is not None:
            # Use whatever input the env gave us for RND — state + pos in
            # diamond, plain state elsewhere. The dim has to match the
            # RND head built at init, which read the same key.
            rnd_feed = rollout.get("rnd_state", rollout["state"])
            rnd.update_stats(rnd_feed, rollout["intrinsic_reward"])
            normalized_intrinsic = rnd.normalize_intrinsic(rollout["intrinsic_reward"])
            rollout["reward"] = rollout["reward"] + rnd.coef * normalized_intrinsic
            last_intrinsic_reward_mean = float(rollout["intrinsic_reward"].mean().item())
            last_rnd_predictor_loss = rnd.train_predictor(rnd_feed)
        obs = rollout["next_obs"]
        total_env_steps += config.num_envs * config.num_steps_per_env
        positive_rewards = extrinsic_reward > 0
        curriculum_targets = rollout.get(
            "curriculum_target_reached",
            rollout["target_milestone_reached"],
        ) > 0
        last_rollout_reward_mean = float(extrinsic_reward.sum(dim=0).mean().item())
        last_positive_reward_events = float(positive_rewards.sum().item())
        last_positive_reward_world_fraction = float(positive_rewards.any(dim=0).to(torch.float32).mean().item())
        last_curriculum_target_events = float(curriculum_targets.sum().item())
        last_curriculum_target_world_fraction = float(curriculum_targets.any(dim=0).to(torch.float32).mean().item())


        if save_best_checkpoint_by_reward_path and last_rollout_reward_mean > best_rollout_reward_mean:
            best_rollout_reward_mean = last_rollout_reward_mean
            _save_training_checkpoint(
                model=model,
                optimizer=optimizer,
                rnd=rnd,
                env_name=env_name,
                config=config,
                diamond_target_milestone=diamond_target_milestone,
                diamond_target_workstation=diamond_target_workstation,
                checkpoint_path=save_best_checkpoint_by_reward_path
            )

        # Env-owned rollout summary. The base WarpCraftFPVEnv returns {}
        # here; concrete wrappers (e.g. WarpCraftGloboEnv) override to
        # aggregate their own `debug_*` tensors into scalar log fields.
        # The trainer stays generic — it never references env-specific keys.
        # Method is optional so lightweight test doubles don't need to
        # implement it; the contract is "if env has summarize_rollout,
        # call it; otherwise there are no extra diagnostics".
        summarize = getattr(env, "summarize_rollout", None)
        last_debug_stats = summarize(rollout) if callable(summarize) else {}
        if save_best_checkpoint_path is not None and (
            last_curriculum_target_world_fraction > best_curriculum_target_world_fraction
            or (
                last_curriculum_target_world_fraction == best_curriculum_target_world_fraction
                and last_curriculum_target_events > best_curriculum_target_events
            )
        ):
            best_curriculum_target_events = last_curriculum_target_events
            best_curriculum_target_world_fraction = last_curriculum_target_world_fraction
            best_iteration = iteration + 1
            _save_training_checkpoint(
                model=model,
                optimizer=optimizer,
                rnd=rnd,
                env_name=env_name,
                config=config,
                checkpoint_path=save_best_checkpoint_path,
                diamond_target_milestone=diamond_target_milestone,
                diamond_target_workstation=diamond_target_workstation,
                best_iteration=best_iteration,
                best_curriculum_target_events=best_curriculum_target_events,
                best_curriculum_target_world_fraction=best_curriculum_target_world_fraction,
            )
        advantages, returns = _compute_gae(rollout, config)
        last_loss = _ppo_update(
            model, optimizer, rollout, advantages, returns, config,
            is_multidiscrete=is_multidiscrete,
            is_flat_discrete=is_flat_discrete,
        )
        if log_every > 0 and (((iteration + 1) % log_every) == 0 or iteration == 0):
            log_record: dict[str, object] = {
                "iteration": iteration + 1,
                "env_name": env_name,
                "total_env_steps": total_env_steps,
                "sps": total_env_steps / (time.time() - start_time),
                "rollout_reward_mean": last_rollout_reward_mean,
                "positive_reward_events": last_positive_reward_events,
                "positive_reward_world_fraction": last_positive_reward_world_fraction,
                "curriculum_target_events": last_curriculum_target_events,
                "curriculum_target_world_fraction": last_curriculum_target_world_fraction,
                "target_milestone_events": last_curriculum_target_events,
                "target_milestone_world_fraction": last_curriculum_target_world_fraction,
                "last_loss": last_loss,
            }
            if rnd is not None:
                log_record["intrinsic_reward_mean"] = last_intrinsic_reward_mean
                log_record["rnd_predictor_loss"] = last_rnd_predictor_loss
            if last_debug_stats:
                log_record.update(last_debug_stats)
            print(log_record, flush=True)

    env.close()
    if save_checkpoint_path is not None:
        _save_training_checkpoint(
            model=model,
            optimizer=optimizer,
            rnd=rnd,
            env_name=env_name,
            config=config,
            checkpoint_path=save_checkpoint_path,
            diamond_target_milestone=diamond_target_milestone,
            diamond_target_workstation=diamond_target_workstation,
        )
    return_dict = {
        "iterations_completed": float(config.max_iterations),
        "total_env_steps": float(total_env_steps),
        "last_loss": float(last_loss),
        "resolved_state_dim": float(config.state_dim),
        "last_rollout_reward_mean": float(last_rollout_reward_mean),
        "last_positive_reward_events": float(last_positive_reward_events),
        "last_positive_reward_world_fraction": float(last_positive_reward_world_fraction),
        "last_curriculum_target_events": float(last_curriculum_target_events),
        "last_curriculum_target_world_fraction": float(last_curriculum_target_world_fraction),
        "last_target_milestone_events": float(last_curriculum_target_events),
        "last_target_milestone_world_fraction": float(last_curriculum_target_world_fraction),
        "best_curriculum_target_events": float(best_curriculum_target_events),
        "best_curriculum_target_world_fraction": float(max(best_curriculum_target_world_fraction, 0.0)),
        "best_iteration": float(best_iteration),
    }
    if rnd is not None:
        return_dict["last_intrinsic_reward_mean"] = float(last_intrinsic_reward_mean)
        return_dict["last_rnd_predictor_loss"] = float(last_rnd_predictor_loss)
    return return_dict


def _save_training_checkpoint(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    rnd: RNDState | None,
    env_name: str,
    config: PPOTrainConfig,
    checkpoint_path: str | Path,
    diamond_target_milestone: int | None,
    diamond_target_workstation: str | None,
    best_iteration: int | None = None,
    best_curriculum_target_events: float | None = None,
    best_curriculum_target_world_fraction: float | None = None,
) -> None:
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "env_name": env_name,
        "resolved_state_dim": int(config.state_dim),
        "diamond_target_milestone": diamond_target_milestone,
        "diamond_target_workstation": diamond_target_workstation,
        # Per-action scale the policy was trained under. The viewer reads
        # these back so replay matches training.
        "diamond_move_speed": DIAMOND_MOVE_SPEED,
        "diamond_look_delta_deg": DIAMOND_LOOK_DELTA_DEG,
    }
    if best_iteration is not None:
        checkpoint["best_iteration"] = int(best_iteration)
        checkpoint["best_curriculum_target_events"] = float(best_curriculum_target_events or 0.0)
        checkpoint["best_curriculum_target_world_fraction"] = float(best_curriculum_target_world_fraction or 0.0)
    if rnd is not None:
        checkpoint["rnd"] = rnd.state_dict()
    from warpcraft.train.checkpoint_io import save_training_checkpoint
    save_training_checkpoint(checkpoint, Path(checkpoint_path))


def _collect_rollout(
    env, model, obs, config: PPOTrainConfig,
    sample_fn=_sample_policy_action,
    rnd: RNDState | None = None,
    hidden=None,
):
    # Gather one on-policy rollout window.
    # hidden: (h, c) LSTM state for recurrent mode, or None for non-recurrent.
    images = []
    states = []
    actions = []
    log_probs = []
    values = []
    rewards = []
    dones = []
    timeouts = []
    target_milestones = []
    timeout_bootstrap_values = []
    intrinsic_rewards: list[torch.Tensor] = []
    # Envs that publish an "rnd_state" key (currently: WarpCraftDiamondEnv)
    # feed a richer input into RND — typically state + player.pos so RND can
    # reward spatial novelty, not just inventory/milestone novelty. Envs that
    # don't publish it fall back to the plain state vector.
    rnd_inputs: list[torch.Tensor] = []
    # Per-step diagnostic tensors accumulated from env.step() extras by
    # convention: any extras key prefixed with "debug_" that holds a
    # torch.Tensor is stacked across the rollout and exposed back to the
    # training loop. This avoids duplicating a key list inside the trainer
    # when a wrapper (currently: WarpCraftGloboEnv) wants to surface new
    # diagnostics — it just adds another `debug_*` field to extras.
    debug_step_tensors: dict[str, list[torch.Tensor]] = {}

    # Store the hidden state at the start of the rollout for BPTT replay.
    h0 = (hidden[0].clone(), hidden[1].clone()) if hidden is not None else None
    current_hidden = hidden
    current_obs = {k: v.to(env.device) for k, v in obs.items()}
    with torch.no_grad():
        for _ in range(config.num_steps_per_env):
            if current_hidden is not None:
                dist, value, current_hidden = model.step_recurrent(current_obs, current_hidden)
                sampled, env_action, log_prob = sample_fn(dist)
            else:
                dist = model.policy(current_obs)
                sampled, env_action, log_prob = sample_fn(dist)
                value = model.value(current_obs)

            next_obs, reward, done, extras = env.step(env_action)
            if rnd is not None:
                # Score the state the agent just reached. Prefer the richer
                # `rnd_state` when the env supplies one (diamond adds player
                # position); falls back to the plain policy `state` otherwise.
                rnd_input = next_obs.get("rnd_state", next_obs["state"]).to(env.device)
                rnd_inputs.append(rnd_input)
                intrinsic_rewards.append(rnd.score(rnd_input).detach())
            timeout_mask = torch.as_tensor(extras["time_outs"], dtype=torch.bool, device=env.device)
            timeout_bootstrap_value = torch.zeros_like(value)
            timeout_bootstrap_obs = extras.get("timeout_bootstrap_obs")
            if timeout_bootstrap_obs is not None and bool(timeout_mask.any()):
                bootstrap_obs = {
                    "image": timeout_bootstrap_obs["image"].to(env.device),
                    "state": timeout_bootstrap_obs["state"].to(env.device),
                }
                if current_hidden is None:
                    bootstrap_value = model.value(bootstrap_obs)
                else:
                    # Evaluate the final state with the episode's outgoing
                    # memory before zeroing hidden state for the new episode.
                    _, bootstrap_value, _ = model.step_recurrent(bootstrap_obs, current_hidden)
                timeout_bootstrap_value = torch.where(timeout_mask, bootstrap_value, timeout_bootstrap_value)
            images.append(current_obs["image"])
            states.append(current_obs["state"])
            actions.append(sampled)
            log_probs.append(log_prob)
            values.append(value)
            rewards.append(reward.to(env.device))
            dones.append(done.to(env.device))
            timeouts.append(torch.as_tensor(extras["time_outs"], dtype=torch.float32, device=env.device))
            target_milestone = extras.get("curriculum_target_reached")
            if target_milestone is None:
                target_milestone = extras.get("target_milestone_reached")
            if target_milestone is None:
                target_milestone = torch.zeros_like(done)
            target_milestones.append(
                torch.as_tensor(target_milestone, dtype=torch.float32, device=env.device)
            )
            timeout_bootstrap_values.append(timeout_bootstrap_value)
            for key, value_tensor in extras.items():
                if key.startswith("debug_") and isinstance(value_tensor, torch.Tensor):
                    debug_step_tensors.setdefault(key, []).append(value_tensor.to(env.device))
            # Zero hidden for envs that just ended an episode so the next
            # rollout starts them with a clean state.
            if current_hidden is not None:
                done_f = done.float().to(env.device)
                timeout_f = torch.as_tensor(extras["time_outs"], dtype=torch.float32, device=env.device)
                keep = (1.0 - (done_f + timeout_f).clamp(0.0, 1.0)).view(1, -1, 1)
                current_hidden = (current_hidden[0] * keep, current_hidden[1] * keep)
            current_obs = {k: v.to(env.device) for k, v in next_obs.items()}

        if current_hidden is not None:
            _, next_value, _ = model.step_recurrent(current_obs, current_hidden)
        else:
            next_value = model.value(current_obs)

    rollout = {
        "image": torch.stack(images),
        "state": torch.stack(states),
        "action": torch.stack(actions),
        "log_prob": torch.stack(log_probs),
        "value": torch.stack(values),
        "reward": torch.stack(rewards),
        "done": torch.stack(dones),
        "time_out": torch.stack(timeouts),
        "target_milestone_reached": torch.stack(target_milestones),
        "curriculum_target_reached": torch.stack(target_milestones),
        "timeout_bootstrap_value": torch.stack(timeout_bootstrap_values),
        "next_value": next_value,
        "next_obs": current_obs,
    }
    if h0 is not None:
        rollout["h0"] = h0
    if rnd is not None:
        rollout["intrinsic_reward"] = torch.stack(intrinsic_rewards)
        rollout["rnd_state"] = torch.stack(rnd_inputs)
    # Stack any debug_* tensors the env surfaced this rollout. Envs that
    # don't emit these keys just result in no extra rollout entries.
    for key, step_list in debug_step_tensors.items():
        rollout[key] = torch.stack(step_list)
    if h0 is not None:
        return rollout, current_hidden
    return rollout


def _compute_gae(rollout, config: PPOTrainConfig):
    # Timeouts retain their final-state value in the TD residual, but every
    # episode boundary cuts the recursive trace before the reset episode.
    rewards = rollout["reward"]
    dones = rollout["done"]
    time_outs = rollout["time_out"]
    values = rollout["value"]
    timeout_bootstrap_values = rollout["timeout_bootstrap_value"]
    next_value = rollout["next_value"]

    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros_like(next_value)
    for step in reversed(range(config.num_steps_per_env)):
        if step == config.num_steps_per_env - 1:
            next_values = next_value
            next_nonterminal = 1.0 - dones[step] + time_outs[step]
        else:
            next_values = values[step + 1]
            next_nonterminal = 1.0 - dones[step] + time_outs[step]
        next_values = torch.where(time_outs[step] != 0, timeout_bootstrap_values[step], next_values)
        delta = rewards[step] + config.gamma * next_values * next_nonterminal - values[step]
        trace_continues = 1.0 - torch.maximum(dones[step], time_outs[step])
        last_advantage = delta + config.gamma * config.lam * trace_continues * last_advantage
        advantages[step] = last_advantage
    returns = advantages + values
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1.0e-8)
    return advantages, returns


def _ppo_update(
    model,
    optimizer,
    rollout,
    advantages,
    returns,
    config: PPOTrainConfig,
    is_multidiscrete: bool = False,
    is_flat_discrete: bool = False,
) -> float:
    if config.recurrent and not is_flat_discrete and not is_multidiscrete:
        return _ppo_update_recurrent(model, optimizer, rollout, advantages, returns, config)

    # Flatten the rollout and run the clipped PPO updates.
    batch_size = config.num_envs * config.num_steps_per_env
    minibatch_size = batch_size // config.num_mini_batches
    flat = {
        "image": rollout["image"].reshape(batch_size, *rollout["image"].shape[2:]),
        "state": rollout["state"].reshape(batch_size, rollout["state"].shape[-1]),
        "action": rollout["action"].reshape(batch_size, rollout["action"].shape[-1]),
        "log_prob": rollout["log_prob"].reshape(batch_size),
        "value": rollout["value"].reshape(batch_size),
        "advantage": advantages.reshape(batch_size),
        "return": returns.reshape(batch_size),
    }

    last_loss = 0.0
    for _ in range(config.num_learning_epochs):
        perm = torch.randperm(batch_size, device=flat["action"].device)
        for start in range(0, batch_size, minibatch_size):
            idx = perm[start : start + minibatch_size]
            obs = {"image": flat["image"][idx], "state": flat["state"][idx]}
            dist = model.policy(obs)
            if is_flat_discrete:
                # action stored as (batch, 1); squeeze to (batch,) for Categorical.
                new_log_prob = dist.log_prob(flat["action"][idx].squeeze(-1))
                entropy = dist.entropy().mean()
            elif is_multidiscrete:
                new_log_prob = dist.log_prob(flat["action"][idx])
                entropy = dist.entropy().mean()
            else:
                new_log_prob = dist.log_prob(flat["action"][idx]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
            new_value = model.value(obs)

            ratio = _safe_probability_ratio(new_log_prob, flat["log_prob"][idx])
            unclipped = ratio * flat["advantage"][idx]
            clipped = torch.clamp(ratio, 1.0 - config.clip_param, 1.0 + config.clip_param) * flat["advantage"][idx]
            policy_loss = -torch.min(unclipped, clipped).mean()

            value_error = new_value - flat["return"][idx]
            value_loss = 0.5 * torch.square(value_error).mean()

            loss = policy_loss + config.value_loss_coef * value_loss - config.entropy_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            if not (is_flat_discrete or is_multidiscrete):
                keep_log_std_in_range(model.log_std)
            last_loss = float(loss.item())
    return last_loss


def _ppo_update_recurrent(model, optimizer, rollout, advantages, returns, config: PPOTrainConfig) -> float:
    # Recurrent PPO update: minibatch over the N (env) dimension, keep T intact for BPTT.
    # For each minibatch, replay the LSTM from the stored h0, zeroing at episode boundaries.
    T = config.num_steps_per_env
    N = config.num_envs
    mb_size = N // config.num_mini_batches
    h0 = rollout["h0"]
    device = rollout["action"].device

    last_loss = 0.0
    for _ in range(config.num_learning_epochs):
        perm = torch.randperm(N, device=device)
        for start in range(0, N, mb_size):
            idx = perm[start : start + mb_size]
            mb = len(idx)
            obs_seq = {
                "image": rollout["image"][:, idx],
                "state": rollout["state"][:, idx],
            }
            h0_mb = (h0[0][:, idx, :].contiguous(), h0[1][:, idx, :].contiguous())
            done_seq = rollout["done"][:, idx]
            timeout_seq = rollout["time_out"][:, idx]

            # BPTT: CNN batched over T*mb, LSTM stepped with boundary zeroing.
            trunk = model.forward_sequence(obs_seq, h0_mb, done_seq, timeout_seq)  # [T, mb, lstm_hidden]
            trunk_flat = trunk.reshape(T * mb, trunk.shape[-1])

            action_flat = rollout["action"][:, idx].reshape(T * mb, rollout["action"].shape[-1])
            log_prob_flat = rollout["log_prob"][:, idx].reshape(T * mb)
            adv_flat = advantages[:, idx].reshape(T * mb)
            ret_flat = returns[:, idx].reshape(T * mb)

            mean = model.actor_mlp(trunk_flat)
            std = gaussian_policy_std(model.log_std).expand_as(mean)
            dist = torch.distributions.Normal(mean, std)
            new_log_prob = dist.log_prob(action_flat).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()
            new_value = model.critic_mlp(trunk_flat).squeeze(-1)

            ratio = _safe_probability_ratio(new_log_prob, log_prob_flat)
            unclipped = ratio * adv_flat
            clipped = torch.clamp(ratio, 1.0 - config.clip_param, 1.0 + config.clip_param) * adv_flat
            policy_loss = -torch.min(unclipped, clipped).mean()

            value_loss = 0.5 * torch.square(new_value - ret_flat).mean()

            loss = policy_loss + config.value_loss_coef * value_loss - config.entropy_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            keep_log_std_in_range(model.log_std)
            last_loss = float(loss.item())
    return last_loss


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch PPO on WarpCraft environments")
    parser.add_argument(
        "env_name",
        choices=["legacy_escape_room", "many_rooms", "escape_room", "memory_maze", "new_memory_maze", "diamond", "globo"],
    )
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--max_iterations", type=int, default=10)
    parser.add_argument("--num_steps_per_env", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--exec-mode", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help=(
            "Override PPO discount factor. None = use PPOTrainConfig default "
            "(0.99, standard short-horizon). For long-horizon envs like globo "
            "pass 0.999 explicitly — the codebase does not auto-pick per-env "
            "gamma. Typical range: short-horizon 0.95–0.99, long-horizon "
            "0.999–0.9997."
        ),
    )
    parser.add_argument("--num_learning_epochs",
            type=int,
            default=None,
            help='Overrides the number of epochs per PPO rollout (default 2).',
    )
    parser.add_argument(
        "--lam",
        type=float,
        default=None,
        help="Override GAE λ. None = use PPOTrainConfig default (0.95). Higher "
             "values (0.98–0.99) propagate credit further back in a rollout.",
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=None,
        help="Override the entropy bonus coefficient. None = use PPOTrainConfig "
             "default (0.01). Higher values (0.03–0.1) keep the policy more "
             "stochastic, useful for hard-exploration curriculum steps.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override Adam learning rate. None = use PPOTrainConfig default "
             "(3e-4). Lower values (1e-4 – 1.5e-4) damp first-MLP-layer "
             "instability when the obs vector is wide / has many near-constant "
             "noise dims (e.g. the 387-dim parity state at level 1).",
    )
    parser.add_argument(
        "--diamond-max-episode-length",
        type=int,
        default=None,
        help="Override diamond episode length in steps. None = 1024 on "
             "curriculum runs, else DiamondEnvConfig default (36000, matching "
             "the original DreamerV3 diamond_env). Longer episodes give more "
             "time for multi-step chains to complete before reset.",
    )
    parser.add_argument(
        "--rnd",
        action="store_true",
        help="Enable Random Network Distillation intrinsic reward. Adds a "
             "per-step novelty bonus (prediction error of a predictor net "
             "vs a frozen random target net) to the reward stream. Useful "
             "for hard-exploration curriculum steps where the policy must "
             "discover a brand-new behavior (e.g. equipping a pickaxe) that "
             "the prior checkpoint has never been rewarded for.",
    )
    parser.add_argument(
        "--rnd-coef",
        type=float,
        default=0.5,
        help="Coefficient on the normalized intrinsic reward. Only "
             "effective when --rnd is set. Default 0.5.",
    )
    parser.add_argument(
        "--recurrent",
        action="store_true",
        help="Enable LSTM recurrent policy (TorchActorCriticSingleTrunk only). "
             "Uses truncated BPTT over the rollout window.",
    )
    parser.add_argument(
        "--lstm_hidden",
        type=int,
        default=256,
        help="LSTM hidden size. Only used when --recurrent is set.",
    )
    parser.add_argument("--bank_path", type=str, default=None,
                        help="Path to a single-variant maze bank .npz. Required for new_memory_maze.")
    parser.add_argument(
        "--new-memory-maze-max-episode-steps",
        type=int,
        default=None,
        help="Override new_memory_maze episode length in steps. None = "
             "MEMORY_MAZE_EPISODE_STEPS default (1000).",
    )
    parser.add_argument("--diamond-target-milestone", type=int, default=None)
    parser.add_argument(
        "--diamond-target-workstation",
        choices=sorted(DIAMOND_WORKSTATION_TARGETS),
        default=None,
    )
    parser.add_argument("--diamond-world-seed", type=int, default=None)
    parser.add_argument(
        "--minecraft-textures",
        action="store_true",
        help=MINECRAFT_TEXTURE_HELP,
    )
    parser.add_argument("--load-checkpoint", type=str, default=None)
    parser.add_argument("--save-checkpoint", type=str, default=None)
    parser.add_argument("--save-best-checkpoint", type=str, default=None,
                        help="checkpoint of the best curriculum-target iteration; one already there is "
                             "replaced only by a better iteration")
    parser.add_argument("--save-best-checkpoint-by-reward", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config_overrides: dict[str, object] = {
        "num_envs": args.num_envs,
        "max_iterations": args.max_iterations,
        "num_steps_per_env": args.num_steps_per_env,
        "seed": args.seed,
    }
    if args.gamma is not None:
        config_overrides["gamma"] = float(args.gamma)
    if args.num_learning_epochs is not None:
        config_overrides["num_learning_epochs"] = int(args.num_learning_epochs)
    if args.lam is not None:
        config_overrides["lam"] = float(args.lam)
    if args.entropy_coef is not None:
        config_overrides["entropy_coef"] = float(args.entropy_coef)
    if args.lr is not None:
        config_overrides["learning_rate"] = float(args.lr)
    if args.recurrent:
        config_overrides["recurrent"] = True
        config_overrides["lstm_hidden"] = int(args.lstm_hidden)
    config = PPOTrainConfig(**config_overrides)
    metrics = train_torch_ppo(
        env_name=args.env_name,
        config=config,
        exec_mode=args.exec_mode,
        log_every=args.log_every,
        bank_path=args.bank_path,
        new_memory_maze_max_episode_steps=args.new_memory_maze_max_episode_steps,
        diamond_target_milestone=args.diamond_target_milestone,
        diamond_target_workstation=args.diamond_target_workstation,
        diamond_world_seed=args.diamond_world_seed,
        diamond_max_episode_length=args.diamond_max_episode_length,
        diamond_minecraft_textures=bool(args.minecraft_textures),
        rnd_enabled=bool(args.rnd),
        rnd_coef=float(args.rnd_coef),
        load_checkpoint_path=args.load_checkpoint,
        save_checkpoint_path=args.save_checkpoint,
        save_best_checkpoint_path=args.save_best_checkpoint,
        save_best_checkpoint_by_reward_path=args.save_best_checkpoint_by_reward,
    )
    config_dict = asdict(config)
    config_dict["state_dim"] = int(metrics["resolved_state_dim"])
    print(config_dict)
    print(metrics)


if __name__ == "__main__":
    main()
