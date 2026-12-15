from __future__ import annotations

# Transformer-policy PPO lane for new_memory_maze, built around one
# simplifying commitment: every rollout is exactly one fixed-length episode
# (T == L). new_memory_maze never terminates early — episodes only ever end
# via the hard step-count time limit (see kernels.py's step_memory_maze_kernel:
# `if state.step_count >= max_episode_steps: episode.done[world] = 1`) — so
# pinning the rollout window to that same length turns several things that
# would otherwise need dynamic bookkeeping into static facts of the design:
#
#   * No episode-boundary attention masking. A rollout can never contain a
#     mid-window reset, so the causal mask for training is a plain upper
#     triangular [T, T] matrix, identical for every env and every layer.
#   * No cross-iteration recurrent-state carrying. Every world starts each
#     rollout at step_count == 0 and ends it exactly at the time limit, so
#     the transformer's KV cache is built fresh every iteration and never
#     threaded into the next one (contrast with torch_ppo.py's LSTM path,
#     which must carry `hidden` across iterations because T < L there).
#   * No stagger hack. torch_ppo.py randomizes each world's starting
#     step_count so a rollout doesn't always sample the same slice of the
#     episode; here T == L means every rollout already contains the full
#     span of the episode (steps 0..L-1) for every world, so there is no
#     "which slice am I sampling" bias to dodge in the first place.
#   * Timeouts bootstrap from the final pre-reset observation with the outgoing
#     episode's full KV context. The terminal value query has one extra cache
#     slot and reuses the last learned position embedding; it never supplies
#     a policy action or enters the next episode's causal training sequence.
import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configs import make_new_memory_maze_env
from .checkpoint_io import previous_best_curriculum_score, save_training_checkpoint
from .rnd import RNDState
from .torch_ppo import gaussian_policy_std, keep_log_std_in_range


@dataclass(frozen=True)
class PPOTransformerTrainConfig:
    # Deliberately separate from PPOTrainConfig (torch_ppo.py) rather than
    # sharing it: this lane has no `recurrent`/`lstm_hidden` knobs, and its
    # rollout length is never an independent choice (see `episode_length`),
    # so reusing the LSTM config would carry fields that don't apply here.
    clip_param: float = 0.2
    entropy_coef: float = 0.01
    gamma: float = 0.99
    lam: float = 0.95
    learning_rate: float = 3.0e-4
    max_grad_norm: float = 1.0
    num_learning_epochs: int = 2
    num_mini_batches: int = 2
    value_loss_coef: float = 1.0
    num_envs: int = 4096
    max_iterations: int = 500
    seed: int = 1
    init_noise_std: float = 1.0
    image_channels: int = 3
    state_dim: int = 6
    action_dim: int = 2
    # Rollout length T and learned positional length L share this field;
    # the KV cache adds one terminal value-query slot. Resolved at
    # startup from the env's own max_episode_steps; 0 here is just the
    # pre-resolution placeholder.
    episode_length: int = 0
    transformer_dim: int = 256
    transformer_heads: int = 4
    transformer_layers: int = 2

    def __post_init__(self) -> None:
        # Updates split whole env episodes into num_mini_batches minibatches.
        if not 1 <= self.num_mini_batches <= self.num_envs:
            raise ValueError(
                f"num_mini_batches={self.num_mini_batches} must be between 1 and the "
                f"{self.num_envs} env episodes each update splits"
            )


class _CachedCausalAttentionLayer(nn.Module):
    # One pre-norm transformer block, usable two ways from the same weights:
    #   - step(): incremental KV-cache attention for rollout collection —
    #     projects Q/K/V for one new token, writes K/V into the env's cache
    #     slot for this step, attends against the cache so far.
    #   - forward_sequence(): full-window attention for the PPO update —
    #     replays an entire stored episode in one batched pass, same as
    #     teacher-forced training in an autoregressive model.
    # Both paths must share parameters: they're two views of the same model,
    # not two different models, so weight-sharing correctness (not just
    # convenience) is why this is one class instead of two.
    def __init__(self, d_model: int, nhead: int) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"transformer_dim={d_model} must be divisible by transformer_heads={nhead}")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B, T, D] -> [B, H, T, Dh]
        b, t, _ = x.shape
        return x.view(b, t, self.nhead, self.head_dim).transpose(1, 2)

    def step(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        step_count: torch.Tensor,
        valid_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [N, 1, D] this step's feature only.
        # k_cache/v_cache: [N, L+1, H, Dh] — one fixed-size buffer per episode,
        # indexed directly by step_count rather than shifted like a FIFO
        # window (step_count *is* the write pointer, since positions are
        # never reused within an episode).
        # valid_length: how many of the L slots have been written so far
        # this episode (== step_count + 1, identical for every env — see
        # step_recurrent's lockstep check). Slicing to exactly this many
        # keys/values instead of attending over the full allocated buffer
        # with a padding mask means step() only ever does O(valid_length)
        # attention work instead of O(L) — the whole point of a KV cache.
        #
        # Writes k_cache/v_cache in place rather than cloning first: step()
        # is only ever called from rollout collection, which runs entirely
        # under torch.no_grad(), so there's no autograd graph to protect —
        # cloning here would just keep both the old and new [N, L, H, Dh]
        # buffers alive per layer per step for no benefit.
        n = x.shape[0]
        residual = x
        h = self.norm1(x)
        q = self._split_heads(self.q_proj(h))                       # [N, H, 1, Dh]
        k_new = self.k_proj(h).view(n, self.nhead, self.head_dim)     # [N, H, Dh]
        v_new = self.v_proj(h).view(n, self.nhead, self.head_dim)

        idx = torch.arange(n, device=x.device)
        k_cache[idx, step_count] = k_new
        v_cache[idx, step_count] = v_new

        # No mask needed: every slot in [:valid_length] was written this
        # episode (so it's valid) and precedes or is the current step (so
        # it's causal) — the slice itself is both the validity and the
        # causality guarantee.
        k = k_cache[:, :valid_length].transpose(1, 2)   # [N, H, valid_length, Dh]
        v = v_cache[:, :valid_length].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)  # [N, H, 1, Dh]
        attn = attn.transpose(1, 2).reshape(n, 1, -1)

        x = residual + self.out_proj(attn)
        x = x + self.ff(self.norm2(x))
        return x, k_cache, v_cache

    def forward_sequence(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        # x: [N, T, D], full self-attention with one shared causal mask
        # [T, T]. Valid only because a stored rollout here is always exactly
        # one clean episode (T == L, no mid-rollout reset) — see module
        # docstring — so no per-env boundary term is needed on top of the
        # plain causal mask.
        residual = x
        h = self.norm1(x)
        q = self._split_heads(self.q_proj(h))
        k = self._split_heads(self.k_proj(h))
        v = self._split_heads(self.v_proj(h))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask)
        attn = attn.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        x = residual + self.out_proj(attn)
        x = x + self.ff(self.norm2(x))
        return x


class TorchActorCriticTransformer(nn.Module):
    # Shared CNN trunk feeding a causal transformer instead of an LSTM.
    # Positions are keyed by step_count (0..episode_length-1), not by a
    # rolling window: since episodes are always exactly `episode_length`
    # steps, "attend up to step_count" is both the causal mask (training)
    # and the KV-cache validity mask (rollout collection) — there is no
    # separate episode-boundary concept anywhere in this class.
    def __init__(self, config: PPOTransformerTrainConfig) -> None:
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
        self.episode_length = int(config.episode_length)
        self.in_proj = nn.Linear(feat_dim, config.transformer_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.episode_length, config.transformer_dim))
        self.nhead = config.transformer_heads
        self.head_dim = config.transformer_dim // config.transformer_heads
        self.layers = nn.ModuleList(
            [
                _CachedCausalAttentionLayer(config.transformer_dim, config.transformer_heads)
                for _ in range(config.transformer_layers)
            ]
        )
        self.actor_mlp = nn.Sequential(
            nn.Linear(config.transformer_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, config.action_dim),
        )
        self.critic_mlp = nn.Sequential(
            nn.Linear(config.transformer_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((config.action_dim,), float(torch.log(torch.tensor(config.init_noise_std)))))

    def _features(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([self.cnn(obs["image"]), obs["state"]], dim=1)

    def initial_kv_cache(self, n: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        # bfloat16, matching the autocast dtype step_recurrent runs under:
        # step()'s indexed write (k_cache[idx, step_count] = k_new) requires
        # the cache and the freshly projected k_new/v_new to share a dtype,
        # and k_new/v_new come out of Linear layers running inside that
        # autocast block. Also halves the cache's memory footprint as a
        # side benefit.
        # Zero-filled rather than torch.empty: step() slices the cache down
        # to exactly the written prefix before attending (see step()'s
        # valid_length), so unwritten slots are never actually read — the
        # zero-fill isn't load-bearing for correctness, just cheap and
        # avoids ever handing uninitialized memory to a tensor op.
        device = next(self.parameters()).device
        length = self.episode_length + 1
        return [
            (
                torch.zeros(n, length, self.nhead, self.head_dim, device=device, dtype=torch.bfloat16),
                torch.zeros(n, length, self.nhead, self.head_dim, device=device, dtype=torch.bfloat16),
            )
            for _ in self.layers
        ]

    def step_recurrent(
        self,
        obs: dict[str, torch.Tensor],
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
        step_count: torch.Tensor,
    ) -> tuple[torch.distributions.Normal, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        # step_count: [N] long tensor, read from engine state for policy
        # observations 0..L-1. The collector supplies L only for its final
        # pre-reset value query.
        #
        # Every world must be at the same step_count here: that's the T == L
        # lockstep invariant this whole design depends on (see module
        # docstring), and it's what lets step() slice the cache to one shared
        # valid_length instead of masking a full-length attention per env.
        # Checked explicitly rather than assumed, since a silent violation
        # would corrupt results rather than crash.
        if not bool(torch.all(step_count == step_count[0])):
            raise RuntimeError(
                "TorchActorCriticTransformer.step_recurrent requires every world "
                "to share the same step_count (the T == episode_length design "
                f"assumes lockstep episodes); got a mismatched batch: {step_count.tolist()}"
            )
        valid_length = int(step_count[0].item()) + 1

        device_type = next(self.parameters()).device.type
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            feat = self.in_proj(self._features(obs))
            # Only the final value query reaches L. Reuse the learned boundary
            # position there while retaining all L action-observation tokens;
            # this keeps policy/checkpoint parameter shapes unchanged.
            pos = self.pos_embed[0, step_count.clamp(max=self.episode_length - 1)]
            x = (feat + pos).unsqueeze(1)  # [N, 1, D]

            new_cache = []
            for layer, (k_cache, v_cache) in zip(self.layers, kv_cache):
                x, k_cache, v_cache = layer.step(x, k_cache, v_cache, step_count, valid_length)
                new_cache.append((k_cache, v_cache))

            trunk = x.squeeze(1)
        # Heads and the Normal distribution stay in fp32: autocast leaves
        # nn.Parameters (log_std included) in fp32 but its matmul outputs
        # (trunk) in bf16, and mean/std dtype mismatch would otherwise reach
        # torch.distributions.Normal — casting back here keeps the
        # probability/ratio math (used for the PPO loss) fully fp32.
        dist, value = self._policy_and_value_from_trunk(trunk.float())
        return dist, value, new_cache

    def forward_sequence(self, obs_seq: dict[str, torch.Tensor]) -> torch.Tensor:
        # obs_seq: image/state stacked [T, N, ...]. T == episode_length by
        # construction — the caller only ever hands this a full episode
        # (see module docstring) — so a single shared causal mask suffices.
        # Returns trunk outputs [T, N, transformer_dim], always fp32 (see
        # step_recurrent's note on why the trunk output is cast back).
        t, n = obs_seq["state"].shape[0], obs_seq["state"].shape[1]
        device_type = next(self.parameters()).device.type
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            img_flat = obs_seq["image"].reshape(t * n, *obs_seq["image"].shape[2:])
            state_flat = obs_seq["state"].reshape(t * n, -1)
            feat = self.in_proj(torch.cat([self.cnn(img_flat), state_flat], dim=1)).reshape(t, n, -1)
            x = feat.transpose(0, 1) + self.pos_embed[:, :t]  # [N, T, D]

            causal_mask = torch.triu(torch.full((t, t), float("-inf"), device=x.device), diagonal=1)
            for layer in self.layers:
                x = layer.forward_sequence(x, causal_mask)
        return x.float().transpose(0, 1)  # [T, N, D]

    def _policy_and_value_from_trunk(self, trunk: torch.Tensor) -> tuple[torch.distributions.Normal, torch.Tensor]:
        mean = self.actor_mlp(trunk)
        std = gaussian_policy_std(self.log_std).expand_as(mean)
        return torch.distributions.Normal(mean, std), self.critic_mlp(trunk).squeeze(-1)

    def policy_and_value_from_trunk(self, trunk: torch.Tensor) -> tuple[torch.distributions.Normal, torch.Tensor]:
        # Public alias used by the PPO update, which already has a flattened
        # trunk from forward_sequence and just needs the two heads applied.
        return self._policy_and_value_from_trunk(trunk)


def _clip_env_action(action: torch.Tensor) -> torch.Tensor:
    return action.clamp(-1.0, 1.0)


def _sample_policy_action(dist: torch.distributions.Normal) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # PPO should score the raw Gaussian sample, while the env only sees the
    # clipped control actually supported by the runtime.
    raw_action = dist.sample()
    env_action = _clip_env_action(raw_action)
    log_prob = dist.log_prob(raw_action).sum(dim=-1)
    return raw_action, env_action, log_prob


def _safe_probability_ratio(new_log_prob: torch.Tensor, old_log_prob: torch.Tensor) -> torch.Tensor:
    # Extreme log-prob deltas can overflow exp() before PPO clipping applies.
    return torch.exp(torch.clamp(new_log_prob - old_log_prob, min=-20.0, max=20.0))


def train_torch_ppo_transformer(
    *,
    config: PPOTransformerTrainConfig,
    bank_path: str | Path,
    exec_mode: int = 1,
    log_every: int = 10,
    new_memory_maze_max_episode_steps: int | None = None,
    rnd_enabled: bool = False,
    rnd_coef: float = 0.5,
    load_checkpoint_path: str | Path | None = None,
    save_checkpoint_path: str | Path | None = None,
    save_best_checkpoint_path: str | Path | None = None,
    save_best_checkpoint_by_reward_path: str | Path | None = None,
) -> dict[str, float]:
    # Run a small transformer-PPO training loop on new_memory_maze and return
    # summary metrics for tests/scripts. Only new_memory_maze is supported:
    # this whole design leans on its episodes always ending via a fixed time
    # limit, never early termination (see module docstring) — a different
    # env would need that guarantee re-verified before this lane applies.
    # A best checkpoint already at the path is replaced only by a better one.
    # Read before the environment is built, so refusing a damaged one leaves
    # nothing to close.
    best_curriculum_target_world_fraction, best_curriculum_target_events = (
        previous_best_curriculum_score(save_best_checkpoint_path))
    torch.manual_seed(config.seed)
    env = make_new_memory_maze_env(
        num_envs=config.num_envs,
        exec_mode=exec_mode,
        bank_path=bank_path,
        rand_seed=config.seed,
        max_episode_steps=new_memory_maze_max_episode_steps,
    )
    device = env.device
    obs = env.reset()
    # T = L: the rollout window is pinned to the env's own episode length, not
    # chosen independently. No stagger is applied — see module docstring:
    # T == L makes every rollout span the full episode for every world, which
    # removes the phase-alignment bias staggering would otherwise dodge.
    episode_length = int(env.environment.max_episode_steps)
    config = replace(
        config,
        episode_length=episode_length,
        state_dim=int(obs["state"].shape[-1]),
    )

    model = TorchActorCriticTransformer(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    if load_checkpoint_path is not None:
        checkpoint = torch.load(Path(load_checkpoint_path), map_location=device, weights_only=True)
        model_state_dict = checkpoint
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model_state_dict = checkpoint["model_state_dict"]
            # Full training checkpoints resume Adam; wrapped policy weights
            # and bare state dictionaries still start with a fresh optimizer.
            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        model.load_state_dict(model_state_dict)

    # Optional RND intrinsic-reward module — same contract as torch_ppo.py's:
    # off by default, zero extra state or compute when disabled.
    rnd: RNDState | None = None
    if rnd_enabled:
        rnd_init_obs = obs.get("rnd_state", obs["state"])
        rnd = RNDState(
            input_dim=int(rnd_init_obs.shape[-1]),
            device=device,
            coef=float(rnd_coef),
        )
        # A checkpoint from an RND run resumes its RND state; one from a run
        # without RND starts RND fresh.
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

    for iteration in range(config.max_iterations):
        rollout = _collect_rollout(env, model, obs, config, rnd=rnd)
        # Metrics and the best-by-reward checkpoint judge the task's own
        # reward; the RND bonus below only shapes the training targets.
        extrinsic_reward = rollout["reward"]
        if rnd is not None:
            rnd_feed = rollout.get("rnd_state", rollout["state"])
            rnd.update_stats(rnd_feed, rollout["intrinsic_reward"])
            normalized_intrinsic = rnd.normalize_intrinsic(rollout["intrinsic_reward"])
            rollout["reward"] = rollout["reward"] + rnd.coef * normalized_intrinsic
            last_intrinsic_reward_mean = float(rollout["intrinsic_reward"].mean().item())
            last_rnd_predictor_loss = rnd.train_predictor(rnd_feed)
        obs = rollout["next_obs"]
        total_env_steps += config.num_envs * config.episode_length
        positive_rewards = extrinsic_reward > 0
        curriculum_targets = rollout["curriculum_target_reached"] > 0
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
                config=config,
                checkpoint_path=save_best_checkpoint_by_reward_path,
            )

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
                config=config,
                checkpoint_path=save_best_checkpoint_path,
                best_iteration=best_iteration,
                best_curriculum_target_events=best_curriculum_target_events,
                best_curriculum_target_world_fraction=best_curriculum_target_world_fraction,
            )

        advantages, returns = _compute_gae(rollout, config)
        last_loss = _ppo_update(model, optimizer, rollout, advantages, returns, config)

        if log_every > 0 and (((iteration + 1) % log_every) == 0 or iteration == 0):
            log_record: dict[str, object] = {
                "iteration": iteration + 1,
                "env_name": "new_memory_maze",
                "total_env_steps": total_env_steps,
                "sps": total_env_steps / (time.time() - start_time),
                "rollout_reward_mean": last_rollout_reward_mean,
                "positive_reward_events": last_positive_reward_events,
                "positive_reward_world_fraction": last_positive_reward_world_fraction,
                "curriculum_target_events": last_curriculum_target_events,
                "curriculum_target_world_fraction": last_curriculum_target_world_fraction,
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
            config=config,
            checkpoint_path=save_checkpoint_path,
        )
    return_dict = {
        "iterations_completed": float(config.max_iterations),
        "total_env_steps": float(total_env_steps),
        "sps": total_env_steps / (time.time() - start_time),
        "last_loss": float(last_loss),
        "resolved_state_dim": float(config.state_dim),
        "episode_length": float(episode_length),
        "last_rollout_reward_mean": float(last_rollout_reward_mean),
        "last_positive_reward_events": float(last_positive_reward_events),
        "last_positive_reward_world_fraction": float(last_positive_reward_world_fraction),
        "last_curriculum_target_events": float(last_curriculum_target_events),
        "last_curriculum_target_world_fraction": float(last_curriculum_target_world_fraction),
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
    config: PPOTransformerTrainConfig,
    checkpoint_path: str | Path,
    best_iteration: int | None = None,
    best_curriculum_target_events: float | None = None,
    best_curriculum_target_world_fraction: float | None = None,
) -> None:
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        # Distinguishes this from torch_ppo.py's LSTM checkpoints (which have
        # no model_kind marker at all) so the viewer can dispatch to the
        # right model class instead of guessing from state_dict keys.
        "model_kind": "ppo_transformer",
        "env_name": "new_memory_maze",
        "resolved_state_dim": int(config.state_dim),
        "episode_length": int(config.episode_length),
        # Needed to reconstruct TorchActorCriticTransformer with the right
        # shapes before load_state_dict — unlike the LSTM checkpoint, whose
        # lstm_hidden the viewer recovers by inspecting a weight shape,
        # there's no single state_dict tensor that recovers all three of
        # these independently.
        "transformer_dim": int(config.transformer_dim),
        "transformer_heads": int(config.transformer_heads),
        "transformer_layers": int(config.transformer_layers),
    }
    if best_iteration is not None:
        checkpoint["best_iteration"] = int(best_iteration)
        checkpoint["best_curriculum_target_events"] = float(best_curriculum_target_events or 0.0)
        checkpoint["best_curriculum_target_world_fraction"] = float(best_curriculum_target_world_fraction or 0.0)
    if rnd is not None:
        checkpoint["rnd"] = rnd.state_dict()
    # Written atomically, like the other trainers' checkpoints: a save cut
    # short used to leave a truncated file in place of the last good one.
    save_training_checkpoint(checkpoint, Path(checkpoint_path))


def _collect_rollout(env, model: TorchActorCriticTransformer, obs, config: PPOTransformerTrainConfig, rnd: RNDState | None = None):
    # Gather exactly one episode (T == config.episode_length) using the KV
    # cache for incremental attention. See module docstring for why this
    # never has to handle a mid-rollout reset.
    images, states, actions, log_probs, values, rewards = [], [], [], [], [], []
    dones, timeouts, target_milestones = [], [], []
    intrinsic_rewards: list[torch.Tensor] = []
    rnd_inputs: list[torch.Tensor] = []
    debug_step_tensors: dict[str, list[torch.Tensor]] = {}

    kv_cache = model.initial_kv_cache(config.num_envs)
    current_obs = {k: v.to(env.device) for k, v in obs.items()}

    with torch.no_grad():
        for _ in range(config.episode_length):
            step_count = env.environment.player.step_count.to(device=env.device, dtype=torch.long)
            dist, value, kv_cache = model.step_recurrent(current_obs, kv_cache, step_count)
            sampled, env_action, log_prob = _sample_policy_action(dist)

            next_obs, reward, done, extras = env.step(env_action)
            if rnd is not None:
                # Intrinsic reward belongs to this transition too, including
                # its terminal state rather than the next episode's reset.
                transition_obs = extras["pre_reset_obs"] if "pre_reset_obs" in extras else next_obs
                rnd_input = transition_obs.get("rnd_state", transition_obs["state"]).to(env.device)
                rnd_inputs.append(rnd_input)
                intrinsic_rewards.append(rnd.score(rnd_input).detach())

            images.append(current_obs["image"])
            states.append(current_obs["state"])
            actions.append(sampled)
            log_probs.append(log_prob)
            values.append(value)
            rewards.append(reward.to(env.device))
            dones.append(done.to(env.device))
            timeouts.append(torch.as_tensor(extras["time_outs"], dtype=torch.float32, device=env.device))
            target_milestone = extras.get("curriculum_target_reached", extras.get("target_milestone_reached"))
            if target_milestone is None:
                target_milestone = torch.zeros_like(done)
            target_milestones.append(torch.as_tensor(target_milestone, dtype=torch.float32, device=env.device))
            for key, value_tensor in extras.items():
                if key.startswith("debug_") and isinstance(value_tensor, torch.Tensor):
                    debug_step_tensors.setdefault(key, []).append(value_tensor.to(env.device))
            current_obs = {k: v.to(env.device) for k, v in next_obs.items()}

        # The wrapper already reset the env, but retained the genuine terminal
        # packet. Query that packet after all L outgoing tokens; the next
        # rollout starts with its own empty cache and reset observation.
        final_obs = {k: v.to(env.device) for k, v in extras["timeout_bootstrap_obs"].items()}
        bootstrap_step_count = torch.full(
            (config.num_envs,), config.episode_length, dtype=torch.long, device=env.device,
        )
        _, next_value, _ = model.step_recurrent(final_obs, kv_cache, bootstrap_step_count)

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
        "next_value": next_value,
        "next_obs": current_obs,
    }
    if rnd is not None:
        rollout["intrinsic_reward"] = torch.stack(intrinsic_rewards)
        rollout["rnd_state"] = torch.stack(rnd_inputs)
    for key, step_list in debug_step_tensors.items():
        rollout[key] = torch.stack(step_list)
    return rollout


def _compute_gae(rollout, config: PPOTransformerTrainConfig):
    # Time limits retain the final-state value. Episode ends stop the GAE
    # trace, so a reset episode can never contribute rewards to this target.
    rewards = rollout["reward"]
    values = rollout["value"]
    next_value = rollout["next_value"]

    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros_like(next_value)
    episode_length = config.episode_length
    for step in reversed(range(episode_length)):
        next_values = next_value if step == episode_length - 1 else values[step + 1]
        done = rollout["done"][step].to(torch.bool)
        timeout = rollout["time_out"][step].to(torch.bool)
        bootstrap = (~done | timeout).to(rewards.dtype)
        continuation = (~done).to(rewards.dtype)
        delta = rewards[step] + config.gamma * bootstrap * next_values - values[step]
        last_advantage = delta + config.gamma * config.lam * continuation * last_advantage
        advantages[step] = last_advantage
    returns = advantages + values
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1.0e-8)
    return advantages, returns


def _ppo_update(model: TorchActorCriticTransformer, optimizer, rollout, advantages, returns, config: PPOTransformerTrainConfig) -> float:
    # Minibatch over the N (env) dimension, keep T == episode_length intact
    # so forward_sequence always sees one full clean episode per call.
    t = config.episode_length
    n = config.num_envs
    mb_size = n // config.num_mini_batches
    device = rollout["action"].device

    last_loss = 0.0
    for _ in range(config.num_learning_epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, mb_size):
            idx = perm[start : start + mb_size]
            mb = len(idx)
            obs_seq = {
                "image": rollout["image"][:, idx],
                "state": rollout["state"][:, idx],
            }
            trunk = model.forward_sequence(obs_seq)  # [T, mb, D]
            trunk_flat = trunk.reshape(t * mb, trunk.shape[-1])

            action_flat = rollout["action"][:, idx].reshape(t * mb, rollout["action"].shape[-1])
            log_prob_flat = rollout["log_prob"][:, idx].reshape(t * mb)
            adv_flat = advantages[:, idx].reshape(t * mb)
            ret_flat = returns[:, idx].reshape(t * mb)

            dist, new_value = model.policy_and_value_from_trunk(trunk_flat)
            new_log_prob = dist.log_prob(action_flat).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()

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
    parser = argparse.ArgumentParser(
        description="Train transformer-policy PPO on new_memory_maze (T == episode length)"
    )
    parser.add_argument("--bank_path", type=str, required=True,
                        help="Path to a single-variant maze bank .npz.")
    parser.add_argument(
        "--new-memory-maze-max-episode-steps",
        type=int,
        default=None,
        help="Override new_memory_maze episode length in steps. None = "
             "MEMORY_MAZE_EPISODE_STEPS default (1000). This also sets the "
             "rollout length T — there is no separate --num_steps_per_env "
             "flag in this script, since T == episode length is the whole "
             "point of this design (see module docstring).",
    )
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--max_iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--exec-mode", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Override PPO discount factor. None = use PPOTransformerTrainConfig "
             "default (0.99).",
    )
    parser.add_argument(
        "--num_learning_epochs",
        type=int,
        default=None,
        help="Overrides the number of epochs per PPO rollout (default 2).",
    )
    parser.add_argument(
        "--lam",
        type=float,
        default=None,
        help="Override GAE lambda. None = use PPOTransformerTrainConfig default (0.95).",
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=None,
        help="Override the entropy bonus coefficient. None = use "
             "PPOTransformerTrainConfig default (0.01).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override Adam learning rate. None = use PPOTransformerTrainConfig "
             "default (3e-4).",
    )
    parser.add_argument("--transformer-dim", type=int, default=256,
                         help="Transformer model width.")
    parser.add_argument("--transformer-heads", type=int, default=4,
                         help="Number of attention heads. transformer-dim must "
                              "be divisible by this.")
    parser.add_argument("--transformer-layers", type=int, default=2,
                         help="Number of stacked attention blocks.")
    parser.add_argument(
        "--rnd",
        action="store_true",
        help="Enable Random Network Distillation intrinsic reward.",
    )
    parser.add_argument(
        "--rnd-coef",
        type=float,
        default=0.5,
        help="Coefficient on the normalized intrinsic reward. Only "
             "effective when --rnd is set. Default 0.5.",
    )
    parser.add_argument("--load-checkpoint", type=str, default=None)
    parser.add_argument("--save-checkpoint", type=str, default=None)
    parser.add_argument("--save-best-checkpoint", type=str, default=None)
    parser.add_argument("--save-best-checkpoint-by-reward", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config_overrides: dict[str, object] = {
        "num_envs": args.num_envs,
        "max_iterations": args.max_iterations,
        "seed": args.seed,
        "transformer_dim": args.transformer_dim,
        "transformer_heads": args.transformer_heads,
        "transformer_layers": args.transformer_layers,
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
    config = PPOTransformerTrainConfig(**config_overrides)
    metrics = train_torch_ppo_transformer(
        config=config,
        bank_path=args.bank_path,
        exec_mode=args.exec_mode,
        log_every=args.log_every,
        new_memory_maze_max_episode_steps=args.new_memory_maze_max_episode_steps,
        rnd_enabled=bool(args.rnd),
        rnd_coef=float(args.rnd_coef),
        load_checkpoint_path=args.load_checkpoint,
        save_checkpoint_path=args.save_checkpoint,
        save_best_checkpoint_path=args.save_best_checkpoint,
        save_best_checkpoint_by_reward_path=args.save_best_checkpoint_by_reward,
    )
    config_dict = asdict(config)
    config_dict["state_dim"] = int(metrics["resolved_state_dim"])
    config_dict["episode_length"] = int(metrics["episode_length"])
    print(config_dict)
    print(metrics)


if __name__ == "__main__":
    main()
