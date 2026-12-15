from __future__ import annotations

# FlashSAC agent: encoder + actor + twin critics + target nets, plus the
# `act` and `update` methods consumed by the training loop.
#
# Discrete SAC formulation (Christodoulou 2019, "Soft Actor-Critic for
# Discrete Action Settings") — the actor head emits logits over K
# actions, the critic emits one Q-value per action.  Soft Bellman target:
#
#   V(s') = Σ_{a'} π(a'|s') [ min(Q1_target(s', a'), Q2_target(s', a')) − α log π(a'|s') ]
#   y     = r + γ (1 − done) V(s')
#
# Critic loss: MSE(Q_i(s, a), y) for i ∈ {1, 2}
# Actor loss: E_{a~π} [ α log π(a|s) − min(Q1(s, a), Q2(s, a)) ]
#             expanded as Σ_a π(a|s) [α log π(a|s) − min_i Q_i(s, a)]
#
# After every update we also:
#   * Project all Linear weights onto the unit sphere (FlashSAC norm bound)
#   * EMA-update target critics with τ = 0.01
#   * Step the cosine LR schedule
#
# Encoder gradient sharing: we deliberately let critic gradients flow into
# the encoder but DETACH it for the actor (DrQ/SAC-AE convention).  This
# stops the actor's KL/entropy pressure from corrupting the visual
# features the critic is using as its target.

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FlashSACConfig
from .networks import FlashActor, FlashCritic, IMPALAEncoder
from .norm import frozen_batch_norm_statistics, project_linear_weights_to_unit_sphere, soft_update_target
from .replay import ReplaySample


@dataclass
class UpdateMetrics:
    critic_loss: float
    actor_loss: float
    actor_entropy: float
    q1_mean: float
    q2_mean: float
    target_q_mean: float
    learning_rate: float


def _scale_image(image: torch.Tensor) -> torch.Tensor:
    """Replay stores uint8 images; downstream code wants (B, C, H, W)
    float in [0, 1]."""
    if image.dtype == torch.uint8:
        x = image.float() / 255.0
    else:
        x = image
    if x.dim() == 4 and x.shape[-1] == 3:
        x = x.permute(0, 3, 1, 2).contiguous()
    return x


class FlashSACAgent(nn.Module):
    """Own the encoder, categorical actor, twin critics and frozen targets.

    Two optimizers separate actor updates from encoder/critic updates.
    An explicit cosine schedule sets learning rates from the env-step budget."""

    def __init__(self, cfg: FlashSACConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        # --- encoder ---------------------------------------------------------
        self.encoder = IMPALAEncoder(
            in_channels=3,
            channels=cfg.impala_channels,
            n_res_blocks=cfg.impala_n_res_blocks,
            embed_dim=cfg.embed_dim,
            image_size=cfg.image_size,
        )
        # MLP-obs branch: just a small projection that's concatenated onto
        # the image embed before the FlashSAC trunks.
        self.mlp_proj = nn.Linear(max(1, cfg.mlp_obs_dim), cfg.embed_dim)
        joint_dim = cfg.embed_dim * (2 if cfg.mlp_obs_dim > 0 else 1)

        # --- actor + critics -------------------------------------------------
        self.actor = FlashActor(
            in_dim=joint_dim,
            num_actions=cfg.num_actions,
            hidden_dim=cfg.hidden_dim,
            n_blocks=cfg.n_blocks,
            expansion=cfg.expansion,
        )
        self.critic1 = FlashCritic(
            in_dim=joint_dim,
            num_actions=cfg.num_actions,
            hidden_dim=cfg.hidden_dim,
            n_blocks=cfg.n_blocks,
            expansion=cfg.expansion,
        )
        self.critic2 = FlashCritic(
            in_dim=joint_dim,
            num_actions=cfg.num_actions,
            hidden_dim=cfg.hidden_dim,
            n_blocks=cfg.n_blocks,
            expansion=cfg.expansion,
        )
        self.target_critic1 = FlashCritic(
            in_dim=joint_dim,
            num_actions=cfg.num_actions,
            hidden_dim=cfg.hidden_dim,
            n_blocks=cfg.n_blocks,
            expansion=cfg.expansion,
        )
        self.target_critic2 = FlashCritic(
            in_dim=joint_dim,
            num_actions=cfg.num_actions,
            hidden_dim=cfg.hidden_dim,
            n_blocks=cfg.n_blocks,
            expansion=cfg.expansion,
        )
        # Initialize targets from sources, freeze.
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        for p in self.target_critic1.parameters():
            p.requires_grad_(False)
        for p in self.target_critic2.parameters():
            p.requires_grad_(False)

        self.to(self.device)

        # --- optimizers ------------------------------------------------------
        self._critic_optim = torch.optim.Adam(
            list(self.encoder.parameters())
            + list(self.mlp_proj.parameters())
            + list(self.critic1.parameters())
            + list(self.critic2.parameters()),
            lr=cfg.lr_start,
            betas=(cfg.beta1, cfg.beta2),
        )
        self._actor_optim = torch.optim.Adam(
            self.actor.parameters(),
            lr=cfg.lr_start,
            betas=(cfg.beta1, cfg.beta2),
        )

        # Cosine LR schedule across the full env-step budget.  We map
        # env-step → fraction → cosine factor → lr.  Updated explicitly
        # from the training loop each gradient step so it can see the
        # current `env_step` counter directly (rather than counting
        # gradient steps).
        self._lr_start = cfg.lr_start
        self._lr_end = cfg.lr_end
        self._max_env_steps = max(1, int(cfg.max_env_steps))

    # --- LR schedule ----------------------------------------------------------

    def _set_lr(self, env_step: int) -> float:
        import math

        frac = min(1.0, env_step / self._max_env_steps)
        # Cosine from lr_start → lr_end across `max_env_steps`.
        new_lr = self._lr_end + 0.5 * (self._lr_start - self._lr_end) * (
            1.0 + math.cos(math.pi * frac)
        )
        for opt in (self._critic_optim, self._actor_optim):
            for g in opt.param_groups:
                g["lr"] = new_lr
        return new_lr

    # --- joint embed (image + mlp) -------------------------------------------

    def _embed(self, image: torch.Tensor, mlp_obs: torch.Tensor) -> torch.Tensor:
        """Encode an observation batch into a single (B, joint_dim) vector."""
        img_embed = self.encoder(_scale_image(image))
        if self.cfg.mlp_obs_dim > 0:
            mlp_embed = self.mlp_proj(mlp_obs.to(img_embed.dtype))
            return torch.cat([img_embed, mlp_embed], dim=-1)
        return img_embed

    # --- act ------------------------------------------------------------------

    @torch.no_grad()
    def act(
        self,
        image: torch.Tensor,
        mlp_obs: torch.Tensor,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Sample a batch of actions.  Returns (B,) int64 flat indices."""
        # Force eval mode for BN/RMSNorm during rollouts; restore on exit.
        was_training = self.training
        self.eval()
        try:
            embed = self._embed(image, mlp_obs)
            logits = self.actor(embed)
            if deterministic:
                action = logits.argmax(dim=-1)
            else:
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
            return action.to(torch.int64)
        finally:
            if was_training:
                self.train()

    # --- update ---------------------------------------------------------------

    def update(self, batch: ReplaySample, env_step: int) -> UpdateMetrics:
        """One gradient step on critic + actor."""
        cfg = self.cfg
        # LR schedule first so this step uses the right lr.
        lr = self._set_lr(env_step)

        # --- critic update ----------------------------------------------------
        with torch.no_grad(), frozen_batch_norm_statistics(self.actor, self.target_critic1, self.target_critic2):
            # Target V(s') using clipped double-Q on TARGET critics + soft entropy term.
            next_embed = self._embed(batch.next_image, batch.next_mlp)
            next_logits = self.actor(next_embed)
            next_probs = F.softmax(next_logits, dim=-1)
            next_log_probs = F.log_softmax(next_logits, dim=-1)
            next_q1 = self.target_critic1(next_embed)
            next_q2 = self.target_critic2(next_embed)
            next_min_q = torch.minimum(next_q1, next_q2)
            # V(s') = Σ_a π(a|s') [ min Q_target(s', a) − α log π(a|s') ]
            next_v = (next_probs * (next_min_q - cfg.alpha * next_log_probs)).sum(dim=-1)
            target_q = batch.reward + cfg.gamma * (~batch.done).float() * next_v

        embed = self._embed(batch.image, batch.mlp)
        q1_all = self.critic1(embed)
        q2_all = self.critic2(embed)
        action_idx = batch.action.unsqueeze(-1)
        q1 = q1_all.gather(-1, action_idx).squeeze(-1)
        q2 = q2_all.gather(-1, action_idx).squeeze(-1)

        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self._critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters())
                + list(self.mlp_proj.parameters())
                + list(self.critic1.parameters())
                + list(self.critic2.parameters()),
                cfg.grad_clip,
            )
        self._critic_optim.step()

        # --- actor update (detached encoder) ---------------------------------
        with torch.no_grad():
            embed_actor = self._embed(batch.image, batch.mlp)
        logits = self.actor(embed_actor)
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        # Use the freshly-stepped (non-target) critics for the actor target.
        with torch.no_grad(), frozen_batch_norm_statistics(self.critic1, self.critic2):
            q1_for_actor = self.critic1(embed_actor)
            q2_for_actor = self.critic2(embed_actor)
        min_q_for_actor = torch.minimum(q1_for_actor, q2_for_actor)
        # E_a[ α log π − Q ]  →  Σ_a π(a|s) ( α log π − Q )
        actor_loss = (probs * (cfg.alpha * log_probs - min_q_for_actor)).sum(dim=-1).mean()
        actor_entropy = -(probs * log_probs).sum(dim=-1).mean()

        self._actor_optim.zero_grad(set_to_none=True)
        actor_loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.grad_clip)
        self._actor_optim.step()

        # --- FlashSAC norm bound: project all Linear weights to unit sphere --
        # (in the actor + critic + encoder.proj + mlp_proj; encoder Convs skipped)
        project_linear_weights_to_unit_sphere(self.actor)
        project_linear_weights_to_unit_sphere(self.critic1)
        project_linear_weights_to_unit_sphere(self.critic2)

        # --- target EMA updates ----------------------------------------------
        soft_update_target(self.target_critic1, self.critic1, cfg.tau)
        soft_update_target(self.target_critic2, self.critic2, cfg.tau)

        return UpdateMetrics(
            critic_loss=float(critic_loss.item()),
            actor_loss=float(actor_loss.item()),
            actor_entropy=float(actor_entropy.item()),
            q1_mean=float(q1.mean().item()),
            q2_mean=float(q2.mean().item()),
            target_q_mean=float(target_q.mean().item()),
            learning_rate=float(lr),
        )
