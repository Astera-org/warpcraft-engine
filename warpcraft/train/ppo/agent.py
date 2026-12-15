from __future__ import annotations

# PPO agent: encoder + categorical actor + scalar critic, with act() and
# update() consumed by the trainer.
#
# Architecture sharing: encoder shared between actor and critic to halve
# forward cost.  Actor head detaches from encoder gradient (DrQ-style) so
# the actor's policy entropy pressure doesn't perturb features the
# critic depends on.
#
# BatchNorm. The actor and critic trunks normalize with BatchNorm, and the
# agent always normalizes with the running statistics: in rollouts, in the
# PPO and SIL updates, and in evaluation. In training mode an action's
# log-probability depended on which other worlds shared its step, the
# update scored it again with a different minibatch's statistics (so PPO's
# ratio was not 1 before any gradient step), and a single world could not
# act at all. The statistics are refreshed once per training iteration,
# after its last gradient step (the PPO update, then any SIL updates), from
# the trunk inputs of the PPO update's last minibatch; the next rollout acts,
# and records its log-probabilities, with them.

import re
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PPOConfig
from .networks import IMPALAEncoder, PPOActor, PPOValueCritic


# Checkpoints name parameters the way the eager modules do. torch.compile
# wraps a submodule as `<name>._orig_mod`, so a compiled run would otherwise
# save `encoder._orig_mod.*` keys that an eager agent (CPU, viewer, MineRL
# eval) cannot load, and an eager run's keys would not load into a compiled
# agent. The two hooks below translate at the module boundary.
_COMPILE_WRAPPER = re.compile(r"\._orig_mod(?=\.|$)")


def _save_eager_key_names(module, state_dict, prefix, local_metadata) -> None:
    # state_dict post-hook: `encoder._orig_mod.weight` -> `encoder.weight`.
    renamed = [(_COMPILE_WRAPPER.sub("", key) if key.startswith(prefix) else key, value)
               for key, value in state_dict.items()]
    state_dict.clear()
    state_dict.update(renamed)
    metadata = getattr(state_dict, "_metadata", None)
    if metadata is not None:
        renamed_metadata = [(_COMPILE_WRAPPER.sub("", key), value) for key, value in metadata.items()]
        metadata.clear()
        metadata.update(renamed_metadata)


def _load_into_compile_wrappers(module, state_dict, prefix, local_metadata, strict,
                                missing_keys, unexpected_keys, error_msgs) -> None:
    # load_state_dict pre-hook: take eager key names (stripping the wrapper
    # from checkpoints saved before this hook existed) and point each key at
    # the wrapper when this agent compiled that submodule.
    compiled_heads = [f"{prefix}{name}." for name, child in module.named_children() if hasattr(child, "_orig_mod")]
    routed = []
    for key, value in state_dict.items():
        if key.startswith(prefix):
            key = _COMPILE_WRAPPER.sub("", key)
            for head in compiled_heads:
                if key.startswith(head):
                    key = f"{head}_orig_mod.{key[len(head):]}"
                    break
        routed.append((key, value))
    state_dict.clear()
    state_dict.update(routed)


@dataclass
class UpdateMetrics:
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float
    learning_rate: float
    epochs_run: int


def _scale_image(image: torch.Tensor) -> torch.Tensor:
    if image.dtype == torch.uint8:
        x = image.float() / 255.0
    else:
        x = image
    if x.dim() == 4 and x.shape[-1] == 3:
        x = x.permute(0, 3, 1, 2)
    # Preserve tensor values while choosing channels-last strides for
    # convolution. Backend selection and numerical rounding may differ.
    if x.dim() == 4:
        x = x.contiguous(memory_format=torch.channels_last)
    return x


# PPO's importance ratio exp(new - old). The log-prob gap is clamped first:
# a gap past ~88 overflows float32 exp() to inf, and with a negative
# advantage the clipped objective then takes min(-inf, ...) and the update
# turns every parameter NaN. Clipping caps the ratio at 1 +/- clip_ratio
# anyway, so the clamp only removes the overflow.
def _probability_ratio(new_log_prob: torch.Tensor, old_log_prob: torch.Tensor) -> torch.Tensor:
    return torch.exp(torch.clamp(new_log_prob - old_log_prob, min=-20.0, max=20.0))


class PPOAgent(nn.Module):
    def __init__(self, cfg: PPOConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        self.encoder = IMPALAEncoder(
            in_channels=3,
            channels=cfg.impala_channels,
            n_res_blocks=cfg.impala_n_res_blocks,
            embed_dim=cfg.embed_dim,
            image_size=cfg.image_size,
        )

        fused_dim = cfg.embed_dim + max(1, cfg.mlp_obs_dim)
        # Optional LSTM memory between the fused embedding and the heads. When
        # recurrent, the actor/critic consume the LSTM output instead of the raw
        # fused embedding, so the policy carries state across steps.
        self.recurrent = bool(cfg.recurrent)
        if self.recurrent:
            self.lstm = nn.LSTM(fused_dim, cfg.lstm_hidden)
            head_in = cfg.lstm_hidden
        else:
            self.lstm = None
            head_in = fused_dim
        self.actor = PPOActor(
            in_dim=head_in,
            num_actions=cfg.num_actions,
            hidden_dim=cfg.hidden_dim,
            n_blocks=cfg.n_blocks,
            expansion=cfg.expansion,
        )
        self.critic = PPOValueCritic(
            in_dim=head_in,
            hidden_dim=cfg.hidden_dim,
            n_blocks=cfg.n_blocks,
            expansion=cfg.expansion,
        )

        self.to(self.device)

        # Choose channels-last strides before compilation so convolution
        # backends see the intended layout. _scale_image applies matching
        # activation strides; this does not promise bitwise kernel equivalence.
        self.encoder = self.encoder.to(memory_format=torch.channels_last)

        self.optimizer = torch.optim.Adam(
            self.parameters(),
            lr=cfg.lr_start,
            betas=(cfg.beta1, cfg.beta2),
            eps=cfg.eps,
        )
        self.scaler = None   # not used; bf16 autocast doesn't need GradScaler

        self._compile_mode = cfg.compile_mode
        # The recurrent path is a per-step sequence-BPTT loop, incompatible with
        # the flat cudagraph path — disable compile/cudagraphs when recurrent.
        if cfg.compile_mode and self.recurrent:
            print("[PPO] recurrent=True → torch.compile/cudagraphs disabled (sequence-BPTT path)")
            self._compile_mode = ""
        elif cfg.compile_mode:
            try:
                self.encoder = torch.compile(self.encoder, mode=cfg.compile_mode)
                self.actor = torch.compile(self.actor, mode=cfg.compile_mode)
                self.critic = torch.compile(self.critic, mode=cfg.compile_mode)
            except Exception as exc:
                print(f"[PPO] torch.compile failed: {exc!r} — falling back to eager")
                self._compile_mode = ""
        # reduce-overhead compile = CUDA graphs. Graph-managed module outputs
        # get reused on the next replay, so any output we store across steps
        # (e.g. act()'s outputs in the rollout buffer) or read after a later
        # compiled call must be cloned, and we must mark each step. Only a
        # compiled agent on a CUDA device runs graphs; the eager fallback and
        # CPU skip the marks and copies.
        self._use_cudagraphs = ("reduce-overhead" in self._compile_mode) and self.device.type == "cuda"
        self.register_state_dict_post_hook(_save_eager_key_names)
        self.register_load_state_dict_pre_hook(_load_into_compile_wrappers)

        self._amp_dtype = torch.bfloat16 if cfg.use_amp else None
        # Running BatchNorm statistics everywhere (see the header).
        self.eval()

        # Optional fixed action mask (diagnostic): restrict the categorical to a
        # set of action indices. Disallowed actions get prob 0 in sampling AND in
        # the loss/entropy. Additive -1e9 (finite, not -inf) keeps the entropy
        # term 0*(-1e9)=0 for masked actions instead of NaN. None = all allowed.
        self._action_mask_additive = None
        if cfg.allowed_actions:
            mask = torch.full((cfg.num_actions,), -1.0e9, device=self.device)
            for a in cfg.allowed_actions:
                mask[int(a)] = 0.0
            self._action_mask_additive = mask
            print(f"[PPO] action mask: allowed={sorted(int(a) for a in cfg.allowed_actions)} "
                  f"of {cfg.num_actions} actions; others masked to prob 0", flush=True)

    # ------------------------------------------------------------------
    # CUDA-graph (reduce-overhead) safety helpers — no-ops otherwise.
    # ------------------------------------------------------------------
    def _cg_step(self) -> None:
        if self._use_cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()

    def _cg_clone(self, t: torch.Tensor) -> torch.Tensor:
        # Copy a graph-managed tensor into regular memory so a later compiled
        # call (or a stored buffer) can't see it overwritten.
        return t.clone() if self._use_cudagraphs else t

    # ------------------------------------------------------------------
    # BatchNorm statistics: one fold per iteration (see the header).
    # ------------------------------------------------------------------
    @torch.no_grad()
    def fold_normalization_statistics(self) -> None:
        # A training-mode pass through each trunk folds the PPO update's last
        # minibatch into its running statistics with the layers' momentum.
        # The eager trunk is used so a compiled head is not recompiled for
        # training mode. The trainer calls this after the iteration's last
        # gradient step; folding inside the update left the SIL steps after it.
        with self._autocast_context():
            for head in (self.actor, self.critic):
                trunk = getattr(head, "_orig_mod", head).trunk
                trunk.train()
                try:
                    trunk(self._last_trunk_inputs)
                finally:
                    trunk.eval()

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------
    def _encode(self, image: torch.Tensor, mlp_obs: torch.Tensor) -> torch.Tensor:
        embed = self.encoder(_scale_image(image))
        if mlp_obs.numel() and self.cfg.mlp_obs_dim > 0:
            embed = torch.cat([embed, mlp_obs], dim=-1)
        return embed

    def _policy_log_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Build the distribution shared by sampling and PPO scoring.

        Unimix combines softmax probabilities with a uniform epsilon/A floor.
        An optional action mask is applied afterward and renormalized, so the
        floor does not apply to masked actions. Epsilon zero uses log_softmax."""
        log_probs = F.log_softmax(logits, dim=-1)
        eps = self.cfg.unimix_ratio
        if eps > 0.0:
            num_actions = log_probs.shape[-1]
            probs = (1.0 - eps) * log_probs.exp() + eps / num_actions
            log_probs = probs.clamp_min(1.0e-12).log()
        if self._action_mask_additive is not None:
            # Zero out disallowed actions and renormalize over the allowed set.
            log_probs = log_probs + self._action_mask_additive
            log_probs = log_probs - log_probs.logsumexp(dim=-1, keepdim=True)
        return log_probs

    @torch.no_grad()
    def act(
        self,
        image: torch.Tensor,
        mlp_obs: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (action, log_prob, value).  Used in rollout."""
        ctx = (
            torch.autocast(device_type=self.device.type, dtype=self._amp_dtype)
            if self._amp_dtype is not None and self.device.type == "cuda"
            else torch.amp.autocast(device_type=self.device.type, enabled=False)
        )
        self._cg_step()
        with ctx:
            embed = self._cg_clone(self._encode(image, mlp_obs))
            logits = self._cg_clone(self.actor(embed))
            value = self._cg_clone(self.critic(embed))
        logits = logits.float()
        log_probs = self._policy_log_probs(logits)
        if deterministic:
            # argmax on the (unimix/mask-adjusted) log-probs so it respects any
            # action mask; equals logits.argmax when neither is active (monotone).
            action = log_probs.argmax(dim=-1)
        else:
            action = torch.multinomial(log_probs.exp(), num_samples=1).squeeze(-1)
        log_prob = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, log_prob, value.float()

    @torch.no_grad()
    def value_only(self, image: torch.Tensor, mlp_obs: torch.Tensor) -> torch.Tensor:
        """V(s) for bootstrap."""
        ctx = (
            torch.autocast(device_type=self.device.type, dtype=self._amp_dtype)
            if self._amp_dtype is not None and self.device.type == "cuda"
            else torch.amp.autocast(device_type=self.device.type, enabled=False)
        )
        self._cg_step()
        with ctx:
            embed = self._cg_clone(self._encode(image, mlp_obs))
            value = self._cg_clone(self.critic(embed))
        return value.float()

    # ------------------------------------------------------------------
    # Recurrent (LSTM) inference — gated by cfg.recurrent. Hidden is a
    # (h, c) pair of [1, N, lstm_hidden] tensors carried across steps by the
    # trainer (reset to zero on episode boundaries).
    # ------------------------------------------------------------------
    def initial_hidden(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(1, n, self.cfg.lstm_hidden, device=self.device)
        return (h, h.clone())

    def _autocast_context(self):
        return (
            torch.autocast(device_type=self.device.type, dtype=self._amp_dtype)
            if self._amp_dtype is not None and self.device.type == "cuda"
            else torch.amp.autocast(device_type=self.device.type, enabled=False)
        )

    @torch.no_grad()
    def act_recurrent(self, image, mlp_obs, hidden, deterministic: bool = False):
        """One recurrent step. Returns (action, log_prob, value, new_hidden)."""
        with self._autocast_context():
            embed = self._encode(image, mlp_obs)                  # [N, fused]
            out, new_hidden = self.lstm(embed.unsqueeze(0), hidden)  # out [1, N, hid]
            feat = out.squeeze(0)
            logits = self.actor(feat)
            value = self.critic(feat)
        logits = logits.float()
        log_probs = self._policy_log_probs(logits)
        if deterministic:
            action = log_probs.argmax(dim=-1)
        else:
            action = torch.multinomial(log_probs.exp(), num_samples=1).squeeze(-1)
        log_prob = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, log_prob, value.float(), new_hidden

    @torch.no_grad()
    def value_only_recurrent(self, image, mlp_obs, hidden) -> torch.Tensor:
        with self._autocast_context():
            embed = self._encode(image, mlp_obs)
            out, _ = self.lstm(embed.unsqueeze(0), hidden)
            value = self.critic(out.squeeze(0))
        return value.float()

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    def update(
        self,
        rollout,
        env_step: int,
    ) -> UpdateMetrics:
        cfg = self.cfg
        # Cosine LR
        total = max(1, cfg.max_env_steps)
        progress = min(1.0, env_step / total)
        cos = 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.141592653589793)).item())
        lr = cfg.lr_end + (cfg.lr_start - cfg.lr_end) * cos
        for g in self.optimizer.param_groups:
            g["lr"] = lr

        last_metrics: UpdateMetrics | None = None
        last_trunk_inputs: torch.Tensor | None = None
        epochs_run = 0
        for epoch in range(cfg.update_epochs):
            mean_kl_epoch = 0.0
            kl_count = 0
            for batch in rollout.iter_minibatches(cfg.num_minibatches):
                adv = batch.advantage
                if cfg.normalize_advantage:
                    adv = (adv - adv.mean()) / (adv.std().clamp(min=1.0e-8))

                ctx = (
                    torch.autocast(device_type=self.device.type, dtype=self._amp_dtype)
                    if self._amp_dtype is not None and self.device.type == "cuda"
                    else torch.amp.autocast(device_type=self.device.type, enabled=False)
                )
                self._cg_step()
                with ctx:
                    embed = self._cg_clone(self._encode(batch.image, batch.mlp))
                    logits = self._cg_clone(self.actor(embed))
                    value = self._cg_clone(self.critic(embed))
                last_trunk_inputs = embed.detach()
                logits = logits.float()
                value = value.float()

                log_probs = self._policy_log_probs(logits)
                new_log_prob = log_probs.gather(-1, batch.action.unsqueeze(-1)).squeeze(-1)
                ratio = _probability_ratio(new_log_prob, batch.old_log_prob)

                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Clipped value loss
                value_clipped = batch.old_value + (value - batch.old_value).clamp(
                    -cfg.clip_value, cfg.clip_value,
                )
                v_loss_unclipped = (value - batch.return_).pow(2)
                v_loss_clipped = (value_clipped - batch.return_).pow(2)
                value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()

                loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = (batch.old_log_prob - new_log_prob).mean()
                    clip_fraction = (
                        (ratio - 1.0).abs().gt(cfg.clip_ratio).float().mean()
                    )

                last_metrics = UpdateMetrics(
                    policy_loss=float(policy_loss.item()),
                    value_loss=float(value_loss.item()),
                    entropy=float(entropy.item()),
                    approx_kl=float(approx_kl.item()),
                    clip_fraction=float(clip_fraction.item()),
                    learning_rate=float(lr),
                    epochs_run=epoch + 1,
                )
                mean_kl_epoch += float(approx_kl.item())
                kl_count += 1
            epochs_run = epoch + 1
            if kl_count and cfg.target_kl > 0:
                if (mean_kl_epoch / kl_count) > cfg.target_kl:
                    break

        assert last_metrics is not None and last_trunk_inputs is not None
        self._last_trunk_inputs = last_trunk_inputs
        last_metrics.epochs_run = epochs_run
        return last_metrics

    # ------------------------------------------------------------------
    # Recurrent update — truncated BPTT over the whole [T, N] rollout.
    #
    # Unlike the flat update, the time order matters: we replay the LSTM from
    # the stored start-of-rollout hidden state, step by step, zeroing the hidden
    # across both terminal and timeout boundaries. Minibatches split worlds
    # while preserving each selected world's entire time sequence.
    # ------------------------------------------------------------------
    def update_recurrent(self, rollout, env_step: int) -> UpdateMetrics:
        cfg = self.cfg
        total = max(1, cfg.max_env_steps)
        progress = min(1.0, env_step / total)
        cos = 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.141592653589793)).item())
        lr = cfg.lr_end + (cfg.lr_start - cfg.lr_end) * cos
        for g in self.optimizer.param_groups:
            g["lr"] = lr

        T, N = rollout.T, rollout.N
        terminal = rollout.terminal          # [T, N]
        time_out = rollout.time_out          # [T, N]
        actions = rollout.action             # [T, N]
        old_log_prob = rollout.log_prob      # [T, N]
        old_value = rollout.value            # [T, N]
        ret_all = rollout.return_            # [T, N]
        adv_all = rollout.advantage          # [T, N]
        h0_h, h0_c = rollout.h0              # [1, N, hid] each

        # Minibatch over the ENV (N) dimension. Each minibatch keeps every
        # selected env's full T-step sequence intact, so truncated-BPTT is
        # unaffected — we only split the batch dim, never the time dim. This
        # yields num_minibatches x update_epochs optimizer steps per rollout
        # (matching the feedforward update) instead of one full-batch backward
        # per epoch, and uses less activation memory per backward.
        num_mb = max(1, cfg.num_minibatches)

        last_metrics: UpdateMetrics | None = None
        last_trunk_inputs: torch.Tensor | None = None
        epochs_run = 0
        for epoch in range(cfg.update_epochs):
            perm = torch.randperm(N, device=self.device)
            mean_kl_epoch = 0.0
            kl_count = 0
            # tensor_split spreads N over num_mb minibatches (sizes differ by
            # at most one), so no env timeline is left out of an epoch.
            for idx in torch.tensor_split(perm, num_mb):
                nb = int(idx.numel())
                if nb == 0:
                    continue
                with self._autocast_context():
                    h = (h0_h[:, idx].contiguous(), h0_c[:, idx].contiguous())
                    feats = []
                    for t in range(T):
                        embed_t = self._encode(rollout.image[t, idx], rollout.mlp[t, idx])  # [nb, fused]
                        out, h = self.lstm(embed_t.unsqueeze(0), h)                          # [1, nb, hid]
                        feats.append(out.squeeze(0))
                        # Reset hidden at ANY env reset (terminal OR timeout) to
                        # match collection; terminal/time_out are mutually exclusive.
                        done_t = terminal[t, idx] + time_out[t, idx]
                        keep = (1.0 - done_t).view(1, nb, 1)
                        h = (h[0] * keep, h[1] * keep)
                    feat = torch.stack(feats, dim=0)            # [T, nb, hid]
                    # Flatten to 2D for the heads (their trunk has BatchNorm1d,
                    # which would misread a 3D [T, nb, hid] input).
                    flat = feat.reshape(T * nb, feat.shape[-1])
                    logits = self.actor(flat).float().view(T, nb, -1)   # [T, nb, A]
                    value = self.critic(flat).float().view(T, nb)        # [T, nb]
                last_trunk_inputs = flat.detach()

                adv = adv_all[:, idx]
                if cfg.normalize_advantage:
                    adv = (adv - adv.mean()) / adv.std().clamp(min=1.0e-8)
                mb_act = actions[:, idx]
                mb_old_lp = old_log_prob[:, idx]
                mb_old_v = old_value[:, idx]
                mb_ret = ret_all[:, idx]

                log_probs = self._policy_log_probs(logits)
                new_log_prob = log_probs.gather(-1, mb_act.unsqueeze(-1)).squeeze(-1)   # [T, nb]
                ratio = _probability_ratio(new_log_prob, mb_old_lp)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio) * adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_clipped = mb_old_v + (value - mb_old_v).clamp(-cfg.clip_value, cfg.clip_value)
                value_loss = 0.5 * torch.max((value - mb_ret).pow(2), (value_clipped - mb_ret).pow(2)).mean()
                entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
                loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = (mb_old_lp - new_log_prob).mean()
                    clip_fraction = (ratio - 1.0).abs().gt(cfg.clip_ratio).float().mean()
                last_metrics = UpdateMetrics(
                    policy_loss=float(policy_loss.item()),
                    value_loss=float(value_loss.item()),
                    entropy=float(entropy.item()),
                    approx_kl=float(approx_kl.item()),
                    clip_fraction=float(clip_fraction.item()),
                    learning_rate=float(lr),
                    epochs_run=epoch + 1,
                )
                mean_kl_epoch += float(approx_kl.item())
                kl_count += 1
            epochs_run = epoch + 1
            if kl_count and cfg.target_kl > 0 and (mean_kl_epoch / kl_count) > cfg.target_kl:
                break

        assert last_metrics is not None and last_trunk_inputs is not None
        self._last_trunk_inputs = last_trunk_inputs
        last_metrics.epochs_run = epochs_run
        return last_metrics

    # ------------------------------------------------------------------
    # Self-Imitation Learning update
    # ------------------------------------------------------------------
    def sil_update(
        self,
        image: torch.Tensor,
        mlp: torch.Tensor,
        action: torch.Tensor,
        ret: torch.Tensor,
    ) -> dict[str, float]:
        # One SIL minibatch step: imitate past decisions whose return beat the
        # current value, weighted by the clipped positive advantage (R - V)_+.
        # Adds no reward; `ret` is the collector's GAE return from a past rollout.
        cfg = self.cfg
        ctx = (
            torch.autocast(device_type=self.device.type, dtype=self._amp_dtype)
            if self._amp_dtype is not None and self.device.type == "cuda"
            else torch.amp.autocast(device_type=self.device.type, enabled=False)
        )
        self._cg_step()
        with ctx:
            embed = self._cg_clone(self._encode(image, mlp))
            logits = self._cg_clone(self.actor(embed))
            value = self._cg_clone(self.critic(embed))
        logits = logits.float()
        value = value.float()

        log_probs = self._policy_log_probs(logits)
        log_prob = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)

        # (R - V)_+ : zero where the value already explains (or exceeds) the
        # return, so only genuinely under-valued good decisions get imitated.
        advantage = (ret - value).clamp(min=0.0)
        policy_loss = -(log_prob * advantage.detach()).mean()
        # Value regression toward R on the under-valued states (grad via `value`).
        value_loss = 0.5 * advantage.pow(2).mean()
        loss = cfg.sil_coef * (policy_loss + cfg.sil_vf_coef * value_loss)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), cfg.max_grad_norm)
        self.optimizer.step()

        with torch.no_grad():
            positive_frac = (advantage > 0).float().mean()
        return {
            "sil/policy_loss": float(policy_loss.item()),
            "sil/value_loss": float(value_loss.item()),
            "sil/positive_frac": float(positive_frac.item()),
            "sil/mean_adv": float(advantage.mean().item()),
        }
