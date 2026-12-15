from __future__ import annotations

# FlashSAC online trainer.
#
# Drives the rollout/train interleave:
#   while env_step < max_env_steps:
#       1. agent.act(obs)        — sample one batched action
#       2. env.step(action)       — N parallel envs advance one tick
#       3. replay.add_batch(...)  — push transitions onto the ring
#       4. for k in range(updates_per_step):
#              batch = replay.sample(B)
#              agent.update(batch)
#       5. log + (optional) save
#
# `updates_per_step` is derived from FlashSAC's UTD ratio:
#   updates_per_step = max(1, round(utd_num * num_envs / utd_denom))
# i.e. for utd=2/1024 with 1024 envs we do 2 updates per env-step.
#
# Logging matches what we read off the DreamerV3 lane so the curriculum
# shell scripts can scrape the same fields:
#   * `[<env_step>] ...` line per `log_every_updates`
#   * `[milestones/snapshot] envs_holding=[...]` per env-step bucket
#   * `[memlog ...]` line per `mem_log_every_updates`
#   * `WALL_SECONDS <seconds>` on normal exit so the time wrapper
#     records the run length even when there's no signal handler.

import gc
import json
import time
from pathlib import Path

import torch

from warpcraft.env.diamond.rl import diamond_checkpoint_metadata
from warpcraft.train.checkpoint_io import save_training_checkpoint, load_training_checkpoint, validate_policy_contract

from .agent import FlashSACAgent
from .config import FlashSACConfig
from .replay import SACReplayBuffer


# Milestone names mirror BatchedDiamondEnv exactly so post-hoc parsers
# can reuse the same regex / column order.
MILESTONE_NAMES: tuple[str, ...] = (
    "log", "planks", "stick", "table", "wood_pick", "cobble",
    "stone_pick", "iron_ore", "furnace", "iron_ingot", "iron_pick",
    "diamond",
)


def _flatten_mlp_obs(obs: dict, mlp_keys: tuple[str, ...]) -> torch.Tensor:
    """Concatenate the scalar / vector obs streams into a single (B, D)
    float32 tensor in a stable key order, so the same layout reaches
    the encoder every tick."""
    if not mlp_keys:
        return torch.zeros(0)
    parts = []
    for k in mlp_keys:
        v = obs[k]
        if v.dim() == 1:
            v = v.unsqueeze(-1)
        parts.append(v.to(torch.float32))
    return torch.cat(parts, dim=-1)


def _img_uint8(obs: dict) -> torch.Tensor:
    """Diamond obs returns image as (B, 3, H, W) float in [0, 1].  Pack
    it as (B, H, W, 3) uint8 so it stores compactly in replay."""
    img = obs["image"]
    if img.dtype != torch.uint8:
        img = (img.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    if img.dim() == 4 and img.shape[1] == 3:
        img = img.permute(0, 2, 3, 1).contiguous()
    return img


def _format_kv(items: list[tuple[str, float]]) -> str:
    return " / ".join(f"{k} {v:.3f}" for k, v in items)


def _make_checkpoint(agent, cfg, env, env_step: int, update_step: int) -> dict:
    """Bundle the agent state, training counters, and config into a
    save-able dict.  Stamping `model_kind="flashsac"` lets downstream
    consumers (the web viewer) tell us apart from PPO / DreamerV3
    checkpoints without needing the sidecar JSON, while still keeping
    the sidecar path open for older runs."""
    payload = {
        "model_kind": "flashsac",
        "agent": agent.state_dict(),
        "actor_optimizer": agent._actor_optim.state_dict(),
        "critic_optimizer": agent._critic_optim.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "env_step": int(env_step),
        "update_step": int(update_step),
        "config": dict(cfg.__dict__),
        **diamond_checkpoint_metadata(env),
    }

    if agent.device.type == 'cuda':
        payload['cuda_rng_state'] = torch.cuda.get_rng_state(agent.device)
    return payload


def _gpu_mem_snapshot(prefix: str, updates: int) -> str:
    if not torch.cuda.is_available():
        return f"{prefix} updates={updates} (CPU only)"
    stats = torch.cuda.memory_stats()
    alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    reserved_gb = torch.cuda.memory_reserved() / (1024 ** 3)
    peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    active_blocks = stats.get("active.all.current", 0)
    return (
        f"{prefix} updates={updates} "
        f"alloc={alloc_gb:.2f}GiB reserved={reserved_gb:.2f}GiB "
        f"peak_alloc={peak_alloc_gb:.2f}GiB active_blocks={active_blocks}"
    )


def run(
    cfg: FlashSACConfig,
    env,                                  # WarpCraftDiamondEnv (already constructed)
    mlp_keys: tuple[str, ...],
    logdir: Path,
    save_checkpoint: Path | None,
    load_checkpoint: Path | None,
) -> None:
    """Single FlashSAC training run.  Caller constructs the env and
    passes it in so the launcher owns env config knobs cleanly."""
    # Every env step adds num_envs transitions to the replay ring at once,
    # and an update samples batch_size of them, so the ring must hold both.
    if cfg.buffer_size < cfg.num_envs:
        raise ValueError(
            f"buffer_size={cfg.buffer_size} is smaller than the {cfg.num_envs} "
            "transitions one env step adds"
        )
    if cfg.buffer_size < cfg.batch_size:
        raise ValueError(
            f"buffer_size={cfg.buffer_size} is smaller than batch_size={cfg.batch_size}; "
            "the replay could never fill a batch, so no update would run"
        )
    device = torch.device(cfg.device)
    logdir.mkdir(parents=True, exist_ok=True)
    log_path = logdir / "metrics.jsonl"

    # --- agent + replay -------------------------------------------------------
    # Resolve mlp_obs_dim now that we have a sample obs in hand.
    sample_obs = env.reset() if cfg.warmup_steps == 0 else env._build_obs()  # type: ignore[attr-defined]
    mlp_sample = _flatten_mlp_obs(sample_obs, mlp_keys)
    cfg.mlp_obs_dim = int(mlp_sample.shape[-1]) if mlp_sample.numel() else 0

    agent = FlashSACAgent(cfg)
    if load_checkpoint is not None:
        print(f"[FlashSAC] loading checkpoint {load_checkpoint}")
        state = load_training_checkpoint(load_checkpoint, model_kind="flashsac", device=device)
        validate_policy_contract(state, cfg)
        agent.load_state_dict(state["agent"])
        if "actor_optimizer" in state:
            agent._actor_optim.load_state_dict(state["actor_optimizer"])
        if "critic_optimizer" in state:
            agent._critic_optim.load_state_dict(state["critic_optimizer"])
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == 'cuda' and 'cuda_rng_state' in state:
            torch.cuda.set_rng_state(state['cuda_rng_state'].cpu(),device)
        starting_env_step = int(state.get("env_step", 0))
        starting_update_step = int(state.get("update_step", 0))
    else:
        starting_env_step = 0
        starting_update_step = 0

    replay = SACReplayBuffer(
        capacity=cfg.buffer_size,
        image_shape=(cfg.image_size, cfg.image_size, 3),
        mlp_dim=max(1, cfg.mlp_obs_dim),
        device=device,
    )

    # --- log helpers ----------------------------------------------------------
    log_fp = log_path.open("a")
    last_log_time = time.time()
    last_log_step = starting_env_step

    def _log_metrics(env_step: int, fields: dict[str, float]) -> None:
        nonlocal last_log_time, last_log_step
        now = time.time()
        dt = max(1.0e-6, now - last_log_time)
        fps_now = (env_step - last_log_step) / dt
        last_log_time = now
        last_log_step = env_step

        items = list(fields.items())
        items.append(("fps/fps", fps_now))
        line = f"[{env_step}] " + _format_kv(items)
        print(line, flush=True)
        log_fp.write(json.dumps({"step": env_step, **dict(items)}) + "\n")
        log_fp.flush()

    def _log_milestones(env_step: int) -> None:
        # Mirror DreamerV3 lane's per-snapshot format so existing parsers
        # work unchanged.  Reads directly off the engine — same source
        # as BatchedDiamondEnv's snapshot path.
        try:
            milestones = env.environment.milestones  # (N, num_milestones) uint8
        except AttributeError:
            return
        counts = milestones.sum(dim=0).cpu().tolist()
        # Pad/truncate to MILESTONE_NAMES length defensively.
        counts = (counts + [0] * len(MILESTONE_NAMES))[: len(MILESTONE_NAMES)]
        deepest = int(milestones.shape[1])
        per_env_deepest = milestones.cumprod(dim=1).sum(dim=1)
        if per_env_deepest.numel():
            deepest = int(per_env_deepest.max().item())
        kv = ", ".join(f"{name}={c}" for name, c in zip(MILESTONE_NAMES, counts))
        print(
            f"[milestones/snapshot] envs_holding=[{kv}] deepest_any_env={deepest}",
            flush=True,
        )

    # --- training loop --------------------------------------------------------
    env_step = starting_env_step
    update_step = starting_update_step
    wall_t0 = time.time()

    # Reset everything to a clean episode boundary.
    obs = env.reset()
    image_u8 = _img_uint8(obs)
    mlp_obs = _flatten_mlp_obs(obs, mlp_keys).to(device)

    num_envs = int(cfg.num_envs)
    updates_per_step = max(1, round(cfg.utd_numerator * num_envs / cfg.utd_denominator))
    print(
        f"[FlashSAC] num_envs={num_envs} updates_per_step={updates_per_step} "
        f"batch_size={cfg.batch_size} buffer_size={cfg.buffer_size}"
    )

    last_save_step = starting_env_step
    last_milestone_log_step = -10**9

    while env_step < cfg.max_env_steps:
        # --- act ----------------------------------------------------------
        if env_step < cfg.warmup_steps:
            # Random exploration during warmup so the buffer has any signal
            # at all before the first gradient step.
            action = torch.randint(
                0, cfg.num_actions, (num_envs,), device=device, dtype=torch.int64
            )
        else:
            action = agent.act(image_u8.to(device), mlp_obs, deterministic=False)

        # --- env step ---------------------------------------------------
        next_obs, reward, done_f, extras = env.step(action.to(torch.int32))
        env_step += num_envs

        # `done_f` is float (0/1).  For SAC's bootstrap we need to treat
        # timeout-vs-terminal differently: time-outs are not "real" terminals,
        # so we want done=False for the bootstrap on those.  Diamond exposes
        # `time_outs` in extras.
        done_bool = done_f.to(torch.bool)
        time_outs = extras.get(
            "time_outs",
            torch.zeros(num_envs, dtype=torch.float32, device=device),
        )
        is_terminal = done_bool & (time_outs == 0)

        next_image_u8 = _img_uint8(next_obs)
        next_mlp_obs = _flatten_mlp_obs(next_obs, mlp_keys).to(device)

        # Replay owns the transition's final state. The policy continues from
        # the returned reset observation, but a timeout target bootstraps from
        # the pre-reset state. Select on device without mutating next_obs.
        replay_image = next_image_u8
        replay_mlp = next_mlp_obs
        final_obs = extras.get("pre_reset_obs")
        if final_obs is not None:
            final_image = _img_uint8(final_obs)
            final_mlp = _flatten_mlp_obs(final_obs, mlp_keys).to(device)
            replay_image = torch.where(done_bool[:, None, None, None], final_image, next_image_u8)
            if mlp_keys:
                replay_mlp = torch.where(done_bool[:, None], final_mlp, next_mlp_obs)

        # --- replay add ---------------------------------------------------
        replay.add_batch(
            image=image_u8,
            mlp=mlp_obs,
            action=action,
            reward=reward,
            next_image=replay_image,
            next_mlp=replay_mlp,
            done=is_terminal,
        )

        # --- updates -------------------------------------------------------
        # The replay buffer is not checkpointed, so a resumed run refills it
        # for warmup_steps transitions, acting with its trained policy, before
        # updating again; counting from env step 0 let it update on its first
        # batch_size transitions.
        refilled = env_step - starting_env_step >= cfg.warmup_steps
        if refilled and len(replay) >= cfg.batch_size:
            for _ in range(updates_per_step):
                batch = replay.sample(cfg.batch_size)
                metrics = agent.update(batch, env_step=env_step)
                update_step += 1

                if cfg.log_every_updates > 0 and update_step % cfg.log_every_updates == 0:
                    _log_metrics(
                        env_step,
                        {
                            "train/critic_loss": metrics.critic_loss,
                            "train/actor_loss": metrics.actor_loss,
                            "train/actor_entropy": metrics.actor_entropy,
                            "train/q1": metrics.q1_mean,
                            "train/q2": metrics.q2_mean,
                            "train/target_q": metrics.target_q_mean,
                            "train/lr": metrics.learning_rate,
                            "train/updates": float(update_step),
                            "replay/size": float(len(replay)),
                        },
                    )
                if (
                    cfg.mem_log_every_updates > 0
                    and update_step % cfg.mem_log_every_updates == 0
                ):
                    print(_gpu_mem_snapshot("[memlog]", update_step), flush=True)

        # --- bookkeeping ---------------------------------------------------
        image_u8 = next_image_u8
        mlp_obs = next_mlp_obs

        # Milestone snapshot at the same cadence as DreamerV3 lane.
        if env_step - last_milestone_log_step >= 5120:
            _log_milestones(env_step)
            last_milestone_log_step = env_step

        # Periodic save.
        if (
            save_checkpoint is not None
            and cfg.save_every_steps > 0
            and (env_step - last_save_step) >= cfg.save_every_steps
        ):
            save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            save_training_checkpoint(_make_checkpoint(agent, cfg, env, env_step, update_step), save_checkpoint)
            print(f"[FlashSAC] saved checkpoint to {save_checkpoint} at env_step={env_step}", flush=True)
            last_save_step = env_step

    # --- final save + summary ------------------------------------------------
    if save_checkpoint is not None:
        save_training_checkpoint(_make_checkpoint(agent, cfg, env, env_step, update_step), save_checkpoint)
        print(f"[FlashSAC] final checkpoint saved to {save_checkpoint}", flush=True)

    wall = time.time() - wall_t0
    print(f"WALL_SECONDS {wall:.2f}", flush=True)
    log_fp.close()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
