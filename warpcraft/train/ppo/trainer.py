from __future__ import annotations

# Fast PPO trainer for diamond.  Auto MC-Reward compatible: optionally
# loads a Designer-written reward script and adds its per-step bonus to
# the env reward before GAE.
#
# Rollout/update loop:
#   while env_step < max_env_steps:
#       for t in range(T):
#           action, log_prob, value = agent.act(obs)
#           next_obs, env_reward, done, extras = env.step(action)
#           bonus = reward_script(state) if script else 0
#           rollout.add(image, mlp, action, log_prob, value,
#                       env_reward + bonus, terminal, time_out)
#       bootstrap_value = agent.value_only(next_obs)
#       rollout.compute_gae(bootstrap_value, gamma, lam)
#       metrics = agent.update(rollout, env_step)
#       optional SIL updates
#       agent.fold_normalization_statistics()
#       env_step += T * N
#       log + maybe save
#
# Logging matches DreamerV3 / FlashSAC so curriculum scripts can scrape
# the same fields.

import gc
import json
import pathlib
import time

import torch

from warpcraft.env.diamond.rl import diamond_checkpoint_metadata
from warpcraft.train.checkpoint_io import save_training_checkpoint, load_training_checkpoint, validate_policy_contract

from .agent import PPOAgent
from .config import PPOConfig, saved_ppo_config
from .reward_loader import RewardScript, RewardPreviousState, build_reward_state
from warpcraft.engine.player_position import read_player_pose
from warpcraft.train.diamond_options import configure_cave_light_gamma
from .rollout import RolloutBuffer
from .sil import SILBuffer
from .go_explore import GoExploreArchive
from .count_explore import CountExploreConfig, CountExploreState
from .reward_normalization import RewardNormalizationState
from ..rnd import RNDState

from warpcraft.engine.constants import ITEM_IRON_PICKAXE


def _apply_band_test(env, idx: torch.Tensor, band_z: int, equip_iron: bool) -> None:
    """Diamond-band conversion test: directly place the given envs into the
    diamond band with an equipped iron pickaxe (GPU tensor writes, mirroring
    Go-Explore's restore). `band_z` > 0 forces player z (embedding the agent in
    intact rock it must dig out of); `equip_iron` puts an iron pickaxe in the
    inventory and selects it. No reward/env change — only the reset state."""
    if int(idx.numel()) == 0:
        return
    player = env.environment.player
    if band_z > 0:
        player.pos[idx, 2] = float(band_z)
    if equip_iron:
        player.inventory[idx, ITEM_IRON_PICKAXE] = 1
        player.selected_block[idx] = ITEM_IRON_PICKAXE


MILESTONE_NAMES: tuple[str, ...] = (
    "log", "planks", "stick", "table", "wood_pick", "cobble",
    "stone_pick", "iron_ore", "furnace", "iron_ingot", "iron_pick",
    "diamond",
)


def _flatten_mlp_obs(obs: dict, mlp_keys: tuple[str, ...]) -> torch.Tensor:
    if not mlp_keys:
        return torch.zeros(0)
    parts = []
    for k in mlp_keys:
        v = obs[k]
        if v.dim() == 1:
            v = v.unsqueeze(-1)
        parts.append(v.to(torch.float32))
    return torch.cat(parts, dim=-1)


def _build_rnd_input(env, mlp_obs: torch.Tensor) -> torch.Tensor:
    # RND novelty is computed over the semantic state (inventory / equipped /
    # health, already flattened in `mlp_obs`) concatenated with the player's
    # world position. Including position lets RND reward *spatial* novelty —
    # crucially the Z/depth axis — so descending toward buried iron ore scores
    # as novel even before any milestone reward exists for it.
    pos = read_player_pose(env.environment).pos
    return torch.cat([mlp_obs, pos], dim=-1)


def _build_count_input(env, mlp_obs: torch.Tensor) -> torch.Tensor:
    # Count novelty hashes the semantic state plus the player's height z only.
    # Diamond reseeds its world every episode, so x/y are not comparable
    # across episodes and would scatter almost every step into a fresh bucket;
    # depth and inventory mean the same thing in every world.
    z = env.environment.player.pos[:, 2:3].to(torch.float32)
    return torch.cat([mlp_obs, z], dim=-1)


def _img_uint8(obs: dict) -> torch.Tensor:
    img = obs["image"]
    if img.dtype != torch.uint8:
        img = (img.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    if img.dim() == 4 and img.shape[1] == 3:
        img = img.permute(0, 2, 3, 1).contiguous()
    return img


def _format_kv(items: list[tuple[str, float]]) -> str:
    return " / ".join(f"{k} {v:.3f}" for k, v in items)


# Settings a resume must share with its checkpoint. A resume builds the agent
# and the exploration state from the CLI, so a difference here would either
# fail deep inside a state load or, worse, train on silently: the agent's
# parameter shapes; the reward normalization, whose units the critic learned;
# and the count bonus's on/off switch and bucket geometry, which give the
# saved visit table its meaning. Playback rebuilds the agent from the saved
# config instead.
_RESUME_CONTRACT_FIELDS = (
    "impala_channels", "impala_n_res_blocks", "embed_dim", "hidden_dim",
    "reward_norm_enabled", "reward_norm_floor",
    "count_explore_enabled", "count_explore_lifelong_hash_bits",
    "count_explore_episodic_hash_bits", "count_explore_hash_seed",
)


def _make_checkpoint(
    agent: PPOAgent,
    rnd: RNDState | None,
    count_explore: CountExploreState | None,
    reward_normalization: RewardNormalizationState | None,
    cfg: PPOConfig,
    env,
    env_step: int,
    iter_step: int,
) -> dict:
    # The SIL replay buffer and the Go-Explore archive are not saved: at the
    # default sizes they hold about 0.8 GB of frames and one window snapshot
    # per cell, so a resumed run refills them from its own rollouts.
    payload = {
        "model_kind": "ppo",
        "agent": agent.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "env_step": int(env_step),
        "iter_step": int(iter_step),
        "config": dict(cfg.__dict__),
        **diamond_checkpoint_metadata(env),
    }

    if agent.device.type == 'cuda':
        payload['cuda_rng_state'] = torch.cuda.get_rng_state(agent.device)
    if rnd is not None:
        payload["rnd"] = rnd.state_dict()
    if count_explore is not None:
        payload["count_explore"] = count_explore.state_dict()
    if reward_normalization is not None:
        payload["reward_normalization"] = reward_normalization.state_dict()
    return payload


def _gpu_mem_snapshot(prefix: str, iters: int) -> str:
    if not torch.cuda.is_available():
        return f"{prefix} iters={iters} (CPU only)"
    alloc = torch.cuda.memory_allocated() / (1024 ** 3)
    reserved = torch.cuda.memory_reserved() / (1024 ** 3)
    peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return (
        f"{prefix} iters={iters} "
        f"alloc={alloc:.2f}GiB reserved={reserved:.2f}GiB peak_alloc={peak:.2f}GiB"
    )


def run(
    cfg: PPOConfig,
    env,
    mlp_keys: tuple[str, ...],
    logdir: pathlib.Path,
    save_checkpoint: pathlib.Path | None,
    load_checkpoint: pathlib.Path | None,
    reward_script: RewardScript | None = None,
) -> None:
    # Each update splits the rollout into num_minibatches minibatches: all
    # samples for the feed-forward update, whole env timelines for the
    # recurrent one. Each update folds one minibatch into the trunks'
    # BatchNorm statistics, which needs at least two samples.
    minibatches = max(1, cfg.num_minibatches)
    if cfg.recurrent:
        minibatch_samples = (cfg.num_envs // minibatches) * cfg.rollout_horizon
    else:
        minibatch_samples = (cfg.num_envs * cfg.rollout_horizon) // minibatches
    if cfg.num_minibatches < 1 or minibatch_samples < 2:
        raise ValueError(
            f"num_minibatches={cfg.num_minibatches} leaves {minibatch_samples} samples per "
            "minibatch; PPO's BatchNorm statistics need at least 2"
        )
    # Reward normalization divides by max(floor, std); with a floor of 0 or
    # less, a step where every return is still 0 divides 0 by 0.
    if cfg.reward_norm_enabled and not cfg.reward_norm_floor > 0.0:
        raise ValueError(f"reward_norm_floor={cfg.reward_norm_floor} must be positive")
    device = torch.device(cfg.device)
    configure_cave_light_gamma(env.environment, cfg.render_gamma)
    logdir.mkdir(parents=True, exist_ok=True)
    log_path = logdir / "metrics.jsonl"

    # Resolve mlp_obs_dim from a sample obs
    sample_obs = env.reset()
    mlp_sample = _flatten_mlp_obs(sample_obs, mlp_keys)
    cfg.mlp_obs_dim = int(mlp_sample.shape[-1]) if mlp_sample.numel() else 0

    agent = PPOAgent(cfg)
    starting_env_step = 0
    starting_iter = 0
    if load_checkpoint is not None:
        print(f"[PPO] loading checkpoint {load_checkpoint}")
        state = load_training_checkpoint(load_checkpoint, model_kind="ppo", device=device)
        validate_policy_contract(state, cfg)
        saved_cfg = saved_ppo_config(state["config"])
        for name in _RESUME_CONTRACT_FIELDS:
            if getattr(saved_cfg, name) != getattr(cfg, name):
                raise ValueError(
                    f"checkpoint {name}={getattr(saved_cfg, name)} does not match runtime "
                    f"{getattr(cfg, name)}; resume with the checkpoint's value"
                )
        agent.load_state_dict(state["agent"])
        if "optimizer" in state:
            agent.optimizer.load_state_dict(state["optimizer"])
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == 'cuda' and 'cuda_rng_state' in state:
            torch.cuda.set_rng_state(state['cuda_rng_state'].cpu(),device)
        starting_env_step = int(state.get("env_step", 0))
        starting_iter = int(state.get("iter_step", 0))

    rollout = RolloutBuffer(
        rollout_horizon=cfg.rollout_horizon,
        num_envs=cfg.num_envs,
        image_shape=(cfg.image_size, cfg.image_size, 3),
        mlp_dim=cfg.mlp_obs_dim,
        device=device,
    )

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
        try:
            milestones = env.environment.milestones
        except AttributeError:
            return
        counts = milestones.sum(dim=0).cpu().tolist()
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
        # Lowest / mean player z across all envs this snapshot (Z-up: lower z =
        # deeper underground; diamond ore lives at z<=16, iron up to z~32,
        # surface ~z64). Pure observability — never enters the agent's obs,
        # reward, or Go-Explore cell key; it only lets us watch whether the
        # policy actually descends toward the diamond band.
        try:
            pz = env.environment.player.pos[:, 2]
            n = float(pz.numel())
            # Band occupancy: what fraction of the population is actually inside
            # each depth stratum right now. diamond band z<=16, iron-reachable
            # z<=32, mid-descent z<=48, surface ~z64. This is what tells us
            # whether the bulk merely descends a little (mean) or genuinely
            # enters the diamond band (frac_diamond) where ore can be found.
            in_diamond = int((pz <= 16).sum().item())
            # The DIAMOND-RELEVANT joint: an agent can only mine diamond if it is
            # BOTH in the band (z<=16) AND already holds an iron pickaxe. The two
            # marginals (band occupancy, iron_pick count) can be disjoint sets, so
            # log the intersection — this is the real count of diamond-capable
            # agents actually positioned to dig one.
            ip_idx = MILESTONE_NAMES.index("iron_pick")
            ironpick = milestones[:, ip_idx] > 0
            n_band_ironpick = int(((pz <= 16) & ironpick).sum().item())
            # The EQUIPPED joint — the true "ready to mine diamond" count. The
            # break gate is on the SELECTED tool, not inventory: an agent can hold
            # an iron pickaxe yet mine with the wrong selected_block and never
            # break diamond ore. n_band_AND_ironpick (above) counts who *could*
            # equip; this counts who actually IS equipped at depth. The dig-prob
            # evals show equip_iron_pickaxe ~0.001, so this is the number we
            # expect to stay near zero until the equip wall breaks.
            from warpcraft.engine.constants import ITEM_IRON_PICKAXE
            equipped_iron = env.environment.player.selected_block == ITEM_IRON_PICKAXE
            n_band_equipped_iron = int(((pz <= 16) & equipped_iron).sum().item())
            print(
                f"[depth/snapshot] min_player_z={float(pz.min().item()):.1f} "
                f"mean_player_z={float(pz.mean().item()):.1f} "
                f"frac_z<=16={in_diamond / n:.3f} "
                f"frac_z<=32={float((pz <= 32).sum().item()) / n:.3f} "
                f"frac_z<=48={float((pz <= 48).sum().item()) / n:.3f} "
                f"n_in_diamond_band={in_diamond} "
                f"n_band_AND_ironpick={n_band_ironpick} "
                f"n_band_AND_equipped_ironpick={n_band_equipped_iron}",
                flush=True,
            )
        except AttributeError:
            pass

    # --- initial obs ---------------------------------------------------------
    obs = env.reset()
    # Diamond-band conversion test: start every env already inside the band with
    # the iron pickaxe equipped, then refresh obs so the first action sees it.
    band_test = bool(cfg.diamond_spawn_band_z > 0 or cfg.diamond_start_equip_iron)
    if band_test:
        _apply_band_test(env, torch.arange(int(cfg.num_envs), device=device),
                         cfg.diamond_spawn_band_z, cfg.diamond_start_equip_iron)
        env.environment.render(force=True)
        obs = env._build_obs()
        print(f"[PPO] diamond-band test ON: spawn_z={cfg.diamond_spawn_band_z} "
              f"equip_iron={cfg.diamond_start_equip_iron} "
              f"(DIAGNOSTIC — relaxes the benchmark)", flush=True)
    image_u8 = _img_uint8(obs)
    mlp_obs = _flatten_mlp_obs(obs, mlp_keys).to(device)

    num_envs = int(cfg.num_envs)
    T = cfg.rollout_horizon
    env_step = starting_env_step
    iter_step = starting_iter
    wall_t0 = time.time()
    last_save_step = starting_env_step
    last_milestone_log = -10**9

    print(
        f"[PPO] num_envs={num_envs} T={T} epochs={cfg.update_epochs} "
        f"minibatches={cfg.num_minibatches} clip={cfg.clip_ratio} "
        f"gamma={cfg.gamma} lambda={cfg.gae_lambda} lr={cfg.lr_start}->{cfg.lr_end} "
        f"compile={cfg.compile_mode or 'off'} amp={cfg.use_amp} "
        f"reward_script={'on:' + reward_script.label if reward_script else 'off'}",
        flush=True,
    )

    # Optional RND intrinsic-reward source. When enabled, each rollout's
    # normalized novelty is added to the env reward before GAE — exploration
    # bonus for the sparse milestone signal, NOT a pure-reward run.
    rnd: RNDState | None = None
    if cfg.rnd_enabled:
        rnd_input0 = _build_rnd_input(env, mlp_obs)
        rnd = RNDState(
            input_dim=int(rnd_input0.shape[-1]),
            device=torch.device(device),
            coef=float(cfg.rnd_coef),
            predictor_lr=float(cfg.rnd_predictor_lr),
        )
        # A checkpoint from an RND run resumes its RND state; one from a run
        # without RND (an earlier curriculum level) starts RND fresh.
        if load_checkpoint is not None and "rnd" in state:
            rnd.load_state_dict(state["rnd"])
        print(
            f"[PPO] RND enabled: coef={cfg.rnd_coef} "
            f"input_dim={int(rnd_input0.shape[-1])} (state+pos) — intrinsic "
            f"bonus added to reward (NOT pure-reward)",
            flush=True,
        )
    last_rnd_intrinsic_mean = 0.0
    last_rnd_predictor_loss = 0.0

    # Optional count-based (SimHash) exploration. Each step's novelty is
    # counted here and folded into the advantage after GAE; the reward and
    # the critic target never see it.
    count_explore: CountExploreState | None = None
    if cfg.count_explore_enabled:
        count_input0 = _build_count_input(env, mlp_obs)
        count_explore = CountExploreState(
            input_dim=int(count_input0.shape[-1]),
            num_envs=num_envs,
            device=device,
            config=CountExploreConfig(
                coef=float(cfg.count_explore_coef),
                decay=float(cfg.count_explore_decay),
                lifelong_hash_bits=int(cfg.count_explore_lifelong_hash_bits),
                episodic_hash_bits=int(cfg.count_explore_episodic_hash_bits),
                hash_seed=int(cfg.count_explore_hash_seed),
            ),
        )
        # The resume contract above guarantees a resumed checkpoint has the
        # same switch and geometry, so it carries this state.
        if load_checkpoint is not None:
            count_explore.load_state_dict(state["count_explore"])
        print(
            f"[PPO] count-explore enabled: coef={cfg.count_explore_coef} "
            f"decay={cfg.count_explore_decay} hash_bits={cfg.count_explore_lifelong_hash_bits}/"
            f"{cfg.count_explore_episodic_hash_bits} hash_seed={cfg.count_explore_hash_seed} "
            f"input_dim={int(count_input0.shape[-1])} "
            f"(numeric observation + height z; novelty added to the advantage, not the reward)",
            flush=True,
        )
    # The last rollout's novelty, read on the host only when logging.
    last_count_novelty: torch.Tensor | None = None

    # Optional reward normalization (reward_normalization.py): the training
    # reward is divided by max(floor, running std of the discounted return).
    reward_normalization: RewardNormalizationState | None = None
    if cfg.reward_norm_enabled:
        reward_normalization = RewardNormalizationState(
            num_envs=num_envs, device=device, gamma=float(cfg.gamma), floor=float(cfg.reward_norm_floor),
        )
        if load_checkpoint is not None:
            reward_normalization.load_state_dict(state["reward_normalization"])
        print(f"[PPO] reward normalization enabled: reward / max({cfg.reward_norm_floor}, "
              f"running std of the discounted return)", flush=True)

    # Optional Self-Imitation Learning replay stores the GAE
    # return of the configured collector reward and re-imitates high-return
    # transitions so rare sparse successes are not washed out on-policy.
    sil: SILBuffer | None = None
    if cfg.sil_enabled:
        sil = SILBuffer(
            capacity=int(cfg.sil_buffer_capacity),
            image_shape=(cfg.image_size, cfg.image_size, 3),
            mlp_dim=int(cfg.mlp_obs_dim),
            device=torch.device(device),
        )
        print(
            f"[PPO] SIL enabled: coef={cfg.sil_coef} buffer={cfg.sil_buffer_capacity} "
            f"updates={cfg.sil_updates} batch={cfg.sil_batch_size} (pure-reward "
            f"self-imitation — no reward added)",
            flush=True,
        )
    last_sil_metrics: dict[str, float] = {}

    # Optional Go-Explore state-restart archives milestone-and-position
    # frontier states and restarts a fraction of resetting envs from them.
    go_explore: GoExploreArchive | None = None
    if cfg.go_explore_enabled:
        go_explore = GoExploreArchive(
            env,
            device=torch.device(device),
            restore_fraction=float(cfg.go_explore_restore_fraction),
            capacity=int(cfg.go_explore_capacity),
            pos_bucket=int(cfg.go_explore_pos_bucket),
            depth_bucket=int(cfg.go_explore_depth_bucket),
            restore_blocks=bool(cfg.go_explore_restore_blocks),
            tool_tier_key=bool(cfg.go_explore_tool_tier_key),
        )
        print(
            f"[PPO] Go-Explore enabled: restore_fraction={cfg.go_explore_restore_fraction} "
            f"capacity={cfg.go_explore_capacity} restore_blocks={cfg.go_explore_restore_blocks} "
            f"tool_tier_key={cfg.go_explore_tool_tier_key} "
            f"(pure-reward state-restart — no reward added)",
            flush=True,
        )
    last_go_explore_archive = 0
    # Cumulative diamonds mined. The diamond milestone is TERMINAL (env sets
    # done on it, then auto-resets and clears the milestone array), so the
    # per-snapshot milestone count is structurally blind to diamond — it reads 0
    # whether or not diamonds were mined. The env exposes the PRE-reset milestone
    # state in extras["episode_milestones"], so we count diamond flags there and
    # accumulate (GPU, no per-step sync). This is the true diamond tally.
    _diamond_idx = MILESTONE_NAMES.index("diamond")
    diamonds_mined_total = torch.zeros((), dtype=torch.long, device=device)
    # Time-to-first-diamond: stamp wall-clock + env_step the moment the tally
    # first leaves 0 (checked at the milestone-log cadence, so accurate to one
    # snapshot interval). Reference is the training-loop start (below).
    _first_diamond_logged = False
    _run_start_wall = time.time()
    # Sum of the per-episode step number (player.step_count) at which each diamond
    # was found, for a running mean "how deep into the episode diamonds are mined".
    _diamond_epstep_sum = torch.zeros((), dtype=torch.float64, device=device)
    # Recurrent (LSTM) hidden state, carried across steps and zeroed per env on
    # episode boundaries. None for the feedforward path.
    hidden = agent.initial_hidden(num_envs) if cfg.recurrent else None
    if cfg.recurrent:
        print("[PPO] recurrent LSTM policy enabled (memory across steps; "
              "compile + SIL disabled, truncated-BPTT update)", flush=True)
    # Sticky (temporally-correlated) exploration: last executed action per env,
    # -1 = episode start (never stick). Feedforward path only.
    prev_action = (
        torch.full((num_envs,), -1, dtype=torch.int64, device=device)
        if (cfg.sticky_prob > 0.0 and not cfg.recurrent) else None
    )
    if prev_action is not None:
        print(f"[PPO] sticky exploration enabled: sticky_prob={cfg.sticky_prob} "
              "(temporally-correlated exploration; pure-reward)", flush=True)

    while env_step < cfg.max_env_steps:
        # --- collect rollout T env-steps ---------------------------------
        rollout.reset()
        if cfg.recurrent:
            rollout.set_initial_hidden(hidden)
        intrinsic_steps: list[torch.Tensor] = []
        rnd_state_steps: list[torch.Tensor] = []
        count_novelty_steps: list[torch.Tensor] = []
        for t in range(T):
            if cfg.recurrent:
                action, log_prob, value, hidden = agent.act_recurrent(
                    image_u8.to(device), mlp_obs, hidden
                )
            else:
                action, log_prob, value = agent.act(image_u8.to(device), mlp_obs)
            # Env-side sticky exploration: the STORED action stays the on-policy
            # sample (so PPO ratios start at 1 — stable, like the control); only
            # the action EXECUTED in the env is, with prob sticky_prob, the
            # previously-executed one. Temporal correlation lives in the env's
            # action stream, never in the stored log-prob.
            if prev_action is not None:
                stick = (torch.rand(num_envs, device=device) < cfg.sticky_prob) & (prev_action >= 0)
                step_action = torch.where(stick, prev_action, action)
            else:
                step_action = action
            # Per-episode step counter BEFORE this step; +1 is the episode-step a
            # diamond is mined at (the env auto-resets it to 0 on the terminal step).
            step_count_prev = env.environment.player.step_count.clone()
            if reward_script is not None:
                previous_reward_state = RewardPreviousState.capture(env.environment)
            next_obs, env_reward, done_f, extras = env.step(step_action.to(torch.int32))

            # Reward script bonus
            bonus = torch.zeros(num_envs, device=device, dtype=torch.float32)
            if reward_script is not None:
                state = build_reward_state(env, env_step, previous_reward_state,
                                           done_f.to(torch.bool), extras.get("terminal_state"))
                bonus = reward_script(state)
            reward_total = env_reward + bonus

            done_bool = done_f.to(torch.bool)
            time_out = extras.get(
                "time_outs",
                torch.zeros(num_envs, dtype=torch.float32, device=device),
            ).to(torch.float32)
            is_terminal = done_bool.to(torch.float32) * (1.0 - time_out)

            # Reward normalization sees the raw reward and restarts each env's
            # return at every episode boundary (terminal or timeout), where GAE
            # also cuts the trace. It runs before the timeout bootstrap below
            # adds gamma * V: the critic learns in normalized units, so its
            # value is already on the normalized scale.
            if reward_normalization is not None:
                reward_total = reward_normalization.normalize(reward_total, done_bool)

            # True diamond tally + the FINDER env's per-episode step number, from
            # the PRE-reset milestone state (diamond is terminal, so the post-reset
            # milestone count never shows it). episode_milestones is milestones[done],
            # row-aligned with nonzero(done_bool).
            _em = extras.get("episode_milestones")
            if _em is not None and _em.numel():
                _dmask = _em[:, _diamond_idx] > 0
                diamonds_mined_total += _dmask.sum()
                _di = torch.nonzero(done_bool, as_tuple=False).flatten()
                if _di.shape[0] == _em.shape[0]:
                    _finder_epstep = (step_count_prev[_di] + 1).to(torch.float64)
                    _diamond_epstep_sum += (_finder_epstep * _dmask.to(torch.float64)).sum()
                    # First diamond: stamp the finder env id(s) and their episode-step.
                    if not _first_diamond_logged and bool(_dmask.any().item()):
                        _first_diamond_logged = True
                        _fe = _di[_dmask]
                        _elapsed = time.time() - _run_start_wall
                        print(f"[diamond/FIRST] *** FIRST DIAMOND *** env_step={env_step} "
                              f"elapsed={_elapsed:.1f}s ({_elapsed / 3600.0:.3f}h) | "
                              f"finder_env={_fe.tolist()} episode_step={(step_count_prev[_fe] + 1).tolist()}",
                              flush=True)

            # Timeout bootstrap: the env auto-resets done envs and returns the
            # post-reset obs, but exposes the pre-reset terminal frame for
            # timed-out envs as extras["timeout_bootstrap_obs"]. Fold
            # gamma * V(that frame) into the reward for timeout steps so GAE
            # (which cuts the trace at any boundary) still bootstraps the
            # truncated value from the correct state rather than the next
            # episode's first frame.
            boot_obs = extras.get("timeout_bootstrap_obs")
            if boot_obs is not None and bool(time_out.any()):
                b_img = _img_uint8(boot_obs).to(device)
                b_mlp = _flatten_mlp_obs(boot_obs, mlp_keys).to(device)
                with torch.no_grad():
                    if cfg.recurrent:
                        v_boot = agent.value_only_recurrent(b_img, b_mlp, hidden)
                    else:
                        v_boot = agent.value_only(b_img, b_mlp)
                reward_total = reward_total + cfg.gamma * v_boot * time_out

            next_image_u8 = _img_uint8(next_obs)
            next_mlp_obs = _flatten_mlp_obs(next_obs, mlp_keys).to(device)

            # Score the state just reached for RND novelty (raw; normalized
            # per-rollout below). no_grad — the predictor trains separately.
            if rnd is not None:
                rnd_state_t = _build_rnd_input(env, next_mlp_obs)
                with torch.no_grad():
                    intrinsic_steps.append(rnd.score(rnd_state_t))
                rnd_state_steps.append(rnd_state_t)

            rollout.add(
                image=image_u8,
                mlp=mlp_obs,
                action=action,
                log_prob=log_prob,
                value=value,
                reward=reward_total,
                terminal=is_terminal,
                time_out=time_out,
            )

            # Reset prev trackers for done envs (so next-step deltas are clean)
            done_idx = torch.nonzero(done_bool, as_tuple=False).flatten()
            if reward_script is not None and int(done_idx.numel()) > 0:
                reward_script.reset_done(done_idx)

            # Count the state just reached, before Go-Explore may replace it.
            # `done_idx` lists envs whose next_mlp_obs already opens a new
            # episode, so visit() clears their episodic rows first. As in the
            # July recipe, an episode's last action is thus scored with the
            # novelty of the next episode's first state. The novelty is folded
            # in after GAE (below).
            if count_explore is not None:
                with torch.no_grad():
                    count_feature = _build_count_input(env, next_mlp_obs)
                    count_novelty_steps.append(count_explore.visit(count_feature, done_idx))

            # Go-Explore: restart a fraction of the just-reset envs from
            # archived frontier states, then refresh their obs so the next
            # action is taken from the restored (deep) state.
            if go_explore is not None:
                ge_done = torch.nonzero(done_bool, as_tuple=False).flatten()
                restore_idx = go_explore.select_restore_indices(ge_done)
                if int(restore_idx.numel()) > 0:
                    go_explore.restore(restore_idx)
                    env.environment.render(force=True)
                    refreshed = env._build_obs()
                    next_image_u8 = _img_uint8(refreshed)
                    next_mlp_obs = _flatten_mlp_obs(refreshed, mlp_keys).to(device)

            # Diamond-band conversion test: re-place every just-reset env back in
            # the band with the iron pick equipped, then refresh its obs so the
            # next action is taken from the band state.
            if band_test:
                bt_idx = torch.nonzero(done_bool, as_tuple=False).flatten()
                if int(bt_idx.numel()) > 0:
                    _apply_band_test(env, bt_idx, cfg.diamond_spawn_band_z,
                                     cfg.diamond_start_equip_iron)
                    env.environment.render(force=True)
                    refreshed = env._build_obs()
                    next_image_u8 = _img_uint8(refreshed)
                    next_mlp_obs = _flatten_mlp_obs(refreshed, mlp_keys).to(device)

            # Reset LSTM hidden for envs that just ended an episode (incl.
            # Go-Explore restored ones, which are a subset of done) so the next
            # step starts from a fresh memory.
            if cfg.recurrent:
                keep = (~done_bool).to(torch.float32).view(1, -1, 1)
                hidden = (hidden[0] * keep, hidden[1] * keep)
            # Carry the executed action as next step's stick candidate; clear it
            # for envs that just ended (incl. Go-Explore restored) so a new
            # episode never sticks to the prior one's last action.
            if prev_action is not None:
                prev_action = step_action.clone()
                prev_action[done_bool] = -1

            image_u8 = next_image_u8
            mlp_obs = next_mlp_obs
            env_step += num_envs

        # Go-Explore: bank novel/deeper frontier states from this rollout.
        if go_explore is not None:
            go_explore.observe()
            last_go_explore_archive = len(go_explore)

        # --- bootstrap + GAE + update -----------------------------------
        with torch.no_grad():
            if cfg.recurrent:
                last_value = agent.value_only_recurrent(image_u8.to(device), mlp_obs, hidden)
            else:
                last_value = agent.value_only(image_u8.to(device), mlp_obs)

        # The logged reward mean is the training reward before the RND bonus is
        # folded in: the task's reward plus any reward-script bonus, divided by
        # the reward-normalization scale when that is on (a device tensor,
        # read only when logging).
        extrinsic_reward_mean = rollout.reward.mean()

        # Fold RND intrinsic reward in before GAE: commit running stats over
        # this rollout, normalize by the running intrinsic std, add the scaled
        # bonus to the stored reward, then take one predictor SGD step.
        if rnd is not None:
            rnd_states = torch.stack(rnd_state_steps, dim=0)
            intrinsic = torch.stack(intrinsic_steps, dim=0)
            rnd.update_stats(rnd_states, intrinsic)
            normalized = rnd.normalize_intrinsic(intrinsic)
            rollout.reward.add_(rnd.coef * normalized)
            last_rnd_intrinsic_mean = float(intrinsic.mean().item())
            last_rnd_predictor_loss = rnd.train_predictor(rnd_states)

        rollout.compute_gae(last_value, cfg.gamma, cfg.gae_lambda)

        # Fold count novelty into the advantage, after the extrinsic GAE. The
        # novelty gets its own zero-baseline discounted sum (novelty-to-go,
        # cut at episode boundaries like GAE), scaled to unit std; the
        # extrinsic advantage is scaled to unit std too, so coef is the
        # intrinsic:extrinsic ratio. return_ (the critic target) is untouched,
        # and agent.update re-normalizes the summed advantage per minibatch.
        # Like the July recipe, the novelty-to-go has no bootstrap: it stops at
        # the rollout's last step.
        if count_explore is not None:
            novelty = torch.stack(count_novelty_steps, dim=0)
            novelty_to_go = torch.zeros_like(rollout.advantage)
            running = torch.zeros(num_envs, dtype=torch.float32, device=device)
            trace = cfg.gamma * cfg.gae_lambda
            for t in reversed(range(T)):
                continues = 1.0 - (rollout.terminal[t] + rollout.time_out[t]).clamp(max=1.0)
                running = novelty[t] + trace * continues * running
                novelty_to_go[t] = running
            extrinsic_std = rollout.advantage.std().clamp(min=1.0e-8)
            rollout.advantage.copy_(
                rollout.advantage / extrinsic_std
                + count_explore.config.coef * count_explore.normalize_bonus(novelty_to_go)
            )
            last_count_novelty = novelty

        metrics = (
            agent.update_recurrent(rollout, env_step=env_step)
            if cfg.recurrent
            else agent.update(rollout, env_step=env_step)
        )
        iter_step += 1

        # Self-Imitation: bank transitions and their configured-reward GAE
        # returns, then run imitation updates over the replay buffer.
        if sil is not None and not cfg.recurrent:
            flat = rollout.flatten_view()
            sil.add(flat["image"], flat["mlp"], flat["action"], flat["return_"])
            if len(sil) >= cfg.sil_batch_size:
                acc: dict[str, float] = {}
                for _ in range(cfg.sil_updates):
                    s_img, s_mlp, s_act, s_ret = sil.sample(cfg.sil_batch_size)
                    m = agent.sil_update(s_img, s_mlp, s_act, s_ret)
                    for k, v in m.items():
                        acc[k] = acc.get(k, 0.0) + v
                last_sil_metrics = {k: v / cfg.sil_updates for k, v in acc.items()}
        # The iteration's gradient steps are done: refresh the BatchNorm
        # statistics the next rollout normalizes with.
        agent.fold_normalization_statistics()

        # --- logging -----------------------------------------------------
        if cfg.log_every_iters > 0 and iter_step % cfg.log_every_iters == 0:
            log_fields = {
                "train/policy_loss": metrics.policy_loss,
                "train/value_loss": metrics.value_loss,
                "train/entropy": metrics.entropy,
                "train/approx_kl": metrics.approx_kl,
                "train/clip_fraction": metrics.clip_fraction,
                "train/epochs_run": float(metrics.epochs_run),
                "train/lr": metrics.learning_rate,
                "train/iter": float(iter_step),
                "rollout/reward_mean": float(extrinsic_reward_mean.item()),
                "rollout/return_mean": float(rollout.return_.mean().item()),
                "rollout/advantage_std": float(rollout.advantage.std().item()),
            }
            if rnd is not None:
                log_fields["rnd/intrinsic_mean"] = last_rnd_intrinsic_mean
                log_fields["rnd/predictor_loss"] = last_rnd_predictor_loss
            if reward_normalization is not None:
                # The logged reward_mean is normalized; multiply by this scale
                # to read it in the task's own units.
                log_fields["rollout/reward_norm_scale"] = float(reward_normalization.scale.item())
            if count_explore is not None:
                log_fields["count_explore/bonus_mean"] = float(last_count_novelty.mean().item())
                log_fields["count_explore/coverage"] = count_explore.coverage()
                log_fields["count_explore/episodic_coverage"] = count_explore.episodic_coverage()
            if sil is not None and last_sil_metrics:
                log_fields.update(last_sil_metrics)
            if go_explore is not None:
                log_fields["go_explore/archive_size"] = float(last_go_explore_archive)
            _log_metrics(env_step, log_fields)
        if cfg.mem_log_every_iters > 0 and iter_step % cfg.mem_log_every_iters == 0:
            print(_gpu_mem_snapshot("[memlog]", iter_step), flush=True)

        # Milestone snapshot (env-step cadence matches DreamerV3 / FlashSAC).
        if env_step - last_milestone_log >= 5120:
            _log_milestones(env_step)
            _dtot = int(diamonds_mined_total.item())
            _mean_ep = (_diamond_epstep_sum.item() / _dtot) if _dtot > 0 else 0.0
            print(f"[diamond/cumulative] diamonds_mined_total={_dtot} "
                  f"mean_finder_episode_step={_mean_ep:.0f} "
                  f"(true tally from pre-reset milestones; snapshot count is blind to terminal diamond)",
                  flush=True)
            last_milestone_log = env_step

        # Save
        if (
            save_checkpoint is not None
            and cfg.save_every_steps > 0
            and (env_step - last_save_step) >= cfg.save_every_steps
        ):
            save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            save_training_checkpoint(
                _make_checkpoint(agent, rnd, count_explore, reward_normalization, cfg, env, env_step, iter_step),
                save_checkpoint,
            )
            print(f"[PPO] saved checkpoint to {save_checkpoint} at env_step={env_step}", flush=True)
            last_save_step = env_step

    # Final save + summary
    if save_checkpoint is not None:
        save_training_checkpoint(
            _make_checkpoint(agent, rnd, count_explore, reward_normalization, cfg, env, env_step, iter_step),
            save_checkpoint,
        )
        print(f"[PPO] final checkpoint saved to {save_checkpoint}", flush=True)

    wall = time.time() - wall_t0
    print(f"WALL_SECONDS {wall:.2f}", flush=True)
    log_fp.close()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
