from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass
class PPOConfig:
    """Configuration for the Diamond PPO collector and optimizer.

    Rollout size, model choice and optional exploration interventions are
    recorded here; performance must be measured for the selected workload."""

    # --- env / observation ---------------------------------------------------
    num_envs: int = 4096
    image_size: int = 32
    num_actions: int = 25
    mlp_obs_dim: int = 0
    obs_dtype_uint8: bool = True

    # --- networks ------------------------------------------------------------
    impala_channels: tuple = (16, 32, 32)
    impala_n_res_blocks: int = 2
    embed_dim: int = 256
    hidden_dim: int = 256
    n_blocks: int = 4
    expansion: int = 2

    # --- recurrence (optional LSTM policy memory) ----------------------------
    # When True, an LSTM sits between the fused encoder embedding and the
    # actor/critic, giving the policy memory across steps so it can commit to
    # long temporally-extended behaviours (e.g. a sustained directed descent)
    # instead of re-deciding from each frame alone. Pure-reward — architecture
    # only, no reward change. The recurrent update is a sequence-BPTT path, so
    # it forces torch.compile OFF (incompatible with the flat cudagraph path)
    # and SIL OFF (SIL replays non-sequential transitions with no hidden state).
    recurrent: bool = False
    lstm_hidden: int = 256

    # --- temporally-correlated exploration (pure) ----------------------------
    # Sticky exploration may execute the previous action instead of the
    # fresh policy sample. The rollout retains the sampled action and its
    # policy log-prob; the repeated action belongs to the environment
    # transition. Zero disables this behavior.
    sticky_prob: float = 0.0

    # --- action-probability floor (unimix, pure) -----------------------------
    # Unimix adds a uniform probability floor before optional action masking.
    # Sampling and PPO scoring share this distribution. Zero disables it;
    # no reward is added by this regularizer.
    unimix_ratio: float = 0.0

    # Minecraft lightmap gamma on Diamond's cave-light level. This does not
    # transform the whole RGB image; 1.0 retains the default lightmap.
    render_gamma: float = 1.0

    # --- diamond-band conversion test (diagnostic — deliberately NOT pure) ----
    # Isolates the final "find + mine diamond ore" step from the full crafting
    # chain. When enabled, on every reset the trainer places the agent inside the
    # diamond band and hands it an equipped iron pickaxe; pair with allowed_actions
    # to restrict the policy to movement/look/attack. This RELAXES the benchmark —
    # it answers "given the precondition, can the policy convert it into a
    # diamond?", it is not a faithful diamond run. All off by default.
    diamond_spawn_band_z: int = 0           # >0: force player z to this on reset
    diamond_start_equip_iron: bool = False  # iron pickaxe in inventory + equipped
    # Restrict the categorical to this action-index set (masked sampling AND
    # loss). Empty = all actions allowed. e.g. (0..10) = noop+attack+look+movement.
    allowed_actions: tuple[int, ...] = ()

    # --- rollout / update ----------------------------------------------------
    rollout_horizon: int = 16
    num_minibatches: int = 8
    update_epochs: int = 2
    clip_ratio: float = 0.2
    clip_value: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.04          # early-stop epoch loop if mean approx-KL exceeds

    # --- GAE / discount ------------------------------------------------------
    gamma: float = 0.99
    gae_lambda: float = 0.95
    normalize_advantage: bool = True

    # --- RND intrinsic reward (sparse-reward exploration) --------------------
    # Off by default so the headline run stays pure-reward. When on, a novelty
    # bonus (normalized RND prediction error over the semantic+spatial state) is
    # added to the env reward before GAE — this is NOT a pure-reward run.
    rnd_enabled: bool = False
    rnd_coef: float = 0.5
    rnd_predictor_lr: float = 1.0e-4

    # --- count-based (SimHash) exploration -----------------------------------
    # Off by default. Novelty = 1/sqrt(lifelong count) x 1/sqrt(episodic
    # count) over a SimHash of the numeric observation plus height z (see
    # count_explore.py). It is added to the ADVANTAGE after GAE, never to the
    # reward, so the critic target stays the task's own return. The trainer
    # builds count_explore.CountExploreConfig from these fields:
    #   coef: weight of the unit-std novelty-to-go against the unit-std
    #     extrinsic advantage;
    #   decay: per-step decay of the lifelong table (1.0 = plain count);
    #   lifelong / episodic hash bits: SimHash code lengths, so 2^bits buckets
    #     (the episodic table holds num_envs x 2^bits floats);
    #   hash_seed: seeds the lifelong projection, hash_seed + 1 the episodic
    #     one; independent of the run seed, so all seeds share one geometry.
    count_explore_enabled: bool = False
    count_explore_coef: float = 0.5
    count_explore_decay: float = 1.0
    count_explore_lifelong_hash_bits: int = 20
    count_explore_episodic_hash_bits: int = 16
    count_explore_hash_seed: int = 0

    # --- reward normalization ------------------------------------------------
    # Off by default. Divides the training reward by max(floor, running std of
    # the per-env discounted return) (Gymnasium's NormalizeReward with a
    # floor; see reward_normalization.py). Diamond's return grows by orders of
    # magnitude as the milestone chain lengthens, while clip_value and
    # vf_coef are sized for unit returns; scaling the reward keeps the value
    # targets near unit scale. With a floor of 1 training is untouched until
    # returns spread wider than 1. The floor must be positive.
    reward_norm_enabled: bool = False
    reward_norm_floor: float = 1.0

    # --- Self-Imitation Learning (sparse-reward, pure-reward) ----------------
    # Replays the agent's own high-return real experiences (GAE return of the
    # configured collector reward) so past successes can be replayed. Adds
    # NO reward; only re-weights learning toward past good decisions.
    sil_enabled: bool = False
    sil_coef: float = 0.1
    sil_vf_coef: float = 0.01
    sil_updates: int = 4
    sil_batch_size: int = 512
    sil_buffer_capacity: int = 262_144

    # --- Go-Explore state-restart (sparse-reward, pure-reward) ---------------
    # Archives milestone-and-position frontier states and restarts a fraction of
    # resetting envs from them, so exploration continues from the frontier.
    # Changes only the initial-state distribution — adds no reward.
    go_explore_enabled: bool = False
    go_explore_restore_fraction: float = 0.25
    go_explore_capacity: int = 4096
    # Cell-abstraction resolution (domain-agnostic): larger buckets = fewer
    # spatial cells, so the archive focuses on milestone-depth frontiers rather
    # than diluting across fine positions.
    go_explore_pos_bucket: int = 16
    go_explore_depth_bucket: int = 8
    # When False, restore rebuilds the window from PRISTINE source at the
    # archived deep origin (intact rock) instead of the agent's dug tunnels, so
    # a restored deep agent must MINE to move. Still pure-reward.
    go_explore_restore_blocks: bool = True
    # Add the agent's EQUIPPED-tool tier (hand/wood/stone/iron) as a cell-key
    # coordinate. This is a DELIBERATE departure from the otherwise domain-
    # agnostic key: it uses our knowledge that "which tool is selected" matters
    # for the diamond goal, so a strict reading calls it a soft hint. It does
    # NOT touch the reward or the env — it only makes the archive cover the
    # (equipped-tool × depth) state space, banking + revisiting the rare
    # "deep AND iron-equipped" cells the agent otherwise reaches ~0.1% of the
    # time. Restore preserves selected_block, so a restored cell stays equipped;
    # the agent must still take equip itself and still must dig. Default False
    # keeps the key byte-identical to the unguided version.
    go_explore_tool_tier_key: bool = False

    # --- optimization --------------------------------------------------------
    lr_start: float = 3.0e-4
    lr_end: float = 1.5e-4
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1.0e-5

    # --- compile / precision -------------------------------------------------
    compile_mode: str = "reduce-overhead"   # "" disables torch.compile
    use_amp: bool = True                    # bf16 autocast on forward/backward

    # --- training budget -----------------------------------------------------
    max_env_steps: int = 100_000_000
    save_every_steps: int = 200_000
    log_every_iters: int = 10
    mem_log_every_iters: int = 100

    # --- misc ----------------------------------------------------------------
    seed: int = 0
    device: str = "cuda"
    exec_mode: int = 1
    gpu_id: int = 0


@dataclass
class PPOOverrides:
    num_envs: int | None = None
    max_env_steps: int | None = None
    image_size: int | None = None
    impala_channels: tuple[int, int, int] | None = None
    impala_n_res_blocks: int | None = None
    embed_dim: int | None = None
    hidden_dim: int | None = None
    rollout_horizon: int | None = None
    num_minibatches: int | None = None
    update_epochs: int | None = None
    lr_start: float | None = None
    lr_end: float | None = None
    clip_ratio: float | None = None
    vf_coef: float | None = None
    ent_coef: float | None = None
    gamma: float | None = None
    gae_lambda: float | None = None
    target_kl: float | None = None
    rnd_enabled: bool | None = None
    rnd_coef: float | None = None
    count_explore_enabled: bool | None = None
    count_explore_coef: float | None = None
    count_explore_decay: float | None = None
    count_explore_lifelong_hash_bits: int | None = None
    count_explore_episodic_hash_bits: int | None = None
    count_explore_hash_seed: int | None = None
    reward_norm_enabled: bool | None = None
    reward_norm_floor: float | None = None
    sil_enabled: bool | None = None
    sil_coef: float | None = None
    sil_updates: int | None = None
    go_explore_enabled: bool | None = None
    go_explore_restore_fraction: float | None = None
    go_explore_pos_bucket: int | None = None
    go_explore_depth_bucket: int | None = None
    go_explore_restore_blocks: bool | None = None
    go_explore_tool_tier_key: bool | None = None
    recurrent: bool | None = None
    lstm_hidden: int | None = None
    sticky_prob: float | None = None
    unimix_ratio: float | None = None
    render_gamma: float | None = None
    diamond_spawn_band_z: int | None = None
    diamond_start_equip_iron: bool | None = None
    allowed_actions: tuple[int, ...] | None = None
    save_every_steps: int | None = None
    compile_mode: str | None = None
    use_amp: bool | None = None
    seed: int | None = None
    gpu_id: int | None = None
    exec_mode: int | None = None


# The config saved in a checkpoint. Fields removed since it was written (such
# as diamond_fill_band_ore) are dropped; PPOConfig(**saved) rejected every
# older checkpoint that carried one.
def saved_ppo_config(saved: dict) -> PPOConfig:
    names = {field.name for field in fields(PPOConfig)}
    return PPOConfig(**{name: value for name, value in dict(saved).items() if name in names})


def build_ppo_config(overrides: PPOOverrides) -> PPOConfig:
    cfg = PPOConfig()
    for attr, value in overrides.__dict__.items():
        if value is not None and hasattr(cfg, attr):
            setattr(cfg, attr, value)
    return cfg
