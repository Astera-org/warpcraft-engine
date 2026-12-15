from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FlashSACConfig:
    """All knobs for the FlashSAC trainer in one place.

    Defaults follow the paper's GPU-vision row (1024 envs, bs=256,
    buffer 1M, UTD=2/1024) wherever they're directly transferable,
    plus our diamond-env conventions (64×64 RGB obs, flat categorical
    25-action space, 60 Hz sim).
    """

    # --- env / observation ---------------------------------------------------
    num_envs: int = 1024
    image_size: int = 64                  # diamond cam_res is 64×64
    num_actions: int = 25                 # flat DIAMOND_ACTIONS
    mlp_obs_dim: int = 0                  # filled at construction time from obs_space
    obs_dtype_uint8: bool = True          # store replay images as uint8 to save memory

    # --- networks ------------------------------------------------------------
    # IMPALA encoder
    impala_channels: tuple = (16, 32, 32)     # 3 IMPALA blocks → ~standard small CNN
    impala_n_res_blocks: int = 2              # residual blocks per IMPALA stage
    embed_dim: int = 256

    # FlashSAC actor / critic MLP
    hidden_dim: int = 256
    n_blocks: int = 6                         # 6 inverted-residual blocks per paper
    expansion: int = 2                        # bottleneck expansion factor

    # --- optimization --------------------------------------------------------
    batch_size: int = 256                     # paper's vision config
    buffer_size: int = 1_000_000              # paper's vision config (1M)
    utd_numerator: int = 2                    # 2 updates per N transitions
    utd_denominator: int = 1024
    warmup_steps: int = 20_000                # collect random transitions before first update

    lr_start: float = 3e-4                    # paper's cosine schedule
    lr_end: float = 1.5e-4
    beta1: float = 0.9
    beta2: float = 0.999
    grad_clip: float = 10.0

    # --- SAC -----------------------------------------------------------------
    gamma: float = 0.99
    tau: float = 0.01                         # target-net EMA, per paper
    alpha: float = 0.1                        # fixed entropy temperature (we skip
                                              # auto-α tuning to match FlashSAC's
                                              # fixed-σ exploration philosophy)

    # --- training budget -----------------------------------------------------
    max_env_steps: int = 100_000_000          # 100,000,000 environment transitions by default
    save_every_steps: int = 200_000
    log_every_updates: int = 100
    mem_log_every_updates: int = 1000

    # --- misc ----------------------------------------------------------------
    seed: int = 0
    device: str = "cuda"
    exec_mode: int = 1                        # 0=CPU, 1=CUDA
    gpu_id: int = 0


@dataclass
class FlashSACOverrides:
    """CLI-overridable subset of FlashSACConfig. Mirrors the pattern in
    DreamerV3Overrides so the launcher can apply only the args the user
    actually passed without touching defaults for the rest."""

    num_envs: int | None = None
    max_env_steps: int | None = None
    batch_size: int | None = None
    buffer_size: int | None = None
    image_size: int | None = None
    lr_start: float | None = None
    lr_end: float | None = None
    alpha: float | None = None
    gamma: float | None = None
    tau: float | None = None
    utd_numerator: int | None = None
    utd_denominator: int | None = None
    warmup_steps: int | None = None
    save_every_steps: int | None = None
    seed: int | None = None
    gpu_id: int | None = None
    exec_mode: int | None = None


def build_flashsac_config(overrides: FlashSACOverrides) -> FlashSACConfig:
    cfg = FlashSACConfig()
    for attr, value in overrides.__dict__.items():
        if value is not None and hasattr(cfg, attr):
            setattr(cfg, attr, value)
    return cfg
