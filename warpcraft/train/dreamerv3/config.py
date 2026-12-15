from __future__ import annotations

# Programmatic OmegaConf config for the dreamerv3 lane.
#
# r2dreamer reads its config through Hydra's YAML chain
# (`configs/configs.yaml` → `configs/env/*.yaml` → `configs/model/*.yaml`).
# We don't want to ship YAML for a single env, so this module reconstructs
# the same composed `DictConfig` directly. The shape of the resulting config
# matches what `_vendored.dreamer.Dreamer`, `_vendored.buffer.Buffer`, and
# `_vendored.trainer.OnlineTrainer` expect — keep it in lockstep when
# re-pulling upstream changes.
#
# Source of truth for defaults: r2dreamer's `configs/model/_base_.yaml`,
# `configs/model/size12M.yaml`, `configs/configs.yaml`. Crafter's
# `configs/env/crafter.yaml` is the closest fit for warpcraft's diamond
# (image-based, 25 discrete actions ≈ Crafter's 17), so we use it as the
# baseline env block.

from dataclasses import dataclass

from omegaconf import DictConfig, OmegaConf


@dataclass
class DreamerV3Overrides:
    # Knobs callers can twist from the CLI without touching the YAML defaults.
    device: str = "cuda:0"
    seed: int = 0
    num_envs: int = 16
    eval_envs: int = 0
    image_size: int = 32
    steps: float = 1.0e6
    train_ratio: float = 512.0
    batch_size: int = 16
    batch_length: int = 64
    buffer_size: float = 5.0e5
    eval_every: float = 1.0e4
    update_log_every: float = 5.0e3
    save_every_steps: float = 0.0  # 0 = no periodic save; only at exit
    pretrain: int = 0
    compile: bool = False
    deterministic_run: bool = False
    logdir: str = "./logdir/dreamerv3"
    # World-model size preset, mirroring r2dreamer's `configs/model/sizeNN.yaml`
    # surface. `size12M` is the upstream default (Crafter recipe); the larger
    # presets are how DreamerV3 actually exploits big replay buffers from
    # high-throughput envs like warpcraft. See `_MODEL_SIZE_PRESETS` for the
    # exact (deter, hidden, discrete, depth, units) tuples.
    model_size: str = "size12M"
    # Value-prioritized replay (default off): bias world-model training samples
    # toward valuable (deep-milestone) trajectories while keeping a coverage
    # floor. Pairs with a high `--num-envs` (cheap collection) so the scarce WM
    # gradient budget is spent on the most informative data. Pure-reward:
    # selection by achieved milestones, never fed to the agent as an obs.
    prioritized_replay: bool = False
    prioritized_oversample: int = 4   # draw K x batch_size slices, subselect by value
    prioritized_alpha: float = 1.0    # value exponent (higher = stronger bias)
    prioritized_floor: float = 1.0    # uniform floor added to value (coverage)


# r2dreamer's six published `configs/model/sizeNN.yaml` overrides, verbatim,
# plus two warpcraft-local downscales BELOW the published floor.
#
# Each row is the `(deter, hidden, discrete, depth, units)` tuple; `act="SiLU"`,
# `norm=True` are constant across all sizes. Param counts include the world
# model (encoder + RSSM + heads) and scale roughly as deter × units × depth.
#
# size6M and size3M are local downscales below the published presets.
# Reducing the recurrent width lowers model work without changing image
# resolution. Measure the chosen model and environment together; this
# authoring table is not a throughput baseline.
_MODEL_SIZE_PRESETS: dict[str, dict] = {
    "size3M":   {"deter": 512,   "hidden": 192,  "discrete": 16, "depth": 8,  "units": 192},
    "size6M":   {"deter": 1024,  "hidden": 256,  "discrete": 16, "depth": 12, "units": 256},
    "size12M":  {"deter": 2048,  "hidden": 256,  "discrete": 16, "depth": 16, "units": 256},
    "size25M":  {"deter": 3072,  "hidden": 384,  "discrete": 24, "depth": 24, "units": 384},
    "size50M":  {"deter": 4096,  "hidden": 512,  "discrete": 32, "depth": 32, "units": 512},
    "size100M": {"deter": 6144,  "hidden": 768,  "discrete": 48, "depth": 48, "units": 768},
    "size200M": {"deter": 8192,  "hidden": 1024, "discrete": 64, "depth": 64, "units": 1024},
    "size400M": {"deter": 12288, "hidden": 1536, "discrete": 96, "depth": 96, "units": 1536},
}


def _model_size_overrides(size_name: str) -> dict:
    if size_name not in _MODEL_SIZE_PRESETS:
        raise ValueError(
            f"unknown model size {size_name!r}; choose from "
            f"{sorted(_MODEL_SIZE_PRESETS)}"
        )
    return {**_MODEL_SIZE_PRESETS[size_name], "act": "SiLU", "norm": True}


def _model_base(device: str, compile: bool) -> dict:
    # `configs/model/_base_.yaml` verbatim. Inline values for env / model
    # interpolations are filled in at compose time so the returned dict is
    # already self-resolved.
    return {
        "act_entropy": 3e-4,
        "kl_free": 1.0,
        "imag_horizon": 15,
        "horizon": 333,
        "lamb": 0.95,
        "compile": bool(compile),
        "log_grads": False,
        "device": device,
        "rep_loss": "r2dreamer",
        "lr": 4e-5,
        "agc": 0.3,
        "pmin": 1e-3,
        "eps": 1e-20,
        "beta1": 0.9,
        "beta2": 0.999,
        "warmup": 1000,
        "slow_target_update": 1,
        "slow_target_fraction": 0.02,
        "loss_scales": {
            "barlow": 0.05,
            "infonce": 1.0,
            "recon": 1.0,
            "rew": 1.0,
            "con": 1.0,
            "dyn": 1.0,
            "rep": 0.1,
            "policy": 1.0,
            "value": 1.0,
            "repval": 0.3,
            "swav": 1.0,
            "temp": 1.0,
            "norm": 1.0,
        },
        "r2dreamer": {"lambd": 5e-4},
        "dreamer_pro": {
            "warm_up": 1,
            "num_prototypes": 2500,
            "proto_dim": 32,
            "temperature": 0.1,
            "sinkhorn_eps": 0.05,
            "sinkhorn_iters": 3,
            "ema_update_every": 1,
            "ema_update_fraction": 0.05,
            "freeze_prototypes_iters": 10000,
            "aug": {"max_delta": 3.0, "same_across_time": True, "bilinear": True},
        },
    }


def _model_block(*, device: str, compile: bool, size_name: str) -> dict:
    # Compose `_base_.yaml` ← `sizeNN.yaml`, mirroring Hydra's `defaults`
    # chain. Then resolve the interpolations the YAML uses (e.g. `units` =>
    # ${model.units}) by inlining them on every consumer.
    base = _model_base(device=device, compile=compile)
    size = _model_size_overrides(size_name)
    base.update(size)

    units = base["units"]
    depth = base["depth"]
    deter = base["deter"]
    hidden = base["hidden"]
    discrete = base["discrete"]
    act = base["act"]
    norm = base["norm"]

    base["rssm"] = {
        "stoch": 32,
        "deter": deter,
        "hidden": hidden,
        "discrete": discrete,
        "img_layers": 2,
        "obs_layers": 1,
        "dyn_layers": 1,
        "blocks": 8,
        "act": act,
        "norm": norm,
        "unimix_ratio": 0.01,
        "initial": "learned",
        "device": device,
    }
    base["encoder"] = {
        # mlp_keys / cnn_keys pulled from env block at compose time.
        "mlp_keys": "",
        "cnn_keys": "",
        "mlp": {
            "shape": None,
            "layers": 3,
            "units": units,
            "act": act,
            "norm": norm,
            "device": device,
            "outscale": None,
            "symlog_inputs": True,
            "name": "mlp_encoder",
        },
        "cnn": {
            "act": act,
            "norm": norm,
            "kernel_size": 5,
            "minres": 4,
            "depth": depth,
            "mults": [2, 3, 4, 4],
        },
    }
    base["decoder"] = {
        "mlp_keys": "",
        "cnn_keys": "",
        "mlp_dist": {"name": "symlog_mse"},
        "cnn_dist": {"name": "mse"},
        "mlp": {
            "shape": None,
            "layers": 3,
            "units": units,
            "act": act,
            "norm": norm,
            "dist": {"name": "identity"},
            "device": device,
            "outscale": 1.0,
            "symlog_inputs": False,
            "name": "mlp_decoder",
        },
        "cnn": {
            "depth": depth,
            "units": units,
            "bspace": 8,
            "mults": [2, 3, 4, 4],
            "act": act,
            "norm": norm,
            "kernel_size": 5,
            "minres": 4,
            "outscale": 1.0,
        },
    }
    base["reward"] = {
        "shape": [255],
        "layers": 1,
        "units": units,
        "act": act,
        "norm": norm,
        "dist": {"name": "symexp_twohot", "bin_num": 255},
        "outscale": 0.0,
        "device": device,
        "symlog_inputs": False,
        "name": "reward",
    }
    base["cont"] = {
        "shape": [1],
        "layers": 1,
        "units": units,
        "act": act,
        "norm": norm,
        "dist": {"name": "binary"},
        "outscale": 1.0,
        "device": device,
        "symlog_inputs": False,
        "name": "cont",
    }
    base["actor"] = {
        "shape": None,
        "layers": 3,
        "units": units,
        "act": act,
        "norm": norm,
        "device": device,
        "dist": {
            "cont": {"name": "bounded_normal", "min_std": 0.1, "max_std": 1.0},
            "disc": {"name": "onehot", "unimix_ratio": 0.01},
            "multi_disc": {"name": "multi_onehot", "unimix_ratio": 0.01},
        },
        "outscale": 0.01,
        "symlog_inputs": False,
        "name": "actor",
    }
    base["critic"] = {
        "shape": [255],
        "layers": 3,
        "units": units,
        "act": act,
        "norm": norm,
        "device": device,
        "dist": {"name": "symexp_twohot", "bin_num": 255},
        "outscale": 0.0,
        "symlog_inputs": False,
        "name": "value",
    }
    return base


def _env_block(*, image_size: int, device: str, seed: int, num_envs: int, eval_envs: int) -> dict:
    # Closest match to r2dreamer's `configs/env/crafter.yaml`. `task` is
    # cosmetic for our adapter (it doesn't go through `envs.make_envs`); we
    # keep it for consistency in the hydra log dump.
    return {
        "task": "warpcraft_diamond",
        "steps": 1.01e6,
        "env_num": int(num_envs),
        "eval_episode_num": int(eval_envs),
        "action_repeat": 1,
        "train_ratio": 512.0,
        "time_limit": 1024,
        "seed": int(seed),
        "device": device,
        "size": [int(image_size), int(image_size)],
        "encoder": {
            "mlp_keys": "^(inventory|equipped|inventory_max|health|hunger|breath)$",
            "cnn_keys": "image",
        },
        "decoder": {
            "mlp_keys": "^(inventory|equipped|inventory_max|health|hunger|breath)$",
            "cnn_keys": "image",
        },
    }


def build_dreamerv3_config(overrides: DreamerV3Overrides) -> DictConfig:
    # Materialize the full DictConfig that `Dreamer`, `Buffer`, and
    # `OnlineTrainer` consume. After this returns, downstream code only
    # needs to read attributes — nothing further composes config blocks.
    env = _env_block(
        image_size=overrides.image_size,
        device=overrides.device,
        seed=overrides.seed,
        num_envs=overrides.num_envs,
        eval_envs=overrides.eval_envs,
    )
    env["train_ratio"] = float(overrides.train_ratio)
    env["steps"] = float(overrides.steps)

    model = _model_block(
        device=overrides.device,
        compile=overrides.compile,
        size_name=overrides.model_size,
    )
    # Push the env's encoder/decoder key regexes into the model block, since
    # `MultiEncoder` reads them off `config.encoder.{mlp,cnn}_keys`.
    model["encoder"]["mlp_keys"] = env["encoder"]["mlp_keys"]
    model["encoder"]["cnn_keys"] = env["encoder"]["cnn_keys"]
    model["decoder"]["mlp_keys"] = env["decoder"]["mlp_keys"]
    model["decoder"]["cnn_keys"] = env["decoder"]["cnn_keys"]

    composed = {
        "logdir": overrides.logdir,
        "seed": overrides.seed,
        "deterministic_run": overrides.deterministic_run,
        "device": overrides.device,
        "batch_size": overrides.batch_size,
        "batch_length": overrides.batch_length,
        "env": env,
        "model": model,
        "buffer": {
            "batch_size": overrides.batch_size,
            "batch_length": overrides.batch_length,
            "max_size": float(overrides.buffer_size),
            "device": overrides.device,
            "storage_device": overrides.device,
            "prioritized_replay": overrides.prioritized_replay,
            "prioritized_oversample": overrides.prioritized_oversample,
            "prioritized_alpha": overrides.prioritized_alpha,
            "prioritized_floor": overrides.prioritized_floor,
        },
        "trainer": {
            "steps": float(overrides.steps),
            "pretrain": int(overrides.pretrain),
            "eval_every": float(overrides.eval_every),
            "eval_episode_num": int(overrides.eval_envs),
            "batch_size": overrides.batch_size,
            "batch_length": overrides.batch_length,
            "train_ratio": float(overrides.train_ratio),
            "video_pred_log": False,
            "params_hist_log": False,
            "update_log_every": float(overrides.update_log_every),
            "save_every_steps": float(overrides.save_every_steps),
            "action_repeat": env["action_repeat"],
        },
    }
    return OmegaConf.create(composed)


__all__ = ["DreamerV3Overrides", "build_dreamerv3_config"]
