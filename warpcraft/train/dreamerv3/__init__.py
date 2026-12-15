# DreamerV3 training lane (parallel to torch_ppo / jax_ppo).
#
# This package wires r2dreamer's PyTorch model-based RL agent to warpcraft's
# diamond env. Layout:
#
#   _vendored/      derived from r2dreamer, with local training/replay/model
#                   changes as well as package-relative imports. It is
#                   audited against the upstream revision recorded in
#                   resources/provenance.json (the original import revision
#                   is unknown); THIRD_PARTY_NOTICES.md records the licenses.
#   batched_env.py  BatchedDiamondEnv: bridges warpcraft's GPU-batched
#                   env to the (CPU-multiprocess-shaped) ParallelEnv contract
#                   the trainer expects.
#   config.py       Programmatic OmegaConf builder that mirrors r2dreamer's
#                   Hydra YAML chain (size12M model + crafter-shaped env).
#   __main__.py     CLI — same argument vocabulary as `warpcraft.train.torch_ppo`
#                   (`--diamond-target-milestone`, `--diamond-aux-*`,
#                    `--load-checkpoint`, `--save-checkpoint`, …) so the
#                   curriculum shell script can swap implementations per
#                   stage without touching its arg lists.
try:
    from .batched_env import BatchedDiamondEnv
    from .config import DreamerV3Overrides, build_dreamerv3_config
except ModuleNotFoundError as exc:
    if exc.name not in ("omegaconf", "tensorboard", "tensordict", "torchrl"):
        raise
    raise ModuleNotFoundError(
        f"DreamerV3 needs the `train` extra ({exc.name} is not installed): pip install 'warpcraft[train]'",
        name=exc.name,
    ) from exc

__all__ = [
    "BatchedDiamondEnv",
    "DreamerV3Overrides",
    "build_dreamerv3_config",
]
