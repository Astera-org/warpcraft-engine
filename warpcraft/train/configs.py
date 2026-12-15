from __future__ import annotations

# Shared PPO config surface for the new training lanes.
#
#     Genesis reference hyperparameters
#         -> one typed config object
#         -> reused by Torch and JAX runners
#         -> same rollout/update schedule across implementations
from dataclasses import dataclass

from .envs import (
    make_diamond_env,
    make_escape_room_env,
    make_globo_env,
    make_legacy_escape_room_env,
    make_many_rooms_env,
    make_memory_maze_env,
    make_new_memory_maze_env,
)


# The Gaussian policy's log standard deviation is a free parameter. Left
# unbounded, the entropy bonus (or a long run) can push it until exp() gives a
# zero or infinite std, and the Normal's log-probs turn NaN or raise. Every
# place that turns it into a std clamps it to these bounds (std 0.0067-7.4,
# for actions in [-1, 1]).
LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


@dataclass(frozen=True)
class PPOTrainConfig:
    # Direct transcription of the Genesis escape-fpv defaults where practical.
    clip_param: float = 0.2
    desired_kl: float = 0.01
    entropy_coef: float = 0.01
    gamma: float = 0.99
    lam: float = 0.95
    learning_rate: float = 3.0e-4
    max_grad_norm: float = 1.0
    num_learning_epochs: int = 2
    num_mini_batches: int = 2
    value_loss_coef: float = 1.0
    num_envs: int = 4096
    num_steps_per_env: int = 12
    max_iterations: int = 500
    seed: int = 1
    init_noise_std: float = 1.0
    image_channels: int = 3
    image_size: int = 32
    state_dim: int = 6
    action_dim: int = 2
    recurrent: bool = False
    lstm_hidden: int = 256

    def __post_init__(self) -> None:
        # Each update splits its samples into num_mini_batches minibatches:
        # every rollout step for the feed-forward update, whole env timelines
        # for the recurrent one (BPTT keeps each env's sequence intact).
        samples = self.num_envs if self.recurrent else self.num_envs * self.num_steps_per_env
        if not 1 <= self.num_mini_batches <= samples:
            unit = "env timelines" if self.recurrent else "rollout steps"
            raise ValueError(
                f"num_mini_batches={self.num_mini_batches} must be between 1 and the "
                f"{samples} {unit} each update splits"
            )


def make_ppo_train_config(**overrides) -> PPOTrainConfig:
    # Small helper for tests and scripts that want Genesis-like defaults with a
    # few explicit overrides.
    return PPOTrainConfig(**overrides)


__all__ = [
    "LOG_STD_MAX",
    "LOG_STD_MIN",
    "PPOTrainConfig",
    "make_diamond_env",
    "make_escape_room_env",
    "make_globo_env",
    "make_legacy_escape_room_env",
    "make_many_rooms_env",
    "make_memory_maze_env",
    "make_new_memory_maze_env",
    "make_ppo_train_config",
]
