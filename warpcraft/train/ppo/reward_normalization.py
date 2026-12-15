from __future__ import annotations

# Reward normalization for the PPO critic (Gymnasium's NormalizeReward with a
# floor).
#
# Diamond's return grows by orders of magnitude as the agent climbs the
# milestone chain, while the critic's clip_value and vf_coef are sized for
# returns near 1: a clipped critic cannot follow the growing targets, and an
# unclipped one pushes large squared errors through the shared encoder.
# Dividing the training reward by the running std of the discounted return
# keeps the value targets near unit scale for the whole run.
#
# The story of one step:
#
#   return[env] = gamma * return[env] + raw_reward[env]     (per env, raw units)
#   moments    += the batch of returns                      (count, sum, sum of squares)
#   scale       = max(floor, std of all returns so far)
#   reward      = raw_reward / scale                        (what GAE and the critic see)
#   return[env] = 0 where the episode just ended            (GAE cuts there too)
#
# The policy gradient is already scale-free (advantages are normalized per
# minibatch), so only the critic's regime changes. With the default floor of
# 1 the scale stays 1, and training is unchanged, until returns spread wider
# than 1. All state lives on the device; the scale reaches the host only when
# the trainer logs it.

import torch


class RewardNormalizationState:
    def __init__(self, *, num_envs: int, device: torch.device, gamma: float, floor: float) -> None:
        self.gamma = float(gamma)
        self.floor = float(floor)
        self.return_accumulator = torch.zeros(int(num_envs), dtype=torch.float32, device=device)
        # float64 moments: a long run adds billions of samples, which would
        # swamp a float32 sum.
        self.sample_count = torch.zeros((), dtype=torch.float64, device=device)
        self.return_sum = torch.zeros((), dtype=torch.float64, device=device)
        self.return_square_sum = torch.zeros((), dtype=torch.float64, device=device)
        self.scale = torch.ones((), dtype=torch.float32, device=device)

    def normalize(self, reward: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        # Fold this step's raw reward into each env's discounted return,
        # update the moments, and return the reward divided by the new scale.
        # `done` marks envs whose episode ended on this step; their returns
        # restart from zero.
        self.return_accumulator = self.return_accumulator * self.gamma + reward
        self.sample_count += float(self.return_accumulator.numel())
        self.return_sum += self.return_accumulator.sum().to(torch.float64)
        self.return_square_sum += self.return_accumulator.square().sum().to(torch.float64)
        mean = self.return_sum / self.sample_count
        variance = (self.return_square_sum / self.sample_count - mean * mean).clamp(min=0.0)
        self.scale = variance.sqrt().to(torch.float32).clamp(min=self.floor)
        normalized = reward / self.scale
        self.return_accumulator = self.return_accumulator * (~done).to(torch.float32)
        return normalized

    # A checkpoint keeps the moments, so a resumed run divides by the same
    # scale. The per-env returns are not saved: the trainer resets every env
    # when it starts, so every return begins at zero.
    def state_dict(self) -> dict:
        return {
            "sample_count": self.sample_count,
            "return_sum": self.return_sum,
            "return_square_sum": self.return_square_sum,
            "scale": self.scale,
        }

    def load_state_dict(self, state: dict) -> None:
        self.sample_count.copy_(state["sample_count"])
        self.return_sum.copy_(state["return_sum"])
        self.return_square_sum.copy_(state["return_square_sum"])
        self.scale = state["scale"].to(self.scale.device, torch.float32)
