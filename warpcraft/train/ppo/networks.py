from __future__ import annotations

# Fast PPO networks for the diamond env.  Reuses FlashSAC's IMPALA
# encoder + inverted-residual trunk; swaps the critic head for a scalar
# value V(s) (PPO doesn't need Q-per-action like discrete SAC).
#
# Layout:
#   image (B, 3, H, W) float in [0, 1] → IMPALA encoder → embed (B, 256)
#   mlp_obs (B, D)           → identity → mlp (B, D)
#   fused = concat([embed, mlp_obs])
#   actor: fused → trunk → Linear(num_actions)  → logits
#   critic: fused → trunk → Linear(1)            → value

import torch
import torch.nn as nn

from warpcraft.train.sac.networks import IMPALAEncoder, _FlashTrunk


class PPOActor(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_actions: int,
        hidden_dim: int,
        n_blocks: int,
        expansion: int,
    ) -> None:
        super().__init__()
        self.trunk = _FlashTrunk(in_dim, hidden_dim, n_blocks, expansion)
        self.head = nn.Linear(hidden_dim, num_actions)

    def forward(self, embed: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(embed))


class PPOValueCritic(nn.Module):
    """Scalar V(s) head."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        n_blocks: int,
        expansion: int,
    ) -> None:
        super().__init__()
        self.trunk = _FlashTrunk(in_dim, hidden_dim, n_blocks, expansion)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, embed: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(embed)).squeeze(-1)


__all__ = ["PPOActor", "PPOValueCritic", "IMPALAEncoder"]
