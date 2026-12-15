from __future__ import annotations

# Self-Imitation Learning (SIL) replay buffer for PPO (Oh et al. 2018).
#
# Why this exists:
#   On-policy PPO discards every rollout after one update. When the milestone
#   reward is extremely sparse (e.g. the iron_ingot smelt, which needs a rare
#   coal+iron+furnace conjunction), a lucky success is seen once and washed out
#   by averaging before it can be reinforced. SIL keeps a ring buffer of past
#   transitions and re-imitates the ones whose *actual return* beat the value
#   estimate — i.e. the agent's own good-but-underrated decisions.
#
# SIL adds no reward of its own. The stored return is whatever the
# collector used for GAE, including any configured intrinsic or script bonus.
# Only a positive return-minus-value gap contributes to imitation loss.

import torch


class SILBuffer:
    # GPU-resident FIFO ring buffer of (image, mlp, action, return) transitions.
    def __init__(
        self,
        *,
        capacity: int,
        image_shape: tuple[int, int, int],   # (H, W, C)
        mlp_dim: int,
        device: torch.device,
    ) -> None:
        H, W, C = image_shape
        self.capacity = int(capacity)
        self.device = device
        self.image = torch.zeros((self.capacity, H, W, C), dtype=torch.uint8, device=device)
        self.mlp = torch.zeros((self.capacity, max(1, mlp_dim)), dtype=torch.float32, device=device)
        self.action = torch.zeros((self.capacity,), dtype=torch.int64, device=device)
        self.ret = torch.zeros((self.capacity,), dtype=torch.float32, device=device)
        self._size = 0
        self._head = 0

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        image: torch.Tensor,
        mlp: torch.Tensor,
        action: torch.Tensor,
        ret: torch.Tensor,
    ) -> None:
        # Copy a flattened rollout (B = T*N transitions) into the ring buffer.
        # Advanced-index assignment copies values, so passing rollout views is
        # safe even though the rollout is overwritten next iteration.
        n = int(action.shape[0])
        idx = (torch.arange(n, device=self.device) + self._head) % self.capacity
        self.image[idx] = image
        if mlp.numel():
            self.mlp[idx] = mlp
        self.action[idx] = action
        self.ret[idx] = ret.to(torch.float32)
        self._head = int((self._head + n) % self.capacity)
        self._size = min(self.capacity, self._size + n)

    def sample(self, batch_size: int):
        bs = min(int(batch_size), self._size)
        idx = torch.randint(0, self._size, (bs,), device=self.device)
        return self.image[idx], self.mlp[idx], self.action[idx], self.ret[idx]


__all__ = ["SILBuffer"]
