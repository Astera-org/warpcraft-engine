from __future__ import annotations

# GPU-resident rollout buffer for fast PPO.
#
# Stores T env-steps × N parallel-envs of (image, mlp, action, log_prob,
# value, reward, done) tensors.  Everything lives on GPU; no copies until
# we hand minibatches to the PPO update.
#
# Image stored as uint8 to keep memory tractable (T=16, N=4096, 32×32×3
# uint8 ≈ 48 MiB vs 192 MiB float32).
#
# GAE computed in-place on `advantages` after we receive the final
# bootstrap value.

from dataclasses import dataclass

import torch


@dataclass
class RolloutBatch:
    image: torch.Tensor       # (B, H, W, 3) uint8
    mlp: torch.Tensor         # (B, D) float32
    action: torch.Tensor      # (B,) int64
    old_log_prob: torch.Tensor   # (B,) float32
    old_value: torch.Tensor      # (B,) float32
    advantage: torch.Tensor   # (B,) float32
    return_: torch.Tensor     # (B,) float32


class RolloutBuffer:
    def __init__(
        self,
        rollout_horizon: int,
        num_envs: int,
        image_shape: tuple[int, int, int],   # (H, W, C)
        mlp_dim: int,
        device: torch.device,
    ) -> None:
        T, N = int(rollout_horizon), int(num_envs)
        H, W, C = image_shape
        self.T = T
        self.N = N
        self.device = device

        self.image = torch.zeros((T, N, H, W, C), dtype=torch.uint8, device=device)
        self.mlp = torch.zeros((T, N, max(1, mlp_dim)), dtype=torch.float32, device=device)
        self.action = torch.zeros((T, N), dtype=torch.int64, device=device)
        self.log_prob = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.value = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.reward = torch.zeros((T, N), dtype=torch.float32, device=device)
        # `done` = terminal (no bootstrap) OR time_out (bootstrap with V).
        # We track them separately so GAE can use the right mask.
        self.terminal = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.time_out = torch.zeros((T, N), dtype=torch.float32, device=device)

        # Filled in `compute_gae`.
        self.advantage = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.return_ = torch.zeros((T, N), dtype=torch.float32, device=device)

        self._t = 0
        # Recurrent only: LSTM hidden (h, c) entering step 0 of the rollout,
        # stored so the recurrent update can replay BPTT from the same state.
        self.h0: tuple[torch.Tensor, torch.Tensor] | None = None

    def reset(self) -> None:
        self._t = 0

    def set_initial_hidden(self, hidden: tuple[torch.Tensor, torch.Tensor]) -> None:
        self.h0 = (hidden[0].detach(), hidden[1].detach())

    def add(
        self,
        image: torch.Tensor,
        mlp: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        reward: torch.Tensor,
        terminal: torch.Tensor,
        time_out: torch.Tensor,
    ) -> None:
        t = self._t
        self.image[t].copy_(image)
        if mlp.numel():
            self.mlp[t].copy_(mlp)
        self.action[t].copy_(action)
        self.log_prob[t].copy_(log_prob)
        self.value[t].copy_(value)
        self.reward[t].copy_(reward)
        self.terminal[t].copy_(terminal.to(torch.float32))
        self.time_out[t].copy_(time_out.to(torch.float32))
        self._t += 1

    def compute_gae(
        self,
        last_value: torch.Tensor,
        gamma: float,
        lam: float,
    ) -> None:
        """Backwards GAE with a trace cut at every episode boundary.

        The collector already adds gamma * V(final_obs) to timeout rewards.
        Neither the reset observation's value nor its advantage may enter
        the previous episode a second time.
        """
        T = self.T
        adv_next = torch.zeros_like(last_value)
        value_next = last_value
        for t in reversed(range(T)):
            non_terminal = 1.0 - torch.maximum(self.terminal[t], self.time_out[t])
            delta = self.reward[t] + gamma * value_next * non_terminal - self.value[t]
            adv_next = delta + gamma * lam * non_terminal * adv_next
            self.advantage[t] = adv_next
            value_next = self.value[t]
        self.return_.copy_(self.advantage + self.value)

    def flatten_view(self) -> dict[str, torch.Tensor]:
        """Return flat (T*N, …) views — no copy.  Used by minibatch
        sampler in the update step."""
        TN = self.T * self.N
        return {
            "image": self.image.view(TN, *self.image.shape[2:]),
            "mlp": self.mlp.view(TN, self.mlp.shape[-1]),
            "action": self.action.view(TN),
            "log_prob": self.log_prob.view(TN),
            "value": self.value.view(TN),
            "advantage": self.advantage.view(TN),
            "return_": self.return_.view(TN),
        }

    def iter_minibatches(self, num_minibatches: int):
        """Yield RolloutBatch over a random permutation of T*N samples.

        tensor_split spreads the samples over num_minibatches batches whose
        sizes differ by at most one; slicing by TN // num_minibatches left
        the remainder out of every epoch."""
        flat = self.flatten_view()
        TN = self.T * self.N
        perm = torch.randperm(TN, device=self.device)
        for idx in torch.tensor_split(perm, num_minibatches):
            yield RolloutBatch(
                image=flat["image"][idx],
                mlp=flat["mlp"][idx],
                action=flat["action"][idx],
                old_log_prob=flat["log_prob"][idx],
                old_value=flat["value"][idx],
                advantage=flat["advantage"][idx],
                return_=flat["return_"][idx],
            )
