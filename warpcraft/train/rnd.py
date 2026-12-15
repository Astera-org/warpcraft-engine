from __future__ import annotations

# Random Network Distillation — optional intrinsic reward bonus for PPO.
#
#     running-normalized state
#         -> frozen random target net
#         -> trainable predictor net
#         -> MSE == novelty == intrinsic reward
#
# Purpose:
#   On sparse-reward curriculum steps (e.g. diamond level 6 where the agent
#   must equip a pickaxe and mine stone — both never previously reinforced),
#   PPO's gradient signal is too weak to discover the new behavior. RND adds
#   a per-step bonus that decays as the agent revisits states: novel states
#   get a large bonus, familiar states get near zero.
#
# Intentional simplifications vs the Burda et al. 2018 paper:
#   * Single value head (not separate V_ext / V_int). Intrinsic and extrinsic
#     rewards are summed with a scalar coefficient before GAE.
#   * Single discount γ (reuses the outer PPOTrainConfig.gamma).
#   * Intrinsic reward normalization divides by the running std of per-step
#     intrinsic values (not discounted returns); this
#     avoids maintaining a separate return-normalization running stat.
#   * Input is a flat feature vector selected by the collector, rather than
#     RGB. Callers may append position to semantic/proprioceptive state.
#     The predictor is an MLP; this module does not choose observation keys.
import torch
import torch.nn as nn


class RunningMeanStd:
    # Welford's online algorithm for running mean/variance. Used both for
    # normalizing the RND input (per-dim over the state vector) and the
    # intrinsic reward stream (scalar).
    def __init__(self, shape, device: torch.device) -> None:
        if isinstance(shape, int):
            shape = (shape,)
        self.mean = torch.zeros(shape, dtype=torch.float32, device=device)
        self.var = torch.ones(shape, dtype=torch.float32, device=device)
        self.count: float = 1.0e-4

    def update(self, x: torch.Tensor) -> None:
        # x shape: (batch, *self.mean.shape). Collapses over dim 0.
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = int(x.shape[0])
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / total_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta * delta) * (self.count * batch_count / total_count)
        self.mean = new_mean
        self.var = m2 / total_count
        self.count = total_count

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + 1.0e-8)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict) -> None:
        self.mean.copy_(state["mean"])
        self.var.copy_(state["var"])
        self.count = float(state["count"])


class RNDHead(nn.Module):
    # Two MLPs over the (normalized) state vector. `target` is a randomly-
    # initialized frozen network that produces an arbitrary but consistent
    # embedding. `predictor` is a trainable network with the same output
    # dimension; we train it to match the target on visited states. Novelty =
    # prediction error = ||target(s) − predictor(s)||².
    def __init__(self, input_dim: int, hidden: int = 128, output: int = 128) -> None:
        super().__init__()
        self.target = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
            nn.Linear(hidden, output),
        )
        self.predictor = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
            nn.Linear(hidden, output),
        )
        for p in self.target.parameters():
            p.requires_grad = False

    def novelty(self, state: torch.Tensor) -> torch.Tensor:
        # Returns a (batch,) tensor of per-sample novelty scores. Detached
        # from the policy's compute graph via the frozen target.
        with torch.no_grad():
            t = self.target(state)
        p = self.predictor(state)
        return ((t - p) ** 2).sum(dim=-1)

    def predictor_loss(self, state: torch.Tensor) -> torch.Tensor:
        # Supervised MSE loss for training the predictor. Target is frozen so
        # grads only flow into the predictor.
        with torch.no_grad():
            t = self.target(state)
        p = self.predictor(state)
        return ((t - p) ** 2).mean()


class RNDState:
    # Bundles the RND head, obs+reward normalizers, and a dedicated optimizer
    # for the predictor so the rest of PPO can treat RND as an opaque
    # "intrinsic reward source" with three methods: score / update_stats /
    # train_predictor.
    def __init__(
        self,
        *,
        input_dim: int,
        device: torch.device,
        coef: float,
        predictor_lr: float = 1.0e-4,
    ) -> None:
        self.head = RNDHead(input_dim).to(device)
        self.obs_stats = RunningMeanStd(input_dim, device)
        self.reward_stats = RunningMeanStd((), device)
        self.coef = float(coef)
        self.optimizer = torch.optim.Adam(
            self.head.predictor.parameters(), lr=float(predictor_lr),
        )

    def score(self, state: torch.Tensor) -> torch.Tensor:
        # Per-sample intrinsic reward for a batch of states. Does not mutate
        # the running stats — rollout collection calls this, then update_stats
        # commits the batch after the rollout is stacked.
        return self.head.novelty(self.obs_stats.normalize(state))

    def update_stats(self, states: torch.Tensor, intrinsic: torch.Tensor) -> None:
        # Commit one rollout's worth of state samples and per-step intrinsic
        # values into the running stats. Flattens over time × envs.
        flat_states = states.reshape(-1, states.shape[-1])
        self.obs_stats.update(flat_states)
        flat_intrinsic = intrinsic.reshape(-1)
        self.reward_stats.update(flat_intrinsic)

    def normalize_intrinsic(self, intrinsic: torch.Tensor) -> torch.Tensor:
        # Divide by running std (not mean — we want the bonus sign preserved).
        return intrinsic / torch.sqrt(self.reward_stats.var + 1.0e-8)

    def train_predictor(self, states: torch.Tensor) -> float:
        # One SGD step on the predictor over the full rollout batch. Returns
        # the loss as a Python float for logging. Uses the current obs_stats
        # (already updated this iteration).
        flat_states = states.reshape(-1, states.shape[-1])
        normalized = self.obs_stats.normalize(flat_states)
        loss = self.head.predictor_loss(normalized)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    # Checkpoints carry the whole RND state. The frozen target network is a
    # random draw, so a resumed run that rebuilt it would score novelty
    # against a different embedding than the one its predictor learned, and
    # the normalizers would restart from their priors.
    def state_dict(self) -> dict:
        return {
            "head": self.head.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "obs_stats": self.obs_stats.state_dict(),
            "reward_stats": self.reward_stats.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.head.load_state_dict(state["head"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.obs_stats.load_state_dict(state["obs_stats"])
        self.reward_stats.load_state_dict(state["reward_stats"])


__all__ = ["RNDHead", "RNDState", "RunningMeanStd"]
