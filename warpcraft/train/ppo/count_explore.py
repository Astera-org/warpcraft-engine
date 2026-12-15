from __future__ import annotations

# Count-based exploration via SimHash (Tang et al. 2017, "#Exploration").
#
# Diamond's reward is a sparse milestone chain. Between "stone pickaxe" and
# "iron ore" lies a long descent that pays nothing, so PPO sees no gradient
# pulling the population deeper. A count bonus manufactures one: states the
# population rarely visits score as novel, and the trainer adds that novelty
# to the advantage so the policy leans toward them.
#
# The story of one step:
#
#   feature  = the policy's numeric observation (inventory, equipped item,
#              inventory_max, health, hunger, breath) plus the player's
#              height z                             (built by the trainer)
#   bucket   = sign pattern of a fixed random projection of the normalized
#              feature (SimHash): nearby features share a bucket
#   novelty  = 1/sqrt(N_lifelong(bucket)) * 1/sqrt(N_episodic(bucket))
#
# Two counts, following NGU/Agent57's split of "novel":
#
#   * the lifelong table counts every visit by every env over the whole run,
#     so 1/sqrt(N) answers "how rare is this cell for the whole population";
#   * the episodic table counts one env's visits within its current episode
#     and is cleared when that episode ends, so its factor is 1 on the first
#     visit this episode and shrinks while the env lingers.
#
# Their product rewards reaching a globally rare cell for the first time in an
# episode. A leaky lifelong table (decay < 1) multiplies every count by
# `decay` each step, so a cell's count settles near visit_rate / (1 - decay):
# frequently hit cells stay near zero novelty while rarely hit deep cells keep
# a nonzero novelty for the whole run instead of decaying toward zero.
#
# x and y are left out of the feature on purpose. Diamond reseeds its world
# every episode, so a position means nothing across episodes and would put
# almost every step in a fresh bucket; depth and inventory mean the same thing
# in every world.
#
# The bonus never touches the environment reward or the critic target. The
# trainer folds it into the advantage after GAE (see trainer.run), so the value
# function keeps fitting the task's own return.

from dataclasses import dataclass

import torch

from warpcraft.train.rnd import RunningMeanStd


@dataclass(frozen=True, slots=True)
class CountExploreConfig:
    # coef: weight of the unit-std novelty-to-go against the unit-std
    #   extrinsic advantage.
    # decay: per-step decay of the lifelong table (1.0 = plain count).
    # lifelong_hash_bits / episodic_hash_bits: SimHash code lengths, so 2^bits
    #   buckets; the episodic table holds num_envs x 2^bits counts.
    # hash_seed: seeds the lifelong projection, hash_seed + 1 the episodic one.
    coef: float
    decay: float
    lifelong_hash_bits: int
    episodic_hash_bits: int
    hash_seed: int


class CountExploreState:
    # Holds the SimHash projections, the lifelong and episodic visit tables,
    # and the running normalizers. The trainer calls visit() once per env step
    # and normalize_bonus() once per rollout; everything stays on the device.
    def __init__(self, *, input_dim: int, num_envs: int, device: torch.device, config: CountExploreConfig) -> None:
        self.config = config

        # The projections come from their own generators seeded by hash_seed
        # (lifelong) and hash_seed + 1 (episodic), not by the run seed, so
        # every training seed sees the same bucket geometry and only the
        # trajectories differ between seeds. CPU and CUDA generators draw
        # different matrices from one seed, so checkpoints save the matrices.
        lifelong_generator = torch.Generator(device=device)
        lifelong_generator.manual_seed(int(config.hash_seed))
        self.projection = torch.randn(
            (input_dim, config.lifelong_hash_bits), generator=lifelong_generator, device=device,
        )
        self.powers = (2 ** torch.arange(config.lifelong_hash_bits, device=device)).to(torch.int64)

        episodic_generator = torch.Generator(device=device)
        episodic_generator.manual_seed(int(config.hash_seed) + 1)
        self.episodic_projection = torch.randn(
            (input_dim, config.episodic_hash_bits), generator=episodic_generator, device=device,
        )
        self.episodic_powers = (2 ** torch.arange(config.episodic_hash_bits, device=device)).to(torch.int64)

        # Lifelong counts: one float per bucket (2^20 buckets at the default
        # 20 bits). float32 counts exactly to 2^24 visits per bucket; past that
        # an increment can round away, which only flattens novelty that is
        # already near zero.
        self.counts = torch.zeros(1 << config.lifelong_hash_bits, dtype=torch.float32, device=device)

        # Episodic counts: one row per env over a coarser hash (16 bits by
        # default: 4,096 envs x 65,536 buckets x 4 bytes = 1 GiB). A rare
        # collision within an episode only softens one first-visit factor.
        self.episodic_counts = torch.zeros(
            (int(num_envs), 1 << config.episodic_hash_bits), dtype=torch.float32, device=device,
        )
        self._env_rows = torch.arange(int(num_envs), device=device)

        # Per-dimension feature normalization keeps one large dimension (depth)
        # from deciding every hyperplane sign; the scalar normalizer scales the
        # novelty-to-go stream to unit std so `coef` is a plain weight.
        self.feature_statistics = RunningMeanStd(input_dim, device)
        self.bonus_statistics = RunningMeanStd((), device)

    def visit(self, feature: torch.Tensor, done_rows: torch.Tensor) -> torch.Tensor:
        # Count the states just reached (one row per env) and return each
        # one's novelty. `done_rows` lists the envs whose episode ended on
        # this step: the env auto-resets before the trainer reads the feature,
        # so their feature is already the new episode's first state, and their
        # episodic rows are cleared before counting. index_fill_ takes the
        # index tensor as is, so an empty step needs no host round trip.
        self.feature_statistics.update(feature)
        normalized = self.feature_statistics.normalize(feature)

        # Lifelong novelty reads the count after this step's increment, so a
        # cell visited right now already reads as less novel. With decay < 1
        # the table ages one step before the increment.
        if self.config.decay < 1.0:
            self.counts.mul_(self.config.decay)
        bucket = (((normalized @ self.projection) > 0.0).to(torch.int64) * self.powers).sum(dim=-1)
        self.counts.scatter_add_(0, bucket, torch.ones_like(bucket, dtype=torch.float32))
        lifelong_novelty = torch.rsqrt(self.counts.gather(0, bucket))

        self.episodic_counts.index_fill_(0, done_rows, 0.0)
        episodic_bucket = (
            ((normalized @ self.episodic_projection) > 0.0).to(torch.int64) * self.episodic_powers
        ).sum(dim=-1)
        self.episodic_counts[self._env_rows, episodic_bucket] += 1.0
        first_visit_gate = torch.rsqrt(self.episodic_counts[self._env_rows, episodic_bucket])

        return lifelong_novelty * first_visit_gate

    def normalize_bonus(self, bonus: torch.Tensor) -> torch.Tensor:
        # Scale the rollout's novelty-to-go to a running unit std. The
        # trainer adds coef times this to the unit-std extrinsic advantage.
        self.bonus_statistics.update(bonus.reshape(-1))
        return bonus / torch.sqrt(self.bonus_statistics.var + 1.0e-8)

    # Diagnostics read only when the trainer logs. Each is a host round trip,
    # and episodic_coverage scans the whole episodic table.
    def coverage(self) -> float:
        # Distinct lifelong buckets ever visited: how much of the
        # (observation x depth) space the population has reached.
        return float((self.counts > 0).sum().item())

    def episodic_coverage(self) -> float:
        # Mean distinct buckets per env in the current episodes: how much new
        # ground an average env covers within one episode.
        return float((self.episodic_counts > 0).sum(dim=1).float().mean().item())

    # A checkpoint keeps both projections, the lifelong table and both
    # normalizers, so a resumed run hashes into the same buckets (whatever
    # device it resumes on) and keeps the population's visit history. The
    # episodic tables are not saved: the trainer resets every env when it
    # starts, so every episode (and every episodic row) begins empty.
    def state_dict(self) -> dict:
        return {
            "projection": self.projection,
            "episodic_projection": self.episodic_projection,
            "counts": self.counts,
            "feature_statistics": self.feature_statistics.state_dict(),
            "bonus_statistics": self.bonus_statistics.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.projection.copy_(state["projection"])
        self.episodic_projection.copy_(state["episodic_projection"])
        self.counts.copy_(state["counts"])
        self.feature_statistics.load_state_dict(state["feature_statistics"])
        self.bonus_statistics.load_state_dict(state["bonus_statistics"])
