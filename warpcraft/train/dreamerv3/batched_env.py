from __future__ import annotations

# Adapter that exposes warpcraft's GPU-batched diamond env through the
# `ParallelEnv`-style contract that r2dreamer's OnlineTrainer expects.
#
# Why this exists
# ---------------
# Upstream r2dreamer is built around one Python process per environment with
# CPU-side stepping (`envs/parallel.py`). For warpcraft we want a single
# process driving thousands of GPU worlds in lockstep. The two interfaces
# look superficially similar — both expose `step(action, done)` returning a
# `TensorDict` and a `done` flag — but they handle episode boundaries
# differently:
#
#   r2dreamer:    if `done[b]`, the next call to `step` invokes `reset()` for
#                 env b instead of stepping it, returning a fresh `is_first`
#                 transition with `reward=0`. Two iterations are needed to
#                 cross an episode boundary.
#
#   warpcraft:    `step()` auto-resets any worlds that finished, all in the
#                 same batched call, and returns the post-reset observation
#                 as the next obs for those worlds.
#
# The adapter resolves the mismatch by deferring `is_first` by one iteration:
# the iteration that ends an episode reports `is_last=True` together with the
# pre-reset (terminal) frame; the next iteration reports `is_first=True` for
# those envs while every world keeps stepping in sync. The world model still
# sees a clean episode-boundary marker; the only price is that the
# `is_first=True` frame is one warpcraft tick into the new episode, not the
# literal post-reset frame. That tick is the reset step: the adapter runs a
# flat noop for those envs (the trainer's action for them was chosen from
# the terminal frame), and the frame carries `reward=0`, as r2dreamer's reset
# transition does. The trainer counts neither a step nor a return for it.

import gymnasium as gym
import numpy as np
import torch
from tensordict import TensorDict

from ..envs import (
    DIAMOND_ACTIONS,
    DIAMOND_NUM_ACTIONS,
    WarpCraftDiamondEnv,
    make_diamond_env,
)


# Channel order for the dreamer encoder: HWC uint8 in [0, 255].
def _warpcraft_image_to_dreamer(image_chw_float: torch.Tensor) -> torch.Tensor:
    # warpcraft `_build_obs` produces (B, 3, H, W) float32 in [0, 1]. The
    # dreamer encoder consumes (B, H, W, C) uint8 and divides by 255 inside
    # `Dreamer.preprocess`, so we round-trip through uint8 to match its
    # input contract exactly.
    return (
        image_chw_float.mul(255.0)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .contiguous()
    )


class _OneHotDiscreteSpace(gym.spaces.Box):
    # `dreamer.py` selects between `disc` and `multi_disc` actor heads using
    # `hasattr(act_space, "discrete")` / `hasattr(act_space, "multi_discrete")`
    # markers from r2dreamer's OneHotAction wrapper. We need the same flag
    # pattern; subclassing Box keeps the gym.spaces type assertions happy.
    def __init__(self, n: int) -> None:
        super().__init__(low=0.0, high=1.0, shape=(int(n),), dtype=np.float32)
        self.discrete = True


class BatchedDiamondEnv:
    # Single-process batched env wrapping warpcraft's diamond lane. The
    # public surface mirrors r2dreamer.envs.parallel.ParallelEnv: a TensorDict
    # producer with `observation_space`, `action_space`, `env_num`, and a
    # `step(action, done) -> (TensorDict, done)` method.

    def __init__(
        self,
        *,
        num_envs: int,
        exec_mode: int,
        env_kwargs: dict,
    ) -> None:
        # Route through `make_diamond_env` so DreamerV3 motor / camera parity
        # (move_speed=12.951 m/s, look_delta_deg=15°, sticky-jump, pitch
        # clamp) is applied identically to the PPO lane.
        self._env: WarpCraftDiamondEnv = make_diamond_env(
            num_envs=int(num_envs),
            exec_mode=int(exec_mode),
            **env_kwargs,
        )
        self.num_envs = int(num_envs)
        self.device = self._env.device

        initial_obs = self._env.reset()
        image_h, image_w = self._env.cfg.cam_res[1], self._env.cfg.cam_res[0]

        self._mlp_keys: tuple[str, ...] = (
            "inventory", "equipped", "inventory_max", "health", "hunger", "breath",
        )

        self._initial_image_uint8 = _warpcraft_image_to_dreamer(initial_obs["image"])
        self._initial_mlp = {k: initial_obs[k].clone() for k in self._mlp_keys}

        # `is_first` is deferred by one iteration: True only on the call that
        # follows the warpcraft auto-reset.
        self._is_first_next = torch.ones(
            self.num_envs, dtype=torch.bool, device=self.device,
        )
        self._first_call = True

        # gym observation space: shapes encode what dreamer's MultiEncoder will
        # route to the CNN vs MLP path. (H, W, C) → CNN; (S,) → MLP.
        space_entries: dict[str, gym.spaces.Space] = {
            "image": gym.spaces.Box(0, 255, shape=(image_h, image_w, 3), dtype=np.uint8),
            "is_first": gym.spaces.Box(0, 1, shape=(), dtype=bool),
            "is_last": gym.spaces.Box(0, 1, shape=(), dtype=bool),
            "is_terminal": gym.spaces.Box(0, 1, shape=(), dtype=bool),
        }
        for key in self._mlp_keys:
            dim = int(initial_obs[key].shape[-1])
            space_entries[key] = gym.spaces.Box(
                -np.inf, np.inf, shape=(dim,), dtype=np.float32,
            )
        self.observation_space = gym.spaces.Dict(space_entries)
        self.action_space = _OneHotDiscreteSpace(DIAMOND_NUM_ACTIONS)

        # Track absolute-step rewards/lengths for the adapter's own episode
        # logging — the upstream OnlineTrainer prints these.
        self._returns_check = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._lengths_check = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

        # Milestone progress visibility. `episode/score` only fires on env
        # done, which is rare on hard curriculum stages where the target
        # milestone isn't reached and the 36000-step timeout takes ~7 min
        # wall-clock per env. Without these prints there's no way to tell
        # which milestones the agent is actually achieving mid-training.
        # MILESTONE_NAMES order matches the engine's milestone bitmask.
        self._milestone_names: tuple[str, ...] = (
            "log", "planks", "stick", "table", "wood_pick", "cobble",
            "stone_pick", "iron_ore", "furnace", "iron_ingot", "iron_pick",
            "diamond",
        )
        self._milestone_log_interval = 5  # outer iters; matches train log cadence
        self._milestone_log_counter = 0

    # --- ParallelEnv-shaped accessors --------------------------------------

    @property
    def env_num(self) -> int:
        return self.num_envs

    # --- step / build_trans -------------------------------------------------

    def close(self) -> None:
        # Release the wrapped environment's device buffers and streams.
        self._env.close()

    def step(self, action: torch.Tensor, done: torch.Tensor):
        # `action`: (B, A) float32 one-hot from the agent. `done`: (B,) bool.
        # Both arrive on whichever device the trainer last moved them to.
        # Note: we ignore `done` for the branching decision (warpcraft is
        # GPU-batched and can't selectively step), but we do propagate
        # warpcraft's per-step done back so OnlineTrainer logs episode scores.
        if self._first_call:
            return self._first_call_trans()

        action_gpu = action.to(self.device, non_blocking=True)
        # one-hot → flat int.
        action_flat = action_gpu.argmax(dim=-1).to(torch.int32)
        # Envs that finished last tick take their reset step now. The trainer
        # masks only the action it stores, not the one it passes here, which
        # it chose from the terminal frame; that stale action used to run on
        # the fresh episode. They run a noop instead.
        is_first = self._is_first_next.clone()
        action_flat = torch.where(is_first, torch.zeros_like(action_flat), action_flat)

        obs, reward, env_done, extras = self._env.step(action_flat)
        # The reset step's reward is not part of the new episode: the trainer
        # counts no step for it, and r2dreamer's reset transition carries none.
        reward = torch.where(is_first, torch.zeros_like(reward), reward)

        env_done_bool = env_done.to(torch.bool)
        time_outs = extras.get(
            "time_outs",
            torch.zeros(self.num_envs, dtype=torch.float32, device=self.device),
        )
        is_terminal = env_done_bool & (time_outs == 0)
        is_last = env_done_bool

        # Substitute the pre-reset (terminal) frame for envs that just
        # finished, so the trans we hand to the world model carries the
        # genuine end-of-episode observation rather than the post-reset one.
        image_uint8 = _warpcraft_image_to_dreamer(obs["image"])
        mlp_obs = {k: obs[k] for k in self._mlp_keys}
        if env_done_bool.any() and "pre_reset_obs" in extras:
            pre = extras["pre_reset_obs"]
            done_idx = env_done_bool.nonzero(as_tuple=False).flatten()
            image_uint8[done_idx] = _warpcraft_image_to_dreamer(pre["image"][done_idx])
            for key in self._mlp_keys:
                mlp_obs[key] = mlp_obs[key].clone()
                mlp_obs[key][done_idx] = pre[key][done_idx]

        self._is_first_next = env_done_bool.clone()

        trans = self._make_trans_td(
            image_uint8=image_uint8,
            mlp_obs=mlp_obs,
            reward=reward.to(torch.float32),
            is_first=is_first,
            is_last=is_last,
            is_terminal=is_terminal,
        )
        # Tag each transition with the agent's CURRENT deepest milestone
        # (count of consecutively-achieved milestones). Used only for
        # value-prioritized replay — it is NOT an observation_space key, so the
        # world-model encoder never sees it and no hint is injected into the
        # agent. Reward-derived data selection only.
        _cur_ms = self._env.environment.milestones.to(torch.int32).clone()
        if "episode_milestones" in extras:
            _cur_ms[env_done_bool] = extras["episode_milestones"].to(torch.int32)
        trans["milestone_depth"] = (
            _cur_ms.cumprod(dim=1).sum(dim=1, keepdim=True).to(torch.float32)
        )
        # Per-episode milestone bitmask logging. Fires only on env done, but
        # captures EXACTLY which milestones each ending episode achieved —
        # disambiguates ambiguous score sums (score=3.0 could be {0,1,2} or
        # {0,2,3} etc.).
        if env_done_bool.any() and "episode_milestones" in extras:
            ms = extras["episode_milestones"].to(torch.bool).cpu().numpy()
            for row in ms:
                hit = [self._milestone_names[i] for i, b in enumerate(row) if b]
                deepest = (max(i for i, b in enumerate(row) if b) + 1) if any(row) else 0
                print(f"[milestones/episode] deepest={deepest} hit={hit}", flush=True)

        # Periodic milestone snapshot. Counts how many envs CURRENTLY hold
        # each milestone in their in-progress episode. Useful for spotting
        # whether the agent is making milestone progress when episodes never
        # terminate (the level-3/5/6/7 case where the curriculum target is
        # unreached and timeouts haven't fired).
        self._milestone_log_counter += 1
        if self._milestone_log_counter >= self._milestone_log_interval:
            self._milestone_log_counter = 0
            cur = self._env.environment.milestones.to(torch.bool)
            per_milestone_counts = cur.sum(dim=0).cpu().tolist()
            deepest_per_env = cur.to(torch.int32).cumsum(dim=1).argmax(dim=1)
            # `argmax` of cumsum picks the LAST nonzero index — i.e. deepest
            # milestone reached. If no milestones hit, cumsum is all zeros
            # and argmax=0; mask those off so we don't count "0 milestones"
            # as having reached milestone 0 (log).
            has_any = cur.any(dim=1)
            deepest_count = (deepest_per_env + 1) * has_any.to(torch.int32)
            max_deepest = int(deepest_count.max().item())
            named = ", ".join(
                f"{n}={c}" for n, c in zip(self._milestone_names, per_milestone_counts)
            )
            print(f"[milestones/snapshot] envs_holding=[{named}] deepest_any_env={max_deepest}", flush=True)

        # `done` flows back so OnlineTrainer can log per-episode score/length.
        # Keep on the env device — the trainer immediately moves it back to
        # `agent.device`, which is the same GPU; staying on GPU avoids a
        # round-trip through CPU.
        return trans, env_done_bool

    def _first_call_trans(self):
        # Mirror r2dreamer's expectation that the very first envs.step() call
        # returns reset-style transitions (is_first=True for everyone, no
        # reward yet). On the next call we begin actually stepping.
        self._first_call = False
        zeros_b = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        ones_b = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        trans = self._make_trans_td(
            image_uint8=self._initial_image_uint8,
            mlp_obs=self._initial_mlp,
            reward=torch.zeros(self.num_envs, dtype=torch.float32, device=self.device),
            is_first=ones_b,
            is_last=zeros_b,
            is_terminal=zeros_b,
        )
        self._is_first_next.zero_()
        return trans, zeros_b

    def _make_trans_td(
        self,
        *,
        image_uint8: torch.Tensor,
        mlp_obs: dict[str, torch.Tensor],
        reward: torch.Tensor,
        is_first: torch.Tensor,
        is_last: torch.Tensor,
        is_terminal: torch.Tensor,
    ) -> TensorDict:
        # Match r2dreamer.parallel.ParallelEnv.lift_dim: any 1D entry is
        # unsqueezed to (B, 1) so downstream indexing like `trans[k][:, 0]`
        # works uniformly. Image / mlp keys stay multi-dimensional (each is
        # already (B, *)) and are not touched by lift_dim.
        td_payload: dict[str, torch.Tensor] = {
            "image": image_uint8,
            "reward": reward.unsqueeze(-1),
            "is_first": is_first.unsqueeze(-1),
            "is_last": is_last.unsqueeze(-1),
            "is_terminal": is_terminal.unsqueeze(-1),
        }
        td_payload.update(mlp_obs)
        td = TensorDict(
            td_payload,
            batch_size=(self.num_envs,),
            device=self.device,
        )
        return td


# ---------------------------------------------------------------------------
# DIAMOND_ACTIONS is re-exported here so callers reaching for the action names
# (e.g. logging tools) don't have to import from warpcraft.train.envs and trip the whole
# PPO-flavored module graph just for the lookup table.
# ---------------------------------------------------------------------------

__all__ = [
    "BatchedDiamondEnv",
    "DIAMOND_ACTIONS",
    "DIAMOND_NUM_ACTIONS",
]
