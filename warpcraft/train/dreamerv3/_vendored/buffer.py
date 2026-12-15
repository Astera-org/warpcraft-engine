import torch
from torchrl.data.replay_buffers import LazyTensorStorage, ReplayBuffer
from torchrl.data.replay_buffers.samplers import SliceSampler


class Buffer:
    def __init__(self, config):
        self.device = torch.device(config.device)
        self.storage_device = torch.device(config.storage_device)
        self.batch_size = int(config.batch_size)
        self.batch_length = int(config.batch_length)
        self.num_eps = 0

        # Value-prioritized replay (optional, default off): collect from many
        # envs, but bias the world-model's training samples toward valuable
        # (deep-milestone) trajectories. We keep the proven uniform SliceSampler
        # for trajectory-aware slicing and do the prioritization in pure torch:
        # oversample K x more slices uniformly, then subselect `batch_size` of
        # them weighted by each slice's max `milestone_depth` (+ a floor that
        # guarantees coverage of shallow states — critical so the world model
        # doesn't collapse onto the success manifold). `milestone_depth` is a
        # stored field, NOT an agent observation, so no hint is injected.
        self._prioritized = bool(getattr(config, "prioritized_replay", False))
        self._prio_oversample = max(1, int(getattr(config, "prioritized_oversample", 4)))
        self._prio_alpha = float(getattr(config, "prioritized_alpha", 1.0))
        self._prio_floor = float(getattr(config, "prioritized_floor", 1.0))
        self._draw_slices = self.batch_size * (self._prio_oversample if self._prioritized else 1)
        self._dbg_counter = 0

        self._buffer = ReplayBuffer(
            storage=LazyTensorStorage(max_size=config.max_size, device=self.storage_device, ndim=2),
            sampler=SliceSampler(
                num_slices=self._draw_slices, end_key=None, traj_key="episode",
                truncated_key=None, strict_length=True,
            ),
            prefetch=0,
            batch_size=self._draw_slices * (self.batch_length + 1),  # +1 for context
        )

    def add_transition(self, data):
        # This is batched data and lifted for storage.
        # (B, ...) -> (B, 1, ...)
        self._buffer.extend(data.unsqueeze(1))

    def sample(self):
        sample_td, info = self._buffer.sample(return_info=True)
        # The sampler returns a flattened batch of length draw_slices*(T+1).
        # (draw_slices*(T+1), ...) -> (draw_slices, T+1, ...)
        n = self._draw_slices
        sample_td = sample_td.view(n, self.batch_length + 1)
        index_full = [ind.view(n, self.batch_length + 1) for ind in info["index"]]

        if self._prioritized:
            # Value of a slice = the deepest milestone reached anywhere in it.
            depth = sample_td["milestone_depth"].squeeze(-1).to(torch.float32)  # (n, T+1)
            slice_val = depth.amax(dim=1)  # (n,)
            weights = (slice_val + self._prio_floor).clamp_(min=1e-6) ** self._prio_alpha
            sel = torch.multinomial(weights, self.batch_size, replacement=False)
            self._log_prioritization(slice_val, sel)
            sample_td = sample_td[sel]
            index_full = [ind[sel] for ind in index_full]

        src_dev = sample_td.device
        if src_dev.type == "cpu" and self.device.type == "cuda":
            sample_td = sample_td.pin_memory().to(self.device, non_blocking=True)
        elif src_dev != self.device:
            sample_td = sample_td.to(self.device, non_blocking=True)
        # The initial ones are used only to extract the latent vector
        initial = (sample_td["stoch"][:, 0], sample_td["deter"][:, 0])
        data = sample_td[:, 1:]
        data.set_("action", sample_td["action"][:, :-1])  # action is 1 step back
        index = [ind[:, 1:] for ind in index_full]
        return data, index, initial

    def _log_prioritization(self, slice_val: torch.Tensor, sel: torch.Tensor) -> None:
        # Periodic sanity check that prioritization is actually biasing toward
        # deeper trajectories: selected mean depth should exceed the pool mean.
        self._dbg_counter += 1
        if self._dbg_counter % 500 == 0:
            pool = float(slice_val.mean().item())
            picked = float(slice_val[sel].mean().item())
            print(
                f"[replay/prioritized] pool_mean_depth={pool:.3f} "
                f"selected_mean_depth={picked:.3f} (oversample={self._prio_oversample}, "
                f"alpha={self._prio_alpha}, floor={self._prio_floor})",
                flush=True,
            )

    def update(self, index, stoch, deter):
        # Flatten the data
        index = [ind.reshape(-1) for ind in index]
        # (B, T, S, K) -> (B*T, S, K)
        stoch = stoch.reshape(-1, *stoch.shape[2:])
        # (B, T, D) -> (B*T, D)
        deter = deter.reshape(-1, *deter.shape[2:])
        # In storage, the length is the first dimension, and the batch (number of environments) is the second dimension.
        self._buffer[index[1], index[0]].set_("stoch", stoch)
        self._buffer[index[1], index[0]].set_("deter", deter)

    def count(self):
        if self._buffer.storage.shape is None:
            return 0
        return self._buffer.storage.shape.numel()
