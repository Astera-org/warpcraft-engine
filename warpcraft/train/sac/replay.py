from __future__ import annotations

# Off-policy replay buffer for FlashSAC.
#
# Storage placement (the throughput-critical choice):
#   The env produces transitions on the GPU and every gradient update samples
#   them back to the GPU. If the ring buffer lives on the host, *every* env-step
#   pays a blocking GPU→CPU copy of the whole batch, and *every* sample pays a
#   CPU→GPU copy — at UTD≫1 that is several PCIe crossings per step and the GPU
#   stalls (spiky, low utilization). So we keep the buffer **on the GPU whenever
#   it comfortably fits** and fall back to pinned host memory only when it would
#   crowd out the model (large images / small GPU).
#
#   Footprint (capacity C, image H×W×C_ch uint8, mlp D float32):
#     2·C·(H·W·C_ch)  bytes  (image + next_image)
#   + 2·C·D·4         bytes  (mlp + next_mlp)
#   + C·(8+4+1)       bytes  (action/reward/done)
#   For diamond at 32×32, 1M cap, D≈387 that's about 8.62 GiB; at 64×64 it is about 25.78 GiB.
#   These estimates exclude model, allocator and simulation storage.
#
# Action combinations: stored as the FLAT integer action (0…24 for diamond),
# matching env.step() and the discrete-SAC loss.

from dataclasses import dataclass

import torch


# Use the GPU for the buffer only if its estimated size stays under this
# fraction of total device memory (leaving room for model + optimizer +
# activations + the live env). Otherwise fall back to pinned host memory.
_GPU_BUFFER_MEM_FRACTION = 0.5


@dataclass
class ReplaySample:
    """Names the fields that come back from `SACReplayBuffer.sample()` —
    keeps the call sites self-documenting rather than playing index
    Whack-a-Mole on a tuple."""

    image: torch.Tensor          # (B, H, W, 3) uint8
    mlp: torch.Tensor            # (B, mlp_dim) float32
    action: torch.Tensor         # (B,) int64
    reward: torch.Tensor         # (B,) float32
    next_image: torch.Tensor     # (B, H, W, 3) uint8
    next_mlp: torch.Tensor       # (B, mlp_dim) float32
    done: torch.Tensor           # (B,) bool — True if next state is terminal


def _estimated_bytes(capacity, image_shape, mlp_dim) -> int:
    h, w, c = image_shape
    img = capacity * h * w * c            # uint8, ×2 for image+next_image below
    mlp = capacity * max(1, mlp_dim) * 4  # float32, ×2 below
    scalars = capacity * (8 + 4 + 1)      # action int64 + reward f32 + done bool
    return 2 * img + 2 * mlp + scalars


def _choose_store_device(device: torch.device, est_bytes: int) -> torch.device:
    # Keep the buffer on-GPU when it fits comfortably; else pinned host memory.
    if device.type != "cuda" or not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        total = torch.cuda.get_device_properties(device).total_memory
    except Exception:
        return torch.device("cpu")
    if est_bytes < _GPU_BUFFER_MEM_FRACTION * total:
        return device
    return torch.device("cpu")


class SACReplayBuffer:
    """Ring-buffer replay sized to `capacity` transitions.  `add_batch` ingests
    one env-step's (N,) batch as a contiguous slice; `sample` pulls a uniform
    (B,) batch. Storage lives on the GPU when it fits (no per-step PCIe copies),
    otherwise on pinned host memory with async H2D on sample."""

    def __init__(
        self,
        capacity: int,
        image_shape: tuple[int, int, int],   # (H, W, C)
        mlp_dim: int,
        device: torch.device,
        store_dtype_image: torch.dtype = torch.uint8,
    ) -> None:
        self.capacity = int(capacity)
        self.device = device
        self.mlp_dim = int(mlp_dim)
        self.image_shape = tuple(image_shape)
        self.store_dtype_image = store_dtype_image

        est = _estimated_bytes(self.capacity, self.image_shape, self.mlp_dim)
        self._store_device = _choose_store_device(device, est)
        self._on_gpu = self._store_device.type == "cuda"
        # Pin host allocations only when stored on CPU (enables async H2D).
        pin = (not self._on_gpu) and torch.cuda.is_available()
        print(
            f"[FlashSAC] replay buffer on {self._store_device} "
            f"(~{est / (1024 ** 3):.1f} GiB, capacity={self.capacity})",
            flush=True,
        )

        def _alloc(*shape, dtype):
            return torch.empty(shape, dtype=dtype, device=self._store_device, pin_memory=pin)

        self._image = _alloc(self.capacity, *self.image_shape, dtype=self.store_dtype_image)
        self._next_image = _alloc(self.capacity, *self.image_shape, dtype=self.store_dtype_image)
        self._mlp = _alloc(self.capacity, self.mlp_dim, dtype=torch.float32)
        self._next_mlp = _alloc(self.capacity, self.mlp_dim, dtype=torch.float32)
        self._action = _alloc(self.capacity, dtype=torch.int64)
        self._reward = _alloc(self.capacity, dtype=torch.float32)
        self._done = _alloc(self.capacity, dtype=torch.bool)

        self._head = 0
        self._size = 0

    # --- ingest ---------------------------------------------------------------

    def add_batch(
        self,
        image: torch.Tensor,
        mlp: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_image: torch.Tensor,
        next_mlp: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        """Ingest a batch of transitions, one per parallel env.  Wraps around
        the ring boundary at capacity. When the buffer is GPU-resident this is
        a pure device-to-device write (no PCIe, no sync); on the CPU-fallback
        path it copies host-ward, as before."""
        n = int(image.shape[0])
        assert image.shape[1:] == self.image_shape, (
            f"image shape {tuple(image.shape[1:])} != configured {self.image_shape}"
        )

        sd = self._store_device
        nb = self._on_gpu  # device→device can be non_blocking; host copies stay sync
        image_s = image.detach().to(sd, dtype=self.store_dtype_image, non_blocking=nb)
        next_image_s = next_image.detach().to(sd, dtype=self.store_dtype_image, non_blocking=nb)
        mlp_s = mlp.detach().to(sd, dtype=torch.float32, non_blocking=nb)
        next_mlp_s = next_mlp.detach().to(sd, dtype=torch.float32, non_blocking=nb)
        action_s = action.detach().to(sd, dtype=torch.int64, non_blocking=nb)
        reward_s = reward.detach().to(sd, dtype=torch.float32, non_blocking=nb)
        done_s = done.detach().to(sd, dtype=torch.bool, non_blocking=nb)

        end = self._head + n
        if end <= self.capacity:
            sl = slice(self._head, end)
            self._image[sl] = image_s
            self._next_image[sl] = next_image_s
            self._mlp[sl] = mlp_s
            self._next_mlp[sl] = next_mlp_s
            self._action[sl] = action_s
            self._reward[sl] = reward_s
            self._done[sl] = done_s
        else:
            # Two-segment wrap.
            first = self.capacity - self._head
            second = n - first
            self._image[self._head:] = image_s[:first]
            self._image[:second] = image_s[first:]
            self._next_image[self._head:] = next_image_s[:first]
            self._next_image[:second] = next_image_s[first:]
            self._mlp[self._head:] = mlp_s[:first]
            self._mlp[:second] = mlp_s[first:]
            self._next_mlp[self._head:] = next_mlp_s[:first]
            self._next_mlp[:second] = next_mlp_s[first:]
            self._action[self._head:] = action_s[:first]
            self._action[:second] = action_s[first:]
            self._reward[self._head:] = reward_s[:first]
            self._reward[:second] = reward_s[first:]
            self._done[self._head:] = done_s[:first]
            self._done[:second] = done_s[first:]

        self._head = end % self.capacity
        self._size = min(self._size + n, self.capacity)

    # --- query ----------------------------------------------------------------

    def __len__(self) -> int:
        return self._size

    def sample(self, batch_size: int) -> ReplaySample:
        """Uniform-random batch on the training device.  GPU-resident path is a
        device gather into a new batch (no host transfer); host-fallback path async-copies to GPU."""
        assert self._size > 0, "cannot sample from empty buffer"
        idx = torch.randint(0, self._size, (batch_size,), device=self._store_device)
        nb = not self._on_gpu  # only the host→device copy benefits from non_blocking

        def _take(buf: torch.Tensor) -> torch.Tensor:
            out = buf[idx]
            return out if self._on_gpu else out.to(self.device, non_blocking=nb)

        return ReplaySample(
            image=_take(self._image),
            mlp=_take(self._mlp),
            action=_take(self._action),
            reward=_take(self._reward),
            next_image=_take(self._next_image),
            next_mlp=_take(self._next_mlp),
            done=_take(self._done),
        )
