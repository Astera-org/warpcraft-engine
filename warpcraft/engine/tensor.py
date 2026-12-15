# Expose caller-owned Torch tensors through the engine tensor interface.
# Warp adapters share storage; this boundary does not move simulation state.

from __future__ import annotations

import warp as wp


class TensorHandle:
    def __init__(self, tensor):
        self._tensor = tensor

    def to_torch(self):
        return self._tensor

    def to_warp(self, dtype=None):
        return wp.from_torch(self._tensor, dtype=dtype)

    def to_jax(self, dtype=None):
        return wp.to_jax(self.to_warp(dtype=dtype))

    def dev_ptr(self) -> int:
        return int(self._tensor.data_ptr())
