from __future__ import annotations

# Unit test for the FlashSAC replay buffer's storage/round-trip correctness,
# covering the GPU-resident fast path (and the CPU fallback) — the change that
# removes the per-step PCIe stalls. Verifies values round-trip, the ring
# buffer wraps, and samples land on the training device with correct shapes.

import torch

from warpcraft.train.sac.replay import SACReplayBuffer


def _mk(n, val, device):
    return (
        torch.full((n, 4, 4, 3), val, dtype=torch.uint8, device=device),
        torch.full((n, 5), float(val), device=device),
        torch.full((n,), val, dtype=torch.int64, device=device),
        torch.full((n,), float(val), device=device),
        torch.full((n, 4, 4, 3), val + 100, dtype=torch.uint8, device=device),
        torch.full((n, 5), float(val) + 1.0, device=device),
        torch.zeros((n,), dtype=torch.bool, device=device),
    )


def _run_round_trip(device: torch.device):
    buf = SACReplayBuffer(capacity=10, image_shape=(4, 4, 3), mlp_dim=5, device=device)

    buf.add_batch(*_mk(6, 7, device))
    assert len(buf) == 6
    assert int(buf._image[0, 0, 0, 0].item()) == 7
    assert int(buf._action[3].item()) == 7

    # Wrap past capacity (6 + 6 > 10).
    buf.add_batch(*_mk(6, 9, device))
    assert len(buf) == 10

    s = buf.sample(8)
    assert s.image.shape == (8, 4, 4, 3) and s.image.dtype == torch.uint8
    assert s.mlp.shape == (8, 5) and s.action.shape == (8,)
    # Samples land on the training device regardless of storage placement.
    assert s.image.device.type == device.type
    # next_image carries the +100 offset, proving field alignment survives.
    assert torch.all(s.next_image.reshape(8, -1)[:, 0] == s.image.reshape(8, -1)[:, 0] + 100)


def test_sac_replay_round_trip_cpu():
    _run_round_trip(torch.device("cpu"))


def test_sac_replay_round_trip_gpu():
    if not torch.cuda.is_available():
        import pytest
        pytest.skip("no CUDA device")
    _run_round_trip(torch.device("cuda"))
