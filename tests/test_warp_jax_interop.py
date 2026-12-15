from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

wp = pytest.importorskip("warp")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from warpcraft.engine.tensor import TensorHandle


def test_tensor_handle_to_jax_round_trips_same_storage_pointer() -> None:
    pytest.importorskip("jax")
    wp.init()

    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    handle = TensorHandle(tensor)

    jax_view = handle.to_jax()
    roundtrip = wp.to_torch(wp.from_jax(jax_view))

    assert tensor.data_ptr() == roundtrip.data_ptr()
    tensor[0, 0] = 77.0
    assert float(roundtrip[0, 0].item()) == pytest.approx(77.0)
