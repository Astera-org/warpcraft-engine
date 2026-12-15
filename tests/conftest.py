from __future__ import annotations

# Run the same small integration scenes on CPU and CUDA. CPU-only contributor
# machines skip the CUDA cases; a GPU host exercises both execution paths.
import pytest
import torch


def pytest_addoption(parser):
    parser.addoption("--actor-worlds", type=int, default=2,
                     help="World count for interacting actor determinism acceptance")


@pytest.fixture(params=[
    pytest.param(0, id="cpu"),
    pytest.param(1, id="cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires CUDA")),
])
def execution_mode(request):
    return request.param
