from __future__ import annotations

# Normalize each Linear weight row after an optimizer update.
# Only Linear matrices are projected; convolution, normalization parameters
# and biases keep their learned values. Near-zero rows use an epsilon floor.

from contextlib import contextmanager

import torch
import torch.nn as nn


@torch.no_grad()
def project_linear_weights_to_unit_sphere(
    module: nn.Module, eps: float = 1.0e-8
) -> None:
    """Normalize Linear weight rows in place using max(L2 norm, eps).

    Nonzero rows above eps have unit norm. Smaller rows stay below unit norm;
    this scales short rows up as well as long rows down, unlike ball clipping."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            w = m.weight.data  # (out_features, in_features)
            norm = w.norm(dim=-1, keepdim=True).clamp_min(eps)
            w.div_(norm)


@torch.no_grad()
def soft_update_target(
    target: nn.Module, source: nn.Module, tau: float
) -> None:
    """Polyak / EMA update: target ← (1−τ) · target + τ · source.

    Used to update the target critics after each gradient step.
    With τ = 0.01 (FlashSAC default) the target tracks the source
    on a ~100-step timescale — slow enough for stable Q targets,
    fast enough that target-source gap doesn't pile up across the
    long training horizons we run."""
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)
    # BatchNorm running statistics follow the source the same way; batch
    # counters are copied. Only weights used to move, so the targets'
    # statistics came from their own forward passes instead.
    for tb, sb in zip(target.buffers(), source.buffers()):
        if tb.is_floating_point():
            tb.mul_(1.0 - tau).add_(sb, alpha=tau)
        else:
            tb.copy_(sb)


@contextmanager
def frozen_batch_norm_statistics(*modules: nn.Module):
    """Normalize with each batch's own statistics, as training mode does,
    without folding the batch into the running statistics.

    For forward passes that only evaluate (target values, the critics'
    view of the actor's batch): each update used to count its batch into
    the running statistics twice, and the targets kept statistics of their
    own."""
    layers = [layer for module in modules for layer in module.modules()
              if isinstance(layer, nn.modules.batchnorm._BatchNorm)]
    momenta = [layer.momentum for layer in layers]
    for layer in layers:
        layer.momentum = 0.0
    try:
        yield
    finally:
        for layer, momentum in zip(layers, momenta):
            layer.momentum = momentum
