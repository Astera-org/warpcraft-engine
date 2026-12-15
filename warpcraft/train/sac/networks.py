from __future__ import annotations

# Network architectures for FlashSAC on the diamond env.
#
# Three pieces:
#   1. IMPALAEncoder — 3-stage residual CNN that turns (B, 3, 64, 64) uint8
#      images into a 256-d embedding.  Follows the "small" IMPALA recipe
#      (Espeholt et al. 2018), which is the standard go-to for image-RL
#      baselines. The projection width is configurable.
#   2. InvertedResidualBlock — the FlashSAC paper's MLP block: BatchNorm
#      → expand-linear → activation → contract-linear → residual.  Paper
#      stacks 6 of these to ~2.5M parameters in the actor/critic heads.
#   3. FlashActor / FlashCritic — wrap the encoder embedding through
#      `n_blocks` inverted-residual blocks, RMSNorm before the head, then
#      a linear projection to (num_actions,) or scalar Q-per-action.
#
# Normalization is split across forward passes and optimizer steps:
#   * BatchNorm uses batch statistics during training.
#   * Learned RMSNorm rescales features before the heads; it does not
#     guarantee a fixed norm cap or prevent out-of-distribution inputs.
#   * norm.py projects Linear weight rows after optimization.

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization.  Cheaper than LayerNorm
    (no mean subtraction) and per the FlashSAC paper does the
    feature-norm bounding job before the policy / value heads."""

    def __init__(self, dim: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., dim)
        rms = x.pow(2).mean(dim=-1, keepdim=True).clamp(min=self.eps).rsqrt()
        return x * rms * self.weight


class _IMPALAResBlock(nn.Module):
    """Two conv-3×3 residual block, ReLU activation.  Mirrors the
    sub-blocks of the IMPALA encoder."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(x)
        h = self.conv1(h)
        h = F.relu(h)
        h = self.conv2(h)
        return x + h


class IMPALAEncoder(nn.Module):
    """3-stage IMPALA CNN.  Input: (B, 3, H, W) float in [0, 1] (we
    accept uint8 too — see `forward`).  Output: (B, embed_dim) float."""

    def __init__(
        self,
        in_channels: int = 3,
        channels: tuple[int, ...] = (16, 32, 32),
        n_res_blocks: int = 2,
        embed_dim: int = 256,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        stages: list[nn.Module] = []
        prev = in_channels
        h = image_size
        for c in channels:
            stages.append(nn.Conv2d(prev, c, kernel_size=3, padding=1))
            stages.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
            for _ in range(n_res_blocks):
                stages.append(_IMPALAResBlock(c))
            prev = c
            h = (h + 1) // 2
        self.stages = nn.Sequential(*stages)
        self.flatten_dim = prev * h * h
        self.proj = nn.Linear(self.flatten_dim, embed_dim)
        self.out_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        if x.dim() == 4 and x.shape[-1] in (1, 3):
            # NHWC → NCHW for users handing us TF-style layout.
            x = x.permute(0, 3, 1, 2).contiguous()
        h = self.stages(x)
        h = F.relu(h)
        h = h.flatten(start_dim=1)
        return F.relu(self.proj(h))


class InvertedResidualBlock(nn.Module):
    """FlashSAC's residual block: pre-activation BatchNorm → expand
    linear → activation → contract linear → residual.  The BN before
    each nonlinearity is the "gradient stability" lever from the paper.

    Architecture (input dim D, expansion E):
        BN(D) → Linear(D, D*E) → ReLU → Linear(D*E, D) → + residual
    """

    def __init__(self, dim: int, expansion: int = 2) -> None:
        super().__init__()
        inner = int(dim * expansion)
        self.bn = nn.BatchNorm1d(dim)
        self.expand = nn.Linear(dim, inner)
        self.contract = nn.Linear(inner, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # BatchNorm1d needs a (B, D) tensor; we accept that and emit it back.
        h = self.bn(x)
        h = self.expand(h)
        h = F.relu(h)
        h = self.contract(h)
        return x + h


class _FlashTrunk(nn.Module):
    """Shared trunk used by actor and critic: project embed → n_blocks of
    inverted-residual → RMSNorm.  The head (one extra Linear) is added by
    each consumer."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        n_blocks: int,
        expansion: int,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [InvertedResidualBlock(hidden_dim, expansion) for _ in range(n_blocks)]
        )
        self.out_norm = RMSNorm(hidden_dim)

    def forward(self, embed: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(embed)
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)


class FlashActor(nn.Module):
    """Categorical actor.  Outputs logits over `num_actions` flat actions."""

    def __init__(
        self,
        in_dim: int,
        num_actions: int,
        hidden_dim: int,
        n_blocks: int,
        expansion: int,
    ) -> None:
        super().__init__()
        self.trunk = _FlashTrunk(in_dim, hidden_dim, n_blocks, expansion)
        self.head = nn.Linear(hidden_dim, num_actions)

    def forward(self, embed: torch.Tensor) -> torch.Tensor:
        h = self.trunk(embed)
        return self.head(h)


class FlashCritic(nn.Module):
    """Discrete-SAC critic.  Outputs Q(s, ·) — one scalar Q-value per
    action.  Used twin (Q1, Q2) for the clipped double-Q target."""

    def __init__(
        self,
        in_dim: int,
        num_actions: int,
        hidden_dim: int,
        n_blocks: int,
        expansion: int,
    ) -> None:
        super().__init__()
        self.trunk = _FlashTrunk(in_dim, hidden_dim, n_blocks, expansion)
        self.head = nn.Linear(hidden_dim, num_actions)

    def forward(self, embed: torch.Tensor) -> torch.Tensor:
        h = self.trunk(embed)
        return self.head(h)
