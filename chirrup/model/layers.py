"""Shared layers. All normalisation is per-frame (over channels only), so padding never
leaks into the statistics and training behaves exactly like inference."""

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channel axis of a [B, C, T] tensor."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class TimeEmbedding(nn.Module):
    """Sinusoidal embedding of flow time t in [0, 1].

    t is scaled by 1000 first: with t in [0, 1] the highest sinusoid frequency (1 rad)
    would barely change across the whole range, leaving the network almost blind to t.
    """

    def __init__(self, dim: int, scale: float = 1000.0):
        super().__init__()
        self.dim, self.scale = dim, scale
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = self.scale * t.float()[:, None] * freqs[None]
        return self.mlp(torch.cat([args.sin(), args.cos()], dim=-1))


class MultiScaleAdapter(nn.Module):
    """Smooths the piecewise-constant, length-regulated text features with parallel
    depthwise convolutions of several widths. Zero-initialised residual => identity at init."""

    def __init__(self, channels: int, kernels: Sequence[int]):
        super().__init__()
        self.norm = ChannelLayerNorm(channels)
        self.branches = nn.ModuleList(
            nn.Conv1d(channels, channels, k, padding=k // 2, groups=channels) for k in kernels)
        self.proj = nn.Conv1d(channels * len(kernels), channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x) * mask
        h = F.gelu(torch.cat([b(h) for b in self.branches], dim=1))
        return (x + self.proj(h)) * mask
