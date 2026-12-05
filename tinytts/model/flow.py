"""Conditional flow-matching (OT-CFM) mel decoder with a dilated-conv velocity network."""

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from tinytts.model.layers import ChannelLayerNorm, TimeEmbedding


class FlowBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int, time_dim: int, dilation: int, dropout: float):
        super().__init__()
        self.norm1 = ChannelLayerNorm(dim)
        self.conv1 = nn.Conv1d(dim, dim, 3, padding=dilation, dilation=dilation)
        self.cond = nn.Conv1d(cond_dim, dim, 1)
        self.time = nn.Linear(time_dim, dim)
        self.norm2 = ChannelLayerNorm(dim)
        self.conv2 = nn.Conv1d(dim, dim, 3, padding=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, cond, t_emb):
        h = self.conv1(F.silu(self.norm1(x)) * mask)
        h = h + self.cond(cond) + self.time(t_emb).unsqueeze(-1)
        h = self.conv2(self.drop(F.silu(self.norm2(h))) * mask)
        return (x + h) * mask


class VelocityNet(nn.Module):
    """v(x_t, t | mu, cond): input is [x_t ; mu] so the decoder always sees the coarse
    prior mel, plus per-block text conditioning and time embedding."""

    def __init__(self, n_mels: int, cond_dim: int, dim: int, layers: int, dilations: Sequence[int],
                 time_dim: int, dropout: float):
        super().__init__()
        self.time_emb = TimeEmbedding(time_dim)
        self.in_proj = nn.Conv1d(2 * n_mels, dim, 3, padding=1)
        self.blocks = nn.ModuleList(
            FlowBlock(dim, cond_dim, time_dim, dilations[i % len(dilations)], dropout) for i in range(layers))
        self.out_norm = ChannelLayerNorm(dim)
        self.out_proj = nn.Conv1d(dim, n_mels, 3, padding=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, t, mu, cond, mask):
        t_emb = self.time_emb(t)
        # zero the padding first so convolutions see exactly what they see at inference
        x, mu, cond = x * mask, mu * mask, cond * mask
        h = self.in_proj(torch.cat([x, mu], dim=1)) * mask
        for block in self.blocks:
            h = block(h, mask, cond, t_emb)
        return self.out_proj(F.silu(self.out_norm(h)) * mask) * mask


class FlowMatching(nn.Module):
    def __init__(self, n_mels: int, cond_dim: int, dim: int, layers: int, dilations: Sequence[int],
                 time_dim: int, dropout: float, sigma_min: float = 1e-4):
        super().__init__()
        self.sigma_min = sigma_min
        self.net = VelocityNet(n_mels, cond_dim, dim, layers, dilations, time_dim, dropout)

    def loss(self, x1, mu, cond, mask):
        """x1: target (normalised) mel [B, n_mels, T]. Returns masked MSE on the velocity."""
        b = x1.size(0)
        t = torch.rand(b, device=x1.device, dtype=torch.float32)
        tt = t.view(b, 1, 1)
        x0 = torch.randn_like(x1)
        xt = (1 - (1 - self.sigma_min) * tt) * x0 + tt * x1
        target = x1 - (1 - self.sigma_min) * x0
        pred = self.net(xt, t, mu, cond, mask)
        return ((pred.float() - target) ** 2 * mask).sum() / (mask.sum() * x1.size(1))

    @torch.no_grad()
    def sample(self, mu, cond, mask, steps: int = 10, temperature: float = 0.667):
        """Euler integration from t=0 (noise) to t=1 (mel)."""
        x = torch.randn_like(mu) * temperature
        t_grid = torch.linspace(0, 1, steps + 1, device=mu.device)
        for i in range(steps):
            t = t_grid[i].expand(mu.size(0))
            x = x + (t_grid[i + 1] - t_grid[i]) * self.net(x, t, mu, cond, mask)
        return x
