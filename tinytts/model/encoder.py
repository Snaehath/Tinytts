"""Transformer text encoder: phoneme ids -> hidden features and a per-token mel prior."""

import math

import torch
import torch.nn as nn


class SinusoidalPositions(nn.Module):
    def __init__(self, dim: int, max_len: int = 4096):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)]


class EncoderLayer(nn.Module):
    """Pre-LN transformer layer followed by a depthwise conv for local phonetic context."""

    def __init__(self, dim: int, heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, dim))
        self.norm3 = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop(self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)[0])
        h = self.norm3(x).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = x + self.drop(self.conv(h.transpose(1, 2)).transpose(1, 2))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int, layers: int, heads: int, ffn_dim: int, dropout: float,
                 n_mels: int):
        super().__init__()
        self.dim = dim
        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, dim ** -0.5)
        self.pos = SinusoidalPositions(dim)
        self.layers = nn.ModuleList(EncoderLayer(dim, heads, ffn_dim, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.proj_mu = nn.Linear(dim, n_mels)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor):
        """tokens [B, T] -> h [B, dim, T], mu [B, n_mels, T], mask [B, 1, T]."""
        pad_mask = torch.arange(tokens.size(1), device=tokens.device)[None] >= lengths[:, None]
        x = self.pos(self.embed(tokens) * math.sqrt(self.dim))
        for layer in self.layers:
            x = layer(x, pad_mask)
        x = self.norm(x)
        mask = (~pad_mask).unsqueeze(1).to(x.dtype)
        h = x.transpose(1, 2) * mask
        mu = self.proj_mu(x).transpose(1, 2) * mask
        return h, mu, mask
