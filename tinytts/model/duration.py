"""Duration predictor and length regulation."""

import torch
import torch.nn as nn

from tinytts.model.layers import ChannelLayerNorm


class DurationPredictor(nn.Module):
    """Predicts log(duration in frames) per token from (detached) encoder features."""

    def __init__(self, in_dim: int, channels: int, kernel: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, channels, kernel, padding=kernel // 2)
        self.norm1 = ChannelLayerNorm(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel, padding=kernel // 2)
        self.norm2 = ChannelLayerNorm(channels)
        self.proj = nn.Conv1d(channels, 1, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """h [B, C, T], mask [B, 1, T] -> log durations [B, T]."""
        x = self.drop(self.norm1(torch.relu(self.conv1(h * mask))))
        x = self.drop(self.norm2(torch.relu(self.conv2(x * mask))))
        return (self.proj(x * mask) * mask).squeeze(1)


def length_regulate(h: torch.Tensor, durations: torch.Tensor) -> torch.Tensor:
    """Expand token features by integer durations. h [B, C, T_text], durations [B, T_text]
    -> [B, C, T_mel] (zero-padded to the longest item), via a 0/1 path matrix."""
    durations = durations.long()
    cum = torch.cumsum(durations, dim=1)  # [B, T_text]
    t_mel = max(int(cum[:, -1].max().item()), 1)
    frames = torch.arange(t_mel, device=h.device)[None, None, :]  # [1, 1, T_mel]
    path = (frames < cum.unsqueeze(-1)) & (frames >= (cum - durations).unsqueeze(-1))
    return torch.bmm(h, path.to(h.dtype))
