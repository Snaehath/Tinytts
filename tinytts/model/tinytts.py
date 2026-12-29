"""TinyTTS acoustic model.

phonemes -> TextEncoder -> (h, mu) -> MAS alignment (training) / DurationPredictor (inference)
         -> length regulation -> MultiScaleAdapter -> FlowMatching decoder -> log-mel
The vocoder lives outside the model (see tinytts.vocoder).
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from tinytts.audio import LOG_SILENCE
from tinytts.config import ModelConfig
from tinytts.model.alignment import gaussian_log_likelihood, monotonic_alignment_search
from tinytts.model.duration import DurationPredictor, length_regulate
from tinytts.model.encoder import TextEncoder
from tinytts.model.flow import FlowMatching
from tinytts.model.layers import MultiScaleAdapter


@dataclass
class Losses:
    total: torch.Tensor
    flow: torch.Tensor
    prior: torch.Tensor
    duration: torch.Tensor


def sequence_mask(lengths: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
    max_len = max_len or int(lengths.max().item())
    return (torch.arange(max_len, device=lengths.device)[None] < lengths[:, None]).unsqueeze(1).float()


class TinyTTS(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = c = config
        self.encoder = TextEncoder(c.vocab_size, c.enc_dim, c.enc_layers, c.enc_heads, c.enc_ffn_dim,
                                   c.enc_dropout, c.n_mels)
        self.duration = DurationPredictor(c.enc_dim, c.dur_channels, c.dur_kernel, c.dur_dropout)
        self.adapter = MultiScaleAdapter(c.enc_dim, c.adapter_kernels)
        self.flow = FlowMatching(c.n_mels, c.enc_dim, c.flow_dim, c.flow_layers, c.flow_dilations,
                                 c.flow_time_dim, c.flow_dropout, c.sigma_min)
        # global log-mel statistics (set from the training data before training)
        self.register_buffer("mel_mean", torch.tensor(0.0))
        self.register_buffer("mel_std", torch.tensor(1.0))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def normalize(self, mel):
        return (mel - self.mel_mean) / self.mel_std

    def denormalize(self, mel):
        return mel * self.mel_std + self.mel_mean

    def forward(self, tokens, token_lengths, mel, mel_lengths) -> Losses:
        h, mu_x, x_mask = self.encoder(tokens, token_lengths)
        y = self.normalize(mel)
        y_mask = sequence_mask(mel_lengths, y.size(-1))

        # 1. Hard monotonic alignment between text priors and target frames
        #    (autocast off: it would run the matrix products in half precision)
        with torch.autocast(tokens.device.type, enabled=False):
            attn = monotonic_alignment_search(gaussian_log_likelihood(mu_x, y), token_lengths, mel_lengths)
            mu_y = torch.bmm(mu_x.float(), attn)

        # 2. Duration predictor regresses log(frames) of the MAS path (encoder detached)
        target_logw = torch.log(attn.sum(-1).clamp(min=1e-8)) * x_mask.squeeze(1)
        logw = self.duration(h.detach(), x_mask)
        dur_loss = ((logw.float() - target_logw) ** 2).sum() / x_mask.sum()

        # 3. Prior loss: aligned text means should already be a coarse mel
        prior_loss = (0.5 * ((y - mu_y) ** 2 + math.log(2 * math.pi)) * y_mask).sum() / (y_mask.sum() * y.size(1))

        # 4. Flow-matching loss on the decoder
        cond = self.adapter(torch.bmm(h.float(), attn).to(h.dtype), y_mask)
        flow_loss = self.flow.loss(y, mu_y, cond, y_mask)

        return Losses(flow_loss + prior_loss + dur_loss, flow_loss, prior_loss, dur_loss)

    @torch.inference_mode()
    def synthesize(self, tokens: torch.Tensor, steps: int = 10, temperature: float = 0.667,
                   length_scale: float = 1.0, token_lengths: Optional[torch.Tensor] = None):
        """tokens [T] or [B, T] -> (log-mel [B, n_mels, T_mel], frame lengths [B]).
        Padded frames are filled with silence."""
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        if token_lengths is None:
            token_lengths = torch.full((tokens.size(0),), tokens.size(1), device=tokens.device, dtype=torch.long)
        h, mu_x, x_mask = self.encoder(tokens, token_lengths)
        durations = torch.ceil(torch.exp(self.duration(h, x_mask)) * length_scale) * x_mask.squeeze(1)
        mel_lengths = durations.sum(1).long().clamp(min=1)
        y_mask = sequence_mask(mel_lengths)
        mu_y = length_regulate(mu_x, durations)[..., : y_mask.size(-1)]
        cond = self.adapter(length_regulate(h, durations)[..., : y_mask.size(-1)], y_mask)
        y = self.flow.sample(mu_y, cond, y_mask, steps=steps, temperature=temperature)
        return torch.where(y_mask > 0, self.denormalize(y), torch.full_like(y, LOG_SILENCE)), mel_lengths
