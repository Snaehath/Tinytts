"""Audio I/O and the log-mel front end.

The mel definition here is the one the Vocos vocoder (BSC-LT/vocos-mel-22khz) was
trained on: Slaney-scale *and* Slaney-normalised filters, f_max = 8 kHz, magnitude
(power=1) STFT, "same" reflect padding. Using a different definition (e.g. torchaudio's
default norm=None) shifts every band by 3.6-5.7 nats and roughly quadruples the
copy-synthesis word error rate.
"""

import math
from pathlib import Path
from typing import Union

import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from tinytts.config import AudioConfig

LOG_SILENCE = math.log(AudioConfig.log_clip)  # log-mel value of digital silence


def load_audio(path: Union[str, Path], sample_rate: int = 22050) -> torch.Tensor:
    """Load a file as a mono float32 tensor of shape [T]."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(data).mean(dim=1)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    return wav


def save_audio(wav: torch.Tensor, path: Union[str, Path], sample_rate: int = 22050) -> None:
    """Save a waveform (any shape that squeezes to [T]) as 16-bit PCM WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = wav.detach().float().cpu().reshape(-1).clamp(-1.0, 1.0)
    sf.write(str(path), wav.numpy(), sample_rate, subtype="PCM_16")


class MelExtractor(nn.Module):
    """Waveform [B, T] or [T] -> log-mel [B, n_mels, frames], frames == T // hop_length."""

    def __init__(self, config: AudioConfig = AudioConfig()):
        super().__init__()
        self.config = config
        self.pad = (config.win_length - config.hop_length) // 2
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=config.n_fft,
            win_length=config.win_length,
            hop_length=config.hop_length,
            f_min=config.f_min,
            f_max=config.f_max,
            n_mels=config.n_mels,
            power=1.0,
            center=False,
            norm="slaney",
            mel_scale="slaney",
        )

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        wav = F.pad(wav.unsqueeze(1), (self.pad, self.pad), mode="reflect").squeeze(1)
        return torch.log(self.mel(wav).clamp(min=self.config.log_clip))
