"""Configuration for TinyTTS.

All settings are plain dataclasses so they can be stored inside checkpoints
(as dicts) and rebuilt exactly at load time.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass
class AudioConfig:
    """Mel definition. Must match the Vocos checkpoint (BSC-LT/vocos-mel-22khz) exactly."""

    sample_rate: int = 22050
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 8000.0
    log_clip: float = 1e-5


@dataclass
class ModelConfig:
    """Default size: ~16M parameters (fits training on a 4 GB GPU)."""

    vocab_size: int = 84
    # Text encoder
    enc_dim: int = 256
    enc_layers: int = 6
    enc_heads: int = 4
    enc_ffn_dim: int = 1024
    enc_dropout: float = 0.1
    # Duration predictor
    dur_channels: int = 256
    dur_kernel: int = 3
    dur_dropout: float = 0.1
    # Conditioning adapter (multi-scale depthwise smoothing of expanded text features)
    adapter_kernels: tuple = (3, 7, 15)
    # Flow-matching decoder
    flow_dim: int = 384
    flow_layers: int = 12
    flow_dilations: tuple = (1, 2, 4, 8)
    flow_time_dim: int = 128
    flow_dropout: float = 0.05
    sigma_min: float = 1e-4
    n_mels: int = 80


@dataclass
class TrainConfig:
    max_frames_per_batch: int = 9000  # ~12 clips of 8 s; fits a 4 GB GPU with bf16 autocast
    max_mel_frames: int = 1000  # drop clips longer than this (~11.6 s); LJSpeech max is ~870
    lr: float = 2e-4
    min_lr: float = 2e-5
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.9995
    val_size: int = 100
    seed: int = 1234
    log_every: int = 100
    eval_every: int = 2000
    save_every: int = 2000


@dataclass
class TinyTTSConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {"audio": asdict(self.audio), "model": asdict(self.model)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TinyTTSConfig":
        model = dict(d.get("model", {}))
        for k in ("adapter_kernels", "flow_dilations"):
            if k in model:
                model[k] = tuple(model[k])
        return cls(audio=AudioConfig(**d.get("audio", {})), model=ModelConfig(**model))
