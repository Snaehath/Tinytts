"""Vocos neural vocoder (80-band, 22.05 kHz), kept outside the acoustic model.

The vocoder is not a submodule of TinyTTS, so its ~13.5M frozen weights are never
written into TinyTTS checkpoints.
"""

import torch
import torch.nn as nn

VOCOS_REPO = "BSC-LT/vocos-mel-22khz"


class Vocoder(nn.Module):
    def __init__(self, repo_id: str = VOCOS_REPO):
        super().__init__()
        try:
            from huggingface_hub import hf_hub_download
            from vocos.heads import ISTFTHead
            from vocos.models import VocosBackbone
        except ImportError as e:  # pragma: no cover
            raise ImportError("Vocos is required: pip install vocos huggingface_hub") from e

        self.backbone = VocosBackbone(input_channels=80, dim=512, intermediate_dim=1536, num_layers=8)
        self.head = ISTFTHead(dim=512, n_fft=1024, hop_length=256, padding="same")
        state = torch.load(hf_hub_download(repo_id, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        self.backbone.load_state_dict({k[9:]: v for k, v in state.items() if k.startswith("backbone.")})
        self.head.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("head.")})
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """log-mel [B, 80, T] -> waveform [B, T * 256]."""
        if mel.ndim == 2:
            mel = mel.unsqueeze(0)
        return self.head(self.backbone(mel.float()))
