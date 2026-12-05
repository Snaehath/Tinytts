"""High-level inference API.

    import tinytts
    tts = tinytts.load_model()                      # checkpoints/tinytts.pt
    wav, sr = tts("Hello there. [pause] [slow] This part is slower.")
    tinytts.synthesize("Hello!", "hello.wav")       # one-shot helper
"""

import re
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch

from tinytts.audio import save_audio
from tinytts.config import TinyTTSConfig
from tinytts.model import TinyTTS
from tinytts.text import Pause, PhonemeTokenizer, clean_text, parse_tags
from tinytts.vocoder import Vocoder

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "tinytts.pt"
SENTENCE_GAP_S = 0.15
MAX_WORDS_PER_CHUNK = 35  # the model was trained on clips of <= ~11 s


def split_sentences(text: str) -> List[str]:
    """Split into sentences, then split very long sentences at commas, so every chunk
    stays within the utterance lengths seen in training."""
    chunks = []
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        words = sent.split()
        if len(words) <= MAX_WORDS_PER_CHUNK:
            if sent:
                chunks.append(sent)
            continue
        cur: List[str] = []
        for w in words:
            cur.append(w)
            if (len(cur) >= 12 and w.endswith(",")) or len(cur) >= MAX_WORDS_PER_CHUNK:
                chunks.append(" ".join(cur))
                cur = []
        if cur:
            chunks.append(" ".join(cur))
    return chunks


class Synthesizer:
    def __init__(self, checkpoint: Union[str, Path, None] = None, device: Union[str, torch.device, None] = None):
        path = Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINT
        if not path.exists():
            raise FileNotFoundError(
                f"No TinyTTS checkpoint at {path}. Train one with scripts/train.py "
                "(it writes <run>/tinytts.pt) and copy it to checkpoints/tinytts.pt, or pass checkpoint=...")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if "config" not in ckpt or "model" not in ckpt:
            raise ValueError(f"{path} is not a TinyTTS v1 checkpoint (old A2.x checkpoints are incompatible).")
        self.config = TinyTTSConfig.from_dict(ckpt["config"])
        self.model = TinyTTS(self.config.model)
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["model"].items()})
        self.model.to(self.device).eval()
        self.vocoder = Vocoder().to(self.device)
        self.tokenizer = PhonemeTokenizer()
        self.sample_rate = self.config.audio.sample_rate

    @torch.inference_mode()
    def mel(self, text: str, steps: int = 10, temperature: float = 0.667, pace: float = 1.0) -> torch.Tensor:
        """Single chunk of plain text -> log-mel [80, T]."""
        tokens = torch.tensor(self.tokenizer.encode(clean_text(text)), device=self.device)
        mel, _ = self.model.synthesize(tokens, steps=steps, temperature=temperature, length_scale=pace)
        return mel[0]

    @torch.inference_mode()
    def __call__(self, text: str, steps: int = 10, temperature: float = 0.667, pace: float = 1.0,
                 seed: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """Text (with optional [pause]/[slow]/[fast]/[pace=x] tags) -> (waveform [T] on CPU, sample rate).

        pace > 1 speaks slower, < 1 faster. temperature scales the initial noise (lower =
        more stable, flatter). steps = ODE steps (more = slower, rarely better past ~10).
        """
        if seed is not None:
            torch.manual_seed(seed)
        parsed = parse_tags(text)
        if parsed.ignored:
            print(f"[tinytts] ignoring unsupported tags: {' '.join(parsed.ignored)}")
        pieces: List[torch.Tensor] = []
        gap = torch.zeros(int(SENTENCE_GAP_S * self.sample_rate))
        for item in parsed.items:
            if isinstance(item, Pause):
                pieces.append(torch.zeros(int(item.seconds * self.sample_rate)))
                continue
            for chunk in split_sentences(item.text):
                if not re.search(r"[A-Za-z0-9]", chunk):
                    continue
                mel = self.mel(chunk, steps, temperature, pace * item.pace)
                if pieces:
                    pieces.append(gap)
                pieces.append(self.vocoder(mel.unsqueeze(0))[0].float().cpu())
        wav = torch.cat(pieces) if pieces else torch.zeros(1)
        peak = wav.abs().max()
        if peak > 0.99:
            wav = wav * (0.99 / peak)
        return wav, self.sample_rate

    def save(self, text: str, path: Union[str, Path], **kwargs) -> Path:
        wav, sr = self(text, **kwargs)
        save_audio(wav, path, sr)
        return Path(path)


def load_model(checkpoint: Union[str, Path, None] = None, device=None) -> Synthesizer:
    return Synthesizer(checkpoint, device)


def synthesize(text: str, output_path: Union[str, Path, None] = None, model: Optional[Synthesizer] = None,
               checkpoint: Union[str, Path, None] = None, device=None, **kwargs) -> Tuple[torch.Tensor, int]:
    """One-shot helper. kwargs: steps, temperature, pace, seed."""
    model = model or load_model(checkpoint, device)
    wav, sr = model(text, **kwargs)
    if output_path is not None:
        save_audio(wav, output_path, sr)
    return wav, sr
