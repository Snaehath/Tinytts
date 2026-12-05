"""Training data: a pre-computed cache of (phoneme ids, log-mel) pairs and a
length-bucketed batch sampler that bounds the number of padded frames per batch."""

import random
from pathlib import Path
from typing import Dict, Iterator, List, Sequence

import torch
from torch.utils.data import Dataset, Sampler

from tinytts.audio import LOG_SILENCE
from tinytts.text.tokenizer import PAD_ID


class CachedTTSDataset(Dataset):
    """Items come from `scripts/prepare_data.py`: {"id", "tokens" (int16), "mel" (fp16 [80, T])}."""

    def __init__(self, items: List[Dict]):
        self.items = items
        self.frame_lengths = [it["mel"].shape[-1] for it in items]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        it = self.items[i]
        return it["tokens"].long(), it["mel"].float(), it["id"]


def collate(batch):
    tokens, mels, ids = zip(*batch)
    tok_len = torch.tensor([len(t) for t in tokens])
    mel_len = torch.tensor([m.shape[-1] for m in mels])
    tok = torch.full((len(batch), int(tok_len.max())), PAD_ID, dtype=torch.long)
    mel = torch.full((len(batch), mels[0].shape[0], int(mel_len.max())), LOG_SILENCE, dtype=torch.float32)
    for i, (t, m) in enumerate(zip(tokens, mels)):
        tok[i, : len(t)] = t
        mel[i, :, : m.shape[-1]] = m
    return {"tokens": tok, "token_lengths": tok_len, "mel": mel, "mel_lengths": mel_len, "ids": list(ids)}


class FrameBucketSampler(Sampler[List[int]]):
    """Groups similar-length items so that batch_size * max_len <= max_frames. Batches are
    reshuffled every epoch (call set_epoch)."""

    def __init__(self, lengths: Sequence[int], max_frames: int, shuffle: bool = True, seed: int = 0):
        self.lengths, self.max_frames, self.shuffle, self.seed, self.epoch = lengths, max_frames, shuffle, seed, 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _batches(self) -> List[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        order = sorted(range(len(self.lengths)), key=lambda i: (self.lengths[i], rng.random()))
        batches, cur, cur_max = [], [], 0
        for i in order:
            new_max = max(cur_max, self.lengths[i])
            if cur and new_max * (len(cur) + 1) > self.max_frames:
                batches.append(cur)
                cur, new_max = [], self.lengths[i]
            cur.append(i)
            cur_max = new_max
        if cur:
            batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self._batches())

    def __len__(self) -> int:
        return len(self._batches())


def load_cache(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload["train"], payload["val"], payload["mel_mean"], payload["mel_std"]
