"""Pre-compute phoneme ids and Vocos-compatible log-mels for LJSpeech.

    python scripts/prepare_data.py --ljspeech data/LJSpeech-1.1 --out data/cache/ljspeech.pt

The 100 sentences in data/eval_manifest_100.json (if present) are held out as the
validation/benchmark set and are never trained on.
"""

import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import g2p_en  # noqa: E402, F401  (before torch: pyarrow, if installed, can crash when loaded after it)
import torch  # noqa: E402

from chirrup.audio import MelExtractor, load_audio  # noqa: E402
from chirrup.config import AudioConfig  # noqa: E402
from chirrup.text import PhonemeTokenizer, clean_text  # noqa: E402

_tok = None
_mel = None


def _work(args):
    global _tok, _mel
    item_id, text, wav_path = args
    if _tok is None:
        torch.set_num_threads(1)
        _tok, _mel = PhonemeTokenizer(), MelExtractor(AudioConfig())
    tokens = torch.tensor(_tok.encode(clean_text(text)), dtype=torch.int16)
    mel = _mel(load_audio(wav_path)).squeeze(0).half()
    return {"id": item_id, "text": text, "tokens": tokens, "mel": mel}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ljspeech", default=str(ROOT / "data" / "LJSpeech-1.1"))
    ap.add_argument("--out", default=str(ROOT / "data" / "cache" / "ljspeech.pt"))
    ap.add_argument("--holdout", default=str(ROOT / "data" / "eval_manifest_100.json"))
    ap.add_argument("--max_frames", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    lj = Path(args.ljspeech)
    with open(lj / "metadata.csv", encoding="utf-8") as f:
        rows = [(r[0], r[2] or r[1], str(lj / "wavs" / f"{r[0]}.wav")) for r in csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE)]
    print(f"{len(rows)} utterances; phonemizing + extracting mels with {args.workers} workers...")

    with Pool(args.workers) as pool:
        items = []
        for i, it in enumerate(pool.imap(_work, rows, chunksize=32)):
            items.append(it)
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(rows)}")

    holdout = set()
    if Path(args.holdout).exists():
        holdout = {x["id"] for x in json.load(open(args.holdout, encoding="utf-8"))}
    usable = [it for it in items if len(it["tokens"]) <= it["mel"].shape[-1] <= args.max_frames]
    print(f"dropped {len(items) - len(usable)} items (too long, or fewer frames than tokens)")
    val = [it for it in usable if it["id"] in holdout]
    train = [it for it in usable if it["id"] not in holdout]
    if not val:  # no manifest: hold out a fixed random 100
        g = torch.Generator().manual_seed(0)
        perm = torch.randperm(len(usable), generator=g).tolist()
        val, train = [usable[i] for i in perm[:100]], [usable[i] for i in perm[100:]]

    allmel = torch.cat([it["mel"].float().flatten() for it in train])
    mean, std = allmel.mean().item(), allmel.std().item()
    print(f"train={len(train)} val={len(val)}  mel mean={mean:.4f} std={std:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train": train, "val": val, "mel_mean": mean, "mel_std": std}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
