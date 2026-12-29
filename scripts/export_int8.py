"""Convert a trained fp16 checkpoint into the smaller 8-bit release file.

    python scripts/export_int8.py outputs/run1/tinytts.pt checkpoints/tinytts.pt
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from tinytts.quantize import quantize_state, restore_state  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()

    ckpt = torch.load(args.input, map_location="cpu", weights_only=True)
    ckpt["model"] = quantize_state(restore_state(ckpt["model"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    size_in = args.input.stat().st_size
    torch.save(ckpt, args.output)
    print(f"{args.input} ({size_in / 1e6:.1f} MB) -> {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
