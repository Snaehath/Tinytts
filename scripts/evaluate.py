"""Intelligibility benchmark: synthesize held-out sentences, transcribe with wav2vec2
(torchaudio WAV2VEC2_ASR_BASE_960H) and report corpus WER / CER and speed.

    python scripts/evaluate.py --checkpoint outputs/run1/tinytts.pt
    python scripts/evaluate.py --checkpoint ... --steps 4 8 16 --temperature 0.5 0.667
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torchaudio  # noqa: E402

from tinytts import load_model  # noqa: E402
from tinytts.audio import load_audio, save_audio  # noqa: E402


def _words(s: str):
    return re.sub(r"[^A-Z' ]", " ", s.upper().replace("-", " ")).split()


def _edits(a, b) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[-1]


class ASR:
    def __init__(self, device):
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.model, self.labels, self.device = bundle.get_model().to(device).eval(), bundle.get_labels(), device
        self.resample = torchaudio.transforms.Resample(22050, 16000).to(device)

    @torch.inference_mode()
    def __call__(self, wav: torch.Tensor) -> str:
        em, _ = self.model(self.resample(wav.reshape(1, -1).to(self.device)))
        out, prev = [], None
        for t in em[0].argmax(-1).tolist():
            if t != prev and self.labels[t] != "-":
                out.append(self.labels[t])
            prev = t
        return "".join(out).replace("|", " ").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "eval_manifest_100.json"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--steps", type=int, nargs="+", default=[10])
    ap.add_argument("--temperature", type=float, nargs="+", default=[0.667])
    ap.add_argument("--seed", type=int, default=1000, help="sentence i uses seed + i")
    ap.add_argument("--save_audio", default=None, help="directory to write wavs for the first setting")
    ap.add_argument("--ground_truth", action="store_true", help="also score the real recordings")
    args = ap.parse_args()

    tts = load_model(args.checkpoint)
    asr = ASR(tts.device)
    items = json.load(open(args.manifest, encoding="utf-8"))[: args.n]
    print(f"{len(items)} sentences | params {tts.model.num_parameters() / 1e6:.2f}M")

    if args.ground_truth:
        e = n = 0
        for it in items:
            ref = _words(it["normalized_text"])
            e += _edits(ref, _words(asr(load_audio(ROOT / it["wav_path"].replace("\\", "/")))))
            n += len(ref)
        print(f"ground truth recordings: WER {100 * e / n:.2f}%")

    first = True
    for steps in args.steps:
        for temp in args.temperature:
            we = wn = ce = cn = 0
            audio_s = synth_s = 0.0
            for i, it in enumerate(items):
                text = it["normalized_text"]
                if tts.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                wav, sr = tts(text, steps=steps, temperature=temp, seed=args.seed + i)
                if tts.device.type == "cuda":
                    torch.cuda.synchronize()
                synth_s += time.perf_counter() - t0
                audio_s += len(wav) / sr
                hyp = asr(wav)
                ref_w, hyp_w = _words(text), _words(hyp)
                we += _edits(ref_w, hyp_w)
                wn += len(ref_w)
                ref_c, hyp_c = " ".join(ref_w), " ".join(hyp_w)
                ce += _edits(ref_c, hyp_c)
                cn += len(ref_c)
                if first and args.save_audio:
                    save_audio(wav, Path(args.save_audio) / f"{it['id']}.wav", sr)
            first = False
            print(f"steps {steps:3d} temp {temp:.3f} | WER {100 * we / wn:6.2f}% | CER {100 * ce / cn:6.2f}% "
                  f"| RTF {synth_s / audio_s:.4f}", flush=True)


if __name__ == "__main__":
    main()
