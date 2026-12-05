"""TinyTTS command line.

    python speak.py "Hello, this is TinyTTS."                 # -> outputs/generated/output.wav
    python speak.py "Hello. [pause] [slow] Goodbye." -o bye.wav --play
    python speak.py                                            # interactive mode
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tinytts import load_model  # noqa: E402
from tinytts.audio import save_audio  # noqa: E402


def play(path: Path) -> None:
    try:
        if sys.platform == "win32":
            import winsound

            winsound.PlaySound(str(path), winsound.SND_FILENAME)
        elif sys.platform == "darwin":
            import subprocess

            subprocess.run(["afplay", str(path)], check=False)
        else:
            import subprocess

            subprocess.run(["aplay", "-q", str(path)], check=False)
    except Exception as e:  # playback is best-effort
        print(f"(could not play audio: {e})")


def main():
    ap = argparse.ArgumentParser(description="TinyTTS text-to-speech")
    ap.add_argument("text", nargs="?", help="text to speak (omit for interactive mode)")
    ap.add_argument("-o", "--output", help="output .wav path")
    ap.add_argument("-c", "--checkpoint", help="model checkpoint (default: checkpoints/tinytts.pt)")
    ap.add_argument("--steps", type=int, default=10, help="ODE steps (default 10)")
    ap.add_argument("--temperature", type=float, default=0.667, help="noise scale (default 0.667)")
    ap.add_argument("--pace", type=float, default=1.0, help=">1 slower, <1 faster")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--play", action="store_true", help="play the result")
    ap.add_argument("--device", default=None, help="cuda or cpu")
    args = ap.parse_args()

    tts = load_model(args.checkpoint, args.device)
    print(f"TinyTTS ready on {tts.device} ({tts.model.num_parameters() / 1e6:.1f}M params)")
    out_dir = ROOT / "outputs" / "generated"

    def run(text: str, out: Path):
        t0 = time.perf_counter()
        wav, sr = tts(text, steps=args.steps, temperature=args.temperature, pace=args.pace, seed=args.seed)
        dt = time.perf_counter() - t0
        save_audio(wav, out, sr)
        print(f"saved {out}  ({len(wav) / sr:.2f}s audio in {dt * 1000:.0f} ms, RTF {dt / max(len(wav) / sr, 1e-3):.3f})")
        if args.play:
            play(out)

    if args.text:
        run(args.text, Path(args.output) if args.output else out_dir / "output.wav")
        return

    print("Interactive mode: type text and press Enter (empty line or 'quit' to exit).")
    n = 1
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text.lower() in ("quit", "exit", "q"):
            break
        run(text, out_dir / f"speech_{n:03d}.wav")
        n += 1


if __name__ == "__main__":
    main()
