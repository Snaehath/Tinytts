# TinyTTS

A small (~18M parameter) English text-to-speech model that **trains and runs on a 4 GB GPU**
(developed on an RTX 3050 Laptop). Single neutral female voice (LJSpeech).

```
text ─► normalise ─► g2p (ARPAbet) ─► Transformer encoder ─► durations ─► length regulation
     ─► multi-scale conv adapter ─► flow-matching mel decoder (10 Euler steps) ─► Vocos vocoder ─► 22.05 kHz audio
```

## Results

Held-out benchmark: 100 LJSpeech sentences never seen in training (`data/eval_manifest_100.json`),
transcribed with wav2vec2-base-960h. Corpus word error rate; lower is better.

| System | WER |
|---|---|
| Real recordings | 3.6% |
| TinyTTS v1 (this repo, 10 steps, step 22k of training) | 5.8% |
| Old v0.2.1 (A2.1) checkpoint | 48.5% |

Speed: real-time factor 0.04 (≈25× faster than real time) on the RTX 3050 Laptop GPU. Training peak VRAM: 1.7 GB.

## Install

```bash
pip install -r requirements.txt
pip install -e .
```

The vocoder weights (`BSC-LT/vocos-mel-22khz`) download from Hugging Face on first use.
Download `tinytts.pt` (~36 MB) from the GitHub release and put it at `checkpoints/tinytts.pt`
(or pass a path).

## Use

```python
import tinytts

tts = tinytts.load_model()                     # loads checkpoints/tinytts.pt
wav, sr = tts("Hello! This is TinyTTS.")       # wav: 1-D float tensor
tts.save("The quick brown fox. [pause] [slow] Jumps over the lazy dog.", "fox.wav")
```

```bash
python speak.py "Hello, this is TinyTTS." -o hello.wav --play
python speak.py            # interactive
```

Options: `steps` (ODE steps, default 10), `temperature` (noise scale, default 0.667; lower =
steadier/flatter), `pace` (>1 slower), `seed`.

Inline tags that work: `[pause]`, `[short pause]`, `[long pause]`, `[pause=0.8]`, `[slow]`,
`[fast]`, `[pace=1.2]`. Other tags (e.g. `[whisper]`) are removed and reported: the model only
knows one neutral reading voice.

## Train your own

```bash
# 1. LJSpeech-1.1 into data/LJSpeech-1.1, then (≈10 min, 12 CPU workers):
python scripts/prepare_data.py
# 2. Train (resumable: rerun the same command after stopping). ~3 it/s on an RTX 3050 Laptop (keep it cool: thermal throttling halves this).
python scripts/train.py --run outputs/run1 --max_steps 80000
# 3. Benchmark
python scripts/evaluate.py --checkpoint outputs/run1/tinytts.pt
cp outputs/run1/tinytts.pt checkpoints/tinytts.pt
```

`--max_frames` (default 9000 padded mel frames per batch) is the VRAM knob: 9000 ≈ 1.7 GB.
Training uses bf16 autocast, EMA weights and a frame-bounded length-bucketed sampler.
`outputs/<run>/tinytts.pt` is the fp16 EMA release file (~36 MB); `last.pt` holds optimizer state.

Tests: `pytest tests`.

## Layout

```
tinytts/
  config.py        audio / model / training settings
  audio.py         audio I/O and the Vocos-matched log-mel front end
  text/            normaliser, tags, phoneme tokenizer (fixed vocabulary)
  model/           encoder, MAS (numba), duration predictor, adapter, flow decoder, TinyTTS
  vocoder.py       Vocos wrapper (kept outside the model / checkpoint)
  data.py          cached dataset + frame-bucket sampler
  synthesizer.py   load_model / synthesize / Synthesizer
scripts/           prepare_data.py, train.py, evaluate.py
speak.py           command-line interface
```

## Limitations

- English only, one speaker, one neutral style; no emotion or whisper control.
- Pronunciation of rare names and abbreviations depends on g2p_en and the normaliser.
- Long inputs are split into sentences (and long sentences at commas) and joined with short gaps.

## What changed from v0.2.x

v1 is a rewrite after an audit. Old checkpoints are incompatible. The main bugs fixed:

1. **Wrong mel definition for the vocoder.** Mels used unnormalised filters, but Vocos expects
   Slaney-normalised filters: every band was 3.6–5.7 nats off. Copy-synthesis WER of *real*
   recordings went from 3.2% to 12.6% through this alone, and correcting just this for the old
   checkpoint dropped its WER from 48.5% to 32.1%.
2. Flow-matching time embedding was almost constant over t∈[0,1] (no ×1000 scale).
3. GroupNorm statistics and convolutions included padded frames, so training ≠ inference.
4. Mel targets were not normalised; MAS likelihood ran in fp16 with a learned σ.
5. Mels were truncated at 800 frames without truncating the text (forced bad alignments).
6. `<pause>` went through g2p as letters; `[slow]`/`[fast]` were parsed but ignored;
   benchmark sentences used a hard-coded phoneme table.
7. Shipped checkpoint no longer loaded with the working-tree code; checkpoints contained the
   vocoder weights (137 MB); MAS was a per-frame Python loop on GPU.

## License

Code: MIT. Data: LJSpeech-1.1 (public domain).
