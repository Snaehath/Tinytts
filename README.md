# TinyTTS

A small English text-to-speech model (18M parameters, 36 MB checkpoint) that trains and runs on a
4 GB GPU. It speaks in one neutral female voice, trained on the LJSpeech dataset.

```
text → normalise → phonemes (g2p_en) → Transformer encoder → durations
     → flow-matching mel decoder → Vocos vocoder → 22.05 kHz audio
```

## Results

Measured on 100 LJSpeech sentences that were held out from training (`data/eval_manifest_100.json`).
Intelligibility is the word error rate (WER) of the wav2vec2-base-960h speech recogniser on the
audio; lower is better.

| Audio | WER |
|---|---|
| Real recordings | 3.6% |
| TinyTTS (10 decoder steps) | 5.8% |

- Speed: about 25× faster than real time on an RTX 3050 Laptop GPU (real-time factor 0.04).
- Training memory: 1.7 GB peak VRAM.

## Install

Requires Python 3.9+ and PyTorch 2.1+.

```bash
git clone https://github.com/Snaehath/Tinytts.git
cd Tinytts
pip install -r requirements.txt
pip install -e .
```

1. Download `tinytts.pt` from the [v1.0.0 release](https://github.com/Snaehath/Tinytts/releases/tag/v1.0.0)
   and place it at `checkpoints/tinytts.pt`:

   ```bash
   mkdir -p checkpoints
   curl -L -o checkpoints/tinytts.pt https://github.com/Snaehath/Tinytts/releases/download/v1.0.0/tinytts.pt
   ```

2. The vocoder (`BSC-LT/vocos-mel-22khz`) downloads from Hugging Face automatically on first use.

## Usage

### Command line

```bash
python speak.py "Hello, this is TinyTTS."                 # writes outputs/generated/output.wav
python speak.py "Hello there." -o hello.wav --play        # choose the file and play it
python speak.py                                            # interactive mode
```

| Option | Default | Effect |
|---|---|---|
| `-o, --output` | `outputs/generated/output.wav` | Output WAV path |
| `-c, --checkpoint` | `checkpoints/tinytts.pt` | Model file |
| `--steps` | 10 | Decoder steps. Fewer is faster; more than 10 rarely helps |
| `--temperature` | 0.667 | Variation. Lower is steadier and flatter |
| `--pace` | 1.0 | Speaking rate. Above 1 is slower |
| `--seed` | random | Makes the output repeatable |
| `--device` | auto | `cuda` or `cpu` |
| `--play` | off | Plays the result |

### Python

```python
import tinytts

tts = tinytts.load_model()                    # or load_model("path/to/tinytts.pt", device="cpu")
wav, sr = tts("Hello! This is TinyTTS.")      # wav is a 1-D float tensor, sr = 22050
tts.save("Good morning.", "morning.wav", pace=1.1, seed=0)
```

### Inline tags

| Tag | Effect |
|---|---|
| `[pause]`, `[short pause]`, `[long pause]` | 0.35 s, 0.15 s or 0.8 s of silence |
| `[pause=0.5]` | Silence of the given length in seconds (up to 5) |
| `[slow]`, `[fast]`, `[normal]` | Speaking rate for the text that follows |
| `[pace=1.2]` | Speaking-rate multiplier for the text that follows (0.5–2) |

Other tags are removed and reported, since the model has only one speaking style.

```bash
python speak.py "Welcome back. [pause] [slow] Let's begin."
```

The input is normalised before synthesis:
- Numbers, ordinals, currency, percentages and common abbreviations are spoken as words.
- Long text is split into sentences.

## Training

1. Prepare the data. Download [LJSpeech-1.1](https://keithito.com/LJ-Speech-Dataset/) and extract it to `data/LJSpeech-1.1`, then build the training cache (about 10 minutes):

   ```bash
   python scripts/prepare_data.py
   ```

2. Train. The run is resumable: stop at any time, then run the same command again.

   ```bash
   python scripts/train.py --run outputs/run1 --max_steps 80000
   ```

3. Evaluate and install the trained model.

   ```bash
   python scripts/evaluate.py --checkpoint outputs/run1/tinytts.pt --ground_truth
   cp outputs/run1/tinytts.pt checkpoints/tinytts.pt
   ```

Notes:
- `--max_frames` (default 9000) caps the padded mel frames per batch and is the VRAM control. 9000 uses about 1.7 GB.
- Training uses bf16 autocast, EMA weights and length-bucketed batches.
- On an RTX 3050 Laptop GPU it runs at about 3 steps/s; overheating can halve that.
- `outputs/<run>/tinytts.pt` holds the fp16 EMA weights used for inference.
- `outputs/<run>/last.pt` holds the full training state used to resume.

Run the tests with `pytest tests`.

## Project layout

```
tinytts/
  config.py        audio, model and training settings
  audio.py         audio I/O and the log-mel front end (matched to the Vocos vocoder)
  text/            text normaliser, inline tags, phoneme tokenizer
  model/           encoder, alignment search, duration predictor, flow-matching decoder
  vocoder.py       Vocos vocoder wrapper
  data.py          training dataset and batch sampler
  synthesizer.py   inference API: load_model, synthesize, Synthesizer
scripts/           prepare_data.py, train.py, evaluate.py
tests/             unit tests
speak.py           command-line interface
```

## Limitations

- English only, with one voice and one neutral speaking style.
- Pronunciation of rare names and unusual abbreviations can be wrong.
- Very long sentences are split at commas, which can make the phrasing slightly choppy.

## License

The code is released under the MIT license. The LJSpeech training data is in the public domain.
