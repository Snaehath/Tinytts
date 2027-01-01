"""Train Chirrup on the cache made by prepare_data.py.

    python scripts/train.py --run outputs/run1 --max_steps 80000

Safe to stop at any time: rerunning the same command resumes from <run>/last.pt.
Writes <run>/chirrup.pt (fp16 EMA weights, the file used for inference) at every save.
"""

import argparse
import copy
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from chirrup.config import ModelConfig, ChirrupConfig, TrainConfig  # noqa: E402
from chirrup.data import CachedTTSDataset, FrameBucketSampler, collate, load_cache  # noqa: E402
from chirrup.model import Chirrup  # noqa: E402


def pick_dtype(precision: str, device: torch.device) -> torch.dtype:
    """bf16 where the GPU has it in hardware (RTX 30 series and newer), otherwise fp16."""
    if precision == "auto":
        native_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
        precision = "bf16" if native_bf16 else "fp16"
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[precision]


def lr_at(step: int, tc: TrainConfig, max_steps: int) -> float:
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    p = min(1.0, (step - tc.warmup_steps) / max(1, max_steps - tc.warmup_steps))
    return tc.min_lr + 0.5 * (tc.lr - tc.min_lr) * (1 + math.cos(math.pi * p))


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p.detach(), 1 - decay)
    for e, b in zip(ema.buffers(), model.buffers()):
        e.copy_(b)


def release_payload(ema: Chirrup, config: ChirrupConfig, step: int) -> dict:
    return {"config": config.to_dict(), "step": step,
            "model": {k: (v.half() if v.is_floating_point() and v.ndim > 0 else v) for k, v in ema.state_dict().items()}}


@torch.no_grad()
def validate(model: Chirrup, loader, device, dtype) -> dict:
    model.eval()
    sums, n = {"total": 0.0, "flow": 0.0, "prior": 0.0, "duration": 0.0}, 0
    g = torch.random.get_rng_state()
    torch.manual_seed(0)  # same flow-noise draw every validation -> comparable numbers
    for batch in loader:
        with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
            losses = model(batch["tokens"].to(device), batch["token_lengths"].to(device),
                           batch["mel"].to(device), batch["mel_lengths"].to(device))
        for k in sums:
            sums[k] += getattr(losses, k).item()
        n += 1
    torch.random.set_rng_state(g)
    model.train()
    return {k: v / max(n, 1) for k, v in sums.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "cache" / "ljspeech.pt"))
    ap.add_argument("--run", default=str(ROOT / "outputs" / "run1"))
    ap.add_argument("--max_steps", type=int, default=100_000)
    ap.add_argument("--max_frames", type=int, default=None, help="padded mel frames per batch (VRAM knob)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--precision", choices=["auto", "bf16", "fp16"], default="auto")
    args = ap.parse_args()

    tc = TrainConfig()
    if args.max_frames:
        tc.max_frames_per_batch = args.max_frames
    if args.lr:
        tc.lr = args.lr
    torch.manual_seed(tc.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = pick_dtype(args.precision, device)
    # fp16 gradients can underflow, so they are scaled; a no-op for bf16
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)

    train_items, val_items, mel_mean, mel_std = load_cache(Path(args.data))
    train_ds, val_ds = CachedTTSDataset(train_items), CachedTTSDataset(val_items)
    sampler = FrameBucketSampler(train_ds.frame_lengths, tc.max_frames_per_batch, shuffle=True, seed=tc.seed)
    train_dl = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate, num_workers=0, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_sampler=FrameBucketSampler(val_ds.frame_lengths, tc.max_frames_per_batch,
                                                                 shuffle=False), collate_fn=collate)

    config = ChirrupConfig(model=ModelConfig())
    model = Chirrup(config.model).to(device)
    model.mel_mean.fill_(mel_mean)
    model.mel_std.fill_(mel_std)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "embed" in name else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=tc.lr, betas=(0.9, 0.99))

    step, epoch = 0, 0
    last = run / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        if scaler.is_enabled() and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step, epoch = ck["step"], ck["epoch"]
        print(f"resumed from {last} at step {step}")

    print(f"params: {model.num_parameters() / 1e6:.2f}M | train {len(train_ds)} val {len(val_ds)} | "
          f"{len(sampler)} batches/epoch | autocast {dtype} | device {device}")

    def save():
        torch.save({"config": config.to_dict(), "train_config": asdict(tc), "model": model.state_dict(),
                    "ema": ema.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "epoch": epoch},
                   run / "last.tmp")
        (run / "last.tmp").replace(last)
        torch.save(release_payload(ema, config, step), run / "chirrup.pt")

    model.train()
    t0, acc, nacc = time.time(), {"total": 0.0, "flow": 0.0, "prior": 0.0, "duration": 0.0}, 0
    while step < args.max_steps:
        sampler.set_epoch(epoch)
        for batch in train_dl:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, tc, args.max_steps)
            with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
                losses = model(batch["tokens"].to(device, non_blocking=True),
                               batch["token_lengths"].to(device, non_blocking=True),
                               batch["mel"].to(device, non_blocking=True),
                               batch["mel_lengths"].to(device, non_blocking=True))
            if not torch.isfinite(losses.total):
                print(f"step {step}: non-finite loss, batch skipped ({batch['ids'][:3]}...)")
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(losses.total).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            ema_update(ema, model, tc.ema_decay if step > tc.warmup_steps else 0.0)
            step += 1

            for k in acc:
                acc[k] += getattr(losses, k).item()
            nacc += 1
            if step % tc.log_every == 0:
                mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
                print(f"step {step} ep {epoch} | " + " ".join(f"{k} {v / nacc:.4f}" for k, v in acc.items())
                      + f" | gnorm {gnorm:.2f} lr {opt.param_groups[0]['lr']:.2e} | {tc.log_every / (time.time() - t0):.2f} it/s"
                      f" | peak {mem:.2f}GB", flush=True)
                t0, acc, nacc = time.time(), {k: 0.0 for k in acc}, 0
            if step % tc.eval_every == 0:
                v = validate(ema, val_dl, device, dtype)
                print(f"== val (EMA) step {step}: " + " ".join(f"{k} {x:.4f}" for k, x in v.items()), flush=True)
            if step % tc.save_every == 0:
                save()
            if step >= args.max_steps:
                break
        epoch += 1
    save()
    print("done")


if __name__ == "__main__":
    main()
