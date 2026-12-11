"""Fine-tune the LDSR-S2 denoising UNet on cleaned SEN2NAIP cross-sensor pairs.

The autoencoder stays frozen; only the latent-diffusion UNet is trained with the standard
epsilon-prediction loss, so the result is a drop-in replacement checkpoint for the app
(set ``SRM_CHECKPOINT`` to the saved file).

    python -m training.finetune --data /kaggle/temp/sen2naip --out /kaggle/working/finetune
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from training.data import LatentDataset, PairDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_ldsr(checkpoint: str, device: str):
    from omegaconf import OmegaConf
    from opensr_model import SRLatentDiffusion

    config = OmegaConf.load(PROJECT_ROOT / "configs" / "ldsrs2.yaml")
    model = SRLatentDiffusion(config, device=device)
    model.load_pretrained(checkpoint)
    return model


def encode_batch(ldm, lr, hr):
    """Latents exactly as the sampler sees them: HR target and bilinear-upsampled LR condition."""
    # The autoencoder overflows in fp16, so it always runs in fp32; only the UNet uses AMP.
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        lr, hr = lr.float(), hr.float()
        z = ldm.get_first_stage_encoding(ldm.first_stage_model.encode(hr))
        up = F.interpolate(lr, scale_factor=4, mode="bilinear", align_corners=False)
        c = ldm.first_stage_model.encode(up).sample()
    return z, c


def diffusion_loss(ldm, z, c, t=None, noise=None):
    if t is None:
        t = torch.randint(0, ldm.num_timesteps, (z.shape[0],), device=z.device)
    noise = torch.randn_like(z) if noise is None else noise
    x_t = ldm.q_sample(z, t, noise)
    return F.mse_loss(ldm.apply_model(x_t, t, c).float(), noise.float())


def latent_mode(loader) -> bool:
    return isinstance(loader.dataset, LatentDataset)


@torch.no_grad()
def validate(ldm, loader, device, amp):
    """Deterministic loss: fixed timesteps and noise per sample, so runs are comparable."""
    ldm.model.eval()
    g = torch.Generator(device=device).manual_seed(0)
    total, n = 0.0, 0
    for a_, b_ in loader:
        a_, b_ = a_.to(device), b_.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            z, c = (a_, b_) if a_.shape[1] == 4 and a_.shape[-1] == b_.shape[-1] and latent_mode(loader) else encode_batch(ldm, a_, b_)
            for t_val in (50, 200, 400, 600, 800, 950):
                t = torch.full((z.shape[0],), t_val, device=device, dtype=torch.long)
                noise = torch.randn(z.shape, generator=g, device=device, dtype=z.dtype)
                v = diffusion_loss(ldm, z, c, t, noise).item()
                if math.isfinite(v):
                    total, n = total + v * z.shape[0], n + z.shape[0]
    ldm.model.train()
    return total / n if n else float("nan")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="prepared dir with train/ and val/ (pixel mode)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--latents", type=Path, help="output of training.encode_latents (much faster)")
    p.add_argument("--checkpoint", default=str(PROJECT_ROOT / "opensr-ldsrs2_v1_0_0.ckpt"))
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--crop", type=int, default=112, help="LR crop (multiple of 8)")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true", help="train the UNet in fp32")
    a = p.parse_args(argv)
    assert a.crop % 8 == 0, "--crop must be a multiple of 8"
    assert a.latents or a.data, "give --latents or --data"

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and not a.no_amp
    a.out.mkdir(parents=True, exist_ok=True)

    model = load_ldsr(a.checkpoint, device)
    ldm = model.model
    ldm.first_stage_model.requires_grad_(False).eval()
    ldm.model.requires_grad_(True).train()
    ema = copy.deepcopy(ldm.model).requires_grad_(False).eval()

    if a.latents:
        train = LatentDataset(a.latents / "train", crop=a.crop, augment=True)
        val = LatentDataset(a.latents / "val", crop=a.crop, augment=False)
    else:
        train = PairDataset(a.data / "train", crop=a.crop, augment=True)
        val = PairDataset(a.data / "val", crop=a.crop, augment=False)
    dl = torch.utils.data.DataLoader(train, a.batch, shuffle=True, drop_last=True,
                                     num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
    vl = torch.utils.data.DataLoader(val, a.batch, shuffle=False, num_workers=a.workers)
    print(f"train={len(train)} val={len(val)} device={device}", flush=True)

    params = [q for q in ldm.model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    history = []
    base = validate(ldm, vl, device, amp)
    best = base
    history.append({"step": 0, "val_loss": base})
    print(f"step 0 | pretrained val loss {base:.5f}", flush=True)

    step, t0, running, bad = 0, time.time(), 0.0, 0
    it = iter(dl)
    while step < a.steps:
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            try:
                lr, hr = next(it)
            except StopIteration:
                it = iter(dl)
                lr, hr = next(it)
            lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                z, c = (lr, hr) if a.latents else encode_batch(ldm, lr, hr)
                loss = diffusion_loss(ldm, z, c) / a.accum
            if not torch.isfinite(loss):
                bad += 1
                if bad > 20:
                    raise RuntimeError("Loss is not finite; try --no-amp or a lower --lr")
                continue
            scaler.scale(loss).backward()
            running += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), ldm.model.parameters()):
                pe.lerp_(pm, 1 - a.ema)
        if step % 50 == 0:
            el = time.time() - t0
            print(f"step {step}/{a.steps} | loss {running / 50:.5f} | lr {sched.get_last_lr()[0]:.2e} | "
                  f"{el / step:.2f}s/step | eta {el / step * (a.steps - step) / 60:.0f} min", flush=True)
            running = 0.0
        if step % a.val_every == 0 or step == a.steps:
            live = ldm.model
            ldm.model = ema
            v = validate(ldm, vl, device, amp)
            ldm.model = live
            history.append({"step": step, "val_loss": v})
            tag = ""
            if v < best:
                best, tag = v, "  <- best, saved"
                save(ldm, ema, a.out / "ldsrs2_finetuned.ckpt", {"step": step, "val_loss": v,
                     "pretrained_val_loss": base, "args": {k: str(x) for k, x in vars(a).items()}})
            print(f"step {step} | EMA val loss {v:.5f} (pretrained {base:.5f}){tag}", flush=True)
            (a.out / "history.json").write_text(json.dumps(history, indent=2))

    print(f"done. best val loss {best:.5f} vs pretrained {base:.5f} "
          f"({100 * (base - best) / base:+.1f}% better)" if best < base else
          "done. fine-tuning did not beat the pretrained model; keep the original checkpoint.", flush=True)


def save(ldm, ema, path: Path, meta: dict):
    """Save a checkpoint with the same key layout as the original (loads with strict=True)."""
    live = ldm.model
    ldm.model = ema
    state = {k: v.detach().cpu() for k, v in ldm.state_dict().items()}
    ldm.model = live
    tmp = path.with_suffix(".tmp")
    torch.save({"state_dict": state, "finetune": meta}, tmp)
    tmp.replace(path)


if __name__ == "__main__":
    main()
