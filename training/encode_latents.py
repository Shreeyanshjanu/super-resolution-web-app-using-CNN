"""Pre-compute autoencoder latents for every prepared pair (run once, can be sharded over GPUs).

The autoencoder is frozen during fine-tuning, so encoding the same images every step wastes ~90%
of the time. For each pair this stores the posterior mean/log-variance of the HR target and of the
bilinear-upsampled LR condition (121 x 121 x 4 each), so training can sample fresh latents cheaply.

    CUDA_VISIBLE_DEVICES=0 python -m training.encode_latents --data D --out L --shard 0 --shards 2
    CUDA_VISIBLE_DEVICES=1 python -m training.encode_latents --data D --out L --shard 1 --shards 2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from training.finetune import PROJECT_ROOT, load_ldsr


@torch.no_grad()
def posterior(ae, x):
    d = ae.encode(x)
    return d.mean.half().cpu().numpy(), d.logvar.half().cpu().numpy()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--checkpoint", default=str(PROJECT_ROOT / "opensr-ldsrs2_v1_0_0.ckpt"))
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ae = load_ldsr(a.checkpoint, device).model.first_stage_model
    for split in a.splits:
        files = sorted((a.data / split).glob("*.npz"))[a.shard::a.shards]
        (a.out / split).mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(files):
            dst = a.out / split / f.name
            if dst.exists():
                continue
            z = np.load(f)
            lr = torch.from_numpy(z["lr"].astype(np.float32))[None].to(device)
            hr = torch.from_numpy(z["hr"].astype(np.float32))[None].to(device)
            up = F.interpolate(lr, scale_factor=4, mode="bilinear", align_corners=False)
            hm, hl = posterior(ae, hr)
            cm, cl = posterior(ae, up)
            np.savez(dst, hr_mean=hm[0], hr_logvar=hl[0], c_mean=cm[0], c_logvar=cl[0])
            if i % 100 == 0:
                print(f"{split}: {i}/{len(files)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
