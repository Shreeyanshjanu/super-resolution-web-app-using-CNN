"""Compare bicubic, the pretrained LDSR-S2 and the fine-tuned model on the held-out test split.

Metrics are computed against the radiometrically harmonised NAIP reference (all 4 bands, reflectance
0-1): PSNR, SSIM and, when the ``lpips`` package is installed, LPIPS on RGB. Every model uses the same
sampling seed. Writes ``metrics.csv``, ``summary.json`` and side-by-side PNGs.

    python -m training.evaluate --data /kaggle/temp/sen2naip --finetuned /kaggle/working/finetune/ldsrs2_finetuned.ckpt
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from training.finetune import PROJECT_ROOT, load_ldsr


def rgb(x: np.ndarray, lo=0.0, hi=0.3) -> Image.Image:
    a = np.clip((x[:3].transpose(1, 2, 0) - lo) / (hi - lo), 0, 1) ** (1 / 1.2)
    return Image.fromarray((a * 255).astype(np.uint8))


def metrics(pred: np.ndarray, ref: np.ndarray, lpips_fn=None, device="cpu") -> dict:
    out = {
        "psnr": float(np.mean([peak_signal_noise_ratio(ref[b], pred[b], data_range=1.0) for b in range(4)])),
        "ssim": float(np.mean([structural_similarity(ref[b], pred[b], data_range=1.0) for b in range(4)])),
    }
    if lpips_fn is not None:
        t = lambda x: torch.from_numpy(np.clip(x[:3] / 0.3, 0, 1) * 2 - 1)[None].float().to(device)
        with torch.no_grad():
            out["lpips"] = float(lpips_fn(t(pred), t(ref)).item())
    return out


@torch.no_grad()
def run_sr(model, lr: torch.Tensor, steps: int, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    return model(lr, sampling_steps=steps).float().cpu().numpy()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--finetuned", required=True)
    p.add_argument("--pretrained", default=str(PROJECT_ROOT / "opensr-ldsrs2_v1_0_0.ckpt"))
    p.add_argument("--out", type=Path, default=Path("eval"))
    p.add_argument("--limit", type=int, default=120)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--images", type=int, default=12, help="comparison PNGs to save")
    a = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a.out.mkdir(parents=True, exist_ok=True)

    files = sorted((a.data / "test").glob("*.npz"))[: a.limit]
    pairs = [(f.stem, np.load(f)) for f in files]
    lrs = np.stack([z["lr"].astype(np.float32) for _, z in pairs])
    hrs = np.stack([z["hr"].astype(np.float32) for _, z in pairs])
    print(f"test pairs: {len(pairs)}", flush=True)

    try:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device)
    except Exception:
        lpips_fn = None

    preds = {"bicubic": F.interpolate(torch.from_numpy(lrs), scale_factor=4, mode="bicubic",
                                      align_corners=False).clamp(min=0).numpy()}
    for name, ckpt in (("pretrained", a.pretrained), ("finetuned", a.finetuned)):
        model = load_ldsr(ckpt, device)
        out = []
        for i in range(0, len(lrs), a.batch):
            out.append(run_sr(model, torch.from_numpy(lrs[i:i + a.batch]).to(device), a.steps, seed=i))
            print(f"{name}: {min(i + a.batch, len(lrs))}/{len(lrs)}", flush=True)
        preds[name] = np.concatenate(out)
        del model
        torch.cuda.empty_cache()

    rows = []
    for i, (roi, _) in enumerate(pairs):
        for name, pr in preds.items():
            rows.append({"roi": roi, "model": name, **metrics(pr[i], hrs[i], lpips_fn, device)})
    with (a.out / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for name in preds:
        r = [x for x in rows if x["model"] == name]
        summary[name] = {k: float(np.mean([x[k] for x in r])) for k in r[0] if k not in ("roi", "model")}
    ft = {x["roi"]: x for x in rows if x["model"] == "finetuned"}
    pt = {x["roi"]: x for x in rows if x["model"] == "pretrained"}
    summary["finetuned_wins_psnr"] = f"{sum(ft[k]['psnr'] > pt[k]['psnr'] for k in ft)}/{len(ft)}"
    summary["steps"], summary["n"] = a.steps, len(pairs)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)

    labels = ["Sentinel-2 input (10 m)", "Bicubic", "Pretrained LDSR-S2", "Fine-tuned", "NAIP reference"]
    for i, (roi, _) in enumerate(pairs[: a.images]):
        lr_up = np.repeat(np.repeat(lrs[i], 4, 1), 4, 2)
        tiles = [rgb(x) for x in (lr_up, preds["bicubic"][i], preds["pretrained"][i], preds["finetuned"][i], hrs[i])]
        w, h = tiles[0].size
        canvas = Image.new("RGB", (w * len(tiles), h + 28), (12, 14, 18))
        from PIL import ImageDraw
        d = ImageDraw.Draw(canvas)
        for j, (tile, lab) in enumerate(zip(tiles, labels)):
            canvas.paste(tile, (j * w, 28))
            d.text((j * w + 8, 8), lab, fill=(235, 235, 235))
        canvas.save(a.out / f"compare_{roi}.png")


if __name__ == "__main__":
    main()
