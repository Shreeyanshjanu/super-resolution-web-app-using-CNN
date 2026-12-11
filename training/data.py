"""SEN2NAIP cross-sensor data: download, quality control, harmonisation and loading.

Raw pairs are ``ROI_xxxx/lr.tif`` (Sentinel-2 L2A, 4 bands R,G,B,NIR, int32 reflectance x 10000,
121 x 121 px at 10 m) and ``ROI_xxxx/hr.tif`` (NAIP, uint8 DN, 484 x 484 px at 2.5 m).

Corrections applied by :func:`prepare`:

* HR is in NAIP digital numbers, not reflectance. Training on it directly would teach the model the
  wrong radiometry, so every HR band is histogram matched to the co-located LR band (the same
  harmonisation the evaluation code uses). Spatial detail comes from NAIP, values from Sentinel-2.
* Pairs are rejected when they contain no-data, cloud/haze, saturation, land-cover change between
  the two acquisition dates, or misregistration. Each decision is written to ``manifest.csv``.
* Splits are deterministic per ROI (hash based), so train/val/test never share a location.
"""
from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

LR_SIZE, HR_SIZE, FACTOR = 121, 484, 4
LR_NODATA = -2147483648


@dataclass
class QC:
    roi: str
    split: str = ""
    status: str = "ok"
    reason: str = ""
    lr_nodata: float = 0.0
    hr_nodata: float = 0.0
    cloud: float = 0.0
    saturated: float = 0.0
    corr: float = 0.0
    shift_px: float = 0.0
    lr_std: float = 0.0


def download(raw_dir: Path) -> Path:
    """Download and extract the 2.2 GB cross-sensor archive from Hugging Face."""
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    marker = raw_dir / ".extracted"
    if not marker.exists():
        zpath = hf_hub_download("isp-uv-es/SEN2NAIP", "cross-sensor/cross-sensor.zip",
                                repo_type="dataset", local_dir=raw_dir)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(raw_dir)
        Path(zpath).unlink()
        marker.touch()
    return raw_dir


def find_rois(raw_dir: Path) -> list[Path]:
    return sorted(p.parent for p in raw_dir.rglob("lr.tif") if (p.parent / "hr.tif").exists())


def split_of(roi: str, val: float = 0.05, test: float = 0.10) -> str:
    h = int(hashlib.sha1(roi.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "val" if h < test + val else "train"


def harmonise(hr: np.ndarray, lr: np.ndarray) -> np.ndarray:
    """Histogram match each HR band (0-1) to the LR band (reflectance 0-1)."""
    from skimage.exposure import match_histograms

    return np.stack([match_histograms(hr[b], lr[b]) for b in range(hr.shape[0])]).astype(np.float32)


def _downsample(x: np.ndarray) -> np.ndarray:
    c, h, w = x.shape
    return x.reshape(c, h // FACTOR, FACTOR, w // FACTOR, FACTOR).mean(axis=(2, 4))


def check_pair(lr_raw: np.ndarray, hr_raw: np.ndarray, qc: QC, *, max_nodata=0.01, max_cloud=0.05,
               min_corr=0.60, max_shift=0.75) -> tuple[np.ndarray, np.ndarray] | None:
    if lr_raw.shape != (4, LR_SIZE, LR_SIZE) or hr_raw.shape != (4, HR_SIZE, HR_SIZE):
        qc.status, qc.reason = "rejected", f"shape lr={lr_raw.shape} hr={hr_raw.shape}"
        return None
    lr_bad = (lr_raw == LR_NODATA) | (lr_raw <= 0) | ~np.isfinite(lr_raw)
    hr_bad = (hr_raw == 0).all(axis=0)
    qc.lr_nodata = float(lr_bad.any(axis=0).mean())
    qc.hr_nodata = float(hr_bad.mean())
    if qc.lr_nodata > max_nodata or qc.hr_nodata > max_nodata:
        qc.status, qc.reason = "rejected", "no-data"
        return None
    lr = np.clip(np.where(lr_bad, 0, lr_raw), 0, 10000).astype(np.float32) / 10000.0
    hr = hr_raw.astype(np.float32) / 255.0
    # Bright blue + bright visible = cloud/haze; NAIP saturation = burnt-out pixels.
    qc.cloud = float(((lr[2] > 0.18) & (lr[:3].mean(0) > 0.20)).mean())
    qc.saturated = float((hr_raw[:3] >= 254).all(axis=0).mean())
    if qc.cloud > max_cloud:
        qc.status, qc.reason = "rejected", "cloud/haze"
        return None
    if qc.saturated > max_cloud:
        qc.status, qc.reason = "rejected", "saturated HR"
        return None
    hr_h = harmonise(hr, lr)
    a, b = lr[:3].mean(0), _downsample(hr_h)[:3].mean(0)
    qc.lr_std = float(a.std())
    qc.corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    from skimage.registration import phase_cross_correlation

    shift, _, _ = phase_cross_correlation(a, b, upsample_factor=10, normalization=None)
    qc.shift_px = float(np.hypot(*shift))
    if qc.corr < min_corr:
        qc.status, qc.reason = "rejected", "low LR/HR agreement (land-cover change)"
        return None
    if qc.shift_px > max_shift:
        qc.status, qc.reason = "rejected", "misregistered"
        return None
    return lr, hr_h


def prepare(raw_dir: Path, out_dir: Path, workers: int = 4) -> dict:
    """Run QC + harmonisation and write ``{split}/ROI.npz`` plus ``manifest.csv``."""
    import rasterio
    from concurrent.futures import ProcessPoolExecutor

    rois = find_rois(raw_dir)
    if not rois:
        raise FileNotFoundError(f"No lr.tif/hr.tif pairs under {raw_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(r), str(out_dir)) for r in rois]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_prepare_one, jobs, chunksize=8))
    with (out_dir / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        w.writeheader()
        w.writerows(asdict(r) for r in rows)
    summary = {"total": len(rows)}
    for r in rows:
        key = r.split if r.status == "ok" else f"rejected: {r.reason}"
        summary[key] = summary.get(key, 0) + 1
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _prepare_one(args) -> QC:
    import rasterio

    roi_dir, out_dir = Path(args[0]), Path(args[1])
    qc = QC(roi=roi_dir.name, split=split_of(roi_dir.name))
    try:
        with rasterio.open(roi_dir / "lr.tif") as s:
            lr_raw = s.read()
        with rasterio.open(roi_dir / "hr.tif") as s:
            hr_raw = s.read()
        res = check_pair(lr_raw, hr_raw, qc)
    except Exception as exc:  # unreadable/corrupt file
        qc.status, qc.reason, res = "rejected", f"read error: {exc}", None
    if res is not None:
        d = out_dir / qc.split
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"{qc.roi}.npz", lr=res[0].astype(np.float16), hr=res[1].astype(np.float16))
    return qc


class PairDataset:
    """Random aligned crops (LR ``crop`` px, HR ``4*crop`` px) with flips/rotations."""

    def __init__(self, split_dir: Path, crop: int = 64, augment: bool = True, cache: bool = True):
        self.files = sorted(Path(split_dir).glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz pairs in {split_dir}")
        self.crop, self.augment = crop, augment
        self._cache = [self._load(f) for f in self.files] if cache else None

    @staticmethod
    def _load(f):
        z = np.load(f)
        return z["lr"], z["hr"]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import torch

        lr, hr = self._cache[i] if self._cache is not None else self._load(self.files[i])
        c = self.crop
        if c and c < LR_SIZE:
            rng = np.random if self.augment else np.random.RandomState(i)
            y, x = rng.randint(0, LR_SIZE - c + 1, size=2)
            lr = lr[:, y:y + c, x:x + c]
            hr = hr[:, y * FACTOR:(y + c) * FACTOR, x * FACTOR:(x + c) * FACTOR]
        if self.augment:
            k = np.random.randint(4)
            lr, hr = np.rot90(lr, k, (1, 2)), np.rot90(hr, k, (1, 2))
            if np.random.rand() < 0.5:
                lr, hr = lr[:, :, ::-1], hr[:, :, ::-1]
        return (torch.from_numpy(np.ascontiguousarray(lr, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(hr, dtype=np.float32)))


class LatentDataset:
    """Random aligned latent crops from :mod:`training.encode_latents` output.

    Returns ``(z, c)``: a fresh sample from the HR posterior and from the LR-condition posterior,
    both ``4 x crop x crop``. Flips only (rotating latents is not equivalent to rotating images).
    """

    def __init__(self, split_dir: Path, crop: int = 112, augment: bool = True):
        self.files = sorted(Path(split_dir).glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No latent .npz files in {split_dir}")
        self.crop, self.augment = crop, augment
        self.data = []
        for f in self.files:
            z = np.load(f)
            self.data.append(np.stack([z["hr_mean"], z["hr_logvar"], z["c_mean"], z["c_logvar"]]))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import torch

        x = self.data[i]
        rng = np.random if self.augment else np.random.RandomState(i)
        size = x.shape[-1]
        c = min(self.crop, size)
        y0, x0 = rng.randint(0, size - c + 1, size=2)
        x = x[..., y0:y0 + c, x0:x0 + c].astype(np.float32)
        if self.augment and rng.rand() < 0.5:
            x = x[..., ::-1]
        if self.augment and rng.rand() < 0.5:
            x = x[..., ::-1, :]
        x = torch.from_numpy(np.ascontiguousarray(x))
        eps = torch.from_numpy(rng.standard_normal(x[0::2].shape).astype(np.float32))
        mean, logvar = x[0::2], x[1::2].clamp(-30, 20)
        sample = mean + torch.exp(0.5 * logvar) * eps
        return sample[0], sample[1]
