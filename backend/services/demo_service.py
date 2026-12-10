"""Fast bicubic stand-in for LDSR-S2, enabled with SRM_DEMO_MODE=1.

Useful for trying the UI on machines without the 1.1 GB checkpoint. Results are
plain interpolation, are labelled as such, and must not be presented as SR.
"""
from __future__ import annotations

import time
from pathlib import Path
from time import perf_counter

import rasterio
from rasterio.enums import Resampling

from backend.settings import MAX_PATCHES, SAMPLING_OPTIONS, SAMPLING_STEPS
from inference.aoi import finish_output


class DemoService:
    def process(self, input_path: Path, job_directory: Path, plan: dict, progress_callback=None,
                sampling_steps: int = SAMPLING_STEPS) -> dict:
        start = perf_counter()
        with rasterio.open(input_path) as src:
            data = src.read(out_shape=(src.count, src.height * 4, src.width * 4), resampling=Resampling.cubic)
            profile = src.profile.copy()
            profile.update(width=src.width * 4, height=src.height * 4,
                           transform=src.transform @ rasterio.Affine.scale(0.25))
        raw = job_directory / "raw.tif"
        with rasterio.open(raw, "w", **profile) as dst:
            dst.write(data)
        for done in range(1, plan["patches"] + 1):
            time.sleep(0.5)
            if progress_callback:
                progress_callback(done, plan["patches"])
        output = finish_output(raw, job_directory / "crop.tif", job_directory / "result.tif")
        raw.unlink(missing_ok=True)
        elapsed = perf_counter() - start
        return {"output_path": str(output), "inference_seconds": elapsed,
                "seconds_per_patch": elapsed / plan["patches"], "sampling_steps": sampling_steps}

    def info(self):
        return {"device": "cpu", "model": "Demo mode (bicubic, not LDSR-S2)", "demo": True, "scale_factor": 4,
                "input_resolution_m": 10, "output_resolution_m": 2.5, "channels": 4,
                "sampling_steps": SAMPLING_STEPS, "patch_size": 128, "overlap": 8,
                "sampling_options": list(SAMPLING_OPTIONS), "max_patches": MAX_PATCHES}
