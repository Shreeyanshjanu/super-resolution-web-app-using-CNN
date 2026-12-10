"""PNG previews of job products for the web UI (display only, never model inputs)."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from inference.preview import comparison_pngs

router = APIRouter(prefix="/api", tags=["previews"])


@router.get("/jobs/{job_id}/preview")
def job_preview(request: Request, job_id: str, product: Literal["crop", "sr", "bicubic"] = "sr"):
    job = request.app.state.job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Job not found.")
    crop = job.get("crop_path")
    if not crop or not Path(crop).is_file():
        raise HTTPException(404, "Crop is unavailable.")
    sr = job.get("output_path")
    if product == "sr" and (job["status"] != "completed" or not sr or not Path(sr).is_file()):
        raise HTTPException(409, f"Job is {job['status']}.")
    images = comparison_pngs(Path(crop), Path(sr) if product == "sr" else None)
    return Response(images[product], media_type="image/png", headers={"Cache-Control": "max-age=3600"})
