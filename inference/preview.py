"""Bounded display previews. Reprojection affects previews, never model inputs."""
from __future__ import annotations
from io import BytesIO
from pathlib import Path

import numpy as np
import rasterio
import rasterio.windows
from affine import Affine
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject, transform_bounds


def rgb_image(array, limits=None):
    array = np.ma.asarray(array, dtype=np.float32)
    valid = ~np.ma.getmaskarray(array).any(axis=0)
    values = array.filled(np.nan)
    valid &= np.isfinite(values).all(axis=0)
    if limits is None:
        samples = values[:, valid]
        if not samples.size:
            raise ValueError("No valid pixels available for a preview.")
        low, high = np.percentile(samples, (2, 98))
        limits = (float(low), float(max(high, low + 1e-6)))
    low, high = limits
    rgb = np.clip((np.nan_to_num(values) - low) / max(high - low, 1e-6), 0, 1)
    rgba = np.concatenate([(rgb.transpose(1, 2, 0) * 255).astype(np.uint8), (valid * 255).astype(np.uint8)[..., None]], axis=2)
    return Image.fromarray(rgba), limits


def create_preview(source: Path, destination: Path, indexes, max_size=768):
    with rasterio.open(source) as src:
        ratio = min(1, max_size / max(src.width, src.height))
        width, height = max(1, round(src.width * ratio)), max(1, round(src.height * ratio))
        data = src.read(indexes[:3], out_shape=(3, height, width), masked=True, resampling=Resampling.bilinear).astype(np.float32)
        bounds_wgs84 = None
        if src.crs:
            # Warp the small preview to Leaflet's Web Mercator grid.
            source_transform = src.transform @ Affine.scale(src.width / width, src.height / height)
            transform, w, h = calculate_default_transform(src.crs, "EPSG:3857", width, height, *src.bounds)
            ratio = min(1, max_size / max(w, h))
            out_w, out_h = max(1, round(w * ratio)), max(1, round(h * ratio))
            transform = transform @ Affine.scale(w / out_w, h / out_h)
            warped = np.full((3, out_h, out_w), np.nan, dtype=np.float32)
            reproject(data.filled(np.nan), warped, src_transform=source_transform, src_crs=src.crs,
                      dst_transform=transform, dst_crs="EPSG:3857", src_nodata=np.nan,
                      dst_nodata=np.nan, resampling=Resampling.bilinear)
            data = np.ma.masked_invalid(warped)
            bounds = rasterio.transform.array_bounds(out_h, out_w, transform)
            bounds_wgs84 = list(transform_bounds("EPSG:3857", "EPSG:4326", *bounds))
        image, _ = rgb_image(data)
        image.save(destination, format="PNG")
        return {"preview_bounds_wgs84": bounds_wgs84}


def png_bytes(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def comparison_pngs(crop_path: Path, sr_path: Path | None, max_size: int = 1024) -> dict:
    """RGB previews of a job's crop and SR product with one shared contrast stretch.

    A shared stretch avoids presenting different contrast as improved detail.
    The crop is upsampled with nearest neighbour to the SR size so both images
    align pixel-for-pixel in the before/after viewer.
    """
    with rasterio.open(crop_path) as crop:
        target_w, target_h = crop.width * 4, crop.height * 4
        ratio = min(1, max_size / max(target_w, target_h))
        out_w, out_h = max(1, round(target_w * ratio)), max(1, round(target_h * ratio))
        crop_rgb = crop.read([1, 2, 3], out_shape=(3, out_h, out_w), masked=True, resampling=Resampling.nearest)
        bicubic_rgb = crop.read([1, 2, 3], out_shape=(3, out_h, out_w), masked=True, resampling=Resampling.cubic)
    images = {}
    images["crop"], limits = rgb_image(crop_rgb)
    images["bicubic"], _ = rgb_image(bicubic_rgb, limits)
    if sr_path is not None:
        with rasterio.open(sr_path) as sr:
            sr_rgb = sr.read([1, 2, 3], out_shape=(3, out_h, out_w), masked=True, resampling=Resampling.bilinear)
        images["sr"], _ = rgb_image(sr_rgb, limits)
    return {name: png_bytes(image) for name, image in images.items()}


def read_rgb(data: bytes):
    with rasterio.MemoryFile(data) as mem, mem.open() as src:
        ratio = min(1, 1024 / max(src.width, src.height))
        return src.read([1, 2, 3], out_shape=(3, max(1, round(src.height * ratio)), max(1, round(src.width * ratio))),
                        masked=True, resampling=Resampling.bilinear)


def detail_images(crop_bytes, sr_bytes, x, y, width, height):
    """Show the same native SR pixels beside an explicitly bicubic LR baseline."""
    _, limits = rgb_image(read_rgb(crop_bytes))
    with rasterio.MemoryFile(crop_bytes) as mem, mem.open() as src:
        if x < 0 or y < 0 or width < 1 or height < 1 or x + width > src.width or y + height > src.height:
            raise ValueError("Detail window is outside the crop.")
        baseline = src.read([1, 2, 3], window=rasterio.windows.Window(x, y, width, height),
                            out_shape=(3, height * 4, width * 4), masked=True,
                            resampling=Resampling.cubic)
    with rasterio.MemoryFile(sr_bytes) as mem, mem.open() as src:
        detail = src.read([1, 2, 3], window=rasterio.windows.Window(x * 4, y * 4, width * 4, height * 4), masked=True)
    images = [rgb_image(data, limits)[0] for data in (baseline, detail)]
    # Integer magnification preserves the displayed pixels without smoothing.
    return tuple(image.resize((image.width * 2, image.height * 2), Image.Resampling.NEAREST) for image in images)
