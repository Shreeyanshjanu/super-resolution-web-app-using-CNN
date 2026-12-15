"""Acquire a bounded, native-grid Sentinel-2 L2A crop from Earth Search."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import numpy as np
import rasterio
import requests
from pydantic import BaseModel, ConfigDict, Field
from rasterio.warp import transform
from rasterio.windows import Window

from inference.aoi import BANDS

CATALOG = "https://earth-search.aws.element84.com/v1/search"
ASSET = re.compile(
    r"https://sentinel-cogs\.s3\.us-west-2\.amazonaws\.com/sentinel-s2-l2a-cogs/"
    r"[a-zA-Z0-9_/]+/(B02|B03|B04|B08|SCL)\.tif"
)


class MapSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    lat: float = Field(ge=-56, le=83)
    lng: float = Field(ge=-180, le=180)
    size: Literal[128, 248] = 128


class SatelliteError(Exception):
    """Public, actionable error for the map picker."""


def search(area):
    response = requests.get(CATALOG, params={
        "collections": "sentinel-2-l2a", "limit": 40,
        "bbox": (f"{max(-180, area.lng - .0001)},{area.lat - .0001},"
                 f"{min(180, area.lng + .0001)},{area.lat + .0001}"),
    }, timeout=(5, 15), allow_redirects=False)
    response.raise_for_status()
    items = response.json()["features"]
    return sorted(items, key=lambda item: item["properties"].get("eo:cloud_cover", 100))


def read_window(asset, band, area):
    url = asset["href"]
    match = ASSET.fullmatch(url)
    if not match or match[1] != band:
        raise SatelliteError("Unexpected catalog asset. Try another location or upload a GeoTIFF.")
    with rasterio.open(url, driver="GTiff") as src:
        resolution = 20 if band == "SCL" else 10
        if src.res != (resolution, resolution) or not src.crs or src.count != 1:
            raise SatelliteError("Unexpected satellite grid.")
        x, y = transform("EPSG:4326", src.crs, [area.lng], [area.lat])
        row, col = src.index(x[0], y[0])
        size = area.size * 10 // resolution
        window = Window(col - size // 2, row - size // 2, size, size)
        if (window.col_off < 0 or window.row_off < 0 or window.col_off + size > src.width
                or window.row_off + size > src.height):
            return None
        return src.read(1, window=window), src.crs, src.window_transform(window)


def fetch_scene(area: MapSelection, path: Path) -> dict:
    try:
        items = search(area)
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="15",
                          GDAL_HTTP_CONNECTTIMEOUT="5", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
            for item in items[:6]:
                assets = item["assets"]
                classification = read_window(assets["scl"], "SCL", area)
                if classification is None:
                    continue
                labels = classification[0]
                # NoData, defective, cloud shadows, clouds and cirrus.
                obscured = float(np.isin(labels, [0, 1, 3, 8, 9, 10]).mean())
                if obscured > 0.05:
                    continue
                planes = []
                grid = None
                for name, band in zip(("red", "green", "blue", "nir"), BANDS):
                    asset = assets[name]
                    result = read_window(asset, band, area)
                    if result is None:
                        break
                    raw, crs, affine = result
                    if grid is not None and grid != (crs, affine):
                        raise SatelliteError("Satellite bands do not share a grid.")
                    grid = crs, affine
                    metadata = asset["raster:bands"][0]
                    if np.any(raw == metadata.get("nodata", 0)):
                        break
                    reflectance = raw.astype("float32") * metadata["scale"] + metadata.get("offset", 0)
                    planes.append(np.rint(np.clip(reflectance, 0, 1) * 10000).astype("uint16"))
                if len(planes) != 4:
                    continue
                info = dict(item_id=item["id"], acquired=item["properties"]["datetime"],
                            obscured_percent=round(100 * obscured, 2))
                with rasterio.open(path, "w", driver="GTiff", width=area.size, height=area.size,
                                   count=4, dtype="uint16", crs=grid[0], transform=grid[1],
                                   compress="deflate") as dst:
                    dst.write(np.stack(planes))
                    dst.descriptions = BANDS
                    dst.update_tags(**info)
                return info
    except (requests.RequestException, rasterio.errors.RasterioError, KeyError, IndexError,
            ValueError, TypeError) as exc:
        raise SatelliteError("Could not read Sentinel-2 imagery. Check internet access to Earth Search "
                             "and AWS, then retry or upload a GeoTIFF.") from exc
    raise SatelliteError("No sufficiently clear scene covered this area in the recent samples. "
                         "Try a nearby location, a smaller area or a GeoTIFF.")
