# Satellite SRM

Selected-area 4× super-resolution of Sentinel-2 L2A RGB + NIR imagery with the pretrained ESA **LDSR-S2** latent-diffusion model. A FastAPI backend runs the model on CPU (or GPU if available) and serves a built-in web interface.

Choose a location on a satellite map or upload a GeoTIFF → pick an area (center, drawn rectangle on a map or image, or pixel coordinates) → preview the patch budget → run → compare input vs. output with a before/after slider → download the 2.5 m-grid GeoTIFF and an evaluation report.

## Quick start (Windows)

Double-click **`start.bat`** in the project folder. On first run it:

1. creates `.venv` (Python 3.13 recommended),
2. installs dependencies,
3. downloads and verifies the 1.13 GB checkpoint,
4. runs `scripts/doctor.py` to check the setup,
5. starts the server and opens <http://127.0.0.1:8000>.

Later runs skip the setup steps. Close the window to stop the server.

To try the interface without the model (bicubic stand-in, clearly labelled as demo):

~~~bat
start.bat demo
~~~

macOS/Linux: `./start.sh` or `./start.sh demo`.

### Manual setup

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m scripts.download_model
.\.venv\Scripts\python.exe -m scripts.doctor
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --workers 1
~~~

Open <http://127.0.0.1:8000>. API docs: <http://127.0.0.1:8000/docs>. Only one terminal is needed now; the web UI is served by FastAPI.

The previous Streamlit interface still works if you prefer it: run the backend as above, then `python -m streamlit run frontend/app.py` in a second terminal and open <http://localhost:8501>.

## Start from a satellite map

Open the built-in web app at <http://127.0.0.1:8000> and choose **Satellite map**.
The Streamlit client still uses file uploads.

1. Use Esri World Imagery without a Google key, or select Google Maps Satellite.
2. Pan and click the centre of the area, or enter latitude and longitude and click **Go to coordinates**. The initial example is near Chennai, India.
3. Choose 1.28 km (one patch) or 2.48 km (four patches). The outline is approximate since the actual square follows the native 10 m satellite grid.
4. Click **Get Sentinel-2 preview**. Check the acquisition date and preview, optionally refine the area, then run super-resolution. Processing does not start automatically.

For Google Maps, [enable the Maps JavaScript API](https://developers.google.com/maps/documentation/javascript/get-api-key) and use a dedicated browser key. [Restrict it](https://developers.google.com/maps/api-security-best-practices) to that API and your website addresses, e.g. `http://127.0.0.1:8000/*` and `http://localhost:8000/*`. For local use, put `SRM_GOOGLE_MAPS_KEY=your_browser_key` in the Git-ignored project `.env` file or set the environment variable. Select **Google Maps Satellite**, leave the field blank and click **Enable Google Maps**. The server provides this browser key only to local requests. A key entered in the field overrides it in the browser for the session. Browser keys are visible in network requests. Keep the file out of shared archives and restrict the key. Google billing may apply. For prototypes, try a [Google Maps Demo Key](https://developers.google.com/maps/documentation/javascript/demo-key).

The basemap only locates the area. Its pixels are never used for inference. Map providers receive viewport requests. The server sends the selected coordinates to Earth Search and reads the corresponding [Sentinel-2 L2A cloud-optimized GeoTIFFs](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md) from AWS. The image can differ from the basemap in date, weather and detail. The source is Copernicus Sentinel-2 data. The app considers up to six low-cloud candidates from 40 recent catalog hits. It rejects incomplete crops or more than 5% flagged pixels in the local scene classification sample. This check can miss haze and clouds. RGB and NIR are scaled using catalog metadata, clipped to [0, 1] and stored at ×10,000. The AI output is an estimate.

The optional live test `python -m tests.map_smoke` uses Edge, Playwright, the public imagery services and an isolated demo processor. It uses Esri by default. Set `SRM_TEST_GOOGLE=1` to test the configured browser key with Google Maps instead.

## Troubleshooting

Run `python -m scripts.doctor` first. It checks the Python version, packages, checkpoint, storage lock and port and prints the fix for each problem.

| Symptom | Cause and fix |
|---|---|
| `Checkpoint not found` at startup | The 1.13 GB `.ckpt` is not in Git. Run `python -m scripts.download_model`. |
| `Use one API worker per storage directory` | Another backend is still running (check other terminals/Task Manager for `python.exe`). Close it, or set `SRM_DATA_ROOT` to another folder. |
| `[Errno 10048]` / address already in use | Port 8000 is taken. Close the old server or use `--port 8001`. |
| `ModuleNotFoundError` | Packages were installed into a different Python. Use `.\.venv\Scripts\python.exe` for every command, or run `start.bat`. |
| pip fails building `rasterio`/`torch` | Your Python is too new or too old for the pinned wheels. Install Python 3.13, delete `.venv`, run `start.bat` again. |
| `This TIFF does not contain Sentinel-2 band descriptions` | Choose RGBN or BGRN in Band order (the SEN2NAIP `lr.tif` is RGBN). |
| `Expected surface reflectance in [0, 10000]` | Choose the 0–1 value scale, or remove the L2A offset/NoData before uploading. |
| Map is blank on the select step | The map tiles and fonts load from the internet. Offline, use Center or Pixel coordinates; processing still works. |
| Job takes very long | 100 steps ≈ 20+ min per patch on a laptop CPU. Use Quick (20) for previews; see timings below. |

## Input requirements

- Exactly four bands: B04 (red), B03 (green), B02 (blue), B08 (NIR).
- Auto band detection uses those band descriptions. For unlabelled images, explicitly select RGBN or BGRN. Crops and outputs are always written as RGBN.
- Select either surface reflectance × 10,000 or reflectance in [0,1]. Values outside the selected range, unsupported embedded scale/offset metadata, and unmasked NaN/infinite values are rejected. A bounded sample is checked at upload; every selected pixel is checked before inference.
- Geographic processing requires a north-up 10 m projected raster with metre units. Reproject unsupported grids before upload.
- Images without a CRS are accepted for **pixel-only experiments**. Their coordinate system is preserved without inventing a location or a ground resolution; map selection and metre-based output claims are unavailable.

The 300 existing prepared test TIFFs have no CRS. They can exercise the CPU crop workflow but cannot demonstrate geographically located 2.5 m products. Obtain georeferenced originals to restore real coordinates. The existing SEN2NAIP demo at `data/raw/demo/demo/cross-sensor/ROI_0000/lr.tif` is georeferenced; select **RGBN** because its bands are unlabelled. Dataset files are not included in Git.

`scripts/prepare_test_images.py` now checks matching RGB/NIR grids and writes correctly labelled RGBN files. Existing prepared files are not overwritten; their BGRN descriptions are recognized and reordered when cropped.

## CPU workflow

The model configuration remains **128×128 inputs, factor 4, overlap 8, batch size 1, and num_workers 0**. The web app starts with **Quick (20 steps)** on CPU. Check the area first, then choose Balanced (50) or Detailed (100) for a longer run. GPU, Streamlit and API defaults remain at 100. During processing, the app reports denoising steps within each patch. Each job saves and uses its own selection, including after a restart.

100 steps performs five times as many denoising iterations as the original preview setting. It takes longer and may produce better reconstructed detail, but more steps do not guarantee better accuracy for every scene. Existing outputs must be regenerated; changing the selector does not alter a finished TIFF. Restart FastAPI after updating this code to enable the new options.

A real 100-step run on the same 128×128 test crop took **1325.7 seconds (22 minutes 6 seconds)** on this machine during development. Its visual change from the saved 20-step result was modest; extra sampling time alone did not produce a dramatic clarity improvement. This is not a controlled quality benchmark (the earlier job did not record its random seed). The report and TIFF are under `outputs/quality-comparison/steps100/`, with `outputs/quality-comparison/comparison.png` showing the shared-contrast comparison.

Use **Inspect fine detail** below the comparison to compare native SR pixels against a labelled bicubic baseline. Both use the same area and contrast. Integer magnification avoids browser smoothing; the TIFF is not sharpened or otherwise altered by the viewer.

- Center crop: at most 128×128 source pixels → one model patch.
- A 248×248 rectangle → four patches.
- A 256×256 rectangle → nine patches because of overlapping edge windows, so the default four-patch limit rejects it.
- A 512×512 image would need 25 patches. The app never sends it automatically.
- The plan and actual OpenSR patch count must agree before inference starts.
- Map rectangles are transformed from WGS84, snapped outward to native pixels, and intersected with the source extent. The displayed plan is the actual processed rectangle.
- Crops smaller than 128 pixels along an axis are edge-padded for inference. The final product removes this padding, retains the AOI extent, divides pixel spacing by four, and restores the valid-data mask.
- Map previews are downsampled and warped to Web Mercator for display only. The inference data is not reprojected or stretched.

Four CPU threads are the default, based on the local benchmark. Override `SRM_CPU_THREADS` to benchmark your hardware. This changes CPU scheduling, not the architecture or sampling count. Cropping reduces available image context, so boundary details can differ from a full-scene run.

### Measured locally

Historical **20-step** measurements on an Intel Core i5-13420H, using a center 128×128 crop from `001_10m_B2B3B4B8.tif`:

| Configuration | Patches | Inference + stitching |
|---|---:|---:|
| Original full-image workflow | 25 | User-reported 45–50 minutes |
| AOI, default PyTorch 8 threads | 1 | 195.6 seconds |
| AOI, 4 threads | 1 | 126.9 seconds |
| Geographic AOI via API, 4 threads (separate run) | 1 | 199.3 seconds |

Checkpoint/import loading took another 19.8 seconds in the four-thread benchmark; the backend pays this once at startup. Timings vary with CPU load and image content. The fixed-crop result is about 2 minutes 7 seconds; the geographic API run took 3 minutes 19 seconds. Sub-two-minute processing is not guaranteed.

Repeat the original 20-step actual-model benchmark (use `--sampling-steps 100` for the new detailed setting):

~~~powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_aoi data/test_images/prepared/001_10m_B2B3B4B8.tif --threads 4 --sampling-steps 20
~~~

For the georeferenced demo:

~~~powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_aoi data/raw/demo/demo/cross-sensor/ROI_0000/lr.tif --band-order rgbn
~~~

Reports and products are written under `outputs/benchmarks/`. The demo is 121×121 and exercises padding and removal.

## API

1. `POST /api/scenes`: multipart `file`, `band_order=auto|rgbn|bgrn`, `value_scale=10000|1`. Upload once; returns a scene ID, metadata and warnings.
2. `GET /api/scenes/{scene_id}/preview`: bounded PNG preview.
3. `POST /api/scenes/{scene_id}/plan`: an AOI JSON object.
4. `POST /api/super-resolve`: `{"scene_id":"...","aoi":{"mode":"center"},"sampling_steps":100}` → HTTP 202 and persistent job ID. Allowed sampling counts: 20, 50, 100; omitted defaults to 100.
5. `GET /api/jobs/{job_id}`: queue state, completed patches, plan and actual timing.
6. `GET /api/jobs/{job_id}/download`: SR TIFF; use `?product=crop` for the original selected area.
7. `GET /api/jobs/{job_id}/preview?product=sr|crop|bicubic`: display PNGs on the SR grid with one shared contrast stretch (used by the web UI's before/after slider).
8. `GET /api/jobs/{job_id}/evaluation` and `/evaluation/report`: band statistics, spatial detail, histograms and a text report.

Other AOIs:

~~~json
{"mode":"pixel","x":192,"y":192,"width":128,"height":128}
~~~

~~~json
{"mode":"bbox","bbox":[-106.229,37.096,-106.222,37.102]}
~~~

Bboxes are west, south, east, north in WGS84. Arbitrary polygons and antimeridian crossing are unsupported. The old multipart `/api/super-resolve` upload contract was replaced: callers must inspect/upload a scene and explicitly select an AOI.

## Jobs and storage

SQLite job records and per-scene metadata live under `outputs/app/`. A single executor serializes model use; up to eight active/queued jobs are accepted. Queue overflow returns HTTP 429.

Completed jobs remain downloadable after restart. Queued jobs resume; interrupted preparation/inference is marked failed with a resubmission message. Shutdown finishes the current job and leaves pending jobs queued.

Use Saved jobs in the sidebar to reopen or delete completed/failed jobs. Equivalent endpoints: `GET /api/jobs`, `DELETE /api/jobs/{id}`, `DELETE /api/scenes/{id}`. Downloads remain until explicitly deleted; there is no automatic expiry. Failed uploads are cleaned immediately.

This is a local single-user application. Keep it bound to localhost unless authentication and per-user access controls are added.

## Configuration

| Environment variable | Default |
|---|---|
| SRM_API_URL | http://127.0.0.1:8000 |
| SRM_DATA_ROOT | outputs/app under the project root |
| SRM_CHECKPOINT | project-root opensr-ldsrs2_v1_0_0.ckpt |
| SRM_CPU_THREADS | 4, capped to available logical CPUs |
| SRM_MAX_PATCHES | 4 |
| SRM_MAX_PENDING_JOBS | 8 |
| SRM_MAX_UPLOAD_MB | 256 |
| SRM_DEMO_MODE | 0 (set 1 for a labelled bicubic stand-in; no checkpoint needed) |

The Streamlit upload limit is also set to 256 MB in `.streamlit/config.toml`; change both if needed. API body limits apply before multipart parsing and again while saving the actual file.

## Validation and scientific limits

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
~~~

Fast tests use a deterministic inference double to check input validation, patch budgets, metadata, padding, band order, queue limits, persistence and downloads. They do not establish model quality. The benchmark runs the actual pretrained model.

Automated tests include Streamlit state regressions, per-job sampling settings, native pixel detail inspection, and agreement with the installed OpenSR patch planner. A real-model API run also verified a WGS84 AOI, patch progress, padding removal, original extent/CRS and a 2.5 m output grid.

Optional browser test (requires installed Microsoft Edge): install `requirements-browser.txt`, run `python -m uvicorn tests.browser_server:app --port 18000`, then run Streamlit on port 18501 with `SRM_API_URL=http://127.0.0.1:18000`. Run `python -m tests.browser_smoke` in a third terminal. This test server is explicitly a fast interpolation double; it checks drawing, previews, job UI and downloads, not model inference. Screenshots and downloads go to `outputs/browser-test/`.

A denser 2.5 m output grid is a learned estimate, not a native 2.5 m observation. Existing saved demo evaluation scored slightly below bicubic (PSNR 18.120 vs 18.346 dB; SSIM 0.37530 vs 0.39278) under the original histogram-matched cross-sensor evaluation. Do not infer quality improvement from sharper previews. Validate more registered reference tiles and report uncertainty before making scientific claims.

The pretrained weights and model architecture are unchanged. Lower-step modes remain available for previews.

LDSR-S2 sampling is stochastic. The current app does not fix random seeds, so repeated jobs need not be pixel-identical even with the same inputs and settings. The benchmark CLI accepts `--seed` (default 42) for controlled comparisons.

## Project layout

~~~text
satellite-srm/
├─ start.bat / start.sh       one-click launcher (setup + doctor + server)
├─ web/                       built-in web UI (index.html, styles.css, app.js)
├─ backend/
│  ├─ main.py                 FastAPI app, upload limits, serves web/
│  ├─ settings.py             environment configuration
│  ├─ routes/                 health, super_resolution, previews, evaluation
│  └─ services/               srm_service (LDSR-S2), demo_service, job_manager, storage, evaluation_service
├─ inference/                 AOI planning/cropping, model loading, geospatial SR, previews
├─ configs/ldsrs2.yaml        upstream model configuration (opensr-model 1.1.1)
├─ frontend/                  legacy Streamlit UI (optional)
├─ evaluation/                offline evaluation scripts
├─ scripts/                   doctor, download_model, benchmark_aoi, compare_quality, prepare_test_images
├─ tests/                     unit + API tests (python -m unittest discover -s tests)
└─ docs/presentations/        project slide decks and their generator scripts
~~~
