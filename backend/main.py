from __future__ import annotations
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from filelock import FileLock, Timeout

from backend.routes.evaluation import router as evaluation_router
from backend.routes.health import router as health_router
from backend.routes.previews import router as previews_router
from backend.routes.super_resolution import router as sr_router
from backend.services.job_manager import JobManager
from backend.services.srm_service import SRMService
from backend.services.storage import SceneStore
from backend.settings import PROJECT_ROOT, DATA_ROOT, DEMO_MODE, MAX_PENDING_JOBS, MAX_UPLOAD_BYTES, WEB_ROOT


class UploadLimit:
    """Limit the request body before multipart parsing and disk spooling."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        limit = MAX_UPLOAD_BYTES + 1024 * 1024
        headers = dict(scope.get("headers", []))
        try:
            size = int(headers.get(b"content-length", b"0"))
        except ValueError:
            size = -1
        if size < 0 or size > limit:
            return await JSONResponse({"detail": "Upload exceeds the configured request size limit."}, status_code=413)(scope, receive, send)
        total = 0
        async def limited_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > limit:
                from starlette.exceptions import HTTPException
                raise HTTPException(413, "Upload exceeds the configured request size limit.")
            return message
        await self.app(scope, limited_receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI):
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(DATA_ROOT / "worker.lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise RuntimeError("Use one API worker per storage directory; another SRM process is running.") from exc
    manager = None
    try:
        if DEMO_MODE:
            from backend.services.demo_service import DemoService
            service = DemoService()
        else:
            service = SRMService()
        manager = JobManager(service, DATA_ROOT / "jobs", MAX_PENDING_JOBS)
        app.state.srm_service = service
        app.state.job_manager = manager
        app.state.scenes = SceneStore(DATA_ROOT / "scenes")
        manager.recover()
        yield
    finally:
        if manager:
            manager.shutdown()
        lock.release()


app = FastAPI(title="Satellite SRM API", version="0.2.0",
              description="Selected-area Sentinel-2 super-resolution with ESA LDSR-S2.", lifespan=lifespan)
app.add_middleware(UploadLimit)
app.include_router(health_router)
app.include_router(sr_router)
app.include_router(evaluation_router)
app.include_router(previews_router)


@app.get("/api/maps/browser-key", include_in_schema=False)
def maps_browser_key(request: Request):
    """Only the local picker may request this optional public browser credential."""
    from os import environ

    headers = {"Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin"}
    if (not request.client or request.client.host not in {"127.0.0.1", "::1"}
            or request.url.hostname not in {"127.0.0.1", "localhost", "::1"}
            or request.headers.get("x-srm-picker") != "1"
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"):
        return JSONResponse({"detail": "Local access only."}, 403, headers=headers)
    key = environ.get("SRM_GOOGLE_MAPS_KEY", "").strip()
    config = PROJECT_ROOT / ".env"
    if not key and config.is_file():
        for line in config.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "SRM_GOOGLE_MAPS_KEY":
                key = value.strip().strip("'").strip('"')
                break
    return JSONResponse({"key": key}, headers=headers)


@app.get("/api")
def api_root():
    return {"name": "Satellite SRM API", "status": "running", "docs": "/docs"}


if WEB_ROOT.is_dir():
    app.mount("/static", StaticFiles(directory=WEB_ROOT), name="static")

    @app.get("/", include_in_schema=False)
    def web_app():
        return FileResponse(WEB_ROOT / "index.html")
else:
    @app.get("/")
    def root():
        return {"name": "Satellite SRM API", "status": "running", "docs": "/docs"}
