"""Web UI serving, job preview PNGs and the demo (bicubic) service."""
import io
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend.routes.previews import router as previews_router
from backend.routes.super_resolution import router
from backend.services.demo_service import DemoService
from backend.services.job_manager import JobManager
from backend.services.storage import SceneStore
from backend.settings import WEB_ROOT
from tests.helpers import RasterTestCase


class FastDemo(DemoService):
    def process(self, *args, **kwargs):
        import backend.services.demo_service as module
        original, module.time.sleep = module.time.sleep, lambda _: None
        try:
            return super().process(*args, **kwargs)
        finally:
            module.time.sleep = original


class WebTests(RasterTestCase):
    def setUp(self):
        super().setUp()
        self.manager = JobManager(FastDemo(), self.root / "jobs", max_pending=2)
        app = FastAPI()
        app.state.job_manager = self.manager
        app.state.scenes = SceneStore(self.root / "scenes")
        app.include_router(router)
        app.include_router(previews_router)
        self.client = TestClient(app)

    def tearDown(self):
        self.manager.shutdown()
        self.client.close()
        super().tearDown()

    def run_job(self, aoi):
        files = {"file": ("source.tif", self.source.read_bytes(), "image/tiff")}
        scene = self.client.post("/api/scenes", files=files).json()
        job = self.client.post("/api/super-resolve", json={"scene_id": scene["scene_id"], "aoi": aoi, "sampling_steps": 20})
        self.assertEqual(job.status_code, 202, job.text)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            result = self.client.get(f"/api/jobs/{job.json()['job_id']}").json()
            if result["status"] in ("completed", "failed"):
                return result
            time.sleep(0.02)
        self.fail("Demo job timed out")

    def test_demo_job_and_aligned_previews(self):
        job = self.run_job({"mode": "pixel", "x": 10, "y": 20, "width": 100, "height": 60})
        self.assertEqual(job["status"], "completed", job)
        sizes = {}
        for product in ("crop", "bicubic", "sr"):
            response = self.client.get(f"/api/jobs/{job['job_id']}/preview", params={"product": product})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.headers["content-type"], "image/png")
            sizes[product] = Image.open(io.BytesIO(response.content)).size
        # All three previews share the SR grid so the before/after slider aligns.
        self.assertEqual(set(sizes.values()), {(400, 240)})

    def test_preview_errors(self):
        self.assertEqual(self.client.get("/api/jobs/" + "0" * 32 + "/preview").status_code, 404)
        self.assertEqual(self.client.get("/api/jobs/x/preview", params={"product": "bad"}).status_code, 422)

    def test_demo_info_is_labelled(self):
        info = DemoService().info()
        self.assertTrue(info["demo"])
        self.assertIn("not LDSR-S2", info["model"])


class StaticTests(RasterTestCase):
    def test_web_files_present_and_reference_api(self):
        html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn("/static/app.js", html)
        script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
        for endpoint in ("/api/health", "/api/scenes", "/api/super-resolve", "/api/jobs", "/preview", "/evaluation"):
            self.assertIn(endpoint, script)
