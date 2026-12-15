from unittest.mock import patch
from starlette.requests import Request

import numpy as np
import rasterio
from affine import Affine
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.routes.super_resolution import router
from backend.services.satellite import MapSelection, SatelliteError, fetch_scene, read_window
from backend.services.storage import SceneStore
from tests.helpers import RasterTestCase


def item():
    assets = {name: {"raster:bands": [{"scale": .0001, "offset": -.1, "nodata": 0}]}
              for name in ("red", "green", "blue", "nir", "scl")}
    return {"id": "S2_TEST", "properties": {"datetime": "2026-11-20T00:00:00Z"}, "assets": assets}


def sample(asset, band, area):
    value = {"SCL": 4, "B04": 2000, "B03": 3000, "B02": 4000, "B08": 5000}[band]
    return (np.full((area.size, area.size), value, dtype="uint16"),
            "EPSG:32644", Affine(10, 0, 395610, 0, -10, 1418400))


class SatelliteTests(RasterTestCase):
    def setUp(self):
        super().setUp()
        self.store = SceneStore(self.root / "scenes")
        app = FastAPI()
        app.state.scenes = self.store
        app.include_router(router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.area = dict(lat=12.823, lng=80.044)

    @patch("backend.services.satellite.search", return_value=[item()])
    @patch("backend.services.satellite.read_window", side_effect=sample)
    def test_map_to_preview_and_plan(self, read, search):
        for size, patches in [(128, 1), (248, 4)]:
            response = self.client.post("/api/scenes/from-map", json=dict(self.area, size=size))
            self.assertEqual(response.status_code, 201, response.text)
            scene = response.json()
            self.assertEqual(scene["acquisition"]["item_id"], "S2_TEST")
            identifier = scene["scene_id"]
            with rasterio.open(self.store.path(identifier) / "source.tif") as src:
                self.assertEqual(src.shape, (size, size))
                self.assertEqual(src.read()[:, 0, 0].tolist(), [1000, 2000, 3000, 4000])
            url = f"/api/scenes/{identifier}"
            self.assertEqual(self.client.get(url + "/preview").status_code, 200)
            plan = self.client.post(url + "/plan", json=dict(mode="pixel", x=0, y=0, width=size, height=size))
            self.assertEqual(plan.json()["patches"], patches)

    def test_invalid_selection_never_contacts_catalog(self):
        with patch("backend.services.satellite.search") as search:
            for override in [dict(lat=95), dict(lng=-181), dict(size=1024), dict(url="bad")]:
                response = self.client.post("/api/scenes/from-map", json=self.area | override)
                self.assertEqual(response.status_code, 422)
            search.assert_not_called()

    @patch("backend.services.satellite.search", return_value=[item()])
    def test_clouds_and_missing_coverage_leave_no_scene(self, search):
        for value in (None, (np.full((64, 64), 9), None, None)):
            with patch("backend.services.satellite.read_window", return_value=value):
                response = self.client.post("/api/scenes/from-map", json=self.area)
                self.assertEqual(response.status_code, 502)
                self.assertEqual(list(self.store.directory.iterdir()), [])

    def test_local_browser_key(self):
        from backend.main import maps_browser_key

        def request(client="127.0.0.1", host=b"localhost", site=b"same-origin", picker=b"1"):
            return Request({"type": "http", "path": "/", "client": (client, 1234),
                            "headers": [(b"host", host), (b"sec-fetch-site", site),
                                        (b"x-srm-picker", picker)]})

        with patch.dict("os.environ", SRM_GOOGLE_MAPS_KEY="test-value"):
            response = maps_browser_key(request())
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertIn(b"test-value", response.body)
            for blocked in (request(client="192.0.2.1"), request(host=b"example.org"),
                            request(site=b"cross-site"), request(picker=b"")):
                response = maps_browser_key(blocked)
                self.assertEqual(response.status_code, 403)
                self.assertNotIn(b"test-value", response.body)

    def test_reject_untrusted_assets(self):
        with self.assertRaises(SatelliteError):
            read_window({"href": "https://example.org/B04.tif"}, "B04", MapSelection(**self.area))
