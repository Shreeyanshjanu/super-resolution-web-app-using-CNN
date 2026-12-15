from io import BytesIO, TextIOWrapper
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import rasterio

from backend.services.srm_service import SRMService
from frontend.components.results import detail_images
from inference.aoi import AOI, plan_crop, write_crop
from tests.helpers import RasterTestCase
from tests.test_api import StubService


class QualityTests(RasterTestCase):
    def test_each_job_uses_its_saved_steps_and_restores_model_config(self):
        config=SimpleNamespace(denoiser_settings=SimpleNamespace(sampling_steps=100))
        model=SimpleNamespace(config=config)
        with patch("backend.services.srm_service.load_model",return_value=(model,"cpu")):
            service=SRMService()
        observed=[]
        def infer(**kwargs):
            observed.append(kwargs["model"].config.denoiser_settings.sampling_steps)
            return self.source
        with patch("inference.geospatial.super_resolve",side_effect=infer), \
             patch("backend.services.srm_service.finish_output",return_value=self.source):
            for steps in (20,100,50):
                result=service.process(self.source,self.root,{"patches":1},sampling_steps=steps)
                self.assertEqual(result["sampling_steps"],steps)
                self.assertEqual(model.config.denoiser_settings.sampling_steps,100)
                with rasterio.open(self.source) as product:
                    self.assertEqual(product.tags()["sampling_steps"],str(steps))
        self.assertEqual(observed,[20,100,50])

    def test_redirected_windows_pipeline_logs(self):
        from inference.geospatial import super_resolve

        for errors in ("surrogateescape", "strict"):
            stream = TextIOWrapper(BytesIO(), encoding="cp1252", errors=errors)
            with self.subTest(errors=errors), patch("sys.stdout", stream), \
                 patch("inference.geospatial.large_file_processing") as pipeline:
                pipeline.return_value.image_meta = {"image_windows": [1]}
                pipeline.return_value.run.side_effect = lambda: print("\U0001f4c4") or self.source
                self.assertEqual(super_resolve(self.source, Mock(), "cpu", max_patches=100), self.source)
                stream.flush()
                self.assertIn(b"\\U0001f4c4", stream.buffer.getvalue())

    def test_pipeline_releases_input_before_job_cleanup(self):
        import torch
        from inference.geospatial import super_resolve
        from tests.helpers import make_raster

        source = make_raster(self.root / "patch.tif", 128, 128)
        output = super_resolve(source, torch.nn.Upsample(scale_factor=4), "cpu")
        self.assertTrue(output.is_file())
        source.rename(self.root / "released.tif")

    def test_step_progress_and_hook_cleanup_on_failure(self):
        model = Mock()
        model.config.denoiser_settings.sampling_steps = 100
        register = model.model.model.register_forward_hook
        reports = []

        def infer(**kwargs):
            hook = register.call_args.args[0]
            for _ in range(21):
                hook(None, None, None)
            raise RuntimeError("interrupted")

        with patch("backend.services.srm_service.load_model", return_value=(model, "cpu")), \
             patch("backend.services.srm_service.perf_counter", side_effect=range(22)), \
             patch("inference.geospatial.super_resolve", side_effect=infer):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                SRMService().process(self.source, self.root, {"patches": 2},
                                     lambda done, total: reports.append((done, total)), 20)
        self.assertEqual(reports[0], (0.05, 2))
        self.assertEqual(reports[-1], (1.05, 2))
        self.assertNotIn((1, 2), reports)
        register.return_value.remove.assert_called_once()
        self.assertEqual(model.config.denoiser_settings.sampling_steps, 100)

    def test_failed_inference_restores_sampling_steps(self):
        model=SimpleNamespace(config=SimpleNamespace(denoiser_settings=SimpleNamespace(sampling_steps=100)))
        with patch("backend.services.srm_service.load_model",return_value=(model,"cpu")):
            service=SRMService()
        with patch("inference.geospatial.super_resolve",side_effect=RuntimeError("test failure")):
            with self.assertRaises(RuntimeError):
                service.process(self.source,self.root,{"patches":1},sampling_steps=20)
        self.assertEqual(model.config.denoiser_settings.sampling_steps,100)

    def test_detail_view_preserves_sr_pixels_without_smoothing(self):
        plan=plan_crop(self.source,AOI())
        crop,model_input=write_crop(self.source,self.root/"job",plan,[1,2,3,4],10000)
        product=StubService().process(model_input,self.root/"job",plan)
        _,detail=detail_images(crop.read_bytes(),Path(product["output_path"]).read_bytes(),10,12,32,32)
        pixels=np.asarray(detail)
        self.assertEqual(detail.size,(256,256))
        np.testing.assert_array_equal(pixels[::2,::2],pixels[1::2,1::2])
