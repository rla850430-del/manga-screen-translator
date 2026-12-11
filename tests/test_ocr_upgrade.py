from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
import hashlib

from app.config import AppConfig, SOURCE_LANGUAGES, DETECTION_MODES
from app.ocr_assets import OCRPreparationCancelled, ensure_ocr_assets
from app.pipeline import TranslationPipeline


class OCRUpgradeTests(unittest.TestCase):
    def test_new_install_defaults_and_existing_values(self):
        config = AppConfig()
        self.assertEqual(config.ocr_profile, "new")
        self.assertEqual(config.ocr_compute, "auto")
        self.assertEqual(config.detection_mode, DETECTION_MODES[0])
        self.assertEqual(config.source_language, SOURCE_LANGUAGES[1])
        self.assertEqual((config.capture_interval_ms, config.debounce_ms), (150, 100))
        self.assertEqual((config.min_font_size, config.max_font_size), (10, 40))
        self.assertEqual(config.embedded_model, "")
        self.assertEqual(config.embedded_compute, "auto")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.json"
            p.write_text('{"ocr_compute":"cpu","capture_interval_ms":400,"ocr_profile":"legacy","min_font_size":15}')
            loaded = AppConfig.load(p)
            self.assertEqual((loaded.ocr_compute, loaded.capture_interval_ms, loaded.ocr_profile, loaded.min_font_size),
                             ("cpu", 400, "legacy", 15))

    def test_gpu_new_and_legacy_general_routing(self):
        configuration = AppConfig(
            embedded_local=False, machine_translation=True, source_language=SOURCE_LANGUAGES[2], detection_mode=DETECTION_MODES[2],
            ocr_profile="new", ocr_compute="auto", fast_text_overlay=True,
        )
        with patch("app.pipeline.supports_advanced_rapid", return_value=True), \
                patch("app.pipeline.PreferredRapidOCR") as preferred, \
                patch("app.pipeline.RapidOCREngine") as legacy:
            p = TranslationPipeline(configuration)
            p._get_rapid_ocr(configuration.source_language)
            preferred.assert_called_once()
            legacy.assert_not_called()
            p.config.ocr_profile = "legacy"
            p._get_rapid_ocr(configuration.source_language)
            legacy.assert_called_once()
            p.config.ocr_profile = "new"
            p.config.ocr_compute = "cpu"
            p._get_rapid_ocr(configuration.source_language)
            self.assertEqual(legacy.call_count, 2)
            p.close()

    def test_standard_gpu_japanese_comics_choose_directml_hayai(self):
        configuration = AppConfig(
            embedded_local=False, machine_translation=True, source_language=SOURCE_LANGUAGES[1],
            detection_mode=DETECTION_MODES[0], ocr_profile="new", ocr_compute="auto", fast_text_overlay=True,
        )
        with patch("app.pipeline.torch.cuda.is_available", return_value=False), \
                patch("app.pipeline.directml_device_id", return_value=0), \
                patch("app.pipeline.ComicTextDetectorEngine"), \
                patch("app.pipeline.HayaiOCREngine") as hayai, \
                patch("app.pipeline.MangaOCREngine") as manga:
            p = TranslationPipeline(configuration)
            p.ensure_loaded()
            self.assertEqual(hayai.call_args.kwargs["backend"], "directml")
            manga.assert_not_called()
            # A user selecting legacy always gets MangaOCR.
            p.config.ocr_profile = "legacy"
            p.manga_ocr = None
            p.ensure_loaded()
            manga.assert_called_with(device="cpu")
            p.close()

    def test_verified_assets_and_cancel(self):
        data = b"known OCR data"
        info = dict(url="https://example.invalid/model.bin", bytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest())
        with tempfile.TemporaryDirectory() as tmp, \
                patch("app.ocr_assets.OCR_MODEL_DIR", Path(tmp)), \
                patch("app.ocr_assets.ASSETS", {"test": {"model.bin": info}}), \
                patch("app.ocr_assets.download_verified_model_file") as download:
            def write(_metadata, target, progress, cancelled):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                progress(100)
            download.side_effect = write
            progress = Mock()
            p = ensure_ocr_assets("test", progress)
            self.assertEqual((p / "model.bin").read_bytes(), data)
            download.assert_called_once()
            progress.assert_called_with(100)
            ensure_ocr_assets("test")
            download.assert_called_once()
            with self.assertRaises(OCRPreparationCancelled):
                ensure_ocr_assets("test", cancelled=lambda: True)

    def test_directml_hayai_converts_old_fp16_cache_to_fp32_without_download(self):
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from app import ocr_assets

        weight = numpy_helper.from_array(np.array([1.5, -2.25], dtype=np.float16), "w")
        graph = helper.make_graph(
            [helper.make_node("Cast", ["x"], ["x16"], to=TensorProto.FLOAT16),
             helper.make_node("Add", ["x16", "w"], ["y"])],
            "tiny", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [2])], [weight],
        )
        old_bytes = helper.make_model(graph).SerializeToString()
        expected = onnx.load_from_string(old_bytes)
        ocr_assets._widen_hayai_fp32(expected.graph)
        new_bytes = expected.SerializeToString()
        tokenizer = b"{}"
        sha = lambda data: hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, \
                patch("app.ocr_assets.OCR_MODEL_DIR", Path(tmp)), \
                patch("app.ocr_assets.HAYAI_ONNX_FILES", {
                    "tokenizer.json": (2, sha(tokenizer)), "hayai_prefill_fp16.onnx": (len(old_bytes), "upstream")}), \
                patch("app.ocr_assets.HAYAI_DML_PATCHES", {"hayai_prefill_fp16.onnx": (0, sha(old_bytes))}), \
                patch("app.ocr_assets.download_verified_model_file") as download:
            old = Path(tmp) / "hayai-directml-fp16"
            old.mkdir()
            (old / "hayai_prefill_fp16.onnx").write_bytes(old_bytes)
            (old / "tokenizer.json").write_bytes(tokenizer)
            # A conversion whose result does not match the pinned hash is refused; finished files stay.
            with patch("app.ocr_assets.HAYAI_DML_FP32", {
                    "hayai_prefill_fp16.onnx": ("hayai_prefill.onnx", len(new_bytes), "0" * 64)}), \
                    self.assertRaises(RuntimeError):
                ocr_assets.ensure_hayai_directml_assets()
            folder = Path(tmp) / "hayai-directml-fp32-v1"
            self.assertTrue((folder / "tokenizer.json").exists())
            self.assertFalse((folder / "hayai_prefill.onnx").exists())
            progress = Mock()
            with patch("app.ocr_assets.HAYAI_DML_FP32", {
                    "hayai_prefill_fp16.onnx": ("hayai_prefill.onnx", len(new_bytes), sha(new_bytes))}), \
                    patch("app.ocr_assets.shutil.copyfile") as copy:
                self.assertEqual(ocr_assets.ensure_hayai_directml_assets(progress), folder)
                copy.assert_not_called()
            download.assert_not_called()
            progress.assert_called_with(100)
            self.assertTrue((old / "hayai_prefill_fp16.onnx").exists())
            converted = onnx.load(str(folder / "hayai_prefill.onnx"))
            self.assertEqual(converted.graph.initializer[0].data_type, TensorProto.FLOAT)
            self.assertEqual(converted.graph.node[0].attribute[0].i, TensorProto.FLOAT)
            self.assertEqual(converted.graph.output[0].type.tensor_type.elem_type, TensorProto.FLOAT)
            self.assertEqual((folder / "tokenizer.json").read_bytes(), tokenizer)


if __name__ == "__main__":
    unittest.main()
