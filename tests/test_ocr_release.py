import gc
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.ocr.rapid import RapidOCREngine
from app.ocr.preferred_rapid import PreferredRapidOCR
from app.ocr.hayai import HayaiOCREngine
from dataclasses import replace
from unittest.mock import Mock, patch
from weakref import ref

from app.config import AppConfig
from app.languages import AUTO_DETECTION_MODE, SOURCE_LANGUAGES
from app.pipeline import COMIC_VERTICAL_MODE, DOCUMENT_MODE, TranslationPipeline


class Model:
    def __init__(self, *args, **kwargs):
        self.cycle = self


class Factory:
    create_detector = create_japanese_recognizer = create_multilingual_recognizer = Model


class OCRReleaseTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("app.pipeline.torch.cuda.is_available", return_value=False))
        self.initialized = self.enterContext(patch("app.pipeline.torch.cuda.is_initialized", return_value=True))
        self.empty = self.enterContext(patch("app.pipeline.torch.cuda.empty_cache"))
        self.enterContext(patch("app.translation_backends.load_ollama_key", return_value=""))
        config = AppConfig(embedded_local=False, fast_text_overlay=True, ocr_profile="new",
                           source_language=SOURCE_LANGUAGES[2], detection_mode=AUTO_DETECTION_MODE)
        self.p = TranslationPipeline(config, ocr_factory=Factory(), translation_factory=lambda _: (Mock(), None))
        self.collect = self.enterContext(patch("app.pipeline.gc.collect", wraps=gc.collect))

    def change(self, **settings):
        self.p.update_config(replace(self.p.config, **settings))

    def load(self):
        self.p.ensure_loaded(comic_mode=False)
        self.p.ensure_loaded(comic_mode=True)
        return tuple(ref(m) for m in (*self.p.rapid_ocrs.values(), self.p.detector, self.p.manga_ocr)
                     if m is not None)

    def test_language_and_japanese_round_trip(self):
        doc, comic, detector = self.load()
        self.change(source_language=SOURCE_LANGUAGES[3])
        self.assertIsNone(doc())
        self.assertIsNone(comic())
        self.assertIs(detector(), self.p.detector)
        self.assertEqual(self.load()[2], detector)
        self.change(source_language=SOURCE_LANGUAGES[1])
        doc, same, manga = self.load()
        self.assertEqual(same, detector)
        self.assertEqual(self.load(), (doc, detector, manga))
        self.change(source_language=SOURCE_LANGUAGES[2])
        self.assertIsNone(manga())
        self.assertIsNone(doc())
        self.assertEqual(self.load()[2], detector)

    def test_fixed_modes_and_auto_reuse(self):
        self.change(detection_mode=COMIC_VERTICAL_MODE)
        self.p.ensure_loaded()
        comic = ref(next(iter(self.p.rapid_ocrs.values())))
        detector = ref(self.p.detector)
        self.change(detection_mode=AUTO_DETECTION_MODE)
        same_comic, doc, same_detector = self.load()
        self.assertEqual((same_comic, same_detector), (comic, detector))
        self.assertEqual(self.load(), (comic, doc, detector))
        self.collect.assert_not_called()
        self.change(detection_mode=COMIC_VERTICAL_MODE)
        self.assertFalse(self.p.rapid_ocrs)
        self.assertIsNone(comic())
        self.assertIsNone(doc())
        self.assertIsNotNone(detector())
        self.assertIs(self.p.detector, detector())
        self.p.ensure_loaded()
        self.assertEqual(len(self.p.rapid_ocrs), 1)
        self.change(detection_mode=DOCUMENT_MODE)
        self.assertFalse(self.p.rapid_ocrs)
        self.assertIsNone(detector())

    def test_japanese_document_drops_comic_models(self):
        self.change(source_language=SOURCE_LANGUAGES[1])
        doc, detector, manga = self.load()
        self.change(detection_mode=DOCUMENT_MODE)
        self.assertIsNone(detector())
        self.assertIsNone(manga())
        self.assertIsNone(doc())

    def test_japanese_comic_keeps_only_cuda_recognizer(self):
        self.change(source_language=SOURCE_LANGUAGES[1])
        for device in ("cpu", "cuda"):
            with self.subTest(device=device):
                self.change(detection_mode=AUTO_DETECTION_MODE)
                self.p.ocr_device = device
                doc, detector, manga = self.load()
                self.change(detection_mode=COMIC_VERTICAL_MODE)
                self.assertIsNone(doc())
                self.assertIsNotNone(detector())
                self.assertIs(self.p.detector, detector())
                self.assertEqual(manga() is not None, device == "cuda")
                self.assertIs(self.p.manga_ocr, manga())

    def test_unrelated_and_fast_settings(self):
        refs = self.load()
        self.change(max_font_size=55, force_horizontal_translation=True)
        self.assertEqual(self.load(), refs)
        self.collect.assert_not_called()
        self.empty.assert_not_called()
        self.change(fast_general_ocr=not self.p.config.fast_general_ocr)
        self.assertIsNone(refs[0]())
        self.assertIsNone(refs[1]())
        self.assertIsNotNone(refs[2]())

    def test_backend_change_releases_all_ocr(self):
        self.change(source_language=SOURCE_LANGUAGES[1])
        refs = self.load()
        self.assertEqual(len(refs), 3)
        self.change(google_translation=True)
        self.assertTrue(all(r() is None for r in refs))
        self.collect.assert_called_once_with()
        self.empty.assert_called_once_with()

    def test_profiles_and_close(self):
        for profile in ("original", "new"):
            refs = self.load()
            self.change(ocr_profile=profile)
            self.assertTrue(all(r() is None for r in refs))
        refs = self.load()
        self.p.close()
        self.p.close()
        self.assertTrue(all(r() is None for r in refs))
        self.assertEqual(self.collect.call_count, 3)
        self.assertEqual(self.empty.call_count, 3)

    def test_close_releases_ocr_and_propagates_backend_error(self):
        refs = self.load()
        error = RuntimeError("translator close failed")
        self.p.translator.close.side_effect = error
        with self.assertRaises(RuntimeError) as raised:
            self.p.close()
        self.assertIs(raised.exception, error)
        self.assertTrue(all(r() is None for r in refs))

    def test_saver_without_cuda(self):
        self.initialized.return_value = False
        refs = self.load()
        with patch("app.pipeline.use_vram_saver", return_value=True):
            self.change(embedded_memory_mode="saver")
        self.assertTrue(all(r() is None for r in refs))
        self.collect.assert_called_once_with()
        self.empty.assert_not_called()

    def rapid(self, comic):
        engine = RapidOCREngine.__new__(RapidOCREngine)
        engine._comic_crops = comic
        engine.directml_lost = False
        cpu = SimpleNamespace(_model_path="fake")
        wrapper = SimpleNamespace(session=cpu)
        engine._engine = Mock(text_rec=SimpleNamespace(session=wrapper))
        engine._engine._load_rec_model.return_value = engine._engine.text_rec
        engine._engine._load_det_model.return_value = engine._engine.text_rec
        engine._comic_sessions = (cpu, Model()) if comic else None
        engine._general_sessions = [] if comic else [(wrapper, cpu, Model())]
        self.p.rapid_ocrs[self.p._rapid_key(self.p.config.source_language, comic)] = engine
        return engine

    def test_comic_failure_auto_reload_once_then_document_failure(self):
        doc = ref(self.rapid(False))
        comic = self.rapid(True)
        frame = np.zeros((40, 50, 3), np.uint8)
        block = SimpleNamespace(vertical=False, lines=[np.array([[2, 2], [30, 15]])])
        comic._engine.recognize_txt.side_effect = RuntimeError
        comic._recognize_comic_lines(frame, [block])
        with patch.object(self.p, "_resolve_frame_mode", return_value=(None, False, None, None)):
            self.assertTrue(self.p.load_auto_ocr_for_frame(frame))
            self.assertFalse(self.p.load_auto_ocr_for_frame(frame))
        self.assertIsNone(doc())
        self.collect.assert_called_once()
        doc = self.rapid(False)
        doc._engine.side_effect = [RuntimeError, None]
        doc._recognize_general_image(frame)
        self.p.ensure_loaded(comic_mode=True)
        self.p.ensure_loaded(comic_mode=False)
        self.assertEqual(list(self.p.rapid_ocrs.values()), [comic, doc])
        self.assertEqual(self.collect.call_count, 2)

    def test_document_failure_releases_comic_before_reload(self):
        comic = ref(self.rapid(True))
        doc = self.rapid(False)
        self.p.ensure_loaded(comic_mode=True)
        detector = self.p.detector
        self.collect.assert_not_called()
        gpu = ref(doc._general_sessions[0][2])
        gpu().cycle = None

        def recognize(*args, **kwargs):
            if doc.general_gpu_active:
                raise RuntimeError
            self.assertIsNone(gpu())

        doc._engine.side_effect = recognize
        doc._recognize_general_image(None)
        self.p.ensure_loaded(comic_mode=True)
        self.assertIsNone(comic())
        self.assertIs(self.p.detector, detector)
        self.assertIn(doc, self.p.rapid_ocrs.values())
        self.assertFalse(doc.directml_lost)

    def test_medium_failure_and_small_partial_initialization(self):
        comic = ref(self.rapid(True))
        medium = self.rapid(False)
        medium._engine.side_effect = [RuntimeError, None]
        small = self.rapid(False)
        small._general_sessions = []
        preferred = PreferredRapidOCR.__new__(PreferredRapidOCR)
        preferred._engine = medium
        preferred._medium = True
        preferred._lost_medium = False
        preferred._cancelled = lambda: False
        preferred._source_language = self.p.config.source_language
        preferred._fast_detection = False
        self.p.rapid_ocrs[self.p._rapid_key(preferred._source_language, False)] = preferred
        gpu = Mock()
        gpu.get_providers.return_value = ["DmlExecutionProvider"]
        with (
            patch("app.ocr.preferred_rapid.RapidOCREngine", return_value=small),
            patch("app.ocr.rapid.directml_device_id", return_value=0),
            patch("onnxruntime.InferenceSession", side_effect=[gpu, RuntimeError]) as create,
        ):
            preferred.detect_and_recognize_general(np.zeros((20, 20, 3), np.uint8))
        self.assertEqual(create.call_count, 2)
        self.assertTrue(small.directml_lost)
        self.p.ensure_loaded(comic_mode=True)
        self.assertIsNone(comic())
        self.assertIn(preferred, self.p.rapid_ocrs.values())
        self.assertFalse(preferred.directml_lost)
        self.assertIs(preferred._engine, small)

    def test_hayai_loss_and_cuda_retention(self):
        doc = ref(self.rapid(False))
        hayai = HayaiOCREngine.__new__(HayaiOCREngine)
        self.p.manga_ocr = hayai
        hayai._backend = "directml"
        hayai._cache = {}
        hayai._model = Mock()
        hayai._model.ocr.side_effect = RuntimeError
        hayai._fallback = Mock()
        hayai._cancelled = lambda: False
        hayai.recognize_blocks(np.zeros((20, 20, 3), np.uint8), [SimpleNamespace(xyxy=(1, 1, 12, 12))])
        self.p.ensure_loaded(comic_mode=False)
        self.assertIsNone(doc())
        self.assertIs(self.p.manga_ocr, hayai)
        self.p.manga_ocr = Model()
        cuda = self.p.manga_ocr
        self.p.ocr_device = "cuda"
        self.rapid(False).directml_lost = True
        self.p.ensure_loaded(comic_mode=False)
        self.assertIs(self.p.manga_ocr, cuda)

    def test_replacement_gpu_survives_own_loss_only(self):
        comic = ref(self.rapid(True))
        medium = self.rapid(False)
        medium._engine.side_effect = [RuntimeError, None]
        small = self.rapid(False)
        small.prepare_gpu = Mock()
        medium.prepare_gpu = Mock()
        with (
            patch("app.ocr.preferred_rapid.ensure_ocr_assets", return_value=Path(".")),
            patch("app.ocr.preferred_rapid.RapidOCREngine", side_effect=[medium, small]),
        ):
            doc = PreferredRapidOCR(self.p.config.source_language, False)
            doc.detect_and_recognize_general(np.zeros((20, 20, 3), np.uint8))
        self.p.rapid_ocrs[self.p._rapid_key(self.p.config.source_language, False)] = doc
        self.p.ensure_loaded(comic_mode=True)
        self.assertIsNone(comic())
        self.assertIn(doc, self.p.rapid_ocrs.values())
        self.assertTrue(doc.directml_active)
        self.assertFalse(doc.general_gpu_active)
        self.rapid(True).directml_lost = True
        self.p.ensure_loaded(comic_mode=True)
        self.assertNotIn(doc, self.p.rapid_ocrs.values())

    def check_creation_failure(self, method):
        old = ref(self.rapid(False))
        cpu = Model()
        self.p.rapid_ocrs[self.p._rapid_key("other", False)] = cpu
        error = RuntimeError("fallback unavailable")
        with patch.object(self.p._ocr_factory, method, side_effect=error):
            with self.assertRaises(RuntimeError) as raised:
                self.p.ensure_loaded(comic_mode=True)
        self.assertIs(raised.exception, error)
        self.assertIsNotNone(old())
        detector = self.p.detector
        self.p.ensure_loaded(comic_mode=False)
        self.assertIsNone(old())
        self.assertIn(cpu, self.p.rapid_ocrs.values())
        self.assertIs(self.p.detector, detector)
        replacement = self.rapid(False)
        self.p.ensure_loaded(comic_mode=False)
        self.assertIn(replacement, self.p.rapid_ocrs.values())
        self.collect.assert_called_once()

    def test_multilingual_creation_failure_keeps_cuda(self):
        self.p.ocr_device = "cuda"
        cuda = self.p.manga_ocr = Model()
        self.check_creation_failure("create_multilingual_recognizer")
        self.assertIs(self.p.manga_ocr, cuda)

    def test_japanese_creation_failure_releases_directml_once(self):
        self.change(source_language=SOURCE_LANGUAGES[1])
        self.check_creation_failure("create_japanese_recognizer")
