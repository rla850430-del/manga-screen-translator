import gc
import unittest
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
