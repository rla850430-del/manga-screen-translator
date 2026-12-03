"""Ensure OCR components remain replaceable without real model weights."""
import unittest
from unittest.mock import Mock

import numpy as np

from app.config import AppConfig, DETECTION_MODES, SOURCE_LANGUAGES
from app.ocr.common import DetectedBlock
from app.ocr.factory import OCRFactory
from app.pipeline import TranslationPipeline


class FakeTranslator:
    def translate_batch(self, texts):
        return [f"translated: {text}" for text in texts]

    def update_settings(self, **settings):
        pass


class FakeDetector:
    def __init__(self, **kwargs):
        pass

    def detect(self, bgr_img, source_language, *, refine_text_mask=True):
        mask = np.zeros(bgr_img.shape[:2], dtype=np.uint8)
        block = DetectedBlock((10, 10, 60, 40), [], False, (0, 0, 0), (255, 255, 255))
        return mask, [block]


class FakeRecognizer:
    def __init__(self, **kwargs):
        self.general_gpu_active = False

    def prepare_gpu(self):
        self.general_gpu_active = True

    def detect_and_recognize_general(self, bgr_img):
        mask, blocks = FakeDetector().detect(bgr_img, "English")
        return mask, self.recognize_blocks(bgr_img, blocks)

    def recognize_blocks(self, bgr_img, blocks):
        for block in blocks:
            block.text = "source"
        return blocks

    def reset_comic_timings(self):
        pass

    def get_comic_timings(self):
        return {"test_ocr": 1.0}


class OCRModularityTests(unittest.TestCase):
    def test_compatibility_imports_point_to_new_adapters(self):
        from app import vision, ocr_upgrade
        from app.ocr.comic_detector import ComicTextDetectorEngine
        from app.ocr.manga import MangaOCREngine
        from app.ocr.hayai import HayaiOCREngine
        from app.ocr.rapid import RapidOCREngine
        from app.ocr.preferred_rapid import PreferredRapidOCR
        from app.ocr.restoration import LamaInpainter

        self.assertIs(vision.DetectedBlock, DetectedBlock)
        self.assertIs(vision.ComicTextDetectorEngine, ComicTextDetectorEngine)
        self.assertIs(vision.MangaOCREngine, MangaOCREngine)
        self.assertIs(vision.RapidOCREngine, RapidOCREngine)
        self.assertIs(vision.LamaInpainter, LamaInpainter)
        self.assertIs(ocr_upgrade.HayaiOCREngine, HayaiOCREngine)
        self.assertIs(ocr_upgrade.PreferredRapidOCR, PreferredRapidOCR)

    def test_cuda_failure_retains_cpu_fallback(self):
        detector = Mock(side_effect=[RuntimeError("CUDA failed"), FakeDetector()])
        manga = Mock(side_effect=[RuntimeError("CUDA failed"), FakeRecognizer()])
        factory = OCRFactory(detector=detector, manga=manga)
        factory.create_detector("cuda")
        factory.create_japanese_recognizer(
            "legacy", "cuda", True, progress=lambda _: None, cancelled=lambda: False,
        )
        self.assertEqual([c.kwargs["device"] for c in detector.call_args_list], ["cuda", "cpu"])
        self.assertEqual([c.kwargs["device"] for c in manga.call_args_list], ["cuda", "cpu"])

    def test_pipeline_processes_replacement_ocr_and_translation_backends(self):
        factory = OCRFactory(detector=FakeDetector, manga=FakeRecognizer, rapid=FakeRecognizer)
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        for detection_mode, source_language in (
            (DETECTION_MODES[0], SOURCE_LANGUAGES[1]),
            (DETECTION_MODES[0], SOURCE_LANGUAGES[2]),
            (DETECTION_MODES[2], SOURCE_LANGUAGES[2]),
        ):
            with self.subTest(detection_mode=detection_mode, source_language=source_language):
                pipeline = TranslationPipeline(
                    AppConfig(
                        embedded_local=False, source_language=source_language, detection_mode=detection_mode,
                        ocr_compute="cpu", fast_text_overlay=True,
                    ),
                    ocr_factory=factory,
                    translation_factory=lambda _: (FakeTranslator(), None),
                )
                try:
                    result = pipeline.process_frame(frame)
                    self.assertEqual(result.blocks[0].source_text, "source")
                    self.assertEqual(result.blocks[0].translated_text, "translated: source")
                    self.assertTrue(result.text_overlay)
                    if detection_mode == DETECTION_MODES[0]:
                        self.assertEqual(result.timings_ms["test_ocr"], 1.0)
                    else:
                        self.assertEqual(result.timings_ms["ocr_directml"], 0)
                finally:
                    pipeline.close()


if __name__ == "__main__":
    unittest.main()
