"""Frame-local false-positive and duplicate suppression regression tests."""
import unittest
from unittest.mock import Mock

import numpy as np

from app.config import AppConfig, DETECTION_MODES, SOURCE_LANGUAGES
from app.ocr.common import DetectedBlock
from app.ocr.factory import OCRFactory
from app.ocr.filtering import FrameOCRFilter, estimate_glyph_size
from app.pipeline import TranslationPipeline


def polygon(box):
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)


def block(box, text, *, lines=None, vertical=False):
    return DetectedBlock(box, [polygon(box)] if lines is None else lines, vertical,
                         (0, 0, 0), (255, 255, 255), text)


class FilteringTests(unittest.TestCase):
    def test_five_times_size_is_rejected_in_both_orientations(self):
        normal = block((0, 0, 60, 20), "normal")
        vertical = block((100, 0, 120, 80), "テスト", vertical=True)
        huge = block((200, 0, 500, 100), "巨大")
        huge_vertical = block((550, 0, 650, 300), "巨大", vertical=True)
        all_blocks = [normal, vertical, huge, huge_vertical]
        self.assertEqual(FrameOCRFilter(all_blocks).filter_recognized(all_blocks), [normal, vertical])

    def test_long_narrow_bar_read_as_one_character_is_rejected(self):
        normal = block((0, 0, 80, 20), "normal")
        bar = block((100, 0, 120, 200), "一", vertical=True)
        self.assertEqual(FrameOCRFilter([normal, bar]).filter_recognized([bar, normal]), [normal])

    def test_long_real_text_and_multiline_paragraph_are_not_oversized(self):
        normal = block((0, 0, 60, 20), "normal")
        long = block((0, 100, 500, 120), "A legitimate very long sentence in a single line")
        paragraph = block((100, 150, 300, 350), "Many lines of normal text",
                          lines=[polygon((100, y, 300, y + 20)) for y in range(150, 350, 25)])
        self.assertEqual(estimate_glyph_size(paragraph), 20)
        all_blocks = [normal, long, paragraph]
        self.assertEqual(FrameOCRFilter(all_blocks).filter_recognized(all_blocks), all_blocks)

    def test_without_a_reference_one_large_title_is_preserved(self):
        title = block((0, 0, 300, 150), "Title")
        self.assertEqual(FrameOCRFilter([title]).filter_recognized([title]), [title])
        unknown = block((0, 200, 600, 400), "Multiline paragraph without any line geometry", lines=[])
        self.assertIsNone(estimate_glyph_size(unknown, recognized=True))

    def test_duplicate_normalization_and_batch_state_preserve_separate_bubbles(self):
        a = block((0, 0, 120, 30), "Hello world")
        duplicate = block((3, 2, 125, 32), "Ｈｅｌｌｏ\nworld")
        elsewhere = block((0, 70, 120, 100), "Hello world")
        different = block((0, 0, 120, 30), "Hello world!")
        cleanup = FrameOCRFilter([a, duplicate, elsewhere, different])
        self.assertEqual(cleanup.filter_recognized([a]), [a])
        self.assertEqual(cleanup.filter_recognized([duplicate, elsewhere, different]), [elsewhere, different])
        self.assertEqual(FrameOCRFilter([duplicate]).filter_recognized([duplicate]), [duplicate])

    def test_same_translation_overlapping_only(self):
        a = block((0, 0, 100, 25), "reading one")
        duplicate = block((2, 2, 102, 27), "reading two")
        elsewhere = block((0, 80, 100, 105), "reading three")
        cleanup = FrameOCRFilter([a, duplicate, elsewhere])
        self.assertEqual(cleanup.filter_translated([a, duplicate, elsewhere], ["same", "same", "same"]),
                         [(a, "same"), (elsewhere, "same")])


class PipelineFilteringTests(unittest.TestCase):
    def test_comic_and_general_pipeline_filter_before_and_after_translation(self):
        frame = np.full((480, 640, 3), 255, dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        common = block((10, 10, 120, 30), "first original")
        fillers = [block((10, 50 + i * 35, 120, 70 + i * 35), f"original {i}") for i in range(7)]
        duplicate = block((12, 11, 122, 31), "first original")  # next comic OCR batch
        alternate_reading = block((11, 12, 121, 32), "second original")
        false_bar = block((370, 10, 390, 310), "一", vertical=True)
        blocks = [common, *fillers, duplicate, alternate_reading, false_bar]
        translator = Mock()
        translator.translate_batch.side_effect = lambda texts: ["same" if text.endswith(" original") else text for text in texts]
        detector = Mock()
        detector.detect.return_value = (mask, blocks)
        recognizer = Mock()
        recognizer.recognize_blocks.side_effect = lambda frame, batch: batch
        recognizer.detect_and_recognize_general.return_value = (mask, blocks)
        recognizer.general_gpu_active = False
        recognizer.get_comic_timings.return_value = {}
        restorer = Mock()
        restorer.inpaint.return_value = (frame.copy(), mask)
        factory = OCRFactory(detector=lambda **kw: detector, manga=lambda **kw: recognizer,
                             rapid=lambda **kw: recognizer, restorer=lambda **kw: restorer)

        for mode, language in ((DETECTION_MODES[0], SOURCE_LANGUAGES[1]),
                               (DETECTION_MODES[2], SOURCE_LANGUAGES[2])):
            for fast in (True, False):
                with self.subTest(mode=mode, fast=fast):
                    translator.reset_mock()
                    pipeline = TranslationPipeline(
                        AppConfig(embedded_local=False, source_language=language, detection_mode=mode,
                                  ocr_compute="cpu", fast_text_overlay=fast),
                        ocr_factory=factory, translation_factory=lambda _: (translator, None),
                    )
                    try:
                        result = pipeline.process_frame(frame)
                        self.assertEqual(len(result.blocks), 8)
                        self.assertEqual([b.source_text for b in result.blocks], [common.text, *[b.text for b in fillers]])
                        sent = [text for call in translator.translate_batch.call_args_list for text in call.args[0]]
                        self.assertEqual(sent.count(common.text), 1)
                        self.assertNotIn(false_bar.text, sent)
                        self.assertIn(alternate_reading.text, sent)
                    finally:
                        pipeline.close()


if __name__ == "__main__":
    unittest.main()
