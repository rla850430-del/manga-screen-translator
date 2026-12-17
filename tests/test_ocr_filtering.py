"""Frame-local false-positive and duplicate suppression regression tests."""
import unittest
from threading import Event
from unittest.mock import Mock

import numpy as np

from app.config import AppConfig, DETECTION_MODES, SOURCE_LANGUAGES
from app.ocr.common import DetectedBlock
from app.ocr.factory import OCRFactory
from app.ocr.filtering import FrameOCRFilter, estimate_glyph_size, suppress_document_furigana
from app.pipeline import COMIC_OCR_BATCH, TranslationPipeline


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

    def test_contained_fragments_are_removed_even_with_an_ocr_error(self):
        paragraph = block((0, 0, 400, 120),
                          "The robot counted seven boxes and marked the door as open.", lines=[])
        first = block((10, 10, 170, 30), "robot counted sewen boxes")
        last = block((10, 60, 170, 80), "marked the door as open.")
        blocks = [first, last, paragraph]
        self.assertEqual(FrameOCRFilter(blocks).filter_recognized(blocks), [paragraph])

    def test_independent_caption_and_partial_reading_are_preserved(self):
        paragraph = block((0, 0, 400, 120), "The rover recorded a signal from the tower.", lines=[])
        caption = block((10, 10, 170, 30), "View from the north ridge")
        partial = block((10, 100, 170, 125), "After midnight the rover recorded a signal")
        blocks = [caption, paragraph, partial]
        self.assertEqual(FrameOCRFilter(blocks).filter_recognized(blocks), blocks)

    def test_short_interjections_survive_source_and_translation_filtering(self):
        first = block((0, 0, 40, 20), "Whoa!")
        second = block((4, 2, 44, 22), "Whoa!")
        blocks = [first, second]
        cleanup = FrameOCRFilter(blocks)
        self.assertEqual(cleanup.filter_recognized(blocks), blocks)
        self.assertEqual(cleanup.filter_translated(blocks, ["Look out!", "Look out!"]),
                         [(first, "Look out!"), (second, "Look out!")])

    def test_more_complete_reading_can_win_from_the_smaller_box(self):
        small = block((10, 10, 180, 35), "A courier delivered a replacement battery.")
        large = block((0, 0, 280, 95), "A courier delivered a replacement batry.", lines=[])
        for blocks in ([large, small], [small, large]):
            self.assertEqual(FrameOCRFilter(blocks).filter_recognized(blocks), [small])

    def test_contained_longer_reading_wins_without_a_length_ratio_limit(self):
        for small_text, large_text in (
            ("The station opens at noon.", "The station opens at noon"),
            ("荷物を受付に届けた", "荷物を受付に届け"),
            ("荷物を受付に届けて署名した", "荷物を受付に届け"),
        ):
            with self.subTest(small_text=small_text):
                small = block((10, 10, 180, 35), small_text, lines=[])
                large = block((0, 0, 280, 95), large_text, lines=[])
                for blocks in ([large, small], [small, large]):
                    self.assertEqual(FrameOCRFilter(blocks).filter_recognized(blocks), [small])

    def test_different_numbers_are_preserved_even_when_other_text_matches(self):
        for small_text, large_text in (
            ("第3倉庫の扉を開く", "第1倉庫の扉を開くよう伝えた"),
            ("Section 1", "Section 2: The road ahead"),
            ("Section 1", "Section 10: The road ahead"),
            ("600円の切符を買う", "1,600円の切符を買う予定です"),
            ("7gの塩を量る", "0.7gの塩を量る手順です"),
            ("Section 3", "Section 3.4: The morning shift"),
            ("気温は8℃まで上がる", "気温は−8℃まで上がる見込み"),
            ("第五工場の入口を開ける", "第二工場の入口を開けるよう頼んだ"),
            ("5 km to the station", "2–5 km to the station on foot"),
            ("Room 9 opens at noon", "Room +9 opens at noon tomorrow"),
            ("第〇三室の照明を消す", "第三室の照明を消すよう頼んだ"),
        ):
            with self.subTest(small_text=small_text):
                small = block((10, 10, 180, 35), small_text, lines=[])
                large = block((0, 0, 280, 95), large_text, lines=[])
                blocks = [small, large]
                self.assertEqual(FrameOCRFilter(blocks).filter_recognized(blocks), blocks)

    def test_damaged_quoted_field_can_be_resolved_from_surrounding_text(self):
        small = block((12, 0, 180, 54), "明朝『24番』の資料を受付に届けて確認する", lines=[])
        large = block((0, 8, 280, 95), "明朝27番』の資料を受付に届けて確認す", lines=[])
        blocks = [large, small]
        self.assertEqual(FrameOCRFilter(blocks).filter_recognized(blocks), [small])

    def test_balanced_brackets_win_against_an_equal_length_damaged_reading(self):
        small = block((10, 10, 180, 54), "明日『37号』の荷物を事務室まで運んで確認する", lines=[])
        large = block((0, 0, 280, 95), small.text.replace("『", "["), lines=[])
        for blocks in ([large, small], [small, large]):
            self.assertEqual(FrameOCRFilter(blocks).filter_recognized(blocks), [small])

    def test_short_sound_word_and_nameplate_inside_longer_text_survive(self):
        for small_text, large_text in (
            ("ワクワク", "旅行のことを考えるとワクワクして眠れない"),
            ("Honestly", "I honestly forgot that we were meeting"),
            ("局長", "局長は明日の便で帰るらしい"),
            ("局長！", "局長は明日の便で帰るらしい"),
        ):
            with self.subTest(small_text=small_text):
                small = block((10, 10, 50, 35), small_text, lines=[])
                large = block((0, 0, 280, 95), large_text, lines=[])
                blocks = [small, large]
                self.assertEqual(FrameOCRFilter(blocks).filter_recognized(blocks), blocks)

    def test_short_ending_fragment_with_matching_punctuation_is_removed(self):
        small = block((192, 68, 250, 90), "到着！", lines=[])
        large = block((0, 0, 280, 95), "長い旅を終えてようやく駅に到着！", lines=[])
        blocks = [small, large]
        self.assertEqual(FrameOCRFilter(blocks).filter_recognized(blocks), [large])

    def test_short_tail_requires_layout_agreement_and_no_clause_boundary(self):
        for box, text, expected in (
            ((15, 55, 35, 90), "受付を済ませたら全員で出発", 1),
            ((155, 55, 175, 90), "受付を済ませたら全員で出発", 2),
            ((15, 55, 35, 90), "手続きを済ませてからだぞ、隊長", 2),
        ):
            with self.subTest(box=box, text=text):
                small = block(box, text[-2:], lines=[], vertical=True)
                large = block((0, 0, 200, 100), text, lines=[], vertical=True)
                blocks = [small, large]
                self.assertEqual(len(FrameOCRFilter(blocks).filter_recognized(blocks)), expected)

    def test_latin_words_keep_contractions_hyphens_and_word_boundaries(self):
        for small_text, large_text in (
            ("Isn't", "It isn’t worth doing today."),
            ("at once", "That once happened ages ago."),
            ("re-check", "Please re-check the entrance."),
            ("take notes", "Retake notes only if the page is missing."),
            ("leave early", "They leave-earlier on Fridays."),
        ):
            with self.subTest(small_text=small_text):
                small = block((10, 10, 90, 35), small_text, lines=[])
                large = block((0, 0, 280, 95), large_text, lines=[])
                blocks = [small, large]
                self.assertEqual(FrameOCRFilter(blocks).filter_recognized(blocks), blocks)

    def test_contained_blank_and_identical_short_readings_are_removed(self):
        large = block((0, 0, 200, 80), "Hey!", lines=[])
        short = block((10, 10, 40, 30), "Hey!", lines=[])
        blank = block((50, 10, 75, 30), " \t ", lines=[])
        blocks = [short, blank, large]
        self.assertEqual(FrameOCRFilter(blocks).filter_recognized(blocks), [large])

    def test_recognition_groups_require_a_positive_batch_size(self):
        for batch_size in (0, -1):
            with self.assertRaises(ValueError):
                FrameOCRFilter([]).recognition_group_ends([], batch_size)

    def test_identical_contained_readings_keep_the_larger_box(self):
        small = block((10, 10, 145, 35), "The launch is delayed.")
        large = block((0, 0, 180, 45), small.text, lines=[])
        for blocks in ([small, large], [large, small]):
            self.assertEqual(FrameOCRFilter(blocks).filter_recognized(blocks), [large])


class PipelineFilteringTests(unittest.TestCase):
    def test_comic_cancellation_during_final_batch_of_one_group(self):
        self._check_comic_group(cancel_during_final_batch=True)

    def test_comic_one_group_returns_results_after_final_batch(self):
        self._check_comic_group(cancel_during_final_batch=False)

    def _check_comic_group(self, *, cancel_during_final_batch):
        frame = np.full((40 * COMIC_OCR_BATCH, 160, 3), 255, dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        blocks = [block((10, 40 * i, 130, 40 * i + 20), f"synthetic entry {i}")
                  for i in range(COMIC_OCR_BATCH)]
        blocks.append(block(blocks[0].xyxy, blocks[0].text))
        self.assertEqual(FrameOCRFilter(blocks).recognition_group_ends(blocks, COMIC_OCR_BATCH),
                         [len(blocks)])

        cancelled = Event()

        def recognize(_frame, batch):
            if cancel_during_final_batch and batch[-1] is blocks[-1]:
                cancelled.set()
            return batch

        detector = Mock()
        detector.detect.return_value = (mask, blocks)
        recognizer = Mock()
        recognizer.recognize_blocks.side_effect = recognize
        recognizer.get_comic_timings.return_value = {}
        translator = Mock()
        translator.translate_batch.side_effect = lambda texts: [f"translated {text}" for text in texts]
        pipeline = TranslationPipeline(
            AppConfig(embedded_local=False, source_language=SOURCE_LANGUAGES[1],
                      detection_mode=DETECTION_MODES[0], ocr_compute="cpu", fast_text_overlay=True),
            ocr_factory=OCRFactory(detector=lambda **kw: detector, manga=lambda **kw: recognizer),
            translation_factory=lambda _: (translator, None),
        )
        self.addCleanup(pipeline.close)

        result = pipeline.process_frame(frame, cancelled.is_set)

        self.assertEqual(recognizer.recognize_blocks.call_count, 2)
        if cancel_during_final_batch:
            self.assertIsNone(result)
            translator.translate_batch.assert_not_called()
        else:
            expected = [item.text for item in blocks[:-1]]
            self.assertEqual([item.source_text for item in result.blocks], expected)
            translator.translate_batch.assert_called_once_with(expected)

    def test_comic_and_general_pipeline_filter_before_and_after_translation(self):
        frame = np.full((480, 640, 3), 255, dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        common = block((10, 10, 120, 30), "first original")
        fillers = [block((10, 50 + i * 35, 120, 70 + i * 35), f"original {i}") for i in range(7)]
        fragment = block((15, 19, 100, 29), "first passage")
        duplicate = block((12, 11, 122, 31), "first original")
        alternate_reading = block((11, 12, 121, 32), "second original")
        false_bar = block((370, 10, 390, 310), "一", vertical=True)
        paragraph = block((5, 5, 160, 35), "Read the first passage aloud.")  # next comic OCR batch
        blocks = [fragment, *fillers, paragraph, common, duplicate, alternate_reading, false_bar]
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
                        self.assertEqual([b.source_text for b in result.blocks],
                                         [*[b.text for b in fillers], paragraph.text, common.text])
                        sent = [text for call in translator.translate_batch.call_args_list for text in call.args[0]]
                        self.assertEqual(sent.count(common.text), 1)
                        self.assertIn(paragraph.text, sent)
                        self.assertNotIn(fragment.text, sent)
                        self.assertNotIn(false_bar.text, sent)
                        self.assertIn(alternate_reading.text, sent)
                    finally:
                        pipeline.close()


class DocumentFuriganaTests(unittest.TestCase):
    def _recognized_texts(self, detection_mode):
        body = block(
            (20, 60, 360, 113), "春の小川で白い石を拾う。 風が吹いている。",
            lines=[polygon((20, 60, 360, 90)), polygon((20, 83, 360, 113))],
        )
        lower_body = block(
            (20, 120, 360, 188), "遠くの森から鳥の声が聞こえる。",
            lines=[polygon((20, 120, 360, 149)), polygon((20, 159, 360, 188))],
        )
        blocks = [
            body,
            lower_body,
            block((15, 81, 55, 94), "おがわ"),
            block((92, 81, 137, 96), "SHIRO"),
            block((20, 12, 80, 27), "Menu"),
            block((45, 124, 110, 151), "地図"),
            block((240, 130, 303, 149), "Note"),
            block((70, 110, 110, 124), "ことり"),
            block((92, 43, 137, 56), "しろい"),
            block((135, 151, 250, 165), "きょうかいせんじょう"),
            block((20, 25, 75, 39), "メニュー"),
            block((146, 130, 210, 144), "カナABCDEF"),
            block((170, 49, 216, 70), "おおきな"),
            block((220, 70, 260, 91), "大文字"),
            block((180, 10, 230, 31), "えらぶ"),
            block((20, 194, 360, 212), "この画像の無断転載は禁止です。"),
        ]
        frame = np.zeros((220, 400, 3), dtype=np.uint8)
        detected = (np.zeros(frame.shape[:2], dtype=np.uint8), blocks)
        detector = Mock()
        detector.detect.return_value = detected
        recognizer = Mock(general_gpu_active=False)
        recognizer.detect_and_recognize_general.return_value = detected
        recognizer.recognize_blocks.return_value = blocks
        recognizer.get_comic_timings.return_value = {}
        factory = OCRFactory(detector=Mock(return_value=detector), rapid=Mock(return_value=recognizer))
        translator = Mock()
        translator.translate_batch.side_effect = lambda texts: [f"translated: {text}" for text in texts]
        pipeline = TranslationPipeline(
            AppConfig(
                embedded_local=False, source_language=SOURCE_LANGUAGES[2], detection_mode=detection_mode,
                ocr_compute="cpu", fast_text_overlay=True,
            ),
            ocr_factory=factory,
            translation_factory=lambda _: (translator, None),
        )
        self.addCleanup(pipeline.close)
        result = pipeline.process_frame(frame)
        return [item.source_text for item in result.blocks]

    def test_document_suppresses_nested_furigana(self):
        texts = self._recognized_texts(DETECTION_MODES[2])
        self.assertTrue(any(text.startswith("春の小川") for text in texts))
        self.assertNotIn("おがわ", texts)
        self.assertNotIn("SHIRO", texts)

    def test_document_preserves_small_outside_menu(self):
        texts = self._recognized_texts(DETECTION_MODES[2])
        self.assertIn("Menu", texts)
        self.assertIn("メニュー", texts)
        self.assertIn("この画像の無断転載は禁止です。", texts)

    def test_document_suppresses_furigana_between_body_boxes(self):
        self.assertNotIn("ことり", self._recognized_texts(DETECTION_MODES[2]))

    def test_document_suppresses_furigana_above_body_box(self):
        self.assertNotIn("しろい", self._recognized_texts(DETECTION_MODES[2]))

    def test_document_suppresses_long_kana_reading(self):
        texts = self._recognized_texts(DETECTION_MODES[2])
        self.assertNotIn("きょうかいせんじょう", texts)
        self.assertIn("カナABCDEF", texts)

    def test_document_preserves_nested_text_near_body_line_height(self):
        texts = self._recognized_texts(DETECTION_MODES[2])
        self.assertIn("地図", texts)
        self.assertIn("Note", texts)

    def test_document_suppresses_kana_at_seventy_percent_of_adjacent_body_line_height(self):
        self.assertNotIn("おおきな", self._recognized_texts(DETECTION_MODES[2]))

    def test_document_preserves_non_kana_at_seventy_percent_of_body_line_height(self):
        self.assertIn("大文字", self._recognized_texts(DETECTION_MODES[2]))

    def test_document_preserves_distant_kana_at_seventy_percent_of_body_line_height(self):
        self.assertIn("えらぶ", self._recognized_texts(DETECTION_MODES[2]))

    def test_comic_preserves_nested_furigana(self):
        texts = self._recognized_texts(DETECTION_MODES[1])
        self.assertIn("おがわ", texts)
        self.assertIn("SHIRO", texts)

    def test_preserves_kana_above_body_with_a_gap(self):
        body = block((20, 60, 360, 90), "春の小川で白い石を拾いました。")
        speaker = block((30, 37, 75, 53), "アロナ")
        self.assertEqual(suppress_document_furigana([body, speaker]), [body, speaker])

    def test_preserves_kana_beside_and_below_body(self):
        body = block((20, 60, 360, 90), "春の小川で白い石を拾いました。")
        beside = block((363, 65, 414, 80), "スキル")
        below = block((30, 92, 80, 107), "つづく")
        blocks = [body, beside, below]
        self.assertEqual(suppress_document_furigana(blocks), blocks)

    def test_clipped_twelve_character_kana_block_cannot_suppress_itself(self):
        clipped = block((20, 0, 180, 10), "あいうえおかきくけこさし",
                        lines=[polygon((20, -20, 180, 10))])
        self.assertEqual(suppress_document_furigana([clipped]), [clipped])

    def test_preserves_nested_non_kana_in_english_and_korean_body_text(self):
        for text, label in (("This is a long English sentence.", "Note"),
                            ("이 문장은 한국어로만 작성한 예시입니다.", "참고")):
            with self.subTest(text=text):
                body = block((20, 60, 360, 90), text)
                fragment = block((30, 62, 70, 72), label)
                self.assertEqual(suppress_document_furigana([body, fragment]), [body, fragment])

    def test_body_without_lines_cannot_suppress_fragments(self):
        body = block((20, 60, 360, 90), "春の小川で白い石を拾いました。", lines=[])
        fragment = block((30, 62, 70, 72), "おがわ")
        self.assertEqual(suppress_document_furigana([body, fragment]), [body, fragment])

    def test_preserves_zero_area_fragment(self):
        body = block((20, 60, 360, 90), "春の小川で白い石を拾いました。")
        fragment = block((30, 62, 30, 62), "おがわ")
        self.assertEqual(suppress_document_furigana([body, fragment]), [body, fragment])

    def test_vertical_blocks_are_neither_bodies_nor_fragments(self):
        for vertical_body in (True, False):
            with self.subTest(vertical_body=vertical_body):
                body = block((20, 60, 360, 90), "春の小川で白い石を拾いました。", vertical=vertical_body)
                fragment = block((30, 62, 70, 72), "おがわ", vertical=not vertical_body)
                self.assertEqual(suppress_document_furigana([body, fragment]), [body, fragment])

    def test_short_title_and_attribute_keep_labels_and_remove_only_attached_kana(self):
        title = block((10, 30, 250, 55), "天空戦士")
        attribute = block((270, 30, 320, 55), "炎")
        unlined = block((340, 30, 400, 55), "水属性", lines=[])
        ruby = [
            block((15, 17, 245, 32), "テンクウノセンシノナガイヨミカタ"),
            block((275, 18, 315, 30), "ほのお"),
        ]
        protected = [
            title, attribute, unlined,
            block((20, 23, 40, 34), "ATK"),
            block((100, 23, 160, 34), "RV01-JP028"),
            block((280, 23, 300, 34), "よ3"),
            block((350, 23, 380, 34), "みず"),
            block((15, 1, 70, 19), "アロナ"),
            block((15, 23, 70, 34), "たて", vertical=True),
            block((20, 37, 60, 49), "した"),
            block((235, 23, 260, 34), "そと"),
            block((70, 11, 100, 31), "あつい"),
        ]
        for blocks in (protected + ruby, list(reversed(protected + ruby))):
            self.assertEqual([item.text for item in suppress_document_furigana(blocks)],
                             [item.text for item in blocks if all(item is not r for r in ruby)])

    def test_mixed_reading_must_cross_a_body_line_and_be_under_sixty_percent(self):
        body = block((0, 20, 300, 110), "春の小川で白い石を拾いました。",
                     lines=[polygon((0, 20, 300, 50)), polygon((0, 80, 300, 100))])
        mixed = block((20, 14, 40, 25), "よ3")
        protected = [
            block((50, 8, 70, 20), "よ3"),
            block((80, 11, 100, 29), "よ3"),
            block((110, 14, 130, 25), "よ123"),
            block((140, 7, 160, 18), "よ3"),
        ]
        for blocks in ([body, mixed, *protected], [*reversed(protected), mixed, body]):
            self.assertEqual([item.text for item in suppress_document_furigana(blocks)],
                             [item.text for item in blocks if item is not mixed])

        contained = [
            block((110, 74, 130, 85), "よ123"),
            block((140, 81, 160, 91), "よ3"),
        ]
        self.assertEqual(suppress_document_furigana([body, *contained]), [body])

    def test_narrow_kana_in_line_gap_but_not_card_metadata_is_suppressed(self):
        body = block((0, 20, 300, 80), "春の小川で白い石を拾いました。",
                     lines=[polygon((0, 20, 300, 40)), polygon((0, 60, 300, 80))])
        reading = block((20, 41, 76, 60), "そんさい")
        protected = [
            block((90, 41, 160, 60), "そんさい"),
            block((20, 1, 65, 20), "アロナ"),
            *[block((30, 63, 75, 72), text)
              for text in ("3000", "AB-01", "炎", "©作者", "【종족】")],
        ]
        self.assertEqual(suppress_document_furigana([body, reading, *protected]), [body, *protected])


if __name__ == "__main__":
    unittest.main()
