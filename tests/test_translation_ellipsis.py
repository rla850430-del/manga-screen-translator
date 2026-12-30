import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from app.config import AppConfig
from app.machine_translation import MachineTranslator
from app.ocr.common import DetectedBlock
from app.pipeline import TranslationPipeline, _normalize_ellipsis
from app.translation.j2k import J2KTranslator
from app.translation.llm import GemmaTranslator


class EllipsisTests(unittest.TestCase):
    def test_runs(self):
        for run in ("…", "⋯", "‥", "……", "….", "......", "．．．", ".．.",
                    "···", "・・・", "･････", "·・･", "・・・…", "…・・・", "・・・."):
            with self.subTest(run=run):
                self.assertEqual(_normalize_ellipsis(f" 기다려{run} 부탁이야 "), " 기다려... 부탁이야 ")
        unchanged = "1.5 .. ．． A·B ・･ .·.・"
        self.assertEqual(_normalize_ellipsis(unchanged), unchanged)
        self.assertEqual(_normalize_ellipsis("……  ⋯\n‥.."), "...  ...\n...")

    def test_short_middle_dot_runs(self):
        for source, expected in (
            ("・……모르겠다", "・...모르겠다"),
            ("아리스·...", "아리스·..."),
            ("..·..", "..·.."),
            (".·.·.", ".·.·."),
            ("·.·.·", "·.·.·"),
            ("．⋯・…", "...・..."),
            ("…・･……", "...・･..."),
        ):
            with self.subTest(source=source):
                self.assertEqual(_normalize_ellipsis(source), expected)

    def test_source_preservation(self):
        for engine in (MachineTranslator, J2KTranslator):
            with self.subTest(engine=engine):
                pipeline = SimpleNamespace(translator=Mock(spec=engine), low_vram=False,
                                           config=AppConfig(), _vertical_output=Mock(return_value=False))
                pipeline.translator.translate_batch.return_value = ["……", "기다려......"]
                blocks = [DetectedBlock((0, 0, 50, 20), [], False, (0, 0, 0), (255, 255, 255), t)
                          for t in ("……", "待って...")]
                result, _ = TranslationPipeline._translate(pipeline, blocks, lambda: False)
                preserve = engine is MachineTranslator
                self.assertEqual(result, ["……" if preserve else "...", "기다려..."])
                self.assertEqual([b.text for b in blocks], ["……", "待って..."])
                rendered = TranslationPipeline._rendered_block(
                    pipeline, blocks[0], result[0], custom_color=None, comic_mode=True)
                self.assertEqual(rendered.preserve_source, preserve)

    def test_compact_batches_and_cancellation(self):
        pipeline = SimpleNamespace(translator=Mock(spec=J2KTranslator), low_vram=True)
        pipeline.translator.translate_batch.side_effect = lambda batch: [t + "……" for t in batch]
        blocks = [SimpleNamespace(text=t) for t in "abcde"]
        result, _ = TranslationPipeline._translate(pipeline, blocks, lambda: False)
        self.assertEqual(result, ["a...", "b...", "c...", "d...", "e..."])
        self.assertEqual(pipeline.translator.translate_batch.call_count, 2)
        cancelled = Mock(side_effect=[False, False, True])
        self.assertEqual(TranslationPipeline._translate(pipeline, blocks, cancelled), ([], 0.0))

    def test_gemma(self):
        pipeline = SimpleNamespace(translator=Mock(spec=GemmaTranslator), low_vram=True)
        pipeline.translator.translate_batch.return_value = ["···에", "……"]
        blocks = [SimpleNamespace(text=t) for t in ("...え", "……")]
        cancelled = Mock(return_value=False)
        result, _ = TranslationPipeline._translate(pipeline, blocks, cancelled)
        self.assertEqual(result, ["...에", "..."])
        pipeline.translator.translate_batch.assert_called_once_with(
            ["...え", "……"], cancelled=cancelled, max_chars=400, max_blocks=4)
