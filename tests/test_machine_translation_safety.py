from types import SimpleNamespace
import unittest

import numpy as np

from app.machine_translation import MachineTranslator, _bad_translation, _has_runaway_repetition, _output_limit
from app.renderer import RenderedBlock, build_overlay_patch


class _FakeTokenizer:
    eos_token = "</s>"

    def convert_tokens_to_ids(self, tokens):
        return tokens

    def decode(self, tokens, **kwargs):
        return "".join(token for token in tokens if token != self.eos_token)


class _FakeEngine:
    def __init__(self):
        self.calls = []

    def translate_batch(self, selected, **options):
        self.calls.append((selected, options))
        if len(self.calls) == 1:
            # A healthy translation, one that hits the end limit, and a repetitive one.
            outputs = [["normal", "</s>"], ["unfinished"], ["repeat " * 20, "</s>"]]
        else:
            outputs = [["fixed", "</s>"], ["repeat " * 20, "</s>"]]
        return [SimpleNamespace(hypotheses=[text]) for text in outputs]


class MachineSafetyTests(unittest.TestCase):
    def test_repetition_and_length(self):
        self.assertTrue(_has_runaway_repetition("딱히 " * 50))
        self.assertTrue(_has_runaway_repetition("ᄏ" * 100))
        self.assertFalse(_has_runaway_repetition("아니, 아니요! 괜찮아요."))
        self.assertTrue(_bad_translation("hello", "hi", False))
        self.assertTrue(_bad_translation("hi", "0123456789" * 8, True))
        self.assertFalse(_bad_translation("hi", "안녕하세요.", True))
        self.assertLess(_output_limit(["x"] * 8), _output_limit(["x"] * 50))

    def test_retry_only_problem_sentences_and_keep_original(self):
        translator = MachineTranslator("영어 (English)", "한국어", "cpu")
        translator._tokenizer = _FakeTokenizer()
        translator._engine = _FakeEngine()
        outputs = [""] * 3
        originals = ["first", "second", "third"]
        tokens = [[text] for text in originals]
        translator._translate_group(originals, tokens, [0, 1, 2], "prefix", 32, outputs)
        self.assertEqual(outputs, ["normal", "fixed", "third"])
        self.assertEqual(translator._engine.calls[1][0], tokens[1:])
        self.assertEqual(translator._engine.calls[0][1]["no_repeat_ngram_size"], 3)
        self.assertEqual(translator._engine.calls[1][1]["beam_size"], 3)

    def test_failed_translation_region_remains_transparent(self):
        good = RenderedBlock((5, 5, 50, 30), "one", "normal", False, (0, 0, 0), (255, 255, 255))
        bad = RenderedBlock((80, 5, 125, 30), "two", "two", False, (0, 0, 0), (255, 255, 255), preserve_source=True)
        canvas = np.full((40, 140, 3), 255, np.uint8)
        mask = np.zeros((40, 140), np.uint8)
        mask[5:30, 80:125] = 255
        patch = build_overlay_patch(canvas, mask, [good, bad], r"C:\Windows\Fonts\malgunbd.ttf")
        self.assertIsNotNone(patch)
        self.assertTrue(np.any(patch.rgba[5:30, 5:50, 3]))
        self.assertFalse(np.any(patch.rgba[5:30, 80:125, 3]))
        self.assertIsNone(build_overlay_patch(canvas, mask, [bad], r"C:\Windows\Fonts\malgunbd.ttf"))


if __name__ == "__main__":
    unittest.main()
