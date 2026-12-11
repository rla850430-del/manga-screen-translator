import unittest
from dataclasses import fields

from app.config import AppConfig, DETECTION_MODES, SOURCE_LANGUAGES
from app.ui.presets import builtin_presets


class BuiltinPresetTests(unittest.TestCase):
    def test_preset_keys_and_fields_are_stable(self):
        presets = builtin_presets()
        self.assertEqual(
            list(presets), ["jp_vertical", "jp_horizontal", "multilingual", "document", "low_spec"]
        )
        config_fields = {field.name for field in fields(AppConfig)}
        for label, settings in presets.values():
            self.assertTrue(label)
            self.assertFalse(set(settings) - config_fields)
            self.assertEqual(settings["min_font_size"], 10)

    def test_preset_modes_and_low_spec_policy(self):
        presets = builtin_presets()
        vertical = presets["jp_vertical"][1]
        horizontal = presets["jp_horizontal"][1]
        self.assertEqual(vertical["source_language"], SOURCE_LANGUAGES[1])
        self.assertEqual(vertical["detection_mode"], DETECTION_MODES[0])
        self.assertFalse(vertical["force_horizontal_translation"])
        self.assertTrue(horizontal["force_horizontal_translation"])
        self.assertEqual(presets["document"][1]["detection_mode"], DETECTION_MODES[2])
        low = presets["low_spec"][1]
        self.assertEqual(low["ocr_compute"], "cpu")
        self.assertEqual(low["ocr_profile"], "legacy")
        self.assertEqual(low["embedded_compute"], "cpu")
        self.assertTrue(low["fast_text_overlay"])

    def test_mutating_a_preset_does_not_change_other_presets(self):
        presets = builtin_presets()
        presets["jp_vertical"][1]["capture_interval_ms"] = 999
        self.assertEqual(presets["jp_horizontal"][1]["capture_interval_ms"], 150)
        self.assertEqual(builtin_presets()["jp_vertical"][1]["capture_interval_ms"], 150)


if __name__ == "__main__":
    unittest.main()
