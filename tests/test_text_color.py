import unittest

import numpy as np

from app.renderer import RenderedBlock, build_overlay_patch, contrast_outline, parse_text_color


class TextColorTests(unittest.TestCase):
    def test_hex_validation(self):
        self.assertEqual(parse_text_color("#F0a520"), (240, 165, 32))
        for value in ("", "#123", "#GG0000", None):
            self.assertIsNone(parse_text_color(value))

    def test_outline_contrast(self):
        self.assertEqual(contrast_outline((0, 0, 0)), (255, 255, 255))
        self.assertEqual(contrast_outline((255, 255, 255)), (15, 15, 20))

    def test_manual_color_overrides_original_on_dark_background(self):
        frame = np.zeros((100, 180, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        block = RenderedBlock((10, 10, 170, 90), "source", "TEST", False,
                              (0, 0, 0), (0, 0, 0), preserve_color=True, custom_color=(255, 220, 0))
        patch = build_overlay_patch(frame, mask, [block], "", 18, 26, auto_font_size=False)
        self.assertIsNotNone(patch)
        pixels = patch.rgba[:, :, :3]
        self.assertTrue(np.any(np.all(pixels == (255, 220, 0), axis=2)))


if __name__ == "__main__":
    unittest.main()
