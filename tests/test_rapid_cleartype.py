import unittest
from unittest.mock import patch

import cv2
import numpy as np

from app.ocr import rapid


WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
DARK = (20, 20, 20)
GRAY = (128, 128, 128)
YELLOW = (255, 255, 0)
CASES = (
    (WHITE, DARK, None),
    (BLACK, WHITE, None),
    (YELLOW, DARK, None),
    ((255, 0, 0), WHITE, None),
    (YELLOW, GRAY, BLACK),
    (BLACK, GRAY, WHITE),
)
POLY = np.array([[2, 2], [148, 2], [148, 26], [2, 26]])


def render(ink, background, outline=None, *, fringe=True, phase=0):
    # Draw H-shaped glyphs at three horizontal samples per pixel.
    coverage = np.zeros((28, 450), np.float32)
    for x in range(18 + phase, 410, 51):
        coverage[6:22, x:x + 9] = 1
        coverage[6:22, x + 23:x + 32] = 1
        coverage[12:15, x:x + 32] = 1

    def blend(base, color, mask):
        smooth = cv2.blur(mask, (3, 1))
        alpha = smooth.reshape(28, 150, 3)
        if not fringe:
            alpha = alpha[:, :, 1:2]
        return base + (np.array(color) - base) * alpha

    rgb = np.array(background)
    if outline is not None:
        rgb = blend(rgb, outline, cv2.dilate(coverage, np.ones((5, 13), np.uint8)))
    rgb = blend(rgb, ink, coverage)
    return np.rint(rgb[:, :, ::-1]).astype(np.uint8)


class ClearTypeTests(unittest.TestCase):
    def extract(self, image, unchanged=False):
        with patch.object(rapid, "_cleartype_ink_color", return_value=None):
            old_mask, old_ink, old_bg = rapid._extract_stroke_mask_and_colors(image, POLY)
        mask, ink, bg = rapid._extract_stroke_mask_and_colors(image, POLY)
        np.testing.assert_array_equal(mask, old_mask)
        self.assertEqual(bg, old_bg)
        if unchanged:
            self.assertEqual(ink, old_ink)
        return ink

    def test_recovers_ink(self):
        for case in CASES:
            with self.subTest(case=case):
                image = render(*case)
                self.assertIsNotNone(rapid._cleartype_ink_color(image))
                np.testing.assert_allclose(self.extract(image), case[0], atol=12)

    def test_plain_text_skips_recovery(self):
        with patch.object(rapid.cv2, "distanceTransform", side_effect=AssertionError):
            for case in CASES:
                with self.subTest(case=case):
                    self.extract(render(*case, fringe=False), unchanged=True)

    def test_light_fill_near_background_keeps_original(self):
        image = render(WHITE, (205, 205, 205), BLACK)
        with patch.object(rapid.cv2, "distanceTransform", wraps=cv2.distanceTransform) as distance:
            self.assertIsNone(rapid._cleartype_ink_color(image))
            distance.assert_called_once()
        self.extract(image, unchanged=True)

    def test_groups_white_lines(self):
        rows = []
        for i, word in enumerate("these words belong together in one paragraph".split()):
            image = render(WHITE, DARK, phase=i % 3)
            _, ink, bg = rapid._extract_stroke_mask_and_colors(image, POLY)
            y = i * 28
            rows.append(((2, y + 2, 148, y + 26), POLY + (0, y), word, ink, bg))
        self.assertEqual(len(rapid._group_rapidocr_lines(rows, 600, "영어")), 1)

    def test_clipped_empty_tiny_and_uniform(self):
        for image, poly in (
            (render(WHITE, DARK), POLY - 10),
            (render(WHITE, DARK), POLY + 500),
            (np.zeros((0, 0, 3), np.uint8), POLY),
            (np.zeros((1, 1, 3), np.uint8), POLY - 2),
            (np.full((28, 150, 3), 120, np.uint8), POLY),
            (render(WHITE, DARK), np.empty((0, 2))),
        ):
            mask, ink, bg = rapid._extract_stroke_mask_and_colors(image, poly)
            self.assertEqual(mask.ndim, 2)
            self.assertEqual(len(ink), len(bg))
