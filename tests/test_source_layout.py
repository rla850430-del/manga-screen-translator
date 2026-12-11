import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from app.renderer import RenderedBlock, build_overlay_patch, measure_source_layout


def _quad(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=np.int32)


class SourceLayoutTests(unittest.TestCase):
    def test_groups_fragments_and_measures_pitch_in_both_paths(self):
        lines = [
            _quad(40, top + 2, 70, top + 14)
            for top in (50, 10, 28)
        ] + [
            _quad(10, top, 30, top + 10)
            for top in (28, 50, 10)
        ]
        mask = np.zeros((80, 100), dtype=np.uint8)
        for top in (10, 28, 50):
            mask[top + 2:top + 8, 10:30] = 255
            mask[top + 4:top + 12, 40:70] = 255

        for source_mask, expected_height in ((None, 11.0), (mask, 7.0)):
            with self.subTest(mask=source_mask is not None):
                layout = measure_source_layout(
                    source_mask, (10, 10, 70, 64), lines, False, True,
                    frame_size=(100, 80),
                )
                self.assertEqual([row.bounds for row in layout.rows], [
                    (10, 10, 70, 24), (10, 28, 70, 42),
                    (10, 50, 70, 64),
                ])
                self.assertEqual([row.center_y for row in layout.rows], [17.0, 35.0, 57.0])
                self.assertEqual([row.median_ink_height for row in layout.rows], [expected_height] * 3)
                self.assertEqual(layout.median_row_pitch, 20.0)

    def test_groups_chain_of_three_fragments(self):
        lines = [_quad(0, 10, 30, 26), _quad(35, 12, 70, 31), _quad(75, 19, 90, 31)]
        layout = measure_source_layout(None, (0, 10, 90, 31), lines, False, False)
        self.assertEqual([row.bounds for row in layout.rows], [(0, 10, 90, 31)])

    def test_groups_fragments_with_shared_baseline(self):
        lines = [_quad(0, 20, 30, 30), _quad(35, 10, 70, 30)]
        layout = measure_source_layout(None, (0, 10, 70, 30), lines, False, False)
        self.assertEqual([row.bounds for row in layout.rows], [(0, 10, 70, 30)])

    def test_keeps_slanted_rows_with_horizontal_overlap_separate(self):
        first = np.array([(0, 10), (180, 38), (180, 48), (0, 20)])
        second = first + (0, 13)
        layout = measure_source_layout(None, (0, 10, 180, 61), [first, second], False, False)
        self.assertEqual(len(layout.rows), 2)
        self.assertEqual(layout.median_row_pitch, 13.0)

    def test_equal_centers_do_not_produce_zero_pitch(self):
        # Horizontally overlapping fragments sharing the same vertical center
        # split in the initial pass and must coalesce in the center-merge pass.
        lines = [_quad(10, 10, 70, 24), _quad(10, 6, 70, 28), _quad(20, 15, 50, 19)]
        layout = measure_source_layout(None, (10, 6, 70, 28), lines, False, False)
        self.assertEqual([row.center_y for row in layout.rows], [17.0])
        self.assertIsNone(layout.median_row_pitch)

    def test_overlapping_same_row_fragments_differing_by_one_pixel_merge(self):
        # Overlapping same-row fragments whose top+bottom differs by 1px must merge
        # instead of splitting into two rows with a 0.5px pitch.
        lines = [_quad(10, 10, 70, 30), _quad(66, 10, 72, 29)]
        layout = measure_source_layout(None, (10, 10, 72, 30), lines, False, False)
        self.assertEqual(len(layout.rows), 1)
        self.assertEqual(layout.rows[0].bounds, (10, 10, 72, 30))
        self.assertIsNone(layout.median_row_pitch)

    def test_masked_and_maskless_row_bounds_clip_to_frame_identically(self):
        mask = np.zeros((20, 30), dtype=np.uint8)
        lines = [_quad(-2, -3, 35, 22), _quad(35, 1, 40, 8)]
        masked = measure_source_layout(mask, (0, 0, 30, 20), lines, False, False)
        maskless = measure_source_layout(
            None, (0, 0, 30, 20), lines, False, False, frame_size=(30, 20),
        )
        self.assertEqual([row.bounds for row in masked.rows], [(0, 0, 30, 20)])
        self.assertEqual([row.bounds for row in maskless.rows], [(0, 0, 30, 20)])
        self.assertEqual([row.center_y for row in masked.rows], [row.center_y for row in maskless.rows])
        self.assertEqual(masked.bounds, maskless.bounds)

    def test_maskless_layout_drives_qt_placement(self):
        from PySide6.QtWidgets import QApplication

        from app.capture import Rect
        from app.overlay import TranslationOverlayWindow

        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            self.application = QApplication.instance() or QApplication([])
        box = (5, 5, 110, 55)
        frame = np.zeros((60, 120, 3), dtype=np.uint8)
        layout = measure_source_layout(None, box, [
            _quad(10, 10, 100, 22), _quad(10, 36, 70, 50),
        ], False, False, frame_size=(120, 60))
        self.assertEqual(layout.bounds, (10, 10, 100, 50))
        self.assertEqual(layout.glyph_size, 13.0)
        self.assertTrue(layout.left_aligned)
        block = RenderedBlock(box, "source", "Translated\ntext", False,
                              (255, 255, 255), (0, 0, 0), source_layout=layout)
        baseline = replace(block, source_layout=None)
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        rect = Rect(0, 0, 120, 60)
        window.set_text(rect, [baseline], auto=True, minimum=10, maximum=24, source_frame=frame)
        before = window.translated_frame()
        window.set_text(rect, [block], auto=True, minimum=10, maximum=24, source_frame=frame)
        after = window.translated_frame()
        self.assertTrue(np.any(before))
        self.assertTrue(np.any(after))
        self.assertFalse(np.array_equal(before, after))

    def test_single_row_has_no_pitch(self):
        layout = measure_source_layout(None, (1, 2, 40, 12), [
            _quad(1, 2, 15, 12), _quad(20, 2, 40, 12),
        ], False, False)
        self.assertEqual(len(layout.rows), 1)
        self.assertIsNone(layout.median_row_pitch)

    def test_unavailable_horizontal_rows_have_no_pitch(self):
        box = (1, 2, 40, 12)
        mask = np.zeros((20, 50), dtype=np.uint8)
        cases = [
            ([], False),
            ([_quad(*box)], True),
            ([np.empty((0, 2), dtype=np.int32)], False),
        ]
        for lines, vertical in cases:
            with self.subTest(lines=len(lines), vertical=vertical):
                layout = measure_source_layout(mask, box, lines, vertical, False)
                self.assertEqual(layout.rows, ())
                self.assertIsNone(layout.median_row_pitch)

    def test_row_metadata_drives_pillow_row_placement(self):
        box = (10, 10, 130, 80)
        frame = np.zeros((90, 140, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        layout = measure_source_layout(mask, box, [
            _quad(10, 12, 120, 26), _quad(10, 54, 120, 68),
        ], False, True)
        block = RenderedBlock(box, "source", "First\nSecond", False,
                              (255, 255, 255), (0, 0, 0), source_layout=layout)
        without_rows = replace(block, source_layout=replace(layout, rows=(), median_row_pitch=None))
        before = build_overlay_patch(frame, mask, [without_rows], "")
        after = build_overlay_patch(frame, mask, [block], "")
        self.assertIsNotNone(before)
        self.assertIsNotNone(after)
        self.assertEqual((before.x, before.y), (after.x, after.y))
        self.assertFalse(np.array_equal(before.rgba, after.rgba))
