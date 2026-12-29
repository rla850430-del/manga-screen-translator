import random
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageDraw

from PySide6.QtGui import QFont, QFontMetricsF, QImage, QPainter, QPicture
from PySide6.QtWidgets import QApplication

from app.overlay import TranslationOverlayWindow
from app.renderer import RenderedBlock, SourceLayout, build_overlay_patch, layout_overflow_horizontal, _ink_bounds


class OverflowTests(unittest.TestCase):
    def test_horizontal_overflow_fits_and_outlines_only_outside_background(self):
        app = QApplication.instance() or QApplication([])
        window = TranslationOverlayWindow()
        window.resize(300, 120)
        window._dpr = 1
        window._custom_font = QFont("Malgun Gothic")
        window._allow_font_overflow = True
        window._text_font = (False, 10, 24)
        draws = []

        class Recorder(QPainter):
            def drawText(self, x, y, text):
                draws.append((self.clipBoundingRect(), self.font().pixelSize(), self.pen().color().red(), text))

        for count in (1, 30, 200, 1000):
            block = RenderedBlock((100, 35, 200, 85), "src", "word " * count,
                                  False, (0, 0, 0), (255, 255, 255))
            window._text_blocks = [block]
            draws.clear()
            picture = QPicture()
            painter = Recorder(picture)
            try:
                window._paint_translation(painter)
            finally:
                painter.end()
            self.assertTrue(draws)
            for clip, size, _, _ in draws:
                self.assertTrue(window.rect().contains(clip.toRect()))
                self.assertGreaterEqual(size, 10)
            foreground = "".join(t for _, _, red, t in draws if red == 20)
            self.assertEqual(any(red != 20 for _, _, red, _ in draws), count > 1, (count, draws[:2]))
            self.assertEqual(block.full_translated_text, "word " * count)
            if count <= 30:
                self.assertFalse(block.truncated)
                self.assertEqual("".join(foreground.split()), "word" * count)
            else:
                self.assertTrue(block.truncated)
                self.assertTrue(foreground.endswith("…"))
                self.assertEqual(draws[-1][1], 10)

        window.resize(1, 1)
        block.xyxy = (0, 0, 1, 1)
        painter = Recorder(picture)
        try:
            window._paint_translation(painter)
        finally:
            painter.end()
        self.assertTrue(block.truncated)

    def test_overflow_pixels_on_second_monitor_and_touching_rows(self):
        app = QApplication.instance() or QApplication([])
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        window._dpr = 1
        window._custom_font = QFont("Malgun Gothic")
        window._allow_font_overflow = True
        window._text_font = (False, 10, 10)
        for w, h, visible, box, neighbour, count in (
            (1500, 600, (0, 0, 800, 600), (950, 300, 1100, 316), (1320, 300, 1480, 316), 9),
            (688, 1000, (0, 0, 688, 1000), (89, 950, 443, 965), (88, 935, 580, 950), 17),
        ):
            window.resize(w, h)
            window._visible_bounds = visible
            block = RenderedBlock(box, "src", "word " * count, False, (0,) * 3, (255,) * 3,
                                  source_layout=SourceLayout(box, 10, True))
            blocks = [block, RenderedBlock(neighbour, "src", "", False, (0,) * 3, (255,) * 3,
                                           preserve_source=True)]
            window._text_blocks = blocks
            for mode in ("image", "fast"):
                with self.subTest(mode=mode, box=box):
                    block.truncated = True
                    if mode == "image":
                        frame = np.full((h, w, 3), 255, dtype=np.uint8)
                        result = build_overlay_patch(frame, None, blocks, "C:/Windows/Fonts/malgun.ttf",
                                                     min_font_size=10, max_font_size=10, auto_font_size=False,
                                                     allow_overflow=True, visible_bounds=visible)
                        self.assertEqual(result.truncated_indices, ())
                        pixels = result.rgba
                    else:
                        image = QImage(w, h, QImage.Format.Format_RGBA8888)
                        image.fill(0)
                        # Qt font substitution varies across headless and desktop runs.
                        font = QFont(window._custom_font)
                        font.setPixelSize(10)
                        advance = QFontMetricsF(font, image).horizontalAdvance("WgWg ")
                        block.translated_text = "WgWg " * round((box[2] - box[0] + 110) / advance)
                        with QPainter(image) as painter:
                            window._paint_translation(painter)
                        pixels = np.frombuffer(image.bits(), np.uint8).reshape(h, w, 4)
                    self.assertFalse(block.truncated)
                    ys, xs = np.nonzero((pixels[:, :, 3] > 0) & (pixels[:, :, 0] < 200))
                    self.assertGreater(xs.size, 0)
                    self.assertGreater(xs.max(), box[2])
                    self.assertGreaterEqual(ys.min(), box[1])
                    self.assertLess(ys.max(), box[3])
                    if neighbour[0] > box[2]:
                        self.assertLess(xs.max(), neighbour[0] - 1)

    def test_shared_space_preservation_and_order(self):
        blocks = [
            RenderedBlock(box, "src", "abcdefgh", False, (0,) * 3, (255,) * 3,
                          source_layout=SourceLayout(box, 11, False))
            for box in ((10, 20, 40, 36), (160, 20, 190, 36), (0, 40, 200, 60))
        ]
        blocks[-1].preserve_source = True

        def plan():
            pending = {
                i: dict(auto=False, min_size=6, max_size=40, source=b.source_layout,
                        widen_horizontal=False, horizontal_alignment="center",
                        fallback_start_size=26, stroke_for_size=lambda size: 1,
                        measure_ink_height=lambda size, text: size,
                        measure_advance=lambda size, text: size * len(text),
                        measure_line=lambda size, text, stroke: (0, 0, size * len(text) + 2, size + 2))
                for i, b in enumerate(blocks) if not b.preserve_source
            }
            plans = layout_overflow_horizontal(blocks, pending, (0, 0, 200, 90))
            return {blocks[i].xyxy: value for i, value in plans.items()}

        expected = plan()
        self.assertEqual([bounds for bounds, _ in expected.values()], [(0, 20, 99, 36), (101, 20, 200, 36)])
        for bounds, layout in expected.values():
            self.assertFalse(layout.truncated)
            self.assertEqual(layout.font_size, 11)
            self.assertLessEqual(_ink_bounds(layout, bounds)[3], 38)
        rng = random.Random(9)
        for _ in range(100):
            rng.shuffle(blocks)
            self.assertEqual(plan(), expected)

    def test_protected_source_and_visible_bounds_limit_final_fallback(self):
        box = (15, 15, 30, 28)
        blocks = [RenderedBlock(box, "src", "long " * 100, False, (0,) * 3, (255,) * 3),
                  RenderedBlock((80, 0, 120, 100), "src", "", False, (0,) * 3, (255,) * 3,
                                preserve_source=True)]
        opts = dict(auto=False, min_size=7, max_size=9, source=SourceLayout(box, 11, True),
                    widen_horizontal=False, horizontal_alignment="center",
                    fallback_start_size=26, stroke_for_size=lambda size: 1,
                    measure_ink_height=lambda size, text: size,
                    measure_advance=lambda size, text: size * len(text),
                    measure_line=lambda size, text, stroke: (0, 0, size * len(text) + 2, size + 2))
        bounds, layout = layout_overflow_horizontal(blocks, {0: opts}, (10, 10, 150, 80))[0]
        self.assertEqual(bounds, (15, 10, 78, 80))
        self.assertTrue(layout.truncated)
        self.assertTrue(layout.lines[-1].text.endswith("…"))
        self.assertEqual(layout.font_size, 7)

    def test_manual_small_vertical_fonts_in_both_outputs(self):
        app = QApplication.instance() or QApplication([])
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        window.resize(140, 100)
        frame = np.zeros((100, 140, 3), dtype=np.uint8)
        block = RenderedBlock((20, 10, 100, 90), "src", "세로", True, (255,) * 3, (0,) * 3)
        window._text_blocks = [block]
        sizes = []

        class Recorder(QPainter):
            def drawText(self, *args):
                sizes.append(self.font().pixelSize())

        for size in range(6, 10):
            for overflow in (False, True):
                window._text_font = (False, size, size)
                window._allow_font_overflow = overflow
                sizes.clear()
                picture = QPicture()
                painter = Recorder(picture)
                try:
                    window._paint_translation(painter)
                finally:
                    painter.end()
                self.assertEqual(set(sizes), {size})
                with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as draw:
                    build_overlay_patch(frame, None, [block], "C:/Windows/Fonts/malgun.ttf",
                                        min_font_size=size, max_font_size=size,
                                        auto_font_size=False, allow_overflow=overflow)
                self.assertEqual({call.kwargs["font"].size for call in draw.call_args_list}, {size})

    def render_plan(self, fast, blocks, *, visible=(0, 0, 300, 200), expanded=(), dpr=1, sizes=(10, 24)):
        from app.renderer import layout_expanded_text
        plans, revealed, obstacles = {}, [], []

        def plan(*args, **kwargs):
            obstacles.extend(kwargs["reserved"])
            plans.update(layout_overflow_horizontal(*args, **kwargs))
            return plans

        def reveal(block, anchor, screen, occupied, *args, **kwargs):
            revealed.append((block, list(occupied)))
            return layout_expanded_text(block, anchor, screen, occupied, *args, **kwargs)

        module = "app.overlay" if fast else "app.renderer"
        with patch(module + ".layout_overflow_horizontal", plan), patch(module + ".layout_expanded_text", reveal):
            if fast:
                app = QApplication.instance() or QApplication([])
                window = TranslationOverlayWindow()
                self.addCleanup(window.close)
                window.resize(300, 200)
                window._visible_bounds = visible
                window._dpr = dpr
                window._text_blocks = blocks
                window._custom_font = QFont("Malgun Gothic")
                window._text_font = (False, *sizes)
                window._allow_font_overflow = True
                window._expanded = bool(expanded)
                image = QImage(300, 200, QImage.Format.Format_RGBA8888)
                image.fill(0)
                with QPainter(image) as painter:
                    window._paint_translation(painter)
                pixels = np.frombuffer(image.bits(), np.uint8).reshape(200, 300, 4).copy()
            else:
                pixels = build_overlay_patch(
                    np.full((200, 300, 3), 255, np.uint8), None, blocks, "C:/Windows/Fonts/malgun.ttf",
                    min_font_size=sizes[0], max_font_size=sizes[1], auto_font_size=False,
                    allow_overflow=True, visible_bounds=visible, expanded_indices=expanded, dpr=dpr).rgba
        return plans, revealed, obstacles, pixels

    def test_monitor_limit_uses_clipped_centre(self):
        for fast in (False, True):
            for right, limit in ((250, 300), (201, 200)):
                box = (196, 90, right, 106)
                block = RenderedBlock(box, "src", "word " * 25, False, (0,) * 3, (255,) * 3,
                                      source_layout=SourceLayout(box, 10, True))
                plans, _, _, pixels = self.render_plan(fast, [block], visible=(0, 0, 200, 200), sizes=(10, 10))
                bounds, layout = plans[0]
                self.assertEqual(bounds[2], limit)
                self.assertTrue(layout.lines)
                self.assertTrue(np.any((pixels[..., 3] > 0) & (pixels[..., 0] < 200)))

    def test_right_edge_below_preserved_row(self):
        for fast in (False, True):
            box = (196, 90, 201, 106)
            block = RenderedBlock(box, "src", "word " * 25, False, (0,) * 3, (255,) * 3,
                                  source_layout=SourceLayout(box, 10, True))
            row = RenderedBlock((10, 10, 195, 50), "src", "", False, (0,) * 3, (255,) * 3,
                                preserve_source=True)
            plans, _, _, pixels = self.render_plan(fast, [block, row], visible=(0, 0, 200, 200), sizes=(10, 10))
            self.assertTrue(plans[0][1].lines)
            self.assertTrue(np.any((pixels[..., 3] > 0) & (pixels[..., 0] < 200)))

    def test_expansion_keeps_shared_gap(self):
        for fast in (False, True):
            a = RenderedBlock((10, 80, 60, 96), "src", "WWW " * 4, False, (0,) * 3, (255,) * 3)
            b = RenderedBlock((160, 80, 210, 96), "src", "word " * 500, False, (0,) * 3, (255,) * 3)
            folded, *_ = self.render_plan(fast, [a, b])
            for expanded in ((1,), (0, 1)):
                plans, revealed, _, _ = self.render_plan(fast, [a, b], expanded=expanded)
                self.assertEqual(plans, folded)
                self.assertEqual([block for block, _ in revealed], [b])
                self.assertIn(a.xyxy, revealed[0][1])
                self.assertIn(_ink_bounds(plans[0][1], plans[0][0]), revealed[0][1])

    def test_expansion_reserves_widened_ink_and_manual_start(self):
        for fast in (False, True):
            a = RenderedBlock((100, 35, 200, 51), "src", "WWW " * 9, False, (0,) * 3, (255,) * 3)
            b = RenderedBlock((100, 145, 200, 161), "src", "word " * 500, False, (0,) * 3, (255,) * 3)
            folded, _, _, pixels = self.render_plan(fast, [a, b])
            self.assertEqual(a._layout_cache["start"], 24)
            self.assertFalse(a.truncated)
            self.assertTrue(b.truncated)
            plans, revealed, _, _ = self.render_plan(fast, [a, b], expanded=(1,))
            self.assertEqual(plans[0][1], folded[0][1])
            self.assertFalse(a.truncated)
            self.assertEqual([block for block, _ in revealed], [b])
            self.assertIn(_ink_bounds(plans[0][1], plans[0][0]), revealed[0][1])

    def test_thin_scaled_boxes_keep_a_plan_and_transparent_margins(self):
        for fast in (False, True):
            for box in ((5, 10, 6, 40), (10, 5, 40, 6)):
                block = RenderedBlock(box, "src", "words", False, (0,) * 3, (255,) * 3)
                plans, _, _, pixels = self.render_plan(fast, [block], dpr=2.5)
                bounds, layout = plans[0]
                self.assertTrue(layout.lines)
                x, y, r, b = _ink_bounds(layout, bounds)
                alpha = pixels[..., 3].copy()
                self.assertTrue(alpha[y:b, x:r].any())
                alpha[y:b, x:r] = 0
                l, t, right, bottom = (round(v / (2.5 if fast else 1)) for v in box)
                alpha[t:max(t+1, bottom), l:max(l+1, right)] = 0
                self.assertFalse(alpha.any())

    def test_truncated_vertical_reserves_drawn_area(self):
        vertical = RenderedBlock((100, 20, 120, 180), "src", "A" * 1000, True, (0,) * 3, (255,) * 3)
        other = RenderedBlock((150, 90, 165, 100), "src", "word " * 10, False, (0,) * 3, (255,) * 3)
        _, _, obstacles, pixels = self.render_plan(False, [vertical, other], sizes=(8, 8))
        self.assertTrue(vertical.truncated)
        self.assertEqual(len(obstacles), 1)
        x, y, r, b = obstacles[0]
        self.assertTrue(np.any(pixels[y:b, x:r, 0] < 200))
