import unittest
from statistics import median
from time import perf_counter
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtWidgets import QApplication

from app.capture import Rect
from app.config import AppConfig
from app.ocr.common import DetectedBlock
from app.overlay import TranslationOverlayWindow
from app.pipeline import TranslationPipeline
from app.renderer import (
    RenderedBlock, SourceLayout, SourceRow, _resolve_font_path, build_overlay_patch,
    group_starts, layout_horizontal_text,
)


def column(heights, scale=1, pitch=18, width=120):
    blocks = []
    for i, h in enumerate(heights):
        box = (0, i * pitch * scale, width * scale, (i + 1) * pitch * scale)
        row = SourceRow(box, (box[1] + box[3]) / 2, h * scale)
        blocks.append(RenderedBlock(
            box, "가" * 10, "가나다", False, (0,) * 3, (255,) * 3,
            SourceLayout(box, h * scale, True, (row,)), horizontal_alignment="left",
            group_language="한국어",
        ))
    return blocks


def starts(blocks, scale=1, output=1):
    return group_starts(blocks, scale, output, lambda size, sample: size,
                        lambda size, text: size * len(text))


class GroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_height_and_scale(self):
        for heights, target in (([12, 11, 11, 11], 11), ([12.8, 13.6] * 2, 13)):
            for scale in (1, 2):
                for output in (1, scale):
                    result = starts(column(heights, scale), scale, output)
                    self.assertEqual(len(result), 4)
                    self.assertEqual({s.target for s in result.values()}, {target * output})
        self.assertFalse(starts(column([10, 11, 12, 13])))
        # Adjacent heights pass individually, but the full range exceeds 13%.
        self.assertFalse(starts(column([20, 22, 24])))
        for title, body in ((18, 12), (16, 13), (15, 12)):
            self.assertEqual(set(starts(column([title, body, body, body]))), {1, 2, 3})

    def test_distance_color_and_exclusions(self):
        self.assertFalse(starts(column([12] * 3, pitch=27)))
        self.assertEqual(len(starts(column([12] * 3, pitch=26))), 3)
        for key, value in (("fg_rgb", (0, 46, 0)), ("bg_rgb", (255, 255, 209)),
                           ("vertical", True), ("widen_horizontal", True),
                           ("preserve_source", True), ("translated_text", " ")):
            blocks = column([12] * 3)
            setattr(blocks[2], key, value)
            self.assertFalse(starts(blocks), key)
        blocks = column([12] * 3)
        blocks[2].source_layout = SourceLayout((200, 36, 320, 54), 12, True,
                                               blocks[2].source_layout.rows)
        self.assertFalse(starts(blocks))

    def test_adjacent_row_and_separate_buttons(self):
        for gap, count in ((5, 17), (30, 0)):
            blocks = column([11, 12] * 8 + [11])
            for i, block in enumerate(blocks):
                x = i * (120 + gap)
                block.xyxy = (x, 0, x + 120, 18)
                row = SourceRow(block.xyxy, 9, block.source_layout.glyph_size)
                block.source_layout = SourceLayout(block.xyxy, row.median_ink_height, True, (row,))
            result = starts(blocks)
            self.assertEqual(len(result), count)
            self.assertLessEqual(len(set(result.values())), 1)

    def test_comic_and_vertical_source(self):
        config = AppConfig(embedded_local=False)
        pipeline = TranslationPipeline(config, translation_factory=lambda _: (Mock(), None))
        self.addCleanup(pipeline.close)
        for fast in (True, False):
            config.fast_text_overlay = fast
            for comic, vertical in ((True, False), (False, True), (False, False)):
                detected = DetectedBlock((0, 0, 100, 18), [], vertical, (0,) * 3, (255,) * 3, "src")
                block = pipeline._rendered_block(detected, "번역", custom_color=None, comic_mode=comic)
                self.assertEqual(bool(block.group_language), not comic and not vertical)
                if comic:
                    blocks = column([11, 12, 11])
                    for item in blocks:
                        item.group_language = block.group_language
                    actual = self.render(blocks, fast)
                    with patch(("app.overlay" if fast else "app.renderer") + ".group_starts", return_value={}):
                        self.assertEqual(actual, self.render(blocks, fast))
                    self.assertEqual(len(actual), 3)

    def test_width_and_sample_once(self):
        blocks = column([10] * 3)
        for b in blocks:
            b.match_source_width = True
        blocks[0].source_text *= 3
        advance = Mock(side_effect=lambda size, text: size * len(text))
        ink = Mock(side_effect=lambda size, sample: size)
        result = group_starts(blocks, 1, 1, ink, advance)
        self.assertEqual([s.size for s in result.values()], [12] * 3)
        self.assertEqual(advance.call_count, 2)
        self.assertEqual({c.args[1] for c in ink.call_args_list}, {"가나다한글"})
        for b in blocks:
            b.translated_text = "!!!"
        self.assertEqual(starts(blocks), result)

    def render(self, blocks, fast, auto=True, overflow=False, dpr=1):
        frame = np.full((blocks[-1].xyxy[3], blocks[0].xyxy[2], 3), 255, np.uint8)
        font = _resolve_font_path(r"C:\Windows\Fonts\malgunbd.ttf")
        results = []

        def capture(*args, **kwargs):
            layout = layout_horizontal_text(*args, **kwargs)
            results.append((kwargs.get("group_start"), layout))
            return layout

        module = "app.overlay" if fast else "app.renderer"
        with patch(module + ".layout_horizontal_text", capture):
            if fast:
                window = TranslationOverlayWindow()
                self.addCleanup(window.close)
                window.set_text(Rect(0, 0, frame.shape[1], frame.shape[0]), blocks, auto=auto,
                                minimum=10, maximum=24, font_path=font, source_frame=frame,
                                allow_overflow=overflow)
                window._dpr = dpr
                window.translated_frame()
            else:
                build_overlay_patch(frame, None, blocks, font, auto_font_size=auto, allow_overflow=overflow, dpr=dpr)
        return results[-len(blocks):]

    def test_individual_fit_and_bounds(self):
        for fast in (True, False):
            blocks = column([12, 11] * 8 + [12], width=100)
            baseline = self.render(blocks, fast)
            self.assertEqual(len(baseline), 17)
            self.assertIsNotNone(baseline[0][0])
            self.assertEqual(len({s for s, _ in baseline}), 1)
            blocks[8].translated_text = "가나다라마바사아자"
            changed = self.render(blocks, fast)
            self.assertEqual(changed[8][0], baseline[8][0])
            self.assertLess(changed[8][1].font_size, baseline[8][1].font_size)
            self.assertGreater(changed[8][1].font_size, 10)
            self.assertEqual(changed[:8] + changed[9:], baseline[:8] + baseline[9:])
            bottom = 0
            for block, (_, layout) in zip(blocks, changed):
                self.assertFalse(layout.truncated)
                self.assertTrue(layout.lines)
                for line in layout.lines:
                    x1, y1, x2, y2 = line.ink_box
                    self.assertGreaterEqual(line.x, 0)
                    self.assertLessEqual(line.x + x2 - x1, 100)
                    self.assertGreaterEqual(line.y, max(bottom, block.xyxy[1]))
                    bottom = line.y + y2 - y1
                    self.assertLessEqual(bottom, block.xyxy[3])

    def test_log_and_disabled_modes(self):
        blocks = column([10] * 3, pitch=14, width=475)
        for b in blocks:
            b.match_source_width = True
            b.source_text = "Hg" * 25
        results = self.render(blocks, True)
        self.assertEqual([layout.font_size for _, layout in results], [12] * 3)
        for _, layout in results:
            self.assertEqual(layout.lines[0].x, 0)
        for fast in (True, False):
            for auto, overflow in ((False, False), (True, True)):
                self.assertEqual(any(s for s, _ in self.render(blocks, fast, auto, overflow)), auto)

    def test_real_ink_across_different_sentences(self):
        from PIL import Image, ImageDraw, ImageFont

        font = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 24)
        tall = ["Writing pages", "Play every day", "Spring garden"]
        short = ["Read the letter", "Home at noon", "Close the door"]
        targets = []
        for texts in (tall[:1] + short, tall + short[:1]):
            blocks = column([24] * 4, pitch=40, width=300)
            raw = []
            for b, text in zip(blocks, texts):
                image = Image.new("L", (300, 48))
                ImageDraw.Draw(image).text((0, 0), text, font=font, fill=255)
                x, y, right, bottom = image.getbbox()
                raw.append(bottom - y)
                b.source_text = text
                row = SourceRow(b.xyxy, b.source_layout.rows[0].center_y, raw[-1])
                b.source_layout = SourceLayout(b.xyxy, raw[-1], True, (row,))
            self.assertGreater(max(raw) - min(raw), 3)
            result = starts(blocks)
            self.assertEqual(set(result), set(range(4)))
            targets.append(result[0].target)
        self.assertLessEqual(abs(targets[0] - targets[1]), .5)

    def test_missing_reference_and_title_boundary(self):
        for text in ("", "Test\U0010ffff"):
            blocks = column([13] * 3)
            for b in blocks:
                b.source_text = text
            self.assertEqual(starts(blocks)[0].target, 13)
        for scale in (1, 1.25, 1.5):
            for title, body in ((18, 12), (16, 13), (15, 12), (14, 12), (20, 16)):
                result = starts(column([title] + [body] * 3, scale), scale)
                self.assertEqual(set(result), {1, 2, 3})
                self.assertFalse(starts(column([title] * 2 + [body] * 2, scale), scale))
        # Raster rounding can leave only one pixel of height difference.
        blocks = column([14, 13, 13, 13])
        for b in blocks:
            b.source_text = "Heading"
        box = (0, 0, 150, 18)
        blocks[0].source_layout = SourceLayout(box, 14, True, (SourceRow(box, 9, 14),))
        self.assertEqual(set(starts(blocks)), {1, 2, 3})

    def test_row_order_and_numbered_list(self):
        for items in (
            [("File", 0, 25, 10), ("Edit", 30, 55, 9.6), ("View", 60, 90, 10)],
            [("1.", 100, 114, 10), ("First", 120, 300, 10),
             ("Second", 120, 300, 28), ("Third", 120, 300, 46)],
        ):
            blocks = column([12] * len(items))
            for b, (text, x, end, cy) in zip(blocks, items):
                b.source_text = text
                box = (x, cy - 6, end, cy + 6)
                b.source_layout = SourceLayout(box, 12, True, (SourceRow(box, cy, 12),))
            self.assertEqual(len(starts(blocks)), len(items))

    def test_script_samples_and_flat_translations(self):
        for language in ("Burmese", "Bengali", "Armenian", "Georgian", "Hebrew",
                         "Persian", "Urdu", "Ukrainian", "Greek", "한국어"):
            blocks = column([12] * 3)
            ink = Mock(side_effect=lambda size, sample: size)
            for b, text in zip(blocks, ("아", "ㅡ", "OK")):
                b.group_language = language
                b.translated_text = text
            group_starts(blocks, 1, 1, ink, None)
            samples = {call.args[1] for call in ink.call_args_list}
            self.assertEqual(len(samples), 1)
            self.assertTrue(samples.isdisjoint({"아", "ㅡ", "OK", "Hg"}))

    def test_width_growth_in_short_cell_and_empty_rows(self):
        blocks = column([10] * 3)
        for b in blocks:
            b.match_source_width = True
        b = blocks[0]
        b.source_text = "ID"
        box = (0, 0, 14, 18)
        b.source_layout = SourceLayout(box, 10, True, (SourceRow(box, 9, 10),))
        start = starts(blocks)[0]
        self.assertEqual(start.size, 12)

        def fit(text, source):
            return layout_horizontal_text(
                text, (0, 0, 80, 30), auto=True, min_size=10, max_size=24, source=source,
                widen_horizontal=False, horizontal_alignment="left", fallback_start_size=10,
                stroke_for_size=lambda s: 0, measure_ink_height=lambda s, t: s,
                measure_advance=lambda s, t: s * len(t),
                measure_line=lambda s, t, w: (0, 0, s * len(t), s), group_start=start)

        self.assertEqual(fit("아이디", b.source_layout).font_size, 12)
        self.assertEqual(fit("아이디", SourceLayout(box, 10, True)).font_size, 10)
        self.assertEqual(fit("아이디 아이디", b.source_layout).font_size, 11)
        self.assertEqual(fit("아이디\n아이디", b.source_layout).font_size, 10)

    def test_repeated_ink_and_ungrouped_output(self):
        repeated = column([13] * 3)
        for b in repeated:
            b.source_text = "Spring garden"
        self.assertEqual(starts(repeated)[0].target, 12.5)
        repeated[0].source_text = "Spring gardens"
        self.assertEqual(starts(repeated)[0].target, 12.5)
        for fast in (True, False):
            blocks = column([12, 12, 12], pitch=48)
            actual = self.render(blocks, fast)
            with patch(("app.overlay" if fast else "app.renderer") + ".group_starts", return_value={}):
                self.assertEqual(actual, self.render(blocks, fast))

    def test_different_log_lines_keep_width_growth(self):
        blocks = column([10] * 19, pitch=14, width=160)
        names = "gate camp bank hall book ring gift mine lake path peak cave bell flag fire road ship gear wolf"
        for block, name in zip(blocks, names.split(), strict=True):
            block.source_text = f"Log entry for {name}"
            block.match_source_width = True
        self.assertEqual([l.font_size for _, l in self.render(blocks, True)], [12] * 19)
        request = 'HTTP 요청: POST http://127.0.0.1:10041/v1/chat/completions "HTTP/1.1 200 OK"'
        blocks = column([10] * 19, pitch=14, width=700)
        for block, name in zip(blocks, names.split(), strict=True):
            block.source_text = f"Log entry for {name} " + "processing request " * 4
            block.match_source_width = True
        for suffix in ("", " (pg)"):
            for block in blocks:
                block.translated_text = request + suffix
            layouts = self.render(blocks, True)
            self.assertEqual([l.font_size for _, l in layouts], [12] * 19)
            self.assertFalse(any(l.truncated for _, l in layouts))

    def test_group_ink_can_exceed_growth_cap_but_not_cell(self):
        blocks = column([9] * 3, pitch=14, width=142)
        for block in blocks:
            block.match_source_width = True
        start = starts(blocks)[0]
        self.assertEqual(start.size, 11)

        def fit(text, height):
            return layout_horizontal_text(
                text, (0, 0, 142, height), auto=True, min_size=10, max_size=24,
                source=blocks[0].source_layout, widen_horizontal=False,
                horizontal_alignment="left", fallback_start_size=10,
                stroke_for_size=lambda s: 0, measure_ink_height=lambda s, t: s,
                measure_advance=lambda s, t: s * len(t),
                measure_line=lambda s, t, w: (0, 0, s * len(t), s + 1), group_start=start)

        self.assertEqual(fit("pg()", 13).font_size, 11)
        self.assertEqual(fit("pg()", 11).font_size, 10)
        long = fit("abcdefgh abcdefgh", 40)
        self.assertFalse(long.truncated)
        self.assertEqual(len(long.lines), 2)
        overflow = fit("abcdefgh " * 10, 25)
        self.assertTrue(overflow.truncated)
        self.assertEqual(len(overflow.lines), 2)

    def test_heading_needs_both_dimensions_and_new_width_maximum(self):
        for height, widths, heading in (
            (21, [106, 100, 100, 100], True),
            (20, [106, 100, 100, 100], False),
            (21, [104, 100, 100, 100], False),
            (21, [106, 107, 100, 100], False),
        ):
            blocks = column([height, 20, 20, 20], pitch=26)
            for i, (block, width) in enumerate(zip(blocks, widths)):
                block.source_text = "Hg"
                h = height if not i else 20
                box = (0, i * 26, width, i * 26 + h)
                block.source_layout = SourceLayout(box, h, True, (SourceRow(box, i * 26 + 10, h),))
            self.assertEqual(0 not in starts(blocks), heading)
        # Constant cell width overrides a misleading proportional estimate.
        blocks[0].source_text = "iiHg"
        for block in blocks[1:]:
            block.source_text = "WWHg"
        self.assertIn(0, starts(blocks))

    def test_single_gap_and_heading_barrier(self):
        for rows, expected in (([12, 12, 17, 12, 12], {0, 1, 3, 4}),
                               ([12, 12, 17, 17, 12, 12], set())):
            blocks = column(rows, pitch=24)
            for block in blocks:
                block.source_text = "Hg"
            self.assertEqual(set(starts(blocks)), expected)
        blocks = column([12] * 5, pitch=24)
        for block in blocks:
            block.source_text = "Hg"
        blocks[2].fg_rgb = (160, 0, 0)
        self.assertEqual(set(starts(blocks)), {0, 1, 3, 4})
        blocks[2].fg_rgb = (180,) * 3
        self.assertEqual(len(starts(blocks)), 5)
        for block in blocks:
            block.fg_rgb = (25, 50, 100)
        blocks[2].fg_rgb = (140, 165, 215)
        self.assertEqual(len(starts(blocks)), 5)
        blocks = column([12, 12, 15, 12, 12], pitch=24)
        for block in blocks:
            block.source_text = "Hg"
        self.assertEqual(len(starts(blocks)), 5)
        box = (0, 48, 150, 72)
        blocks[2].source_layout = SourceLayout(box, 15, True, (SourceRow(box, 60, 15),))
        self.assertFalse(starts(blocks))

    def test_body_size_from_rendered_source(self):
        from PIL import ImageFont

        sentences = ("Find the hidden passage", "Silver coins collected",
                     "Meet the blacksmith", "Cross the northern valley",
                     "Take a break at noon", "Exchange 350 tokens",
                     "Check your supplies", "Open the west gate",
                     "Board the last train", "Return to camp")
        for face in ("malgun", "arial", "segoeui", "consola", "cour", "georgia"):
            for scale in (1, 1.25, 1.5):
                for title, body in ((18, 12), (16, 13), (15, 12), (14, 12), (20, 16)):
                    blocks = column([body] * 11, pitch=round(2 * body * scale), width=500)
                    for j, (block, text) in enumerate(zip(blocks, ("Explore the ruins", *sentences))):
                        font = ImageFont.truetype(f"C:/Windows/Fonts/{face}.ttf",
                                                  round((body if j else title) * scale))
                        x, y, r, z = font.getbbox(text)
                        top = block.xyxy[1]
                        box = (0, top, r - x, top + z - y)
                        row = SourceRow(box, top + (z - y) / 2, z - y)
                        block.source_layout = SourceLayout(box, z - y, True, (row,))
                        block.source_text = text
                        block.match_source_width = True
                    key = (face, scale, title, body)
                    self.assertEqual(set(starts(blocks, scale)), set(range(1, 11)), key)
                    if face in ("malgun", "arial", "segoeui"):
                        grouped = self.render(blocks, True, dpr=scale)[1:]
                        with patch("app.overlay.group_starts", return_value={}):
                            original = self.render(blocks, True, dpr=scale)[1:]
                        size = median(l.font_size for _, l in grouped)
                        self.assertLessEqual(abs(size - body), 1, key)
                        self.assertGreaterEqual(size, median(l.font_size for _, l in original) - 1, key)

    def test_reference_breaks_and_missing_font(self):
        from app.renderer import _reference_advance, _reference_height
        self.assertEqual(_reference_advance("\n"), 0)
        self.assertEqual(_reference_height("Hg\r\nHg"), _reference_height("Hg"))
        with patch("app.renderer._reference_font", return_value=None):
            _reference_advance.cache_clear()
            try:
                self.assertEqual(_reference_advance("A"), 0)
            finally:
                _reference_advance.cache_clear()

    def test_missing_mask_and_row_gap(self):
        from app.renderer import _missing_mask
        font = Mock()
        font.getmask.return_value = b"missing"
        for _ in range(2):
            self.assertEqual(_missing_mask(font), b"missing")
        font.getmask.assert_called_once()
        blocks = column([12, 12, 11])
        for i, b in enumerate(blocks):
            x = i * 132
            box = (x, 0, x + 120, 18)
            h = b.source_layout.glyph_size
            b.source_layout = SourceLayout(box, h, True, (SourceRow(box, 9, h),))
        self.assertEqual(len(starts(blocks)), 3)

    def test_section_breaks(self):
        for h, width, pitch in ((15, 150, 18), (18, 180, 24), (12, 120, 24)):
            blocks = column([12, 12, h, 12, 12], pitch=pitch)
            for b in blocks:
                b.source_text = "Hg"
            box = (0, 2 * pitch, width, 3 * pitch)
            blocks[2].source_layout = SourceLayout(box, h, True, (SourceRow(box, 2.5 * pitch, h),))
            if h == 12:
                blocks[2].bg_rgb = (40, 90, 200)
            self.assertFalse(starts(blocks))

    def test_continuous_foreground(self):
        blocks = column([12] * 4)
        for i, b in enumerate(blocks):
            b.fg_rgb = (30, 34, 42 + i % 2)
        self.assertEqual(len(starts(blocks)), 4)
        for color in ((180, 0, 0), (0, 0, 180)):
            blocks = column([12] * 3)
            blocks[1].fg_rgb = color
            self.assertFalse(starts(blocks))

    def test_source_scripts_and_lowercase(self):
        from app.renderer import _reference_height
        self.assertEqual(_reference_height("!?."), 0)
        for texts in (("つづく", "もどる", "せってい"), ("設定を保存", "画面を表示", "変更を破棄"),
                      ("设置", "保存游戏", "保存A")):
            blocks = column([12] * 3)
            for b, text in zip(blocks, texts):
                b.source_text = text
                self.assertEqual(_reference_height(text), 0)
            self.assertEqual(starts(blocks)[0].target, 12)
        blocks = column([9, 7, 7, 9], width=40)
        for b, text in zip(blocks, ("open", "save", "more", "load")):
            b.source_text = text
        self.assertEqual(starts(blocks)[0].target, 12)
        self.assertEqual(len(starts(blocks)), 4)

    def test_group_time(self):
        blocks = column([12, 11] * 50)
        for i, b in enumerate(blocks):
            b.source_text = f"Every page has different words {i}."
            b.match_source_width = True
        timings = []
        for _ in range(15):
            before = perf_counter()
            result = starts(blocks)
            timings.append(perf_counter() - before)
        self.assertEqual(len(result), 100)
        self.assertLess(median(timings), .002)
