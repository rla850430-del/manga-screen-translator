import inspect
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import QRect
from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics, QRawFont, QTextLayout, QTextOption
from PySide6.QtWidgets import QApplication

from app.capture import Rect
from app.config import AppConfig
from app.ocr.common import DetectedBlock
from app.ocr.filtering import FrameOCRFilter
from app.overlay import TranslationOverlayWindow, _qt_ink_box, _qt_wrap_text_anywhere
from app.pipeline import PipelineResult, TranslationPipeline
from app.worker import MonitorWorker
from app.renderer import (
    MIN_LOGICAL_FONT_SIZE,
    RenderedBlock,
    SourceLayout,
    SourceRow,
    _ink_box,
    _resolve_font_path,
    build_overlay_patch,
    layout_horizontal_text,
    measure_source_layout,
)
from app.ui.presets import builtin_presets

FONT_PATH = _resolve_font_path(r"C:\Windows\Fonts\malgunbd.ttf")


def _quad(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=np.int32)


def _row_ink_bands(ink_mask: np.ndarray) -> list[tuple[int, int]]:
    """Return contiguous (top, bottom_exclusive) vertical bands containing ink pixels."""
    row_has_ink = np.any(ink_mask, axis=1)
    bands: list[tuple[int, int]] = []
    start = None
    for y, has in enumerate(row_has_ink):
        if has and start is None:
            start = y
        elif not has and start is not None:
            bands.append((start, y))
            start = None
    if start is not None:
        bands.append((start, len(row_has_ink)))
    return bands


def _pillow_callbacks(font_path: str):
    canvas = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    cache: dict[int, ImageFont.FreeTypeFont] = {}

    def get_font(sz: int) -> ImageFont.FreeTypeFont:
        f = cache.get(sz)
        if f is None:
            f = ImageFont.truetype(font_path, sz)
            cache[sz] = f
        return f

    return dict(
        stroke_for_size=lambda sz: min(3, sz // 9),
        measure_ink_height=lambda sz, s: (lambda b: b[3] - b[1])(_ink_box(get_font(sz), s, 0)),
        measure_advance=lambda sz, s: (lambda b: b[2] - b[0])(draw.textbbox((0, 0), s, font=get_font(sz))),
        measure_line=lambda sz, s, st: _ink_box(get_font(sz), s, st),
    )


def _qt_callbacks(base_font: QFont, stroke_px: int = 0):
    font_cache: dict[int, QFont] = {}
    cache: dict[int, QFontMetrics] = {}

    def get_font(sz: int) -> QFont:
        f = font_cache.get(sz)
        if f is None:
            f = QFont(base_font)
            f.setPixelSize(sz)
            font_cache[sz] = f
        return f

    def get_fm(sz: int) -> QFontMetrics:
        fm = cache.get(sz)
        if fm is None:
            fm = QFontMetrics(get_font(sz))
            cache[sz] = fm
        return fm

    return dict(
        stroke_for_size=lambda _sz: stroke_px,
        measure_ink_height=lambda sz, s: (lambda b: b[3] - b[1])(_qt_ink_box(get_fm(sz), s, 0)),
        measure_advance=lambda sz, s: max(
            get_fm(sz).horizontalAdvance(s),
            get_fm(sz).boundingRect(s).width(),
        ),
        measure_line=lambda sz, s, st: _qt_ink_box(get_fm(sz), s, st),
        wrap_text=lambda sz, s, w: _qt_wrap_text_anywhere(get_font(sz), s, w),
    )


class HorizontalLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.font_id = QFontDatabase.addApplicationFont(FONT_PATH)
        families = QFontDatabase.applicationFontFamilies(cls.font_id) if cls.font_id >= 0 else []
        cls.qt_font = QFont(families[0]) if families else QFont()
        if families:
            cls.qt_font.setStyleName(QRawFont(FONT_PATH, 12).styleName())

    def test_matching_row_count_aligns_line_centers_pillow_and_qt(self):
        box = (10, 10, 230, 120)
        rows = (
            SourceRow((20, 21, 210, 39), 30.0, 18.0),
            SourceRow((20, 81, 210, 99), 90.0, 18.0),
        )
        source = SourceLayout((20, 21, 210, 99), 18.0, True, rows, 60.0)
        frame = np.zeros((130, 240, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        # Pillow path (tolerance <= 1.5 px from exact source row center_y)
        pil_block = RenderedBlock(
            box, "src", "첫째 줄입니다\n둘째 줄입니다", False,
            (255, 255, 255), (0, 0, 0), source_layout=source,
        )
        patch_out = build_overlay_patch(frame, mask, [pil_block], FONT_PATH)
        self.assertIsNotNone(patch_out)
        pil_ink = np.any(patch_out.rgba[:, :, :3] > 0, axis=2)
        pil_bands = _row_ink_bands(pil_ink)
        self.assertEqual(len(pil_bands), 2)
        pil_centers = [(t + b) / 2.0 for t, b in pil_bands]
        for actual, expected in zip(pil_centers, (30.0, 90.0)):
            self.assertLessEqual(abs(actual - expected), 1.5)

        # Qt path (tolerance <= 1.5 px from exact source row center_y)
        qt_block = RenderedBlock(
            box, "src", "첫째 줄입니다\n둘째 줄입니다", False,
            (255, 255, 255), (0, 0, 0), source_layout=source,
        )
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        window.set_text(
            Rect(0, 0, 240, 130), [qt_block],
            auto=True, minimum=10, maximum=40, font_path=FONT_PATH, source_frame=frame,
        )
        rendered = window.translated_frame()
        qt_ink = np.any(rendered > 0, axis=2)
        qt_bands = _row_ink_bands(qt_ink)
        self.assertEqual(len(qt_bands), 2)
        qt_centers = [(t + b) / 2.0 for t, b in qt_bands]
        for actual, expected in zip(qt_centers, (30.0, 90.0)):
            self.assertLessEqual(abs(actual - expected), 1.5)

    def test_different_row_count_flows_from_first_row_with_pitch_and_no_overlap(self):
        box = (10, 10, 240, 130)
        rows = (
            SourceRow((20, 19, 210, 33), 26.0, 14.0),
            SourceRow((20, 49, 210, 63), 56.0, 14.0),
        )
        source = SourceLayout((20, 19, 210, 63), 14.0, True, rows, 30.0)
        text = "첫째 줄\n둘째 줄\n셋째 줄"
        frame = np.zeros((140, 250, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        # Pillow path
        pil_block = RenderedBlock(
            box, "src", text, False, (255, 255, 255), (0, 0, 0), source_layout=source,
        )
        patch_out = build_overlay_patch(frame, mask, [pil_block], FONT_PATH)
        self.assertIsNotNone(patch_out)
        pil_ink = np.any(patch_out.rgba[:, :, :3] > 0, axis=2)
        pil_bands = _row_ink_bands(pil_ink)
        self.assertEqual(len(pil_bands), 3)
        self.assertGreaterEqual(pil_bands[0][0], box[1])
        self.assertLessEqual(pil_bands[-1][1], box[3])
        for i in range(2):
            self.assertGreaterEqual(pil_bands[i + 1][0] - pil_bands[i][1], 1)
        pil_centers = [(t + b) / 2.0 for t, b in pil_bands]
        self.assertLessEqual(abs(pil_centers[0] - 26.0), 1.5)
        self.assertLessEqual(abs((pil_centers[1] - pil_centers[0]) - 30.0), 1.5)
        self.assertLessEqual(abs((pil_centers[2] - pil_centers[1]) - 30.0), 1.5)

        # Qt path (with outline enabled to verify outline-included non-overlap)
        qt_block = RenderedBlock(
            box, "src", text, False, (255, 255, 255), (0, 0, 0),
            source_layout=source, custom_color=(255, 220, 0),
        )
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        window.set_text(
            Rect(0, 0, 250, 140), [qt_block],
            auto=True, minimum=10, maximum=40, font_path=FONT_PATH, source_frame=frame,
        )
        rendered = window.translated_frame()
        qt_ink = np.any(rendered > 0, axis=2)
        qt_bands = _row_ink_bands(qt_ink)
        self.assertEqual(len(qt_bands), 3)
        self.assertGreaterEqual(qt_bands[0][0], box[1])
        self.assertLessEqual(qt_bands[-1][1], box[3])
        for i in range(2):
            self.assertGreaterEqual(qt_bands[i + 1][0] - qt_bands[i][1], 1)
        qt_centers = [(t + b) / 2.0 for t, b in qt_bands]
        self.assertLessEqual(abs(qt_centers[0] - 26.0), 1.5)
        self.assertLessEqual(abs((qt_centers[1] - qt_centers[0]) - 30.0), 1.5)

    def test_left_aligned_and_centered_alignment_in_pillow_and_qt(self):
        box = (10, 10, 230, 80)
        rows = (
            SourceRow((20, 16, 210, 32), 24.0, 16.0),
            SourceRow((20, 48, 120, 64), 56.0, 16.0),
        )
        left_src = SourceLayout((20, 16, 210, 64), 16.0, True, rows, 32.0)
        center_src = SourceLayout((20, 16, 210, 64), 16.0, False, rows, 32.0)
        text = "가나다라마바사아\n가나"
        frame = np.zeros((90, 240, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        def second_line_left_x(ink_mask: np.ndarray) -> int:
            bands = _row_ink_bands(ink_mask)
            self.assertEqual(len(bands), 2)
            t, b = bands[1]
            xs = np.where(np.any(ink_mask[t:b, :], axis=0))[0]
            return int(xs.min())

        # Pillow
        p_left = build_overlay_patch(
            frame, mask,
            [RenderedBlock(box, "s", text, False, (255, 255, 255), (0, 0, 0), source_layout=left_src)],
            FONT_PATH,
        )
        p_center = build_overlay_patch(
            frame, mask,
            [RenderedBlock(box, "s", text, False, (255, 255, 255), (0, 0, 0), source_layout=center_src)],
            FONT_PATH,
        )
        x_left = second_line_left_x(np.any(p_left.rgba[:, :, :3] > 0, axis=2))
        x_center = second_line_left_x(np.any(p_center.rgba[:, :, :3] > 0, axis=2))
        self.assertLess(x_left + 30, x_center)

        # Qt
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        rect = Rect(0, 0, 240, 90)
        window.set_text(
            rect,
            [RenderedBlock(box, "s", text, False, (255, 255, 255), (0, 0, 0), source_layout=left_src)],
            auto=True, minimum=10, maximum=40, font_path=FONT_PATH, source_frame=frame,
        )
        qx_left = second_line_left_x(np.any(window.translated_frame() > 0, axis=2))
        window.set_text(
            rect,
            [RenderedBlock(box, "s", text, False, (255, 255, 255), (0, 0, 0), source_layout=center_src)],
            auto=True, minimum=10, maximum=40, font_path=FONT_PATH, source_frame=frame,
        )
        qx_center = second_line_left_x(np.any(window.translated_frame() > 0, axis=2))
        self.assertLess(qx_left + 30, qx_center)

    def test_overflow_shrinks_line_gap_before_font_size(self):
        box = (10, 10, 260, 88)  # height = 78
        rows = (
            SourceRow((20, 14, 240, 32), 23.0, 18.0),
            SourceRow((20, 54, 240, 72), 63.0, 18.0),
        )
        source = SourceLayout((20, 14, 240, 72), 18.0, True, rows, 40.0)

        for name, cbs in (
            ("pillow", _pillow_callbacks(FONT_PATH)),
            ("qt", _qt_callbacks(self.qt_font, stroke_px=1)),
        ):
            with self.subTest(backend=name):
                # 2 lines fit at exact source row centers -> baseline start_size
                two_line = layout_horizontal_text(
                    "첫째 줄\n둘째 줄", box,
                    auto=True, min_size=10, max_size=40, source=source,
                    widen_horizontal=False, horizontal_alignment="center",
                    fallback_start_size=24, **cbs,
                )
                self.assertFalse(two_line.truncated)
                start_size = two_line.font_size
                self.assertGreater(start_size, MIN_LOGICAL_FONT_SIZE)

                # 3 lines overflow original 40px pitch, but fit by shrinking line gap ONLY
                three_line = layout_horizontal_text(
                    "첫째 줄\n둘째 줄\n셋째 줄", box,
                    auto=True, min_size=10, max_size=40, source=source,
                    widen_horizontal=False, horizontal_alignment="center",
                    fallback_start_size=24, **cbs,
                )
                self.assertFalse(three_line.truncated)
                self.assertEqual(three_line.font_size, start_size)
                gaps = [
                    three_line.lines[i + 1].y - (
                        three_line.lines[i].y
                        + (three_line.lines[i].ink_box[3] - three_line.lines[i].ink_box[1])
                    )
                    for i in range(2)
                ]
                self.assertTrue(all(g >= 1 for g in gaps))
                self.assertLess(three_line.lines[1].y - three_line.lines[0].y, 40)

                # 5 lines cannot fit even at 1px gap -> now font size shrinks
                five_line = layout_horizontal_text(
                    "첫째 줄\n둘째 줄\n셋째 줄\n넷째 줄\n다섯째 줄", box,
                    auto=True, min_size=10, max_size=40, source=source,
                    widen_horizontal=False, horizontal_alignment="center",
                    fallback_start_size=24, **cbs,
                )
                self.assertLess(five_line.font_size, start_size)
                self.assertGreaterEqual(five_line.font_size, MIN_LOGICAL_FONT_SIZE)

    def test_floor_10px_defaults_and_user_config_preserved(self):
        self.assertEqual(AppConfig().min_font_size, 10)
        self.assertEqual(
            inspect.signature(build_overlay_patch).parameters["min_font_size"].default,
            10,
        )
        for _label, preset in builtin_presets().values():
            self.assertEqual(preset["min_font_size"], 10)

        with tempfile.TemporaryDirectory() as tmp:
            for saved in (14, 8):
                cfg_path = Path(tmp) / f"config_{saved}.json"
                cfg_path.write_text(f'{{"min_font_size": {saved}}}', encoding="utf-8")
                self.assertEqual(AppConfig.load(cfg_path).min_font_size, saved)

        tiny_box = (10, 10, 60, 28)
        long_text = "아주 긴 번역 문장이 작은 틀에 들어가는 경우 테스트입니다"
        small_source = SourceLayout((10, 10, 60, 28), 6.0, False, (SourceRow((10, 10, 60, 16), 13.0, 6.0),), None)

        for name, cbs in (
            ("pillow", _pillow_callbacks(FONT_PATH)),
            ("qt", _qt_callbacks(self.qt_font, stroke_px=0)),
        ):
            for auto, widen, min_sz in (
                (True, False, 6),
                (False, True, 1),
                (True, True, 1),
                (False, False, 6),
            ):
                with self.subTest(backend=name, auto=auto, widen=widen, min_sz=min_sz):
                    layout = layout_horizontal_text(
                        long_text, tiny_box,
                        auto=auto, min_size=min_sz, max_size=24, source=small_source,
                        widen_horizontal=widen, horizontal_alignment="center",
                        fallback_start_size=12, **cbs,
                    )
                    self.assertGreaterEqual(layout.font_size, 10)

        # End-to-end check on widen_horizontal in both Pillow and Qt paths
        frame = np.zeros((60, 120, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        seen_sizes: list[int] = []
        real_layout = layout_horizontal_text

        def _record_layout(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            seen_sizes.append(res.font_size)
            return res

        widen_pil = RenderedBlock(
            (40, 10, 60, 36), "src", long_text, False, (255, 255, 255), (0, 0, 0),
            widen_horizontal=True, display_bounds=(10, 10, 90, 36),
        )
        with patch("app.renderer.layout_horizontal_text", side_effect=_record_layout):
            build_overlay_patch(frame, mask, [widen_pil], FONT_PATH, min_font_size=4, max_font_size=24)
        widen_qt = RenderedBlock(
            (40, 10, 60, 36), "src", long_text, False, (255, 255, 255), (0, 0, 0),
            widen_horizontal=True, display_bounds=(10, 10, 90, 36),
        )
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        with patch("app.overlay.layout_horizontal_text", side_effect=_record_layout):
            window.set_text(
                Rect(0, 0, 120, 60), [widen_qt],
                auto=True, minimum=4, maximum=24, font_path=FONT_PATH, source_frame=frame,
            )
            window.translated_frame()
        self.assertEqual(len(seen_sizes), 2)
        self.assertTrue(all(sz >= 10 for sz in seen_sizes))

    def test_truncation_at_floor_10_clips_cleanly_with_ellipsis_pillow_and_qt(self):
        box = (20, 20, 140, 58)  # 120x38
        full_text = (
            "첫 번째 문장입니다. 두 번째 문장도 이어집니다. "
            "세 번째 문장과 네 번째 문장은 틀에 절대로 다 들어갈 수 없습니다."
        )
        source = SourceLayout(
            (20, 22, 140, 54), 14.0, True,
            (SourceRow((20, 22, 140, 36), 29.0, 14.0), SourceRow((20, 40, 140, 54), 47.0, 14.0)),
            18.0,
        )
        frame = np.zeros((90, 180, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        # Verify Pillow path
        pil_captured = []
        real_layout = layout_horizontal_text

        def _spy_pil(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            pil_captured.append(res)
            return res

        pil_block = RenderedBlock(
            box, "src", full_text, False, (255, 255, 255), (0, 0, 0), source_layout=source,
        )
        with patch("app.renderer.layout_horizontal_text", side_effect=_spy_pil):
            patch_out = build_overlay_patch(frame, mask, [pil_block], FONT_PATH)
        self.assertIsNotNone(patch_out)
        self.assertTrue(pil_block.truncated)
        self.assertEqual(pil_block.translated_text, full_text)
        self.assertEqual(pil_block.full_translated_text, full_text)
        self.assertEqual(len(pil_captured), 1)
        pil_layout = pil_captured[0]
        self.assertEqual(pil_layout.font_size, 10)
        self.assertTrue(pil_layout.truncated)
        self.assertGreaterEqual(len(pil_layout.lines), 1)
        self.assertTrue(pil_layout.lines[-1].text.endswith("…"))

        pil_ink = np.any(patch_out.rgba[:, :, :3] > 0, axis=2)
        outside = pil_ink.copy()
        outside[box[1]:box[3], box[0]:box[2]] = False
        self.assertEqual(int(np.count_nonzero(outside)), 0)
        pil_bands = _row_ink_bands(pil_ink)
        self.assertEqual(len(pil_bands), len(pil_layout.lines))
        for (t, b), placed in zip(pil_bands, pil_layout.lines):
            expected_h = placed.ink_box[3] - placed.ink_box[1]
            self.assertEqual(b - t, expected_h)

        # Verify Qt path
        qt_captured = []

        def _spy_qt(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            qt_captured.append(res)
            return res

        qt_block = RenderedBlock(
            box, "src", full_text, False, (255, 255, 255), (0, 0, 0), source_layout=source,
        )
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        with patch("app.overlay.layout_horizontal_text", side_effect=_spy_qt):
            window.set_text(
                Rect(0, 0, 180, 90), [qt_block],
                auto=True, minimum=10, maximum=40, font_path=FONT_PATH, source_frame=frame,
            )
            qt_rendered = window.translated_frame()
        self.assertTrue(qt_block.truncated)
        self.assertEqual(qt_block.translated_text, full_text)
        self.assertEqual(qt_block.full_translated_text, full_text)
        self.assertEqual(len(qt_captured), 1)
        qt_layout = qt_captured[0]
        self.assertEqual(qt_layout.font_size, 10)
        self.assertTrue(qt_layout.truncated)
        self.assertGreaterEqual(len(qt_layout.lines), 1)
        self.assertTrue(qt_layout.lines[-1].text.endswith("…"))

        qt_ink = np.any(qt_rendered > 0, axis=2)
        qt_outside = qt_ink.copy()
        qt_outside[box[1]:box[3], box[0]:box[2]] = False
        self.assertEqual(int(np.count_nonzero(qt_outside)), 0)
        qt_bands = _row_ink_bands(qt_ink)
        self.assertEqual(len(qt_bands), len(qt_layout.lines))
        for (t, b), placed in zip(qt_bands, qt_layout.lines):
            expected_h = placed.ink_box[3] - placed.ink_box[1]
            self.assertLessEqual(abs((b - t) - expected_h), 1)

    def test_tiny_box_shows_standalone_ellipsis_when_ellipsis_fits(self):
        # Height 6 is shorter than a 10px Korean line (~9-11px), but tall enough for "…" (~2-4px).
        box = (20, 20, 140, 26)
        full_text = "짧은 문장"
        frame = np.zeros((60, 180, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        real_layout = layout_horizontal_text

        pil_captured = []

        def _spy_pil(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            pil_captured.append(res)
            return res

        pil_block = RenderedBlock(box, "src", full_text, False, (255, 255, 255), (0, 0, 0))
        with patch("app.renderer.layout_horizontal_text", side_effect=_spy_pil):
            patch_out = build_overlay_patch(frame, mask, [pil_block], FONT_PATH)
        self.assertIsNotNone(patch_out)
        self.assertTrue(pil_block.truncated)
        self.assertEqual(pil_block.translated_text, full_text)
        self.assertEqual(pil_block.full_translated_text, full_text)
        self.assertEqual(len(pil_captured), 1)
        self.assertEqual([ln.text for ln in pil_captured[0].lines], ["…"])
        pil_ink = np.any(patch_out.rgba[:, :, :3] > 0, axis=2)
        self.assertGreater(int(np.count_nonzero(pil_ink)), 0)
        pil_outside = pil_ink.copy()
        pil_outside[box[1]:box[3], box[0]:box[2]] = False
        self.assertEqual(int(np.count_nonzero(pil_outside)), 0)

        qt_captured = []

        def _spy_qt(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            qt_captured.append(res)
            return res

        qt_block = RenderedBlock(box, "src", full_text, False, (255, 255, 255), (0, 0, 0))
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        with patch("app.overlay.layout_horizontal_text", side_effect=_spy_qt):
            window.set_text(
                Rect(0, 0, 180, 60), [qt_block],
                auto=True, minimum=10, maximum=40, font_path=FONT_PATH, source_frame=frame,
            )
            qt_rendered = window.translated_frame()
        self.assertTrue(qt_block.truncated)
        self.assertEqual(qt_block.translated_text, full_text)
        self.assertEqual(qt_block.full_translated_text, full_text)
        self.assertEqual(len(qt_captured), 1)
        self.assertEqual([ln.text for ln in qt_captured[0].lines], ["…"])
        qt_ink = np.any(qt_rendered > 0, axis=2)
        self.assertGreater(int(np.count_nonzero(qt_ink)), 0)
        qt_outside = qt_ink.copy()
        qt_outside[box[1]:box[3], box[0]:box[2]] = False
        self.assertEqual(int(np.count_nonzero(qt_outside)), 0)

    def test_tiny_box_renders_blank_when_even_ellipsis_does_not_fit(self):
        # Height 1 cannot even contain "…" cleanly -> render nothing and mark truncated.
        box = (20, 20, 140, 21)
        full_text = "짧은 문장"
        frame = np.zeros((60, 180, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        real_layout = layout_horizontal_text

        pil_captured = []

        def _spy_pil(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            pil_captured.append(res)
            return res

        pil_block = RenderedBlock(box, "src", full_text, False, (255, 255, 255), (0, 0, 0))
        with patch("app.renderer.layout_horizontal_text", side_effect=_spy_pil):
            patch_out = build_overlay_patch(frame, mask, [pil_block], FONT_PATH)
        self.assertIsNotNone(patch_out)
        self.assertTrue(pil_block.truncated)
        self.assertEqual(pil_block.translated_text, full_text)
        self.assertEqual(pil_block.full_translated_text, full_text)
        self.assertEqual(pil_captured[0].lines, ())
        self.assertEqual(int(np.count_nonzero(np.any(patch_out.rgba[:, :, :3] > 0, axis=2))), 0)

        qt_captured = []

        def _spy_qt(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            qt_captured.append(res)
            return res

        qt_block = RenderedBlock(box, "src", full_text, False, (255, 255, 255), (0, 0, 0))
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        with patch("app.overlay.layout_horizontal_text", side_effect=_spy_qt):
            window.set_text(
                Rect(0, 0, 180, 60), [qt_block],
                auto=True, minimum=10, maximum=40, font_path=FONT_PATH, source_frame=frame,
            )
            qt_rendered = window.translated_frame()
        self.assertTrue(qt_block.truncated)
        self.assertEqual(qt_block.translated_text, full_text)
        self.assertEqual(qt_block.full_translated_text, full_text)
        self.assertEqual(qt_captured[0].lines, ())
        self.assertEqual(int(np.count_nonzero(np.any(qt_rendered > 0, axis=2))), 0)

    def test_allow_font_overflow_preserves_existing_overflow_behavior(self):
        box = (80, 40, 120, 60)  # 40x20
        full_text = "넘침 허용 모드에서는 틀 밖으로 그려집니다"
        frame = np.zeros((120, 240, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        # Pillow with allow_overflow=True
        pil_block = RenderedBlock(box, "src", full_text, False, (255, 255, 255), (0, 0, 0))
        patch_out = build_overlay_patch(
            frame, mask, [pil_block], FONT_PATH,
            min_font_size=14, max_font_size=18, auto_font_size=False, allow_overflow=True,
        )
        self.assertIsNotNone(patch_out)
        self.assertFalse(pil_block.truncated)
        pil_ink = np.any(patch_out.rgba[:, :, :3] > 0, axis=2)
        pil_outside = pil_ink.copy()
        pil_outside[box[1]:box[3], box[0]:box[2]] = False
        self.assertGreater(int(np.count_nonzero(pil_outside)), 0)

        # Qt with allow_overflow=True
        qt_block = RenderedBlock(box, "src", full_text, False, (255, 255, 255), (0, 0, 0))
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        window.set_text(
            Rect(0, 0, 240, 120), [qt_block],
            auto=False, minimum=14, maximum=18, font_path=FONT_PATH,
            source_frame=frame, allow_overflow=True,
        )
        qt_rendered = window.translated_frame()
        self.assertFalse(qt_block.truncated)
        qt_ink = np.any(qt_rendered > 0, axis=2)
        qt_outside = qt_ink.copy()
        qt_outside[box[1]:box[3], box[0]:box[2]] = False
        self.assertGreater(int(np.count_nonzero(qt_outside)), 0)

    def test_qt_dpr_scales_exactly_once_without_double_conversion(self):
        # Physical 400x200 capture rendered on a 2.0x DPR display -> logical 200x100
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        box_phys = (20, 20, 380, 180)
        rows_phys = (
            SourceRow((40, 43, 340, 77), 60.0, 34.0),
            SourceRow((40, 123, 340, 157), 140.0, 34.0),
        )
        source_phys = SourceLayout((40, 43, 340, 157), 34.0, True, rows_phys, 80.0)
        block = RenderedBlock(
            box_phys, "src", "첫째 줄\n둘째 줄", False,
            (255, 255, 255), (0, 0, 0), source_layout=source_phys,
        )

        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        with patch("app.overlay._logical_rect_for_physical", return_value=(QRect(0, 0, 200, 100), 2.0)):
            window.set_text(
                Rect(0, 0, 400, 200), [block],
                auto=True, minimum=10, maximum=40, font_path=FONT_PATH, source_frame=frame,
            )
        rendered = window.translated_frame()
        self.assertEqual(rendered.shape[:2], (200, 400))
        ink = np.any(rendered > 30, axis=2)
        bands = _row_ink_bands(ink)
        self.assertEqual(len(bands), 2)
        centers_phys = [(t + b) / 2.0 for t, b in bands]
        heights_phys = [b - t for t, b in bands]
        # Centers must match physical 60 and 140 (not halved to 30/70 or doubled).
        self.assertLessEqual(abs(centers_phys[0] - 60.0), 2.5)
        self.assertLessEqual(abs(centers_phys[1] - 140.0), 2.5)
        # Ink heights must match physical ~34px (not ~17px from double division).
        for h_phys in heights_phys:
            self.assertGreaterEqual(h_phys, 28)
            self.assertLessEqual(h_phys, 40)

    def test_pipeline_passes_frame_size_to_maskless_source_layout(self):
        class _DummyTranslator:
            def translate_batch(self, texts):
                return texts

        pipeline = TranslationPipeline(
            AppConfig(embedded_local=False, fast_text_overlay=True),
            translation_factory=lambda _: (_DummyTranslator(), None),
        )
        self.addCleanup(pipeline.close)
        detected = DetectedBlock(
            xyxy=(0, 0, 100, 50),
            lines=[_quad(-10, -5, 130, 25), _quad(110, 10, 140, 20)],
            vertical=False,
            fg_rgb=(0, 0, 0),
            bg_rgb=(255, 255, 255),
            text="hello",
        )
        rendered = pipeline._rendered_blocks(
            [detected], ["안녕"], FrameOCRFilter([detected]),
            width=100, height=50, source_mask=None, comic_mode=False,
        )
        self.assertEqual(len(rendered), 1)
        layout = rendered[0].source_layout
        self.assertIsNotNone(layout)
        self.assertEqual([row.bounds for row in layout.rows], [(0, 0, 100, 25)])
        self.assertEqual(layout.bounds, (0, 0, 100, 25))

    def test_pillow_dpr_scales_floor_and_manual_font_size_once(self):
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        real_layout = layout_horizontal_text
        captured = []

        def _spy(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            captured.append(res)
            return res

        # 1) Auto mode at DPR 2.0 with small source text and tight box -> physical >= 20 (logical >= 10)
        small_src = SourceLayout(
            (20, 20, 140, 56), 12.0, True,
            (SourceRow((20, 20, 140, 32), 26.0, 12.0),),
            None,
        )
        auto_blk = RenderedBlock(
            (20, 20, 140, 56), "src", "아주 길어서 축소가 필요한 문장입니다", False,
            (255, 255, 255), (0, 0, 0), source_layout=small_src,
        )
        with patch("app.renderer.layout_horizontal_text", side_effect=_spy):
            patch_auto = build_overlay_patch(
                frame, mask, [auto_blk], FONT_PATH,
                min_font_size=10, max_font_size=28, auto_font_size=True, dpr=2.0,
            )
        self.assertIsNotNone(patch_auto)
        self.assertEqual(len(captured), 1)
        self.assertGreaterEqual(captured[0].font_size, 20)
        self.assertGreaterEqual(captured[0].font_size / 2.0, MIN_LOGICAL_FONT_SIZE)

        # 2) Manual mode at DPR 2.0 (logical 16px) -> physical 32px (scaled exactly once, not 16 or 64)
        captured.clear()
        manual_blk = RenderedBlock(
            (20, 20, 380, 160), "src", "수동 크기 테스트", False,
            (255, 255, 255), (0, 0, 0),
        )
        with patch("app.renderer.layout_horizontal_text", side_effect=_spy):
            patch_manual = build_overlay_patch(
                frame, mask, [manual_blk], FONT_PATH,
                min_font_size=12, max_font_size=16, auto_font_size=False, dpr=2.0,
            )
        self.assertIsNotNone(patch_manual)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].font_size, 32)
        self.assertFalse(manual_blk.truncated)

        # 3) Manual mode with tight box at DPR 2.0 respects logical min_font_size=12 -> physical >= 24
        captured.clear()
        manual_tight = RenderedBlock(
            (20, 20, 120, 60), "src", "좁은 틀에 길게 들어가서 하한까지 줄어드는 문장", False,
            (255, 255, 255), (0, 0, 0),
        )
        with patch("app.renderer.layout_horizontal_text", side_effect=_spy):
            build_overlay_patch(
                frame, mask, [manual_tight], FONT_PATH,
                min_font_size=12, max_font_size=16, auto_font_size=False, dpr=2.0,
            )
        self.assertEqual(len(captured), 1)
        self.assertGreaterEqual(captured[0].font_size, 24)

        # 4) Overlay set_patch applies DPR 2.0 to the physical patch so logical size is physical/2.0
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        with patch("app.overlay._logical_rect_for_physical", return_value=(QRect(0, 0, 200, 100), 2.0)):
            window.set_patch(Rect(0, 0, 400, 200), patch_auto, source_frame=frame)
        self.assertIsNotNone(window._pixmap)
        self.assertEqual(window._pixmap.devicePixelRatio(), 2.0)

        # 5) Pipeline forwards dpr to build_overlay_patch in restored-patch mode
        class _DummyTranslator:
            def translate_batch(self, texts):
                return texts

        class _DummyInpainter:
            def inpaint(self, bgr, m, **_kw):
                return bgr, m

        pipeline = TranslationPipeline(
            AppConfig(embedded_local=False, fast_text_overlay=False),
            translation_factory=lambda _: (_DummyTranslator(), None),
        )
        self.addCleanup(pipeline.close)
        pipeline.inpainter = _DummyInpainter()
        detected = DetectedBlock(
            xyxy=(20, 20, 140, 56),
            lines=[_quad(20, 20, 140, 32)],
            vertical=False,
            fg_rgb=(0, 0, 0),
            bg_rgb=(255, 255, 255),
            text="hello",
        )
        seen_dprs: list[float] = []
        real_build = build_overlay_patch

        def _spy_build(*args, **kwargs):
            seen_dprs.append(kwargs.get("dpr", 1.0))
            return real_build(*args, **kwargs)

        with (
            patch.object(pipeline, "_resolve_frame_mode", return_value=("document", False, None, None)),
            patch.object(pipeline, "ensure_loaded"),
            patch.object(
                pipeline, "_recognize_screen",
                return_value=(mask, [detected], FrameOCRFilter([detected])),
            ),
            patch("app.pipeline.build_overlay_patch", side_effect=_spy_build),
        ):
            pipeline.process_frame(frame, dpr=2.0)
        self.assertEqual(seen_dprs, [2.0])

    def test_qt_horizontal_preserves_wrap_anywhere_line_breaking(self):
        # Narrow box (width 52) with spaced Korean text:
        # Word-first wrap produces 3 lines ("안녕" / "세상입니" / "다"),
        # whereas Qt's TextWrapAnywhere breaks mid-word into 2 lines ("안녕 세상" / "입니다").
        text = "안녕 세상입니다"
        box = (10, 10, 62, 42)  # 52x32
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        real_layout = layout_horizontal_text
        qt_captured = []

        def _spy_qt(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            qt_captured.append(res)
            return res

        block = RenderedBlock(
            box, "src", text, False, (255, 255, 255), (0, 0, 0),
        )
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        with patch("app.overlay.layout_horizontal_text", side_effect=_spy_qt):
            window.set_text(
                Rect(0, 0, 80, 60), [block],
                auto=False, minimum=10, maximum=11, font_path=FONT_PATH, source_frame=frame,
            )
            window.translated_frame()
        self.assertEqual(len(qt_captured), 1)
        qt_lines = [ln.text for ln in qt_captured[0].lines]
        self.assertEqual(len(qt_lines), 2)
        self.assertFalse(block.truncated)
        # First line includes part of the second word ("세상"), proving mid-word wrapping.
        self.assertIn(" ", qt_lines[0])
        self.assertTrue(qt_lines[0].startswith("안녕"))
        self.assertFalse(qt_lines[0].endswith("세상입니다"))

    def test_vertical_kept_blocks_respect_floor_and_mark_truncated(self):
        long_text = "세로로길게이어지는번역문장입니다다못담깁니다"
        short_text = "세로"
        frame = np.zeros((160, 160, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        # Pillow vertical kept block: tight box + small source must NOT drop below 10px (or 20px at DPR 2.0)
        for dpr, expected_floor in ((1.0, 10), (2.0, 20)):
            with self.subTest(backend="pillow", dpr=dpr):
                seen_sizes: list[int] = []
                real_truetype = ImageFont.truetype

                def _spy_truetype(font, size=10, *args, **kwargs):
                    seen_sizes.append(size)
                    return real_truetype(font, size, *args, **kwargs)

                box = (20, 20, 56, 80) if dpr == 1.0 else (20, 20, 72, 110)
                small_src = SourceLayout(box, 6.0 * dpr, False)
                pil_blk = RenderedBlock(
                    box, "src", long_text, True, (255, 255, 255), (0, 0, 0),
                    source_layout=small_src, widen_horizontal=False,
                )
                with patch("app.renderer.ImageFont.truetype", side_effect=_spy_truetype):
                    patch_out = build_overlay_patch(
                        frame, mask, [pil_blk], FONT_PATH,
                        min_font_size=4, max_font_size=24, auto_font_size=True, dpr=dpr,
                    )
                self.assertIsNotNone(patch_out)
                self.assertTrue(seen_sizes)
                self.assertTrue(all(sz >= expected_floor for sz in seen_sizes), f"sizes={seen_sizes}")
                self.assertTrue(pil_blk.truncated)
                self.assertEqual(pil_blk.translated_text, long_text)
                self.assertEqual(pil_blk.full_translated_text, long_text)
                ink = np.any(patch_out.rgba[:, :, :3] > 0, axis=2)
                outside = ink.copy()
                outside[box[1]:box[3], box[0]:box[2]] = False
                self.assertEqual(int(np.count_nonzero(outside)), 0)

        # Pillow vertical kept block that fits comfortably -> truncated=False
        fit_pil = RenderedBlock(
            (20, 20, 80, 120), "src", short_text, True, (255, 255, 255), (0, 0, 0),
            widen_horizontal=False,
        )
        patch_fit = build_overlay_patch(frame, mask, [fit_pil], FONT_PATH, auto_font_size=True)
        self.assertIsNotNone(patch_fit)
        self.assertFalse(fit_pil.truncated)

        # Qt vertical kept block: tight box -> respects 10px floor, marks truncated, preserves full text
        qt_tight_box = (20, 20, 44, 65)  # 24x45 -> at 10px floor fits at most 2*4=8 chars
        qt_blk = RenderedBlock(
            qt_tight_box, "src", long_text, True, (255, 255, 255), (0, 0, 0),
            widen_horizontal=False,
        )
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        window.set_text(
            Rect(0, 0, 160, 160), [qt_blk],
            auto=True, minimum=4, maximum=24, font_path=FONT_PATH, source_frame=frame,
        )
        qt_rendered = window.translated_frame()
        self.assertTrue(qt_blk.truncated)
        self.assertEqual(qt_blk.translated_text, long_text)
        self.assertEqual(qt_blk.full_translated_text, long_text)
        qt_ink = np.any(qt_rendered > 0, axis=2)
        self.assertGreater(int(np.count_nonzero(qt_ink)), 0)
        qt_outside = qt_ink.copy()
        qt_outside[qt_tight_box[1]:qt_tight_box[3], qt_tight_box[0]:qt_tight_box[2]] = False
        self.assertEqual(int(np.count_nonzero(qt_outside)), 0)

        # Qt vertical kept block that fits comfortably -> truncated=False
        fit_qt = RenderedBlock(
            (20, 20, 80, 120), "src", short_text, True, (255, 255, 255), (0, 0, 0),
            widen_horizontal=False,
        )
        window.set_text(
            Rect(0, 0, 160, 160), [fit_qt],
            auto=True, minimum=10, maximum=24, font_path=FONT_PATH, source_frame=frame,
        )
        window.translated_frame()
        self.assertFalse(fit_qt.truncated)

    def test_widen_horizontal_blocks_respect_floor_wrap_and_truncation(self):
        frame = np.zeros((160, 240, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        real_layout = layout_horizontal_text

        # 1) Qt widen_horizontal keeps TextWrapAnywhere (mid-word break) in a narrow bubble
        qt_captured = []

        def _spy_qt(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            qt_captured.append(res)
            return res

        widen_fit_qt = RenderedBlock(
            (40, 20, 62, 52), "src", "안녕 세상입니다", False, (255, 255, 255), (0, 0, 0),
            widen_horizontal=True, display_bounds=(20, 20, 72, 52),  # 52x32
        )
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        with patch("app.overlay.layout_horizontal_text", side_effect=_spy_qt):
            window.set_text(
                Rect(0, 0, 240, 160), [widen_fit_qt],
                auto=False, minimum=10, maximum=11, font_path=FONT_PATH, source_frame=frame,
            )
            window.translated_frame()
        self.assertEqual(len(qt_captured), 1)
        self.assertFalse(widen_fit_qt.truncated)
        self.assertEqual(len(qt_captured[0].lines), 2)
        self.assertIn(" ", qt_captured[0].lines[0].text)

        # 2) Overflowing widen_horizontal at DPR 2.0 (Pillow) and DPR 1.0 (Qt) enforces floor & truncation
        long_text = "좁은 만화 말풍선에서 가로 전환된 아주 긴 대사라서 절대로 다 들어갈 수 없습니다"
        pil_captured = []

        def _spy_pil(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            pil_captured.append(res)
            return res

        widen_pil = RenderedBlock(
            (60, 20, 100, 76), "src", long_text, False, (255, 255, 255), (0, 0, 0),
            widen_horizontal=True, display_bounds=(20, 20, 160, 76),
        )
        with patch("app.renderer.layout_horizontal_text", side_effect=_spy_pil):
            patch_out = build_overlay_patch(
                frame, mask, [widen_pil], FONT_PATH,
                min_font_size=4, max_font_size=24, auto_font_size=True, dpr=2.0,
            )
        self.assertIsNotNone(patch_out)
        self.assertEqual(len(pil_captured), 1)
        self.assertGreaterEqual(pil_captured[0].font_size, 20)
        self.assertTrue(widen_pil.truncated)
        self.assertEqual(widen_pil.translated_text, long_text)
        self.assertEqual(widen_pil.full_translated_text, long_text)
        self.assertTrue(pil_captured[0].lines[-1].text.endswith("…"))
        pil_ink = np.any(patch_out.rgba[:, :, :3] > 0, axis=2)
        pil_outside = pil_ink.copy()
        pil_outside[20:76, 20:160] = False
        self.assertEqual(int(np.count_nonzero(pil_outside)), 0)

        qt_captured.clear()
        widen_overflow_qt = RenderedBlock(
            (40, 20, 60, 48), "src", long_text, False, (255, 255, 255), (0, 0, 0),
            widen_horizontal=True, display_bounds=(20, 20, 90, 48),
        )
        with patch("app.overlay.layout_horizontal_text", side_effect=_spy_qt):
            window.set_text(
                Rect(0, 0, 240, 160), [widen_overflow_qt],
                auto=True, minimum=4, maximum=24, font_path=FONT_PATH, source_frame=frame,
            )
            qt_rendered = window.translated_frame()
        self.assertEqual(len(qt_captured), 1)
        self.assertGreaterEqual(qt_captured[0].font_size, 10)
        self.assertTrue(widen_overflow_qt.truncated)
        self.assertEqual(widen_overflow_qt.translated_text, long_text)
        self.assertEqual(widen_overflow_qt.full_translated_text, long_text)
        self.assertTrue(qt_captured[0].lines[-1].text.endswith("…"))
        qt_ink = np.any(qt_rendered > 0, axis=2)
        qt_outside = qt_ink.copy()
        qt_outside[20:48, 20:90] = False
        self.assertEqual(int(np.count_nonzero(qt_outside)), 0)

    def test_worker_invalidates_and_reprocesses_when_only_dpr_changes(self):
        rect = Rect(0, 0, 100, 100)
        same_frame = np.full((100, 100, 3), 128, dtype=np.uint8)

        # Case 1: DPR changes 1.0 -> 2.0 while the 1.0 job is still running (pending).
        # The 1.0 result must be discarded (never emitted) and reprocessed at 2.0.
        with self.subTest(phase="pending_in_flight"):
            current_dpr = [1.0]
            seen_dprs: list[float] = []
            emitted_dprs: list[float] = []
            invalidated = []
            started_1 = threading.Event()
            release_1 = threading.Event()
            iterations = [0]

            def fake_process(frame, is_cancelled, dpr=1.0):
                seen_dprs.append(dpr)
                if dpr == 1.0:
                    started_1.set()
                    release_1.wait(timeout=2.0)
                return PipelineResult(None, [], {"dpr": dpr}, text_overlay=True)

            with (
                patch("app.worker.TranslationPipeline") as pipeline_cls,
                patch("app.worker.ScreenCapturer") as capturer_cls,
                patch("app.worker.monitor_scale_for_rect", side_effect=lambda _r: current_dpr[0]),
            ):
                pipeline = pipeline_cls.return_value
                pipeline.embedded = None
                pipeline.config = AppConfig(automatic_translation=True, debounce_ms=0, capture_interval_ms=0)
                pipeline.process_frame.side_effect = fake_process
                capturer_cls.return_value.grab.side_effect = lambda _r: same_frame.copy()

                worker = MonitorWorker(AppConfig(automatic_translation=True, debounce_ms=0, capture_interval_ms=0))
                worker.configure_region(rect)
                worker.frame_translated.connect(lambda _r, res, _c, _f: emitted_dprs.append(res.timings_ms["dpr"]))
                worker.frame_invalidated.connect(lambda: invalidated.append(True))

                def after_loop(_timeout):
                    iterations[0] += 1
                    if iterations[0] > 40:
                        release_1.set()
                        worker.stop()
                        return
                    if started_1.is_set() and current_dpr[0] == 1.0:
                        current_dpr[0] = 2.0
                        return
                    if invalidated and not release_1.is_set():
                        release_1.set()
                    if 2.0 in emitted_dprs:
                        worker.stop()

                with patch.object(worker._wake, "wait", side_effect=after_loop):
                    worker.run()

            self.assertEqual(seen_dprs, [1.0, 2.0])
            self.assertEqual(emitted_dprs, [2.0])
            self.assertGreaterEqual(len(invalidated), 1)

        # Case 2: DPR changes 1.0 -> 2.0 after the 1.0 result is already displayed on the same frame.
        # The displayed 1.0 result must be invalidated and reprocessed at 2.0.
        with self.subTest(phase="after_displayed"):
            current_dpr = [1.0]
            seen_dprs = []
            events: list[tuple[str, object]] = []
            iterations = [0]

            def fake_process_fast(frame, is_cancelled, dpr=1.0):
                seen_dprs.append(dpr)
                return PipelineResult(None, [], {"dpr": dpr}, text_overlay=True)

            with (
                patch("app.worker.TranslationPipeline") as pipeline_cls,
                patch("app.worker.ScreenCapturer") as capturer_cls,
                patch("app.worker.monitor_scale_for_rect", side_effect=lambda _r: current_dpr[0]),
            ):
                pipeline = pipeline_cls.return_value
                pipeline.embedded = None
                pipeline.config = AppConfig(automatic_translation=True, debounce_ms=0, capture_interval_ms=0)
                pipeline.process_frame.side_effect = fake_process_fast
                capturer_cls.return_value.grab.side_effect = lambda _r: same_frame.copy()

                worker = MonitorWorker(AppConfig(automatic_translation=True, debounce_ms=0, capture_interval_ms=0))
                worker.configure_region(rect)

                def on_translated(_r, res, _c, _f):
                    dpr = res.timings_ms["dpr"]
                    events.append(("translated", dpr))
                    if dpr == 1.0:
                        current_dpr[0] = 2.0

                worker.frame_translated.connect(on_translated)
                worker.frame_invalidated.connect(lambda: events.append(("invalidated", None)))
                worker.rect_updated.connect(lambda r: events.append(("rect", r)))

                def after_loop(_timeout):
                    iterations[0] += 1
                    if iterations[0] > 40 or ("translated", 2.0) in events:
                        worker.stop()

                with patch.object(worker._wake, "wait", side_effect=after_loop):
                    worker.run()

            self.assertEqual(seen_dprs, [1.0, 2.0])
            idx_first = events.index(("translated", 1.0))
            idx_inv = events.index(("invalidated", None), idx_first + 1)
            idx_second = events.index(("translated", 2.0), idx_inv + 1)
            self.assertLess(idx_first, idx_inv)
            self.assertLess(idx_inv, idx_second)

    def test_qt_wrap_text_anywhere_handles_surrogate_pairs_at_line_boundary(self):
        font = QFont(self.qt_font)
        font.setPixelSize(16)
        option = QTextOption()
        option.setWrapMode(QTextOption.WrapMode.WrapAnywhere)

        def find_width_for_u16_split(text: str, expected_first_u16_len: int) -> int:
            for width in range(200, 0, -1):
                layout = QTextLayout(text, font)
                layout.setTextOption(option)
                layout.beginLayout()
                line = layout.createLine()
                if line.isValid():
                    line.setLineWidth(width)
                    first_len = line.textLength()
                else:
                    first_len = 0
                layout.endLayout()
                if first_len == expected_first_u16_len:
                    return width
            self.fail(f"Could not find wrap width producing UTF-16 length {expected_first_u16_len} for {text!r}")

        # Emoji surrogate pair at line boundary: "가😀" (UTF-16 len 3) / "나다" (UTF-16 len 2)
        emoji_text = "가😀나다"
        emoji_width = find_width_for_u16_split(emoji_text, 3)
        self.assertEqual(_qt_wrap_text_anywhere(font, emoji_text, emoji_width), ["가😀", "나다"])

        # CJK Extension B surrogate pair (U+20000) at line boundary: "가𠀀" (UTF-16 len 3) / "나다"
        ext_hanja_text = "가𠀀나다"
        ext_width = find_width_for_u16_split(ext_hanja_text, 3)
        self.assertEqual(_qt_wrap_text_anywhere(font, ext_hanja_text, ext_width), ["가𠀀", "나다"])

        # Consecutive surrogate pairs before boundary: "😀😀" (UTF-16 len 4) / "나다"
        double_emoji_text = "😀😀나다"
        double_width = find_width_for_u16_split(double_emoji_text, 4)
        self.assertEqual(_qt_wrap_text_anywhere(font, double_emoji_text, double_width), ["😀😀", "나다"])

        # End-to-end through TranslationOverlayWindow horizontal layout
        frame = np.zeros((100, 140, 3), dtype=np.uint8)
        real_layout = layout_horizontal_text
        captured = []

        def _spy(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            captured.append(res)
            return res

        block = RenderedBlock(
            (10, 10, 10 + emoji_width, 80), "src", emoji_text, False,
            (255, 255, 255), (0, 0, 0),
        )
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        with patch("app.overlay.layout_horizontal_text", side_effect=_spy):
            window.set_text(
                Rect(0, 0, 140, 100), [block],
                auto=False, minimum=16, maximum=16, font_path=FONT_PATH, source_frame=frame,
            )
            window.translated_frame()
        self.assertEqual(len(captured), 1)
        self.assertEqual([ln.text for ln in captured[0].lines], ["가😀", "나다"])

    def test_qt_horizontal_preserves_blank_paragraph_lines(self):
        font = QFont(self.qt_font)
        font.setPixelSize(16)
        self.assertEqual(_qt_wrap_text_anywhere(font, "첫 줄\n\n끝 줄", 200), ["첫 줄", "", "끝 줄"])
        self.assertEqual(_qt_wrap_text_anywhere(font, "첫 줄\n\n\n끝 줄", 200), ["첫 줄", "", "", "끝 줄"])
        self.assertEqual(_qt_wrap_text_anywhere(font, "첫 줄\n   \n끝 줄", 200), ["첫 줄", "", "끝 줄"])

        box = (10, 10, 210, 130)
        frame = np.zeros((140, 220, 3), dtype=np.uint8)
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)

        real_layout = layout_horizontal_text
        captured = []

        def _spy(*args, **kwargs):
            res = real_layout(*args, **kwargs)
            captured.append(res)
            return res

        with patch("app.overlay.layout_horizontal_text", side_effect=_spy):
            window.set_text(
                Rect(0, 0, 220, 140),
                [RenderedBlock(box, "src", "첫 줄\n끝 줄", False, (255, 255, 255), (0, 0, 0))],
                auto=False, minimum=16, maximum=16, font_path=FONT_PATH, source_frame=frame,
            )
            tight_img = window.translated_frame()

            window.set_text(
                Rect(0, 0, 220, 140),
                [RenderedBlock(box, "src", "첫 줄\n\n끝 줄", False, (255, 255, 255), (0, 0, 0))],
                auto=False, minimum=16, maximum=16, font_path=FONT_PATH, source_frame=frame,
            )
            spaced_img = window.translated_frame()

        self.assertEqual(len(captured), 2)
        self.assertEqual([ln.text for ln in captured[0].lines], ["첫 줄", "끝 줄"])
        self.assertEqual([ln.text for ln in captured[1].lines], ["첫 줄", "", "끝 줄"])

        tight_bands = _row_ink_bands(np.any(tight_img > 0, axis=2))
        spaced_bands = _row_ink_bands(np.any(spaced_img > 0, axis=2))
        self.assertEqual(len(tight_bands), 2)
        self.assertEqual(len(spaced_bands), 2)
        tight_gap = tight_bands[1][0] - tight_bands[0][1]
        spaced_gap = spaced_bands[1][0] - spaced_bands[0][1]
        self.assertGreaterEqual(spaced_gap - tight_gap, 14)


if __name__ == "__main__":
    unittest.main()
