import inspect
import tempfile
import threading
import unittest
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import QRect
from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics, QPainter, QRawFont
from PySide6.QtWidgets import QApplication

from app.capture import Rect
from app.config import AppConfig
from app.ocr.common import DetectedBlock
from app.ocr.filtering import FrameOCRFilter
from app.overlay import TranslationOverlayWindow, _qt_ink_box, _qt_line_width
from app.languages import AUTO_DETECTION_MODE
from app.pipeline import COMIC_VERTICAL_MODE, DOCUMENT_MODE, PipelineResult, TranslationPipeline
from app.worker import MonitorWorker
from app.renderer import (
    MIN_LOGICAL_FONT_SIZE,
    RenderedBlock,
    SourceLayout,
    SourceRow,
    _display_text,
    _find_vertical_fit,
    _fit_text_layout,
    _fit_vertical_at_size,
    _horizontal_ink_box,
    _ink_box,
    _resolve_font_path,
    _vertical_columns,
    _vertical_measurements,
    _wrap_text_measured,
    _wrap_text_verified,
    build_overlay_patch,
    can_skip_outline,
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
        measure_line=lambda sz, s, st: _horizontal_ink_box(get_font(sz), s, st),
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
            cfg_path = Path(tmp) / "config.json"
            AppConfig(
                min_font_size=2,
                max_font_size=3,
                user_presets={
                    "small": {"min_font_size": 2, "max_font_size": 8},
                    "normal": {"min_font_size": 14, "max_font_size": 40},
                    "partial": {"max_font_size": 4},
                },
            ).save(cfg_path)
            loaded = AppConfig.load(cfg_path)
            self.assertEqual((loaded.min_font_size, loaded.max_font_size), (6, 6))
            self.assertEqual(loaded.user_presets, {
                "small": {"min_font_size": 6, "max_font_size": 8},
                "normal": {"min_font_size": 14, "max_font_size": 40},
                "partial": {"max_font_size": 6},
            })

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
                    self.assertGreaterEqual(layout.font_size, 10 if auto or widen else 6)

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

    def test_masked_fast_alignment_uses_rows_only_for_text_overlay(self):
        config = AppConfig(embedded_local=False)
        pipeline = TranslationPipeline(config, translation_factory=lambda _: (Mock(), None))
        self.addCleanup(pipeline.close)
        for centered in (False, True):
            mask = np.zeros((60, 240), np.uint8)
            lines = []
            for y, width in ((5, 200), (25, 120)):
                x = (240 - width) // 2 if centered else 20
                split = x + width * 7 // 10
                for a, b in ((x, split), (split + 10, x + width)):
                    lines.append(_quad(a, y, b, y + 14))
                    mask[y + 2:y + 12, a:b] = 255
            box = (20, 5, 220, 39)
            block = DetectedBlock(box, lines, False, (0, 0, 0), (255, 255, 255), "sample")
            for fast in (True, False):
                config.fast_text_overlay = fast
                rendered = pipeline._rendered_block(block, "sample", custom_color=None,
                                                    source_mask=mask, comic_mode=False)
                self.assertEqual(rendered.match_source_width, fast)
                if fast:
                    self.assertEqual(rendered.source_layout.left_aligned, not centered)
                else:
                    self.assertEqual(rendered.source_layout, measure_source_layout(mask, box, lines, False, True))
                    self.assertFalse(rendered.source_layout.left_aligned)

    def test_masked_fast_width_fits_without_changing_image_size(self):
        mask = np.zeros((40, 500), np.uint8)
        mask[2:12, :475] = mask[16:26, :475] = 255
        box = (0, 0, 490, 28)
        lines = [_quad(0, y, 475, y + 14) for y in (0, 14)]
        source = measure_source_layout(mask, box, lines, False, True, align_rows=True)
        # Fixed measurements keep this regression independent of installed fonts.
        def width(size, text):
            return (374 + 36 * (size - 10)) * len(text) / 68

        for reference, expected in (("", 10), ("x" * 136, 12)):
            result = layout_horizontal_text(
                "x" * 68, box, auto=True, min_size=10, max_size=24,
                source=source, width_reference=reference, widen_horizontal=False,
                horizontal_alignment="left", fallback_start_size=14,
                stroke_for_size=lambda size: 0, measure_ink_height=lambda size, text: size,
                measure_advance=width,
                measure_line=lambda size, text, stroke: (0, 0, round(width(size, text)), size),
            )
            self.assertEqual(result.font_size, expected)
            self.assertFalse(result.truncated)

    def test_restored_outline_checks_entire_display_and_draws_measured_stroke(self):
        white = (255,) * 3
        blue = (20, 103, 192)
        frame = np.full((50, 160, 3), 255, np.uint8)
        for case in ("flat", "edge", "picture", "pattern", "gradient", "custom", "low", "overflow"):
            with self.subTest(case=case):
                frame.fill(255)
                if case == "edge":
                    frame[10:40, 149] = 0
                elif case == "picture":
                    frame[20:23, 20:23] = 0
                elif case == "pattern":
                    frame[:, ::2] = 110
                elif case == "gradient":
                    frame[:] = np.arange(160)[None, :, None]
                block = RenderedBlock(
                    (60, 10, 90, 40), "src", "긴 글입니다 " * 100, False,
                    (180,) * 3 if case == "low" else blue, white, preserve_color=True,
                    custom_color=blue if case == "custom" else None,
                    widen_horizontal=True, display_bounds=(10, 10, 150, 40),
                )
                expected = int(case != "flat")
                with (patch("app.renderer._horizontal_ink_box", wraps=_horizontal_ink_box) as measured,
                      patch.object(ImageDraw.ImageDraw, "text", autospec=True) as drawn):
                    build_overlay_patch(frame, None, [block], FONT_PATH, max_font_size=10,
                                        allow_overflow=case == "overflow")
                self.assertTrue(block.truncated)
                self.assertEqual({c.args[2] for c in measured.call_args_list}, {expected})
                self.assertEqual({c.kwargs["stroke_width"] for c in drawn.call_args_list}, {expected})
                self.assertTrue(drawn.call_args.args[2].endswith("…"))
        for width in (0, 3):
            self.assertFalse(can_skip_outline(blue, restored=frame[:3, :width]))
        self.assertTrue(can_skip_outline((135,) * 3, background=white))
        self.assertFalse(can_skip_outline((136,) * 3, background=white))

    def test_restored_bgr_contrast_boundary(self):
        # BGR gray is 120 (119 with channels reversed).
        restored = np.full((4, 4, 3), (116, 119, 123), np.uint8)
        self.assertTrue(can_skip_outline((0,) * 3, restored=restored))
        self.assertFalse(can_skip_outline((0,) * 3, restored=restored[:, :, ::-1].copy()))

    def test_outline_decision_includes_regular_overflow_only(self):
        frame = np.full((120, 250, 3), 255, np.uint8)
        for mode in ("vertical", "overflow", "expanded"):
            block = RenderedBlock((10, 10, 80, 60), "src", "가나다", mode == "vertical",
                                  (20, 103, 192), (255,) * 3, preserve_color=True)
            with patch("app.renderer.can_skip_outline") as decision:
                build_overlay_patch(frame, None, [block], FONT_PATH,
                                    allow_overflow=mode == "overflow",
                                    expanded_indices=(0,) if mode == "expanded" else ())
                if mode == "overflow":
                    decision.assert_called_once()
                else:
                    decision.assert_not_called()

    def test_fast_preserved_color_uses_painted_bounds_and_source_pitch(self):
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        frame = np.full((60, 500, 3), 255, np.uint8)
        blue = (20, 103, 192)
        for count, case in ((1, "flat"), (2, "flat"), (3, "flat"),
                            (1, "wide"), (1, "custom"), (1, "low"),
                            (2, "custom"), (3, "custom"), (1, "overflow")):
            with self.subTest(count=count, case=case):
                mask = np.zeros(frame.shape[:2], np.uint8)
                rows = []
                for y in range(0, 14 * count, 14):
                    mask[y + 2:y + 12, :475] = 255
                    rows.append(_quad(0, y, 475, y + 14))
                box = (0, 0, 475, 14 * count)
                source = measure_source_layout(mask, box, rows, False, True, align_rows=True)
                block = RenderedBlock(
                    box, "x" * (50 * count), "\n".join(["가나다 ag"] * count), False,
                    (180,) * 3 if case == "low" else blue, (255,) * 3,
                    source_layout=source, match_source_width=True, preserve_color=True,
                    custom_color=blue if case == "custom" else None, horizontal_alignment="left",
                    widen_horizontal=case == "overflow",
                    display_bounds=(0, 0, 500, 14) if case == "wide" else None,
                )
                results = []

                def capture(*args, **kwargs):
                    results.append(layout_horizontal_text(*args, **kwargs))
                    return results[-1]

                original_draw = QPainter.drawText
                draws = []

                def record_draw(painter, *args):
                    draws.append(args[:2])
                    return original_draw(painter, *args)

                with (patch("app.overlay.layout_horizontal_text", capture),
                      patch.object(QPainter, "drawText", record_draw)):
                    window.set_text(Rect(0, 0, 500, 60), [block], auto=True, minimum=10,
                                    maximum=24, font_path=FONT_PATH, source_frame=frame,
                                    allow_overflow=case == "overflow")
                    window.translated_frame()
                layout = results[-1]
                self.assertEqual(layout.stroke, int(case != "flat"))
                self.assertEqual(len(draws), sum(len(r.lines) * (1 + 4 * r.stroke) for r in results))
                if case == "flat":
                    self.assertEqual(layout.font_size, 12)
                if case in ("flat", "custom"):
                    self.assertFalse(layout.truncated)
                    self.assertEqual(len(layout.lines), count)
                    bottom = 0
                    for line in layout.lines:
                        self.assertGreaterEqual(line.x, 0)
                        self.assertLessEqual(line.x + line.ink_box[2] - line.ink_box[0], box[2])
                        self.assertLessEqual(line.x, 1)
                        self.assertGreaterEqual(line.y, bottom)
                        bottom = line.y + line.ink_box[3] - line.ink_box[1]
                    self.assertLessEqual(bottom, box[3])

    def test_similar_masked_rows_keep_qt_size(self):
        def metrics(size):
            font = QFont(self.qt_font)
            font.setPixelSize(size)
            return QFontMetrics(font)

        def ink_height(size, text):
            bounds = _qt_ink_box(metrics(size), text, 0)
            return bounds[3] - bounds[1]

        for screen in range(36):
            mask = np.zeros((60, 500), np.uint8)
            sizes = []
            for index in range(4):
                y = 14 * index
                width = 475 + (screen + index) % 5 - 2
                mask[y + 2:y + 12, :width] = 255
                box = (0, y, width, y + 14)
                source = measure_source_layout(mask, box, [_quad(*box)], False, True, align_rows=True)
                text = ("0123456789 " * 5) + f"{screen:02}{index:02}456789 ag"
                layout = layout_horizontal_text(
                    text, box, auto=True, min_size=10, max_size=24,
                    source=source, width_reference=text, widen_horizontal=False,
                    horizontal_alignment="left", fallback_start_size=14,
                    stroke_for_size=lambda size: 0, measure_ink_height=ink_height,
                    measure_advance=lambda size, line: _qt_line_width(metrics(size), line),
                    measure_line=lambda size, line, stroke: _qt_ink_box(metrics(size), line, stroke),
                )
                sizes.append(layout.font_size)
            self.assertEqual(sizes, [12] * 4)

        # Exercise actual enlargement with both one and multiple source rows.
        for count, padding, pitch in ((1, 0, 14), (1, 2, 14), (2, 1, 14), (3, 2, 28)):
            mask = np.zeros((100, 500), np.uint8)
            lines = []
            for row in range(count):
                y = 2 + row * pitch
                mask[y:y + 10, :475] = 255
                lines.append(_quad(0, y - padding, 475 + padding, y + 10 + padding))
            box = (0, 0, 490, y + 12)
            source = measure_source_layout(mask, box, lines, False, True, align_rows=True)
            sizes = []
            for reference in ("", "x" * (50 * count)):
                layout = layout_horizontal_text(
                    "\uac00\ub098\ub2e4 " * (8 * count), box, auto=True, min_size=10, max_size=24,
                    source=source, width_reference=reference, widen_horizontal=False,
                    horizontal_alignment="left", fallback_start_size=14,
                    stroke_for_size=lambda size: 0, measure_ink_height=ink_height,
                    measure_advance=lambda size, line: _qt_line_width(metrics(size), line),
                    measure_line=lambda size, line, stroke: _qt_ink_box(metrics(size), line, stroke),
                )
                sizes.append(layout.font_size)
            self.assertLess(sizes[0], sizes[1])
            self.assertEqual(sizes[1], 12)

    def test_frame_source_mask_by_overlay_and_resolved_mode(self):
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        mask[24:36, 25:115] = 255
        mask[0, 0] = 255
        box = (20, 20, 120, 40)
        block = DetectedBlock(box, [_quad(*box)], False, (0, 0, 0), (255, 255, 255), "hello")
        config = AppConfig(embedded_local=False, fast_text_overlay=True)
        pipeline = TranslationPipeline(config, translation_factory=lambda _: (Mock(), None))
        self.addCleanup(pipeline.close)
        pipeline.inpainter = Mock()
        pipeline.inpainter.inpaint.side_effect = lambda image, m, **kw: (image, m)

        def render_block(mode, document, source_mask, fast=True):
            config.detection_mode = mode
            config.fast_text_overlay = fast
            recognize = "_recognize_screen" if document else "_recognize_comic"
            with (
                patch("app.pipeline.choose_document_mode", return_value=Mock(document=document)),
                patch.object(pipeline, "ensure_loaded"),
                patch.object(pipeline, recognize, return_value=(source_mask, [block], FrameOCRFilter([block]))),
                patch.object(pipeline, "_translate", return_value=(["world"], 0.0)),
                patch("app.pipeline.build_overlay_patch") as build,
            ):
                result = pipeline.process_frame(frame)
                self.assertEqual(result.text_overlay, fast)
                if not fast:
                    expected = mask.copy()
                    expected[0, 0] = 0
                    np.testing.assert_array_equal(build.call_args.kwargs["text_mask"], expected)
                return result.blocks[0]

        def run(mode, document, source_mask, fast=True):
            return render_block(mode, document, source_mask, fast).source_layout

        measured = run(DOCUMENT_MODE, True, mask)
        self.assertEqual(measured.rows[0].median_ink_height, 12)
        self.assertEqual(measured.bounds, (25, 24, 115, 36))
        self.assertEqual(run(AUTO_DETECTION_MODE, True, mask), measured)
        self.assertEqual(run(DOCUMENT_MODE, True, mask, fast=False), measured)
        for mode, document, candidate in (
            (DOCUMENT_MODE, True, None),
            (DOCUMENT_MODE, True, mask[:-1]),
            (COMIC_VERTICAL_MODE, False, mask),
            (AUTO_DETECTION_MODE, False, mask),
        ):
            with self.subTest(mode=mode, missing=candidate is None):
                expected = measure_source_layout(None, box, block.lines, False, prefer_left=document)
                self.assertEqual(run(mode, document, candidate), expected)

        frame = np.zeros((160, 80, 3), dtype=np.uint8)
        mask = mask.T.copy()
        box = (20, 20, 40, 120)
        block = DetectedBlock(box, [_quad(*box)], True, (0, 0, 0), (255, 255, 255), "hello")
        config.force_horizontal_translation = True
        measured = run(DOCUMENT_MODE, True, mask)
        self.assertEqual(measured.glyph_size, 12)
        self.assertEqual(measured, run(DOCUMENT_MODE, True, mask, fast=False))

        config.force_horizontal_translation = False
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)

        def vertical_frame(source_mask):
            rendered = render_block(DOCUMENT_MODE, True, source_mask)
            self.assertTrue(rendered.vertical)
            window.set_text(
                Rect(0, 0, 80, 160), [rendered], auto=True, minimum=10, maximum=24,
                font_path=FONT_PATH, source_frame=frame,
            )
            return window.translated_frame().copy()

        masked = vertical_frame(mask)
        self.assertTrue(masked.any())
        np.testing.assert_array_equal(masked, vertical_frame(None))

    def test_qt_horizontal_preserves_a_word_in_a_box_with_room(self):
        text = "안녕 가나다라"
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
        self.assertEqual(qt_lines, ["안녕", "가나다라"])
        self.assertEqual(qt_captured[0].font_size, 11)

    def test_wrap_preserves_graphemes_blank_lines_and_automatic_punctuation(self):
        self.assertEqual(_wrap_text_measured("가👩‍💻나\r\n\r\n다\n", len, 3),
                         ["가", "👩‍💻", "나", "", "다"])
        self.assertEqual(_wrap_text_measured("가나(다라)마", len, 3), ["가나", "(다", "라)마"])
        self.assertEqual(_wrap_text_measured("가나\n)다", len, 2), ["가나", ")다"])
        self.assertEqual(_wrap_text_measured("(가)", len, 1), ["(", "가", ")"])

    def test_narrow_wrap_keeps_word_boundaries_at_two_characters(self):
        self.assertEqual(
            _wrap_text_measured("내 남닝에서 남방군과", len, 2),
            ["내", "남닝", "에서", "남방", "군과"],
        )

    def test_nonmonotonic_width_does_not_enter_exact_pass_without_a_protected_path(self):
        def measure(value):
            return {"ab": 8, "abcd": 4}.get(value, len(value))

        lines = _wrap_text_measured("abcd ef", measure, 4)
        self.assertEqual("".join("".join(lines).split()), "abcdef")

    def test_narrow_wrap_keeps_a_number_with_its_word(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                self.assertEqual(
                    _wrap_text_measured("계속 걸어 50명까지 줄어", len, 4, compact=compact),
                    ["계속", "걸어", "50명까", "지 줄어"],
                )

    def test_narrow_wrap_starts_a_long_word_on_its_own_line(self):
        self.assertEqual(
            _wrap_text_measured("20세기 동남아시아에서는 영국령", len, 5),
            ["20세기", "동남아시아", "에서는", "영국령"],
        )

    def test_vertical_columns_keep_words_and_use_the_same_columns_for_ellipsis(self):
        self.assertEqual(_vertical_columns("생각이 정리된것같아", 6, 2),
                         [list("생각이"), list("정리된것같아")])
        self.assertEqual(_vertical_columns("생각이 정리된것같아", 6, 1, truncate=True),
                         [list("생각이…")])
        self.assertEqual(_vertical_columns("가\n\n나", 4, 3), [["가"], [], ["나"]])
        self.assertEqual(_vertical_columns(" \n안녕\n ", 2, 1), [["안", "녕"]])

    def test_vertical_search_matches_descending_exact_fit(self):
        from functools import lru_cache

        @lru_cache(maxsize=None)
        def get_font(size):
            return ImageFont.truetype(FONT_PATH, size)

        measurements = _vertical_measurements(get_font)
        for value in ("…", "abc def ghi", "사과・포도와 자두", "これは文章です。　次の列", "e\u0301 A\r\n15kg"):
            for bounds in ((0, 0, 8, 25), (0, 0, 35, 71), (0, 0, 90, 200)):
                for source_size in (None, 17):
                    with self.subTest(value=value, bounds=bounds, source_size=source_size):
                        expected = None
                        for size in range(64, 9, -1):
                            expected = _fit_vertical_at_size(
                                value, FONT_PATH, size, bounds, source_size, 10,
                                allow_split=size == 10, measurements=measurements,
                            )
                            if expected is not None:
                                break
                        result = _find_vertical_fit(value, FONT_PATH, bounds, 10, 64, source_size, measurements)
                        self.assertEqual(result, expected)

    def test_full_vertical_manga_page_builds_within_budget(self):
        phrases = (
            "잠깐만 기다려. 저 모퉁이를 돌면 우리가 찾던 가게가 보일 거야.",
            "책상 위에 놓인 오래된 사진에서 낯익은 얼굴을 발견하고 걸음을 멈췄다.",
            "정말 그 이야기를 믿는 거야? 그럼 나도 처음부터 다시 들려줄게.",
            "바람이 잦아들자 창가에 앉아 있던 고양이가 불쑥 고개를 내밀었다.",
            "서둘러 출발하면 막차를 탈 수 있어. 짐은 내일 아침에 가지러 오자.",
        )
        frame = np.zeros((1330, 900, 3), dtype=np.uint8)
        blocks = []
        for i in range(35):
            x, y = i % 5 * 180 + 12, i // 5 * 190 + 8
            phrase = phrases[i % len(phrases)]
            value = (f"{i + 1} {phrase} " * 2)[:40]
            blocks.append(RenderedBlock(
                (x, y, x + 55 + 10 * (i % 5), y + 140 + i % 3 * 10),
                "src", value, True, (0, 0, 0), (255, 255, 255),
            ))
        self.assertEqual(sum(len(block.translated_text) for block in blocks), 1400)
        elapsed = []
        for _ in range(3):
            start = perf_counter()
            result = build_overlay_patch(frame, None, blocks, FONT_PATH)
            elapsed.append(perf_counter() - start)
            self.assertIsNotNone(result)
        duration = max(elapsed)
        print(f"Vertical manga overlay (slowest of three): {duration * 1000:.1f} ms")
        self.assertLess(duration, 1.2)

    def test_empty_vertical_fit_returns_none(self):
        self.assertIsNone(_fit_vertical_at_size(" \n ", FONT_PATH, 10, (0, 0, 20, 30), None, 10))

    def test_cjk_paragraphs_keep_the_largest_size_and_avoid_leading_punctuation(self):
        common = dict(
            auto=False, min_size=10, max_size=13, source=None, widen_horizontal=False,
            horizontal_alignment="center", fallback_start_size=13,
            stroke_for_size=lambda _size: 1, measure_ink_height=lambda _size, _text: 5,
            measure_advance=lambda size, text: size * len(text),
            measure_line=lambda size, text, stroke: (0, 0, size * len(text) + 2 * stroke, 5),
        )
        for value in ("これはとても長い日本語の文章です", "这是一个很长的中文段落，测试换行。"):
            with self.subTest(value=value):
                lines = _wrap_text_measured(value, lambda line: len(line) * 10, 80,
                                            require_whole_words=True)
                self.assertEqual("".join(lines), value)
                self.assertFalse(any(line.startswith(("，", "。")) for line in lines))
                fitted = layout_horizontal_text(value, (0, 0, 106, 40), **common)
                self.assertEqual(fitted.font_size, 13)
                self.assertFalse(fitted.truncated)
                self.assertEqual("".join(line.text for line in fitted.lines), value)
                columns = _vertical_columns(value, 8, 3, require_whole_words=True, floor_rows=10)
                self.assertEqual("".join("".join(column) for column in columns), value)

    def test_overwide_grapheme_at_floor_stops_before_later_lines(self):
        def measure(_size, value, _stroke):
            return (0, 0, 90 if "👩‍💻" in value else 5 * len(value), 5)

        layout = layout_horizontal_text(
            "앞줄\n👩‍💻\n끝줄", (0, 0, 20, 40), auto=False, min_size=10, max_size=10,
            source=None, widen_horizontal=False, horizontal_alignment="center",
            fallback_start_size=10, stroke_for_size=lambda _size: 0,
            measure_ink_height=lambda _size, _text: 5,
            measure_advance=lambda _size, text: len(text), measure_line=measure,
        )
        self.assertTrue(layout.truncated)
        self.assertEqual([line.text for line in layout.lines], ["앞줄", "…"])

    def test_shared_horizontal_boundaries_and_compact_fallback_at_the_selected_size(self):
        common = dict(
            auto=False, min_size=10, max_size=10, source=None, widen_horizontal=False,
            horizontal_alignment="center", fallback_start_size=10,
            stroke_for_size=lambda _size: 0, measure_ink_height=lambda _size, _text: 5,
            measure_advance=lambda _size, text: len(text),
            measure_line=lambda _size, text, _stroke: (0, 0, len(text), 5),
        )
        wide = layout_horizontal_text("가나 다라마바 사아", (0, 0, 5, 30), **common)
        self.assertEqual([line.text for line in wide.lines], ["가나", "다라마바", "사아"])
        tight = layout_horizontal_text("가나 다라마바 사아", (0, 0, 5, 12), **common)
        self.assertFalse(tight.truncated)
        self.assertEqual(tight.font_size, 10)
        self.assertEqual([line.text for line in tight.lines], ["가나 다라", "마바 사아"])


    def test_horizontal_size_search_preserves_words_before_floor_fallback(self):
        common = dict(
            auto=False, min_size=10, max_size=13, source=None, widen_horizontal=False,
            horizontal_alignment="center", fallback_start_size=13,
            stroke_for_size=lambda _size: 0, measure_ink_height=lambda _size, _text: 5,
            measure_advance=lambda size, text: size * len(text),
            measure_line=lambda size, text, _stroke: (0, 0, size * len(text), 5),
        )
        value = "abc def ghi"
        preferred = layout_horizontal_text(value, (0, 0, 77, 12), **common)
        self.assertEqual(preferred.font_size, 11)
        self.assertEqual([line.text for line in preferred.lines], ["abc def", "ghi"])
        self.assertFalse(preferred.truncated)

        fallback = layout_horizontal_text(value, (0, 0, 60, 12), **common)
        self.assertEqual(fallback.font_size, 10)
        self.assertFalse(fallback.truncated)
        self.assertEqual("".join("".join(line.text.split()) for line in fallback.lines), "abcdefghi")

    def test_area_probe_matches_descending_search_with_nonmonotone_fit(self):
        common = dict(
            auto=False, min_size=2, max_size=20, min_floor=2, source=None,
            widen_horizontal=True, horizontal_alignment="center", fallback_start_size=20,
            stroke_for_size=lambda _size: 0, measure_ink_height=lambda _size, _text: 5,
            measure_advance=lambda size, text: size * len(text),
            measure_line=lambda size, text, _stroke: (
                0, 0, size * len(text), 5 if size in (8, 16) else 30
            ),
        )
        box = (0, 0, 112, 12)
        for value in ("abc def ghi", "사과 포도 자두", "これは文章です"):
            with self.subTest(value=value):
                with patch("app.renderer._estimate_horizontal_size", return_value=8):
                    probed = layout_horizontal_text(value, box, **common)
                with patch("app.renderer._estimate_horizontal_size", return_value=20):
                    linear = layout_horizontal_text(value, box, **common)
                self.assertEqual(probed, linear)
                self.assertEqual(probed.font_size, 16)

    def test_ten_widened_card_blocks_build_within_budget(self):
        prefix = "공격 카드를 사용할 때마다 피해를 한 점 얻고 덱에서 카드 한 장을 뽑습니다. 이번 턴에 사용한 카드는"
        endings = (
            " 손으로 돌아오며, 턴이 끝날 때까지 비용이 한 점 감소합니다.",
            " 버린 카드 더미에 놓고, 다음 공격에 방어력을 추가합니다.",
            " 다시 섞은 뒤 덱의 위에 놓고, 카드를 한 장 더 뽑습니다.",
            " 모두 버리며, 버린 카드마다 다음 공격의 피해가 증가합니다.",
            " 소멸하며, 이번 전투에서 사용할 수 있는 카드가 한 장 늘어납니다.",
            " 이 턴에 다시 쓸 수 있고, 다음 턴까지 방어력이 유지됩니다.",
            " 보존하고, 손에 남아 있는 카드의 비용을 한 점 낮춥니다.",
            " 덱의 맨 아래에 놓고, 다음 턴 시작 시 에너지를 얻습니다.",
            " 다음 턴에 돌아오고, 돌아온 카드 수만큼 적에게 피해를 줍니다.",
            " 복제하여 버린 카드 더미에 넣고, 방어 카드를 한 장 뽑습니다.",
        )
        frame = np.zeros((300, 700, 3), dtype=np.uint8)
        blocks = []
        for i, ending in enumerate(endings):
            x, y = i % 5 * 140 + 4, i // 5 * 120 + 4
            blocks.append(RenderedBlock((x, y, x + 120, y + 36), "src", prefix + ending, False,
                                        (0, 0, 0), (255, 255, 255), widen_horizontal=True))
        for expanded in ((), tuple(range(len(blocks)))):
            with self.subTest(expanded=bool(expanded)):
                elapsed = []
                for _ in range(3):
                    start = perf_counter()
                    result = build_overlay_patch(
                        frame, None, blocks, FONT_PATH, min_font_size=2, max_font_size=20,
                        auto_font_size=False, expanded_indices=expanded,
                    )
                    elapsed.append(perf_counter() - start)
                    self.assertIsNotNone(result)
                duration = median(elapsed)
                print(f"Card overlay ({'expanded' if expanded else 'folded'}): {duration * 1000:.1f} ms")
                self.assertLess(duration, 0.4)

    def test_long_single_block_builds_within_budget(self):
        phrase = "Animation direction, background art, and production credits. "
        value = (phrase * 60)[:3000]
        frame = np.zeros((270, 480, 3), dtype=np.uint8)
        block = RenderedBlock((0, 0, 480, 270), "src", value, False,
                              (0, 0, 0), (255, 255, 255))
        start = perf_counter()
        result = build_overlay_patch(
            frame, None, [block], FONT_PATH, min_font_size=2, max_font_size=20,
            auto_font_size=False,
        )
        duration = perf_counter() - start
        print(f"3,000-character overlay: {duration * 1000:.1f} ms")
        self.assertIsNotNone(result)
        self.assertEqual(block.full_translated_text, value)
        self.assertLess(duration, 1.5)

    def test_long_floor_overflow_measures_only_visible_lines(self):
        value = ("WIDE CREDITS " * 250)[:3000]
        measured_sizes = []

        def line_box(size, line, stroke):
            measured_sizes.append(size)
            return 0, 0, size * len(line), size

        layout = layout_horizontal_text(
            value, (0, 0, 480, 270), auto=False, min_size=10, max_size=40,
            source=None, widen_horizontal=False, horizontal_alignment="center",
            fallback_start_size=40, stroke_for_size=lambda _: 0,
            measure_ink_height=lambda size, _: size,
            measure_advance=lambda size, line: size * len(line),
            measure_unit_advance=lambda size, unit: size,
            measure_line=line_box,
        )
        self.assertTrue(layout.truncated)
        self.assertEqual(layout.font_size, 10)
        self.assertTrue(layout.lines[-1].text.endswith("…"))
        self.assertEqual(set(measured_sizes), {10})
        self.assertLess(len(measured_sizes), 40)

    def test_long_expanded_wrap_repairs_kerning_overflow_without_remeasuring_every_candidate(self):
        value = "AV direction and credits " * 30
        measured = []

        def width(line):
            measured.append(line)
            return len(line) * 2

        lines = _wrap_text_verified(value, width, 80, lambda _: 1.9)
        self.assertTrue(all(len(line) * 2 <= 80 for line in lines))
        self.assertEqual("".join("".join(lines).split()), "".join(value.split()))
        self.assertLess(len(measured), 200)

    def test_horizontal_size_search_rejects_oversized_words_above_floor(self):
        common = dict(
            auto=False, min_size=10, max_size=13, source=None, widen_horizontal=True,
            min_floor=10, horizontal_alignment="center", fallback_start_size=13,
            stroke_for_size=lambda size: size // 9,
            measure_ink_height=lambda _size, _text: 5,
            measure_advance=lambda size, text: size * len(text),
            measure_line=lambda size, text, stroke: (0, 0, size * len(text) + 2 * stroke, 5),
        )
        draw = ImageDraw.Draw(Image.new("L", (1, 1)))

        for word in ("잠수부대는", "(가 나 다)", "1234명"):
            value = f"{word} 해당"
            for width in (len(word) * 11 + 2, len(word) * 10 + 1):
                with self.subTest(word=word, width=width):
                    layout = layout_horizontal_text(value, (0, 0, width, 40), **common)
                    with (
                        patch("app.renderer._horizontal_ink_box", side_effect=lambda font, line, stroke:
                              (0, 0, font.size * len(line) + 2 * stroke, 5)),
                        patch("app.renderer._pillow_line_width", side_effect=lambda font, line:
                              font.size * len(line)),
                    ):
                        font, lines, _, _ = _fit_text_layout(draw, value, FONT_PATH, width, 40, 10, 13, None)
                    self.assertFalse(layout.truncated)
                    self.assertEqual(layout.font_size, font.size)
                    self.assertEqual([line.text for line in layout.lines], lines)
                    if width == len(word) * 11 + 2:
                        self.assertEqual((font.size, lines), (11, [word, "해당"]))
                    else:
                        self.assertEqual(font.size, 13)
                        self.assertNotIn(word, lines)
                        self.assertEqual("".join("".join(lines).split()), "".join(value.split()))

    def test_pillow_widened_outline_fits_at_visible_edges(self):
        value = "하앗?!"
        font = ImageFont.truetype(FONT_PATH, 32)
        ink = _ink_box(font, value, 3)
        width = ink[2] - ink[0]
        layout_box = font.getbbox(value, stroke_width=3)
        self.assertGreater(layout_box[2] - layout_box[0], width)
        frame = np.zeros((80, 200, 3), dtype=np.uint8)
        visible = (10, 0, 190, 80)

        for left, right, alignment in ((0, 10 + width, "left"), (190 - width, 200, "right")):
            with self.subTest(alignment=alignment):
                block = RenderedBlock(
                    (left, 10, right, 70), "src", value, False, (20, 20, 20), (0, 0, 0),
                    custom_color=(20, 20, 20), widen_horizontal=True,
                    display_bounds=(left, 10, right, 70), horizontal_alignment=alignment,
                )
                with patch("app.renderer.layout_horizontal_text", wraps=layout_horizontal_text) as spy:
                    result = build_overlay_patch(frame, None, [block], FONT_PATH, max_font_size=32,
                                                 auto_font_size=False, visible_bounds=visible)
                ys, xs = np.nonzero(np.any(result.rgba[:, :, :3], axis=2))
                x1, x2 = max(10, left), min(190, right)
                self.assertGreater(xs.size, 0)
                self.assertGreaterEqual(xs.min(), x1)
                self.assertLess(xs.max(), x2)
                self.assertGreaterEqual(ys.min(), 10)
                self.assertLess(ys.max(), 70)
                self.assertFalse(block.truncated)
                self.assertEqual(spy.call_args.args[1], (x1, 10, x2, 70))
                fitted = layout_horizontal_text(*spy.call_args.args, **spy.call_args.kwargs)
                self.assertLess(fitted.font_size, 32)
                self.assertTrue(np.any(result.rgba[:, :, :3] > 20))

    def test_qt_widened_outline_fits_at_visible_edges_without_clipping(self):
        frame = np.zeros((80, 200, 3), dtype=np.uint8)
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        for left, right, alignment in ((0, 91, "left"), (109, 200, "right")):
            with self.subTest(alignment=alignment):
                block = RenderedBlock(
                    (left, 10, right, 70), "src", "하앗?!", False, (20, 20, 20), (0, 0, 0),
                    custom_color=(20, 20, 20), widen_horizontal=True,
                    display_bounds=(left, 10, right, 70), horizontal_alignment=alignment,
                )
                window.set_text(Rect(0, 0, 200, 80), [block], auto=False, minimum=10, maximum=32,
                                font_path=FONT_PATH, source_frame=frame)
                window._visible_bounds = (10, 0, 190, 80)
                with patch.object(QPainter, "setClipRect"):
                    rendered = window.translated_frame()
                ys, xs = np.nonzero(np.any(rendered, axis=2))
                self.assertGreater(xs.size, 0)
                self.assertGreaterEqual(xs.min(), max(10, left))
                self.assertLess(xs.max(), min(190, right))
                self.assertGreaterEqual(ys.min(), 10)
                self.assertLess(ys.max(), 70)
                self.assertFalse(block.truncated)
                self.assertTrue(np.any(rendered > 20))

    def test_vertical_size_search_preserves_words_before_floor_fallback(self):
        from app.renderer import _fit_vertical_at_size

        value = "abc def ghi"
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)

        for floor, expected in ((10, [list("abcdef"), list("ghi")]),
                                (12, [list("abcde"), list("fghi")])):
            with self.subTest(floor=floor):
                with patch("app.renderer._ink_box", return_value=(0, 0, 8, 8)):
                    preferred = _fit_vertical_at_size(
                        value, FONT_PATH, 12, (0, 0, 24, 63), None, floor, allow_split=floor == 12,
                    )
                    if floor == 10:
                        self.assertIsNone(preferred)
                        preferred = _fit_vertical_at_size(value, FONT_PATH, 10, (0, 0, 24, 63), None, floor)
                    self.assertEqual([char for col in preferred[3] for char in col], list("abcdefghi"))
                    self.assertEqual([len(col) for col in preferred[3]], list(map(len, expected)))

                block = RenderedBlock((20, 20, 44, 80), "src", value, True, (255, 255, 255), (0, 0, 0))
                window.set_text(
                    Rect(0, 0, 100, 100), [block], auto=False, minimum=floor,
                    maximum=12, font_path=FONT_PATH, source_frame=frame,
                )
                with patch("app.overlay._vertical_columns", wraps=_vertical_columns) as wrap:
                    window.translated_frame()
                self.assertFalse(block.truncated)
                self.assertEqual(wrap.call_args.args[1], len(expected[0]))
                self.assertTrue(wrap.call_args.kwargs["allow_split"])

    def test_vertical_size_search_rejects_oversized_words_above_floor(self):
        from app.renderer import _fit_vertical_at_size

        value = "잠수부대는 해당"
        bounds = (20, 20, 44, 74)
        window = TranslationOverlayWindow()
        self.addCleanup(window.close)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        for floor in (10, 11):
            with self.subTest(floor=floor):
                with patch("app.renderer._ink_box", return_value=(0, 0, 8, 8)):
                    preferred = _fit_vertical_at_size(value, FONT_PATH, 12, bounds, None, floor)
                    if floor == 10:
                        self.assertIsNone(preferred)
                    else:
                        self.assertEqual(preferred[0].size, 12)
                    fitted = preferred or _fit_vertical_at_size(
                        value, FONT_PATH, floor, bounds, None, floor, allow_split=True,
                    )
                block = RenderedBlock(bounds, "src", value, True, (255, 255, 255), (0, 0, 0))
                window.set_text(
                    Rect(0, 0, 100, 100), [block], auto=False, minimum=floor,
                    maximum=12, font_path=FONT_PATH, source_frame=frame,
                )
                with patch("app.overlay._vertical_columns", wraps=_vertical_columns) as wrap:
                    window.translated_frame()
                self.assertFalse(block.truncated)
                rows = 5 if floor == 10 else 4
                self.assertEqual(wrap.call_args.args[1], rows)
                self.assertEqual(wrap.call_args.kwargs["allow_split"], floor == 10)
                self.assertEqual(fitted[3], _vertical_columns(value, rows, 2, allow_split=True))
                self.assertEqual("".join("".join(col) for col in fitted[3]), "잠수부대는해당")
                self.assertEqual(fitted[3][0] == list("잠수부대는"), floor == 10)

    def test_middle_dot_substitution_is_conditional(self):
        self.assertEqual(_display_text("가・나", lambda: True), "가・나")
        self.assertEqual(_display_text("가・나", lambda: False), "가·나")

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

        # 1) Qt widen_horizontal reduces the size to keep both words intact.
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
        self.assertLess(qt_captured[0].font_size, 11)
        self.assertEqual([line.text for line in qt_captured[0].lines], ["안녕", "세상입니다"])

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

    def test_qt_wrap_handles_surrogate_pairs_at_line_boundary(self):
        font = QFont(self.qt_font)
        font.setPixelSize(16)
        metrics = QFontMetrics(font)

        def measure(value):
            return _qt_line_width(metrics, value)

        for first in ("가😀", "가𠀀", "😀😀"):
            self.assertEqual(_wrap_text_measured(first + "나다", measure, max(measure(first), measure("나다"))),
                             [first, "나다"])

        emoji_text = "가😀나다"
        emoji_width = max(measure(emoji_text[:2]), measure(emoji_text[2:]))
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
        metrics = QFontMetrics(font)

        def measure(text):
            return _qt_line_width(metrics, text)

        self.assertEqual(_wrap_text_measured("첫 줄\n\n끝 줄", measure, 200), ["첫 줄", "", "끝 줄"])
        self.assertEqual(_wrap_text_measured("첫 줄\n\n\n끝 줄", measure, 200), ["첫 줄", "", "", "끝 줄"])
        self.assertEqual(_wrap_text_measured("첫 줄\n   \n끝 줄", measure, 200), ["첫 줄", "", "끝 줄"])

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
