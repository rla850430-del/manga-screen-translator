from copy import deepcopy
import json
import subprocess
import sys
import tempfile
import threading
from types import ModuleType
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QRect
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QApplication, QCheckBox

from app import renderer as reference
from app.capture import Rect
from app.config import AppConfig
from app.overlay import TranslationOverlayWindow
from app.renderer import (
    RenderedBlock,
    _place_expanded_text,
    _resolve_font_path,
    build_overlay_patch,
    layout_expanded_text,
)
from app.ui.monitoring import WindowMonitoringMixin
from app.ui.settings import WindowSettingsMixin


class EllipsizeConfigTests(unittest.TestCase):
    def load_settings(self, settings):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps(settings), encoding="utf-8")
            config = AppConfig.load(path)
        return config.ellipsize_long_text

    def test_legacy_true_disables_ellipsizing(self):
        self.assertFalse(self.load_settings({"allow_font_overflow": True}))

    def test_legacy_false_enables_ellipsizing(self):
        self.assertTrue(self.load_settings({"allow_font_overflow": False}))

    def test_missing_keys_default_to_ellipsizing(self):
        self.assertTrue(self.load_settings({}))
        self.assertTrue(self.load_settings({"allow_font_overflow": "true"}))

    def test_new_key_takes_precedence(self):
        for value in (True, False):
            with self.subTest(value=value):
                self.assertEqual(self.load_settings({
                    "allow_font_overflow": value, "ellipsize_long_text": value,
                }), value)

    def test_save_and_reload_use_only_new_key(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            path = Path(directory) / "settings.json"
            path.write_text('{"allow_font_overflow": true}', encoding="utf-8")
            AppConfig.load(path).save(path)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("allow_font_overflow", saved)
            self.assertIs(saved["ellipsize_long_text"], False)
            self.assertFalse(AppConfig.load(path).ellipsize_long_text)

    def test_legacy_user_presets_apply_and_round_trip(self):
        self.app = QApplication.instance() or QApplication([])
        presets = {
            "overflow": {"allow_font_overflow": True},
            "ellipsis": {"allow_font_overflow": False},
            "new_wins": {"allow_font_overflow": True, "ellipsize_long_text": True},
        }
        expected = {"overflow": False, "ellipsis": True, "new_wins": True}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps({"user_presets": presets}), encoding="utf-8")
            config = AppConfig.load(path)
            for name, value in expected.items():
                with self.subTest(preset=name):
                    checkbox = QCheckBox()
                    checkbox.setChecked(not value)
                    window = Mock(_worker=None, config=config)
                    window.combo_preset.currentData.return_value = f"user:{name}"
                    window._preset_controls.return_value = {"ellipsize_long_text": checkbox}
                    WindowSettingsMixin._apply_preset(window)
                    self.assertIs(checkbox.isChecked(), value)
            config.save(path)
            saved = json.loads(path.read_text(encoding="utf-8"))["user_presets"]
            self.assertEqual(saved, {name: {"ellipsize_long_text": value} for name, value in expected.items()})
            self.assertEqual(AppConfig.load(path).user_presets, saved)


class ExpandedPlacementTests(unittest.TestCase):
    def test_corner_falls_back_to_center_when_free_space_does_not_touch_anchor(self):
        visible = (10, 10, 110, 70)
        first = _place_expanded_text((0, 0, 15, 15), 40, 30, visible, [(10, 10, 50, 40)])
        self.assertEqual(first, (10, 10, 50, 40))
        second = _place_expanded_text((0, 0, 15, 15), 40, 30, visible, [(10, 10, 50, 40), first])
        self.assertEqual(second, first)
        self.assertEqual(
            _place_expanded_text((0, 0, 15, 15), 200, 100, visible, [first, second]),
            visible,
        )

    def test_multiple_expansions_take_nearest_free_overlapping_slots(self):
        visible = (0, 0, 100, 100)
        anchor = (30, 40, 60, 60)
        occupied = [(40, 0, 50, 100)]
        first = _place_expanded_text(anchor, 20, 20, visible, occupied)
        self.assertEqual(first, (20, 40, 40, 60))
        second = _place_expanded_text(anchor, 20, 20, visible, [*occupied, first])
        self.assertEqual(second, (50, 40, 70, 60))

    def test_expanded_vertical_columns_preserve_words_and_explicit_empty_columns(self):
        anchor = (3, 1, 8, 8)
        block = RenderedBlock(anchor, "", "생각이 정리된것같아\n\n끝", True, (0, 0, 0), (255, 255, 255))
        bounds, glyphs = layout_expanded_text(
            block, anchor, (0, 0, 60, 16), [], 2, lambda _: (0, 0, 2, 2), len,
        )
        self.assertEqual([(x, value) for x, _, value in glyphs],
                         [(2, c) for c in "생각이"] + [(4, c) for c in "정리된것같아"] + [(8, "끝")])
        self.assertLess(bounds[0], anchor[2])
        self.assertGreater(bounds[2], anchor[0])


class TranslationExpansionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.font = _resolve_font_path(r"C:\Windows\Fonts\malgunbd.ttf")

    def setUp(self):
        self.rect = Rect(0, 0, 1000, 600)
        self.frame = np.zeros((self.rect.height, self.rect.width, 3), dtype=np.uint8)
        self.mask = np.zeros(self.frame.shape[:2], dtype=np.uint8)
        self.screen = Mock()
        self.screen.geometry.return_value = QRect(0, 0, self.rect.width, self.rect.height)
        self.screen.devicePixelRatio.return_value = 1
        monitor = patch("app.overlay._screen_for_physical_point", return_value=(self.screen, (0, 0)))
        monitor.start()
        self.addCleanup(monitor.stop)
        self.window = TranslationOverlayWindow()
        self.addCleanup(self.window.close)

    @staticmethod
    def block(bounds, text, *, vertical=False, widen=False):
        return RenderedBlock(
            bounds, "source", text, vertical, (250, 250, 250), (0, 0, 0),
            widen_horizontal=widen, display_bounds=bounds if widen else None,
        )

    def show_frame(self, backend, blocks, rect=None, monitoring=None):
        rect = rect or self.rect
        rendered = None
        if backend == "patch":
            rendered = build_overlay_patch(
                self.frame, self.mask, blocks, self.font,
                min_font_size=10, max_font_size=16, auto_font_size=False,
                dpr=self.screen.devicePixelRatio(),
            )
        if monitoring is not None:
            result = SimpleNamespace(text_overlay=backend == "Qt", blocks=blocks, patch=rendered, timings_ms={})
            monitoring._on_frame_translated(rect, result, threading.Event(), self.frame)
        elif backend == "Qt":
            self.window.set_text(rect, blocks, auto=False, minimum=10,
                                 maximum=16, font_path=self.font, source_frame=self.frame)
        else:
            self.window.set_patch(rect, rendered, source_frame=self.frame)

    def test_vertical_overflow_with_explicit_columns_does_not_ellipsize(self):
        rect = Rect(0, 0, 44, 100)
        frame = np.zeros((rect.height, rect.width, 3), dtype=np.uint8)
        self.screen.geometry.return_value = QRect(0, 0, rect.width, rect.height)
        block = self.block((0, 0, 16, 32), "\n".join("안녕" for _ in range(7)), vertical=True)
        self.window.set_text(rect, [block], auto=False, minimum=10, maximum=16,
                             font_path=self.font, source_frame=frame, allow_overflow=True)
        self.window.translated_frame()
        self.assertFalse(block.truncated)
        build_overlay_patch(frame, None, [block], self.font, min_font_size=10, max_font_size=16,
                            auto_font_size=False, allow_overflow=True)
        self.assertFalse(block.truncated)

    def test_trailing_newline_fits_in_one_vertical_column(self):
        for backend in ("Qt", "patch"):
            with self.subTest(backend=backend):
                block = self.block((0, 0, 17, 34), "안녕\n", vertical=True)
                self.show_frame(backend, [block])
                self.window.translated_frame()
                self.assertFalse(block.truncated)

    def test_patch_draws_expanded_ink_over_a_preserved_source_block(self):
        bounds = (0, 0, 60, 40)
        expanded = self.block((-5, -2, 30, 12), "Expanded")
        source = self.block(bounds, "")
        source.preserve_source = True
        with patch("app.renderer.layout_expanded_text",
                   return_value=(bounds, [(10, 0, "Expanded")])) as layout:
            patch_result = build_overlay_patch(
                self.frame, self.mask, [expanded, source], self.font, expanded_indices=(0,),
            )
        self.assertEqual(layout.call_args.args[1], (0, 0, 30, 12))
        self.assertTrue(patch_result.rgba[:40, :60, 3].any())
        self.assertEqual(patch_result.rgba[0, 0, 3], 0)

    def test_folded_pixels_match_base_revision_with_the_same_runtime_font(self):
        root = Path(__file__).resolve().parents[1]
        revision = "ea1d79d"
        try:
            sources = {
                name: subprocess.check_output(["git", "show", f"{revision}:app/{name}.py"],
                                              cwd=root, stderr=subprocess.DEVNULL)
                for name in ("renderer", "overlay")
            }
        except (FileNotFoundError, subprocess.CalledProcessError):
            self.skipTest(f"Git source for {revision} is unavailable")
        renderer = ModuleType("app.renderer")
        overlay = ModuleType("app.overlay")
        with patch.dict(sys.modules, {"app.renderer": renderer}):
            exec(compile(sources["renderer"], f"{revision}:app/renderer.py", "exec"), renderer.__dict__)
            exec(compile(sources["overlay"], f"{revision}:app/overlay.py", "exec"), overlay.__dict__)
        overlay._screen_for_physical_point = lambda *_: (self.screen, (0, 0))
        baseline = overlay.TranslationOverlayWindow()
        self.addCleanup(baseline.close)
        blocks = [
            self.block((5, 5, 42, 20), "Long horizontal translation"),
            self.block((100, 50, 120, 75), "VERTICAL TEXT", vertical=True),
            self.block((200, 80, 315, 120), "OK …"),
        ]
        for dpr in (1, 1.25, 1.5, 2):
            self.screen.devicePixelRatio.return_value = dpr
            for backend, allow_overflow in (("Qt", False), ("patch", False)):
                with self.subTest(dpr=dpr, backend=backend, allow_overflow=allow_overflow):
                    if backend == "Qt":
                        self.window.set_text(self.rect, deepcopy(blocks), auto=False, minimum=10,
                                             maximum=16, font_path=self.font, source_frame=self.frame,
                                             allow_overflow=allow_overflow)
                    else:
                        self.show_frame(backend, deepcopy(blocks))
                    old_blocks = [renderer.RenderedBlock(
                        b.xyxy, b.source_text, b.translated_text, b.vertical, b.fg_rgb, b.bg_rgb,
                    ) for b in blocks]
                    if backend == "Qt":
                        baseline.set_text(self.rect, old_blocks, auto=False, minimum=10, maximum=16,
                                          font_path=self.font, source_frame=self.frame,
                                          allow_overflow=allow_overflow)
                    else:
                        old_patch = renderer.build_overlay_patch(
                            self.frame, self.mask, old_blocks, self.font, min_font_size=10,
                            max_font_size=16, auto_font_size=False, dpr=dpr,
                        )
                        baseline.set_patch(self.rect, old_patch, source_frame=self.frame)
                    np.testing.assert_array_equal(self.window.translated_frame(), baseline.translated_frame())

    def test_fitting_horizontal_pixels_are_identical_in_both_modes(self):
        for dpr in (1, 1.25, 1.5, 2):
            self.screen.devicePixelRatio.return_value = dpr
            for auto in (True, False):
                for backend in ("Qt", "patch"):
                    frames = []
                    for overflow in (False, True):
                        block = self.block((10, 10, 300, 110), "OK …")
                        block.preserve_color = True
                        if backend == "Qt":
                            self.window.set_text(self.rect, [block], auto=auto, minimum=10, maximum=16,
                                                 font_path=self.font, source_frame=self.frame,
                                                 allow_overflow=overflow)
                            frames.append(self.window.translated_frame())
                        else:
                            frames.append(build_overlay_patch(
                                self.frame, self.mask, [block], self.font, max_font_size=16,
                                auto_font_size=auto, allow_overflow=overflow, dpr=dpr).rgba)
                        self.assertFalse(block.truncated)
                    np.testing.assert_array_equal(*frames)

    def test_folded_patch_matches_zero_horizontal_stroke(self):
        baseline = TranslationOverlayWindow()
        self.addCleanup(baseline.close)
        blocks = [
            self.block((5, 5, 42, 20), "Long horizontal translation"),
            self.block((100, 50, 120, 75), "VERTICAL TEXT", vertical=True),
            self.block((200, 80, 315, 120), "OK …"),
        ]
        for dpr in (1, 1.25, 2):
            self.screen.devicePixelRatio.return_value = dpr
            with self.subTest(dpr=dpr):
                # Same uniform frame, with only the reference horizontal stroke changed.
                self.show_frame("patch", deepcopy(blocks))
                original_layout = reference.layout_horizontal_text
                def without_outline(*args, **kwargs):
                    kwargs["stroke_for_size"] = lambda size: 0
                    return original_layout(*args, **kwargs)
                with patch.object(reference, "layout_horizontal_text", without_outline):
                    expected = reference.build_overlay_patch(
                        self.frame, self.mask, deepcopy(blocks), self.font, min_font_size=10,
                        max_font_size=16, auto_font_size=False, dpr=dpr,
                    )
                baseline.set_patch(self.rect, expected, source_frame=self.frame)
                np.testing.assert_array_equal(self.window.translated_frame(), baseline.translated_frame())
    def test_wide_shallow_viewport_contains_the_last_glyph(self):
        rect = Rect(0, 0, self.rect.width, 19)
        for backend, module in (("Qt", "app.overlay"), ("patch", "app.renderer")):
            with self.subTest(backend=backend):
                self.window.clear_patch(reset_expansion=True)
                block = self.block((0, 0, 12, 14), "M" * 64 + "Z")
                results = []

                def record(*args, **kwargs):
                    bounds, glyphs = layout_expanded_text(*args, **kwargs)
                    x, y, line = glyphs[-1]
                    # The last line's ink includes the last glyph and its outline.
                    left, top, right, bottom = args[5](line)
                    results.append((bounds, (x + left, y + top, x + right, y + bottom), line))
                    return bounds, glyphs

                with patch(f"{module}.layout_expanded_text", side_effect=record):
                    self.show_frame(backend, [block], rect)
                    self.assertTrue(self.window.toggle_expansion())
                    self.window.translated_image()
                (bounds, ink, line), = results
                self.assertEqual(line, block.translated_text)
                self.assertGreaterEqual(min(ink[:2]), 0)
                self.assertLessEqual(ink[2], bounds[2] - bounds[0])
                self.assertLessEqual(ink[3], bounds[3] - bounds[1])

    def test_expanded_paths_keep_spaces_blank_lines_and_vertical_rows_at_scaled_dpr(self):
        for dpr in (1.25, 2):
            self.screen.devicePixelRatio.return_value = dpr
            for backend, module in (("Qt", "app.overlay"), ("patch", "app.renderer")):
                for vertical, content in ((False, "A  B\n\nC"), (True, "IIIIIIII")):
                    with self.subTest(dpr=dpr, backend=backend, vertical=vertical):
                        self.window.clear_patch(reset_expansion=True)
                        rect = Rect(0, 0, self.rect.width, int((36 if vertical else 80) * dpr))
                        records = []

                        def record(*args, **kwargs):
                            bounds, glyphs = layout_expanded_text(*args, **kwargs)
                            size, measure = args[4:6]
                            ink_tops = [y + measure(value)[1] for _, y, value in glyphs]
                            records.append((size, ink_tops, [value for _, _, value in glyphs]))
                            return bounds, glyphs

                        with patch(f"{module}.layout_expanded_text", side_effect=record):
                            self.show_frame(backend, [self.block((0, 0, 6, 6), content, vertical=vertical)], rect)
                            self.assertTrue(self.window.toggle_expansion())
                            self.window.translated_image()
                        (size, ink_tops, glyphs), = records
                        if vertical:
                            self.assertEqual(glyphs, list(content))
                            self.assertEqual(len(set(ink_tops)), 3)
                        else:
                            self.assertEqual(glyphs, ["A  B", "C"])
                            self.assertEqual(ink_tops[0], 2 if backend == "Qt" else int(2 * dpr + 0.5))
                            self.assertGreaterEqual(ink_tops[1] - ink_tops[0], 2 * size)

    def test_preserved_horizontal_outline_returns_on_expansion(self):
        original_draw = QPainter.drawText
        pens = []

        def record_draw(painter, *args):
            pens.append(painter.pen().color().getRgb()[:3])
            return original_draw(painter, *args)

        for backend in ("Qt", "patch"):
            with self.subTest(backend=backend):
                self.window.clear_patch(reset_expansion=True)
                block = self.block((20, 20, 75, 40), "Long horizontal translation")
                block.preserve_color = True
                self.show_frame(backend, [block])
                with patch.object(QPainter, "drawText", record_draw):
                    pens.clear()
                    folded = self.window.translated_frame().copy()
                    self.assertTrue(block.truncated)
                    if backend == "Qt":
                        self.assertEqual(set(pens), {block.fg_rgb})
                    self.assertTrue(self.window.toggle_expansion())
                    pens.clear()
                    expanded = self.window.translated_frame()
                    self.assertFalse(np.array_equal(expanded, folded))
                    if backend == "Qt":
                        self.assertGreater(pens.count(block.fg_rgb), 0)
                        self.assertEqual(pens.count((15, 15, 20)), 4 * pens.count(block.fg_rgb))
                    self.assertTrue(self.window.toggle_expansion())
                    np.testing.assert_array_equal(self.window.translated_frame(), folded)

    def test_both_backends_expand_only_omitted_text_and_restore_folded_pixels(self):
        for backend in ("Qt", "patch"):
            with self.subTest(backend=backend):
                self.window.clear_patch(reset_expansion=True)
                blocks = [
                    self.block((0, 0, 31, 14), "Long horizontal translation"),
                    self.block((170, 0, 188, 20), "VERTICAL TEXT", vertical=True),
                    self.block((0, 100, 75, 101), "Tiny box"),
                    self.block((0, 200, 30, 215), "Forced horizontal translation", widen=True),
                    self.block((800, 400, 920, 475), "Original …"),
                    self.block((800, 500, 920, 575), "Already fits", vertical=True),
                ]
                self.show_frame(backend, blocks)
                # A separate window supplies the folded baseline without painting this one.
                baseline = self.window
                self.window = TranslationOverlayWindow()
                try:
                    self.show_frame(backend, deepcopy(blocks))
                    folded = self.window.translated_frame()
                finally:
                    self.window.close()
                    self.window = baseline
                module = "app.overlay" if backend == "Qt" else "app.renderer"
                with patch(f"{module}.layout_expanded_text", wraps=layout_expanded_text) as layout:
                    self.assertTrue(self.window.toggle_expansion())
                    expanded = self.window.translated_frame()
                    self.assertEqual([call.args[0].full_translated_text for call in layout.call_args_list],
                                     [block.translated_text for block in blocks[:4]])
                self.assertEqual([block.truncated for block in blocks], [True] * 4 + [False] * 2)
                self.assertFalse(np.array_equal(expanded, folded))
                np.testing.assert_array_equal(expanded[400:, 800:], folded[400:, 800:])
                self.assertTrue(self.window.toggle_expansion())
                np.testing.assert_array_equal(self.window.translated_frame(), folded)

    def test_qt_overlap_restores_only_paint_outline_without_moving_regular_text(self):
        long = self.block((10, 10, 22, 24), "First long translation")
        long.bg_rgb = (20, 20, 20)
        regular = self.block((110, 100, 190, 140), "Fits")
        distant = self.block((210, 100, 290, 140), "Away")
        for block in (regular, distant):
            block.bg_rgb = (255, 255, 255)
            block.fg_rgb = (20, 20, 25)
            block.preserve_color = True
        self.show_frame("Qt", [long, regular, distant])
        original = QPainter.drawText
        draws = []

        def record(painter, *args):
            if args[-1] in ("Fits", "Away"):
                draws.append((args, painter.font().pixelSize(), painter.pen().color().getRgb()[:3]))
            return original(painter, *args)

        with patch.object(QPainter, "drawText", record), patch(
            "app.overlay.layout_expanded_text", return_value=((100, 65, 205, 150), [(10, 25, "FIRST")]),
        ):
            folded = self.window.translated_frame().copy()
            baseline = draws.copy()
            self.assertEqual(len(baseline), 2)
            self.assertTrue(self.window.toggle_expansion())
            draws.clear()
            expanded = self.window.translated_frame()
            self.assertEqual([d for d in draws if d[2] == regular.fg_rgb], baseline)
            self.assertEqual([d[0][-1] for d in draws if d[2] == (255, 255, 255)], ["Fits"] * 4)
            region = expanded[100:140, 110:190]
            self.assertTrue(np.any(np.all(region > 200, axis=2)))
            self.assertTrue(np.any(np.all(region == regular.fg_rgb[::-1], axis=2)))
            np.testing.assert_array_equal(expanded[100:140, 210:290], folded[100:140, 210:290])
            self.assertTrue(self.window.toggle_expansion())
            np.testing.assert_array_equal(self.window.translated_frame(), folded)

    def test_qt_expansion_paints_backgrounds_before_overlapping_text(self):
        self.frame.fill(128)
        first = self.block((10, 10, 22, 24), "First long translation")
        second = self.block((30, 10, 42, 24), "Second long translation")
        regular = self.block((110, 100, 190, 140), "Fits")
        first.bg_rgb = (245, 240, 225)
        second.bg_rgb = (225, 240, 245)
        regular.bg_rgb = (240, 240, 240)
        self.show_frame("Qt", [first, second, regular])
        folded = self.window.translated_frame()

        # Force both expanded backgrounds to cover the regular text and each
        # other's glyphs, while placing the glyphs on separate rows.
        with patch("app.overlay.layout_expanded_text", side_effect=[
            ((100, 65, 205, 150), [(10, 25, "FIRST")]),
            ((105, 70, 200, 165), [(10, 88, "SECOND")]),
        ]):
            self.assertTrue(self.window.toggle_expansion())
            expanded = self.window.translated_frame()

        np.testing.assert_array_equal(expanded[15, 12], (225, 240, 245))
        np.testing.assert_array_equal(expanded[66, 101], (225, 240, 245))
        np.testing.assert_array_equal(expanded[71, 106], (245, 240, 225))
        self.assertTrue(np.any(np.all(expanded[75:91, 110:190] == 20, axis=2)))
        self.assertTrue(np.any(np.all(expanded[143:159, 115:195] == 20, axis=2)))
        regular_region = np.s_[100:140, 110:190]
        regular_ink = np.all(folded[regular_region] == 20, axis=2)
        self.assertTrue(regular_ink.any())
        self.assertTrue(np.all(expanded[regular_region][regular_ink] == 20))

        self.assertTrue(self.window.toggle_expansion())
        np.testing.assert_array_equal(self.window.translated_frame(), folded)

    def test_new_frame_reselects_blocks_and_target_replacement_resets_expansion(self):
        for backend in ("Qt", "patch"):
            with self.subTest(backend=backend):
                self.window.clear_patch(reset_expansion=True)
                self.show_frame(backend, [self.block((10, 10, 22, 25), "First long translation")])
                self.assertTrue(self.window.toggle_expansion())
                monitoring = WindowMonitoringMixin()
                monitoring.overlay = self.window
                monitoring._worker = Mock()
                monitoring.sender = lambda: monitoring._worker
                monitoring.txt_log = Mock()
                monitoring._tr = lambda value: value
                monitoring._j2k = monitoring._machine = monitoring._google = False
                monitoring._worker_stopping = False
                monitoring._selected_region = self.rect
                monitoring._watched_hwnd = None
                monitoring.chk_show_overlay = Mock()
                monitoring.chk_show_overlay.isChecked.return_value = True
                monitoring.config = AppConfig(auto_font_size=False, min_font_size=10, max_font_size=16,
                                              overlay_font_path=self.font, embedded_local=False)
                fresh = self.block((300, 20, 317, 36), "New long translation")
                module = "app.overlay" if backend == "Qt" else "app.renderer"
                for clear in (None, monitoring._on_frame_invalidated, lambda: monitoring._on_rect_updated(None)):
                    if clear is not None:
                        clear()
                    with patch(f"{module}.layout_expanded_text", wraps=layout_expanded_text) as layout:
                        self.show_frame(backend, [self.block((50, 50, 150, 100), "Fits"), fresh],
                                        monitoring=monitoring)
                        self.assertTrue(layout.called)
                        self.assertTrue(all(call.args[0] is fresh for call in layout.call_args_list))
                self.show_frame(backend, [self.block((50, 50, 150, 100), "Fits …")])
                self.assertTrue(self.window.toggle_expansion())
                self.assertFalse(self.window.toggle_expansion())

                self.show_frame(backend, [fresh])
                self.assertTrue(self.window.toggle_expansion())
                monitoring._selected_region = self.rect
                monitoring._watched_hwnd = None
                monitoring._worker = Mock()
                monitoring._worker_stopping = False
                monitoring._selector = None
                monitoring._sync_region_outline = Mock()
                monitoring._foreground_timer = Mock()
                monitoring.btn_clear_region = Mock()
                monitoring.chk_watch_region = Mock()
                monitoring.combo_translation_mode = Mock()
                replacement = Rect(30, 0, self.rect.width, self.rect.height)
                monitoring._on_region_selected(replacement)
                with patch(f"{module}.layout_expanded_text", wraps=layout_expanded_text) as layout:
                    self.show_frame(backend, [fresh], replacement, monitoring=monitoring)
                    layout.assert_not_called()

    def test_overlay_off_stop_and_option_off_reset_expansion(self):
        class Monitoring(WindowMonitoringMixin, WindowSettingsMixin):
            pass

        for action in ("overlay_off", "stop", "option_off"):
            with self.subTest(action=action):
                self.window.clear_patch(reset_expansion=True)
                block = self.block((20, 20, 35, 35), "A long translation")
                self.show_frame("Qt", [block])
                self.assertTrue(self.window.toggle_expansion())
                monitoring = Monitoring()
                monitoring.overlay = self.window
                monitoring.config = AppConfig(background_translation=True)
                monitoring._worker = Mock()
                monitoring._worker_stopping = False
                monitoring._overlay_frame_event = None
                monitoring._sync_region_outline = Mock()
                monitoring._on_status_changed = Mock()
                monitoring._on_live_setting_changed = Mock()
                monitoring._tr = lambda value: value
                monitoring.btn_start = monitoring.btn_refresh_now = monitoring.lbl_status = Mock()
                if action == "overlay_off":
                    monitoring._on_toggle_overlay(False)
                elif action == "stop":
                    monitoring._stop_monitoring()
                else:
                    monitoring._on_ellipsize_changed(False)
                with patch("app.overlay.layout_expanded_text", wraps=layout_expanded_text) as layout:
                    self.show_frame("Qt", [block])
                    self.window.translated_image()
                    layout.assert_not_called()

    def test_alt4_updates_current_region_reference_without_worker_requests(self):
        class Monitoring(WindowMonitoringMixin):
            pass

        monitoring = Monitoring()
        monitoring._worker = Mock()
        monitoring._worker_stopping = False
        monitoring._watched_hwnd = None
        monitoring._selected_region = self.rect
        monitoring._overlay_frame_event = threading.Event()
        monitoring.chk_ellipsize_long_text = SimpleNamespace(isChecked=lambda: True)
        monitoring.chk_show_overlay = SimpleNamespace(isChecked=lambda: True)
        monitoring.overlay = self.window
        monitoring._tr = lambda value: value
        monitoring.lbl_status = Mock()
        self.show_frame("Qt", [self.block((20, 20, 35, 35), "A long translation")])
        with (
            patch.object(self.window, "isVisible", return_value=True),
            patch("app.ui.monitoring.QGuiApplication.clipboard") as clipboard,
        ):
            folded = self.window.translated_image()
            monitoring._toggle_translation_expansion()
            monitoring._copy_translated_image()
            expanded = clipboard.return_value.setImage.call_args.args[0]
            self.assertEqual(expanded, self.window.translated_image())
            self.assertNotEqual(expanded, folded)
            monitoring._toggle_translation_expansion()
            monitoring._copy_translated_image()
            self.assertEqual(clipboard.return_value.setImage.call_args.args[0], folded)
            calls = monitoring._worker.method_calls
            self.assertEqual([call[0] for call in calls], ["set_overlay_reference"] * 2)
            self.assertTrue(all(call.args[0] is monitoring._overlay_frame_event for call in calls))
            self.assertFalse(np.array_equal(calls[0].args[1], calls[1].args[1]))
            monitoring._overlay_frame_event.set()
            monitoring._toggle_translation_expansion()
            self.assertEqual(len(monitoring._worker.method_calls), 2)

    def test_move_and_dpi_change_preserve_expansion_in_both_backends(self):
        for backend in ("Qt", "patch"):
            with self.subTest(backend=backend):
                self.screen.devicePixelRatio.return_value = 1
                self.window.clear_patch(reset_expansion=True)
                self.show_frame(backend, [self.block((20, 20, 35, 35), "A long translation")])
                self.assertTrue(self.window.toggle_expansion())
                moved = Rect(10, 0, self.rect.width, self.rect.height)
                self.window.update_geometry_physical(moved)
                self.screen.devicePixelRatio.return_value = 2
                module = "app.overlay" if backend == "Qt" else "app.renderer"
                with patch(f"{module}.layout_expanded_text", wraps=layout_expanded_text) as layout:
                    self.window.update_geometry_physical(moved)
                    self.window.translated_image()
                    layout.assert_called_once()
                    self.assertEqual(layout.call_args.args[1][:2], (10, 10) if backend == "Qt" else (20, 20))
                self.assertTrue(self.window.toggle_expansion())
