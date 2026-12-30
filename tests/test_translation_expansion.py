from copy import deepcopy
import json
import subprocess
import sys
import tempfile
import threading
from time import perf_counter
from types import ModuleType
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QRect
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QCheckBox

from app import renderer as reference
from app.capture import Rect
from app.config import AppConfig
from app.overlay import TranslationOverlayWindow
from app.renderer import (
    RenderedBlock,
    _resolve_font_path,
    build_overlay_patch,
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

    def test_reader_uses_selected_font_in_both_modes(self):
        from PySide6.QtGui import QRawFont

        path = r"C:\Windows\Fonts\batang.ttc"
        if not Path(path).exists():
            path = self.font
        for backend in ("Qt", "patch"):
            with self.subTest(backend=backend):
                blocks = [self.block((20, 20, 80, 45), "긴 문장 " * 100)]
                if backend == "Qt":
                    self.window.set_text(self.rect, blocks, auto=True, minimum=10,
                                         maximum=26, font_path=path, source_frame=self.frame)
                else:
                    image = build_overlay_patch(self.frame, self.mask, blocks, self.font,
                                                overlay_font_path=path)
                    self.window.set_patch(self.rect, image, source_frame=self.frame)
                self.window.translated_image()
                self.window.toggle_expansion()
                self.assertEqual(self.window._reading.font.family(), QRawFont(path, 12).familyName())

    def test_folded_plan_reused_until_inputs_change(self):
        w = self.window
        blocks = [self.block((20, 20, 80, 45), "긴 문장 " * 1000)]
        self.show_frame("Qt", blocks)
        with patch.object(w, "_plan_folded", wraps=w._plan_folded) as plan:
            initial = w.translated_image()
            for _ in range(2):
                w.toggle_expansion()
                self.assertIsNotNone(w._reading)
                w.translated_image()
            w.reset_expansion()
            self.assertEqual(initial, w.translated_image())
            self.assertEqual(plan.call_count, 1)
            blocks[0].bg_rgb = (255, 255, 255)
            self.assertNotEqual(initial, w.translated_image())
            self.assertEqual(plan.call_count, 2)
            w._visible_bounds = (0, 0, 800, 600)
            w.translated_image()
            self.assertEqual(plan.call_count, 3)
            w._dpr = 1.25
            w.translated_image()
            self.assertEqual(plan.call_count, 4)
            self.show_frame("Qt", blocks)
            w.translated_image()
            for result, size, font in ((blocks, 18, self.font), (blocks, 18, ""), (list(blocks), 18, "")):
                before = plan.call_count
                w.set_text(self.rect, result, auto=False, minimum=10, maximum=size,
                           font_path=font, source_frame=self.frame)
                w.translated_image()
                self.assertEqual(plan.call_count, before + 1)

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

    def test_folded_pixels_match_base_revision_with_the_same_runtime_font(self):
        root = Path(__file__).resolve().parents[1]
        revision = "1711fe7"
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
            self.block((450, 120, 510, 140), "words " * 70),
        ]
        for dpr in (1, 1.25, 1.5, 2):
            self.screen.devicePixelRatio.return_value = dpr
            for backend, allow_overflow in (("Qt", False), ("patch", False), ("Qt", True), ("patch", True)):
                with self.subTest(dpr=dpr, backend=backend, allow_overflow=allow_overflow):
                    if backend == "Qt":
                        self.window.set_text(self.rect, deepcopy(blocks), auto=False, minimum=10,
                                             maximum=16, font_path=self.font, source_frame=self.frame,
                                             allow_overflow=allow_overflow)
                    else:
                        current = build_overlay_patch(
                            self.frame, self.mask, deepcopy(blocks), self.font, min_font_size=10,
                            max_font_size=16, auto_font_size=False, dpr=dpr, allow_overflow=allow_overflow)
                        self.window.set_patch(self.rect, current, source_frame=self.frame)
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
                            max_font_size=16, auto_font_size=False, dpr=dpr, allow_overflow=allow_overflow,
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
            self.block((450, 120, 510, 140), "words " * 70),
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
    def test_reading_sequence_pixels_and_source_ranges(self):
        for backend in ("Qt", "patch"):
            for dpr in (1, 1.25, 1.5):
                self.screen.devicePixelRatio.return_value = dpr
                blocks = [
                    self.block((-10, 5, 25, 21), "short"),
                    self.block((300, 80, 340, 109), "OK"),
                    self.block((950, 570, 990, 599), "short", vertical=True),
                    self.block((1200, 10, 1220, 30), "outside " * 20),
                ]
                blocks[0].full_translated_text = "\n  " + ("word  12개 e\u0301👩‍💻\r\n\n" * 170) + "END\n"
                blocks[2].full_translated_text = "無" * 3000 + "\n\n끝"
                blocks[2].vertical_rtl = True
                for i in (0, 2):
                    blocks[i].translated_text = "truncated translation " * 5
                self.show_frame(backend, blocks)
                folded = self.window.translated_image()
                if backend == "patch":
                    self.window._folded_patch.rebuild = Mock(side_effect=AssertionError)
                for i in (0, 2):
                    self.assertTrue(self.window.toggle_expansion())
                    state = self.window._reading
                    self.assertEqual(state.indices, [0, 2])
                    self.assertEqual(state.index, i)
                    self.assertEqual(state.font.pixelSize(), 14)
                    self.assertTrue(self.window.rect().contains(state.box))
                    self.assertNotEqual(folded, self.window.translated_image())
                    self.assertGreater(len(state.pages), 1)
                    text = blocks[i].full_translated_text
                    pieces = []
                    drawn = []
                    for n, page in enumerate(state.pages):
                        if n:
                            self.assertTrue(self.window.toggle_expansion())
                        self.assertEqual(state.page, n)
                        self.assertGreater(page.end, page.start)
                        pieces.append(text[page.start:page.end])
                        drawn.extend(g[2] for g in page.glyphs)
                    self.assertEqual("".join(pieces), text)
                    self.assertEqual("".join("".join(drawn).split()), "".join(text.split()))
                    if i == 2:
                        self.assertGreater(state.pages[0].glyphs[0][0], state.pages[0].glyphs[-1][0])
                self.assertTrue(self.window.toggle_expansion())
                self.assertIsNone(self.window._reading)
                self.assertEqual(folded, self.window.translated_image())

    def test_move_dpi_redelivery_and_new_result(self):
        for backend in ("patch", "Qt"):
            self.screen.devicePixelRatio.return_value = 1
            blocks = [self.block((130, 60, 161, 92), "read " * 600)]
            self.show_frame(backend, blocks)
            original = self.window._folded_patch
            self.assertTrue(self.window.toggle_expansion())
            self.assertTrue(self.window.toggle_expansion())
            offset = self.window._reading.offset
            self.assertGreater(offset, 0)
            self.screen.devicePixelRatio.return_value = 1.5
            moved = Rect(-100, 0, 900, 600)
            self.window.update_geometry_physical(moved)
            if original:
                self.window.set_patch(moved, original, source_frame=self.frame)
            else:
                self.show_frame(backend, blocks, moved)
            state = self.window._reading
            self.assertLessEqual(state.pages[state.page].start, offset)
            self.assertGreater(state.pages[state.page].end, offset)
            self.assertGreaterEqual(state.box.left(), self.window._visible_bounds[0])
            self.show_frame(backend, list(blocks))
            self.assertIsNone(self.window._reading)

    def test_tiny_screen_and_manual_floor(self):
        self.window.set_text(self.rect, [self.block((0, 0, 10, 10), "TEST " * 60)],
                             auto=False, minimum=22, maximum=23)
        self.assertTrue(self.window.toggle_expansion())
        self.assertEqual(self.window._reading.font.pixelSize(), 22)
        self.window.reset_expansion()
        self.assertIsNone(self.window._reading)
        self.screen.geometry.return_value = QRect(0, 0, 2, 2)
        self.window.update_geometry_physical(self.rect)
        self.assertFalse(self.window.toggle_expansion())
        self.assertTrue(self.window.reading_unavailable)

    def test_overlay_off_stop_and_option_off_reset_expansion(self):
        class Monitoring(WindowMonitoringMixin, WindowSettingsMixin):
            pass

        for action in ("overlay_off", "stop", "option_off", "option_on", "target"):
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
                elif action == "target":
                    monitoring._on_rect_updated(None)
                else:
                    monitoring._on_ellipsize_changed(action == "option_on")
                self.assertIsNone(self.window._reading)

    def test_alt4_updates_current_region_reference_without_worker_requests(self):
        class Monitoring(WindowMonitoringMixin):
            pass

        monitoring = Monitoring()
        monitoring._worker = Mock()
        monitoring._worker_stopping = False
        monitoring._watched_hwnd = None
        monitoring._selected_region = self.rect
        monitoring._overlay_frame_event = threading.Event()
        monitoring.chk_ellipsize_long_text = SimpleNamespace(isChecked=lambda: False)
        monitoring.chk_show_overlay = SimpleNamespace(isChecked=lambda: True)
        monitoring.overlay = self.window
        monitoring._tr = lambda value: value
        monitoring.lbl_status = Mock()
        monitoring.config = AppConfig()
        monitoring.lbl_capture_result = Mock()
        monitoring.btn_capture_open = Mock()
        self.show_frame("Qt", [self.block((20, 20, 35, 35), "A long translation " * 80)])
        with (
            patch.object(self.window, "isVisible", return_value=True),
            patch("app.ui.monitoring.QGuiApplication.clipboard") as clipboard,
        ):
            folded = self.window.translated_image()
            monitoring._toggle_translation_expansion()
            clipboard.assert_not_called()
            monitoring._copy_translated_image()
            expanded = clipboard.return_value.setImage.call_args.args[0]
            self.assertEqual(expanded, self.window.translated_image())
            self.assertNotEqual(expanded, folded)
            with tempfile.TemporaryDirectory() as folder:
                monitoring.config = AppConfig(capture_save_enabled=True, capture_notice_seen=True,
                                              capture_save_folder=folder)
                monitoring._exit_requested = False
                monitoring._copy_translated_image()
                monitoring._capture_saver.close()
                monitoring.config.capture_save_enabled = False
                saved, = Path(folder).glob("*.png")
                copied = clipboard.return_value.setImage.call_args.args[0]
                self.assertEqual(QImage(str(saved)).convertToFormat(copied.format()), copied)
                self.assertEqual(copied, expanded)
            count = len(self.window._reading.pages)
            self.assertGreater(count, 1)
            for _ in range(count):
                monitoring._toggle_translation_expansion()
            monitoring._copy_translated_image()
            self.assertEqual(clipboard.return_value.setImage.call_args.args[0], folded)
            calls = monitoring._worker.method_calls
            self.assertEqual([call[0] for call in calls], ["set_overlay_reference"] * (count + 1))
            self.assertTrue(all(call.args[0] is monitoring._overlay_frame_event for call in calls))
            self.assertFalse(np.array_equal(calls[0].args[1], calls[1].args[1]))
            monitoring._overlay_frame_event.set()
            monitoring._toggle_translation_expansion()
            self.assertEqual(len(monitoring._worker.method_calls), count + 1)

    def test_reading_latency_with_folded_result_ready(self):
        for backend in ("Qt", "patch"):
            block = self.block((25, 25, 65, 44), ("word 12개 e\u0301 👩‍💻 " * 250)[:3000])
            self.show_frame(backend, [block])
            self.window.translated_image()
            samples = [[], []]
            for _ in range(21):
                self.window.reset_expansion()
                for sample in samples:
                    start = perf_counter()
                    self.assertTrue(self.window.toggle_expansion())
                    self.window.translated_image()
                    sample.append((perf_counter() - start) * 1000)
            first, next_page = (sorted(sample)[-2] for sample in samples)
            print(f"{backend} reading p95 (ms): {first:.2f}, {next_page:.2f}")
            self.assertLess(first, 100)
            self.assertLess(next_page, 32)

    def test_reader_avoids_preserved_source_and_clips_anchor(self):
        from app.reading import open_reader
        block = self.block((-30, 260, 20, 280), "text")
        block.truncated = True
        block.full_translated_text = "read this"
        block.display_bounds = (0, 0, 900, 400)
        source = self.block((30, 260, 400, 280), "")
        source.preserve_source = True
        state, _ = open_reader([block, source], (0, 0, 900, 600), 1, self.window.font(), 12)
        self.assertFalse(state.box.intersects(QRect(30, 260, 370, 20)))
        self.assertLessEqual(max(state.box.top() - 280, 260 - state.box.bottom() - 1,
                                 state.box.left() - 20), 8)
        self.assertTrue(QRect(0, 0, 900, 600).contains(state.box))

        source.xyxy = (0, 0, 900, 600)
        state, _ = open_reader([block, source], (0, 0, 900, 600), 1, self.window.font(), 12)
        self.assertTrue(state.box.contains(10, 270))

    def test_shallow_screen_has_no_blank_pages(self):
        from app.reading import open_reader
        block = self.block((0, 0, 10, 10), "text")
        block.truncated = True
        block.full_translated_text = "\n\nA\n\n\nB\n\n"
        state, _ = open_reader([block], (0, 0, 80, 18), 1, self.window.font(), 12)
        self.assertEqual([p.glyphs[0][2] for p in state.pages], ["A", "B"])
        self.assertEqual(state.pages[0].start, 0)
        self.assertEqual(state.pages[0].end, state.pages[1].start)
        self.assertEqual(state.pages[-1].end, len(block.full_translated_text))

    def test_real_overflow_without_ellipsis_and_no_truncation(self):
        for backend in ("Qt", "patch"):
            for text, expected in (("OK", False), ("long text " * 300, True)):
                block = self.block((20, 20, 80, 45), text)
                rect = Rect(0, 0, 320, 180)
                if backend == "Qt":
                    self.window.set_text(rect, [block], auto=False, minimum=12,
                                         maximum=16, allow_overflow=True)
                else:
                    folded = build_overlay_patch(self.frame[:180, :320], None, [block], self.font,
                                                 auto_font_size=False, min_font_size=12,
                                                 max_font_size=16, allow_overflow=True)
                    self.window.set_patch(rect, folded)
                self.assertEqual(self.window.toggle_expansion(), expected)
                self.assertEqual(self.window._reading is not None, expected)

    def test_vertical_reader_shrinks_and_keeps_one_box_across_pages(self):
        from PySide6.QtGui import QFontMetrics
        from app.reading import open_reader

        for rtl in (False, True):
            for text in ("가나", "가나다라마바사아자차" * 65):
                block = self.block((310, 170, 330, 190), text, vertical=True)
                block.truncated = True
                block.vertical_rtl = rtl
                block.full_translated_text = text
                state, _ = open_reader([block], (0, 0, 640, 360), 1, self.window.font(), 12)
                box = QRect(state.box)
                self.assertTrue(QRect(0, 0, 640, 360).contains(box))
                self.assertLess(box.width(), 24 * state.font.pixelSize() + 2 * state.padding)
                self.assertEqual(len(state.pages) > 1, len(text) > 2)
                if len(text) == 2:
                    self.assertLess(box.height(), 216)
                fm = QFontMetrics(state.font)
                body = QRect(0, 0, box.width(), box.height())
                self.window._reading = state
                for n, page in enumerate(state.pages):
                    if n:
                        self.assertTrue(self.window.toggle_expansion())
                    self.assertEqual(self.window._reading.box, box)
                    self.assertEqual(state.page, n)
                    for x, y, unit in page.glyphs:
                        self.assertTrue(body.contains(fm.tightBoundingRect(unit).translated(x, y)))
                    x, y, unit = page.glyphs[0]
                    first = fm.tightBoundingRect(unit).translated(x, y)
                    margin = body.right() - first.right() if rtl else first.left()
                    self.assertLessEqual(margin, state.padding + 3)

    def test_reader_skips_unfit_middle_block_and_closes(self):
        from app.reading import open_reader

        blocks = [self.block((i * 90, 0, i * 90 + 70, 10), "abc", vertical=i == 1)
                  for i in range(3)]
        for block in blocks:
            block.truncated = True
            block.full_translated_text = block.translated_text
        w = self.window
        w._text_blocks = blocks
        w._visible_bounds = (0, 0, 300, 20)
        w._text_font = (False, 22, 24)
        w._layout_ready = True
        self.assertTrue(w.toggle_expansion())
        self.assertEqual(w._reading.indices, [0, 2])
        self.assertEqual(w._reading.index, 0)
        self.assertTrue(w.toggle_expansion())
        self.assertEqual(w._reading.index, 2)
        self.assertTrue(w.toggle_expansion())
        self.assertIsNone(w._reading)
        self.assertFalse(w.reading_unavailable)
        self.assertEqual(open_reader(blocks[1:2], w._visible_bounds, 1, w.font(), 22), (None, True))

    def test_long_single_paragraph_preserves_ranges_and_graphemes(self):
        from app.reading import open_reader

        text = "  " + "가나다   word\t\te\u0301 👩\u200d💻  xyz " * 160
        for vertical in (False, True):
            block = self.block((10, 10, 30, 30), text, vertical=vertical)
            block.truncated = True
            block.full_translated_text = text
            state, _ = open_reader([block], (0, 0, 320, 200), 1, self.window.font(), 12)
            self.assertGreater(len(state.pages), 1)
            self.assertEqual("".join(text[p.start:p.end] for p in state.pages), text)
            drawn = [u for p in state.pages for _, _, line in p.glyphs
                     for u in reference._GRAPHEME.findall(line) if not u.isspace()]
            self.assertEqual(drawn, [u for u in reference._GRAPHEME.findall(text) if not u.isspace()])

    def test_patch_clears_skipped_overflow(self):
        blocks = [self.block((10, 10, 30, 30), text) for text in (" ", "abc")]
        blocks[1].preserve_source = True
        for block in blocks:
            block.truncated = True
            block.overflow_ink = block.xyxy
        build_overlay_patch(self.frame, self.mask, blocks, self.font, min_font_size=10, max_font_size=26)
        for block in blocks:
            self.assertFalse(block.truncated)
            self.assertIsNone(block.overflow_ink)

    def test_vertical_words_blank_column_and_direction(self):
        from app.reading import open_reader
        for rtl in (False, True):
            block = self.block((20, 20, 28, 28), "one two\n\nend", vertical=True)
            block.truncated = True
            block.vertical_rtl = rtl
            block.full_translated_text = block.translated_text
            state, _ = open_reader([block], (0, 0, 400, 210), 1, self.window.font(), 12)
            glyphs = state.pages[0].glyphs
            self.assertEqual("".join(g[2] for g in glyphs), "onetwoend")
            first = [(x, unit) for x, _, unit in glyphs[::3]]
            self.assertEqual([unit for _, unit in first], ["o", "t", "e"])
            self.assertEqual(first[0][0] > first[1][0], rtl)
            self.assertGreater(abs(first[2][0] - first[1][0]), abs(first[1][0] - first[0][0]))
