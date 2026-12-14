"""Manual region selection should request a single refresh only when allowed."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from app.capture import Rect
from app.config import AppConfig
from app.ui.monitoring import WindowMonitoringMixin
from app.worker import MonitorWorker


class ManualRegionRefreshTests(unittest.TestCase):
    def test_worker_requests_one_refresh_atomically(self):
        rect = Rect(30, 40, 100, 200)
        for automatic, overlay, background, explicit, expected in (
            (False, False, True, True, True),
            (False, True, True, True, True),
            (False, True, False, False, False),
            (False, False, False, True, False),
            (True, True, False, False, True),
        ):
            with self.subTest(automatic=automatic, overlay=overlay, background=background):
                with patch("app.worker.TranslationPipeline"):
                    worker = MonitorWorker(AppConfig(automatic_translation=automatic, show_overlay=overlay,
                                                     background_translation=background))
                worker.configure_region(rect, refresh=explicit)
                mode, hwnd, target, _, force, invalidate = worker._current_target()
                self.assertEqual((mode, hwnd, target, force, invalidate), ("region", None, rect, expected, True))
                self.assertFalse(worker._current_target()[4])
                worker.configure_region(None, refresh=explicit)
                self.assertFalse(worker._current_target()[4])

    def test_ui_region_selection_requests_refresh_for_manual_with_background_enabled(self):
        rect = Rect(10, 20, 50, 60)
        for automatic, background, expected in ((False, True, True), (False, False, False), (True, True, False)):
            with self.subTest(automatic=automatic, background=background):
                window = SimpleNamespace(
                    _selector=None, _worker=Mock(), _worker_stopping=False,
                    _watched_hwnd=None, _selected_region=None,
                    btn_clear_region=Mock(), chk_watch_region=Mock(), _foreground_timer=Mock(),
                    overlay=Mock(), _sync_region_outline=Mock(), combo_translation_mode=Mock(),
                    chk_background_translation=Mock(),
                )
                window.combo_translation_mode.currentData.return_value = automatic
                window.chk_background_translation.isChecked.return_value = background
                WindowMonitoringMixin._on_region_selected(window, rect)
                window._worker.configure_region.assert_called_once_with(rect, refresh=expected)
                window._worker.configure_region.reset_mock()
                WindowMonitoringMixin._on_region_selected(window, None)
                window._worker.configure_region.assert_not_called()


if __name__ == "__main__":
    unittest.main()
