import unittest
from ctypes import wintypes
from unittest.mock import patch

from app.capture import (
    Rect, ScreenCapturer, WDA_EXCLUDEFROMCAPTURE, WindowCaptureBlockedError,
    _can_capture_visible_window,
)


class WindowCaptureAffinityTests(unittest.TestCase):
    def setUp(self):
        self.hwnd = 123
        self.rect = Rect(0, 0, 100, 100)
        self.capturer = ScreenCapturer()
        self.get_affinity = self.enterContext(
            patch("app.capture.ctypes.windll.user32.GetWindowDisplayAffinity")
        )
        self.visible = self.enterContext(patch("app.capture._can_capture_visible_window"))
        self.desktop = self.enterContext(patch.object(self.capturer, "_grab_desktop_with_layers"))
        self.print_window = self.enterContext(patch("app.capture._grab_window"))

    def set_affinity(self, value):
        def get_affinity(hwnd, result):
            self.assertEqual(hwnd, self.hwnd)
            self.assertIsInstance(result._obj, wintypes.DWORD)
            result._obj.value = value
            return True

        self.get_affinity.side_effect = get_affinity

    def test_blocked_window_skips_both_capture_paths(self):
        for affinity in (0x1, WDA_EXCLUDEFROMCAPTURE):
            with self.subTest(affinity=affinity):
                self.set_affinity(affinity)
                with self.assertRaises(WindowCaptureBlockedError):
                    self.capturer.grab_selected_window(self.hwnd, self.rect)
                self.desktop.assert_not_called()
                self.print_window.assert_not_called()

    def test_unrestricted_visible_window_uses_desktop_capture(self):
        self.set_affinity(0)
        self.visible.return_value = True

        frame = self.capturer.grab_selected_window(self.hwnd, self.rect)

        self.assertIs(frame, self.desktop.return_value)
        self.desktop.assert_called_once_with(self.rect)
        self.print_window.assert_not_called()

    def test_failed_affinity_query_preserves_print_window_fallback(self):
        self.get_affinity.return_value = False
        self.visible.return_value = False

        frame = self.capturer.grab_selected_window(self.hwnd, self.rect)

        self.assertIs(frame, self.print_window.return_value)
        self.print_window.assert_called_once_with(self.hwnd, self.rect)
        self.desktop.assert_not_called()


class VisibleWindowAffinityTests(unittest.TestCase):
    def test_only_excluded_window_is_skipped(self):
        rect = Rect(0, 0, 100, 100)
        with (
            patch("app.capture.is_foreground_window", return_value=True),
            patch("app.capture.get_window_rect", return_value=rect),
            patch("app.capture.win32gui.GetWindow", side_effect=lambda hwnd, _: 456 if hwnd == 123 else 0),
            patch("app.capture.win32gui.IsWindowVisible", return_value=True),
            patch("app.capture.win32gui.IsIconic", return_value=False),
            patch("app.capture.win32gui.GetWindowRect", return_value=(0, 0, 80, 80)),
            patch("app.capture.ctypes.windll.dwmapi.DwmGetWindowAttribute"),
            patch("app.capture._get_window_display_affinity") as affinity,
        ):
            for value, expected in ((WDA_EXCLUDEFROMCAPTURE, True), (0x1, False), (None, False)):
                with self.subTest(affinity=value):
                    affinity.return_value = value
                    self.assertIs(_can_capture_visible_window(123, rect), expected)
