import unittest
from unittest.mock import patch

import numpy as np

from app.capture import Rect, WindowCaptureBlockedError
from app.config import AppConfig
from app.worker import MonitorWorker


class WorkerCaptureAffinityTests(unittest.TestCase):
    def run_captures(self, steps):
        rect = Rect(0, 0, 100, 100)
        errors, rectangles, statuses = [], [], []
        with (
            patch("app.worker.TranslationPipeline") as pipeline,
            patch("app.worker.ScreenCapturer") as capturer,
            patch("app.worker.is_foreground_window", return_value=True),
            patch("app.worker.get_window_rect", return_value=rect),
        ):
            pipeline.return_value.embedded = None
            worker = MonitorWorker(AppConfig(automatic_translation=False))
            worker.configure_window(123)
            worker.error_occurred.connect(errors.append)
            worker.rect_updated.connect(rectangles.append)
            worker.status_changed.connect(statuses.append)
            capture = capturer.return_value.grab_selected_window
            capture.side_effect = [
                WindowCaptureBlockedError() if blocked else np.zeros((100, 100, 3), dtype=np.uint8)
                for blocked, _ in steps
            ]
            actions = iter(action for _, action in steps)

            def after_capture_loop(_):
                action = next(actions)
                if action == "force":
                    worker.request_refresh()
                elif action == "switch":
                    worker.configure_window(456)
                elif action == "stop":
                    worker.stop()

            with patch.object(worker._wake, "wait", side_effect=after_capture_loop):
                worker.run()
            self.assertEqual(capture.call_count, len(steps))
        return rect, errors, rectangles, statuses

    def test_blocked_capture_hides_existing_overlay_and_reports_once(self):
        rect, errors, rectangles, statuses = self.run_captures([
            (False, None), (True, None), (True, None), (True, "stop"),
        ])
        self.assertEqual(len(errors), 1)
        self.assertEqual(rectangles, [rect, None])
        self.assertEqual(statuses.count("화면 캡처 차단됨"), 1)
        self.assertEqual(statuses[-1], "화면 캡처 차단됨")

    def test_recovery_restores_overlay_and_manual_waiting(self):
        rect, errors, rectangles, statuses = self.run_captures([
            (True, None), (True, None), (False, "stop"),
        ])
        self.assertEqual(len(errors), 1)
        self.assertEqual(rectangles, [rect])
        self.assertEqual(statuses[-2:], ["화면 캡처 차단됨", "수동 번역 대기 중 · F10"])

    def test_force_and_target_change_each_report_block_again(self):
        _, errors, rectangles, statuses = self.run_captures([
            (True, "force"), (True, None), (True, "switch"), (True, "stop"),
        ])
        self.assertEqual(len(errors), 3)
        self.assertEqual(rectangles, [])
        self.assertEqual(statuses.count("화면 캡처 차단됨"), 3)
