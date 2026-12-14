from concurrent.futures import Future
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from app.capture import Rect, WindowCaptureBlockedError
from app.config import AppConfig
from app.worker import MonitorWorker


class WorkerCaptureAffinityTests(unittest.TestCase):
    def test_region_compares_both_sides_of_overlay_transition_then_retires_old_reference(self):
        rect = Rect(0, 0, 100, 100)
        original, folded, expanded, changed = [
            np.full((100, 100, 3), value, dtype=np.uint8)
            for value in (0, 64, 128, 255)
        ]
        for name, steps in (
            ("new composite during publication", (
                (0.0, (expanded,), expanded, 0.0),
                (0.1, (), folded, 0.1),
            )),
            ("two delayed paints", (
                (0.0, (expanded,), folded, 0.0),
                (0.1, (), folded, 0.1),
                (0.2, (), expanded, 0.2),
                (0.3, (), folded, 0.3),
            )),
            ("expiry uses capture start", (
                (0.0, (expanded,), folded, 0.0),
                (0.49, (), folded, 0.51),
                (0.51, (), folded, 0.51),
            )),
            ("rapid double toggle", (
                (0.0, (expanded, folded), expanded, 0.0),
                (0.1, (), folded, 0.1),
                (0.2, (), expanded, 0.2),
            )),
            ("unrelated change", (
                (0.0, (expanded,), changed, 0.0),
            )),
        ):
            with (
                self.subTest(name=name),
                patch("app.worker.TranslationPipeline") as pipeline,
                patch("app.worker.ScreenCapturer") as capturer,
                patch("app.worker.ThreadPoolExecutor") as executor,
                patch("app.worker.monitor_scale_for_rect", return_value=1),
            ):
                pipeline.return_value.embedded = None
                worker = MonitorWorker(AppConfig(automatic_translation=True, debounce_ms=0))
                worker.configure_region(rect)
                errors, invalidations, translated = [], [], []
                worker.error_occurred.connect(errors.append)
                worker.frame_invalidated.connect(lambda: invalidations.append(capture.call_count))

                def submit(process, frame, cancelled, dpr):
                    translated.append(frame)
                    result = Future()
                    result.set_result(SimpleNamespace(blocks=[], processing_ms=0))
                    return result

                executor.return_value.submit.side_effect = submit
                worker.frame_translated.connect(
                    lambda _, result, event, source: worker.set_overlay_reference(event, folded)
                )
                capture = capturer.return_value.grab

                now = 0.0
                expected_index = len(steps) + 2
                captures = iter(((0.0, (), original, 0.0),) * 2 + steps)

                def grab(_):
                    nonlocal now
                    _, publications, frame, now = next(captures)
                    for composite in publications:
                        worker.set_overlay_reference(worker._frame_cancel, composite)
                    return frame

                capture.side_effect = grab

                def wait(_):
                    nonlocal now
                    if capture.call_count >= expected_index:
                        worker.stop()
                    elif capture.call_count >= 2:
                        now = steps[capture.call_count - 2][0]

                with (
                    patch("app.worker.time", SimpleNamespace(monotonic=lambda: now)),
                    patch.object(worker._wake, "wait", side_effect=wait),
                ):
                    worker.run()
                self.assertEqual(errors, [])
                self.assertEqual(invalidations, [expected_index])
                self.assertEqual(len(translated), 2)
                np.testing.assert_array_equal(translated[-1], steps[-1][2])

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
