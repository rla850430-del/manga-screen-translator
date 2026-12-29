import asyncio
import gc
import json
import threading
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

import httpx
import numpy as np

from app.capture import Rect
from app.config import AppConfig
from app.embedded_engine import EmbeddedEngine
from app.languages import SOURCE_LANGUAGES
from app.local_hardware import GpuDevice
from app.pipeline import TranslationPipeline
from app.translation.llm import GemmaTranslator
from app.translation.ollama import OLLAMA_NUM_CTX, prepare_model, verify_ollama_cloud_chat
from app.ui.monitoring import WindowMonitoringMixin
from app.worker import MonitorWorker


URL = "http://localhost:11434"
MODEL = "qwen3.5:9b"


class OllamaPreparationTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.handler = Mock(side_effect=self.respond)
        transport = httpx.MockTransport(self.handler)
        async_client = httpx.AsyncClient
        for mock in (
            patch("app.translation.ollama._ollama_client",
                  side_effect=lambda *a, **kw: httpx.Client(transport=transport)),
            patch("app.translation.ollama.httpx.AsyncClient",
                  side_effect=lambda **kw: async_client(transport=transport, **kw)),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def respond(self, request):
        body = json.loads(request.content) if request.content else None
        self.calls.append((request.url.path, body))
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True, "response": ""})
        if json.dumps([{"id": 0, "text": "b"}]) not in body["messages"][-1]["content"]:
            content = '<think>batch reasoning</think>{"0": "translation"}'
        else:
            content = '<think>single reasoning</think>{"0":"fallback"}'
        return httpx.Response(200, json={"message": {"content": content, "thinking": "separate reasoning"}})

    def prepare(self):
        prepare_model(URL, MODEL, "", lambda: False, lambda: None)

    def test_warmup_batch_single_and_cloud_verification_use_generation_options(self):
        self.prepare()
        translator = GemmaTranslator(URL, MODEL)
        self.assertEqual(translator.translate_batch(["a", "b"]), ["translation", "fallback"])
        verify_ollama_cloud_chat("https://ollama.com/api", "test-key", "model:cloud")
        self.assertEqual([path for path, _ in self.calls],
                         ["/api/ps", "/api/generate", "/api/chat", "/api/chat", "/api/chat"])
        self.assertEqual(self.calls[1][1]["prompt"], "")
        self.assertEqual(self.calls[2][1]["format"], "json")
        self.assertEqual(self.calls[3][1]["format"], "json")
        self.assertEqual(self.calls[3][1]["options"]["temperature"], 0.2)
        for _, body in self.calls[1:]:
            self.assertEqual(body["options"]["num_ctx"], OLLAMA_NUM_CTX)
            self.assertIs(body["think"], False)
            self.assertNotIn("keep_alive", body)

    def test_residency_is_checked_for_each_frame_and_requires_matching_context(self):
        responses = iter((
            [{"name": MODEL, "context_length": OLLAMA_NUM_CTX}],
            [],
            [{"model": MODEL, "context_length": 2048}],
            [{"model": MODEL}],
            [{"name": "other:latest", "context_length": OLLAMA_NUM_CTX}],
            None,
        ))

        def respond(request):
            if request.url.path == "/api/ps":
                models = next(responses)
                if models is None:
                    return httpx.Response(500)
                return httpx.Response(200, json={"models": models})
            return self.respond(request)

        self.handler.side_effect = respond
        self.prepare()
        self.assertEqual(self.calls, [])
        for _ in range(5):
            self.prepare()
        self.assertEqual([path for path, _ in self.calls], ["/api/generate"] * 5)

    def test_residency_normalizes_names_and_skips_lookup_for_blank_model(self):
        def respond(request):
            if request.url.path == "/api/ps":
                return httpx.Response(200, json={"models": [
                    {"name": "", "context_length": OLLAMA_NUM_CTX},
                    {"model": " QWEN3.5:9B ", "context_length": OLLAMA_NUM_CTX},
                ]})
            return self.respond(request)

        self.handler.side_effect = respond
        self.prepare()
        self.assertEqual(self.calls, [])
        self.handler.reset_mock()
        prepare_model(URL, "  ", "", lambda: False, lambda: None)
        self.assertEqual(self.handler.call_args.args[0].url.path, "/api/generate")
        self.handler.assert_called_once()

    def test_only_an_explicit_think_rejection_retries_with_other_fields_identical(self):
        for code, error, retries in (
            (400, 'json: unknown field "think"', True),
            (422, "model does not support thinking", True),
            (422, "invalid thinking value", True),
            (400, "unsupported think mode", True),
            (400, "unknown thinking option", True),
            (400, "unknown field thinking", True),
            (400, "model not found", False),
            (401, 'unknown field "think"', False),
            (500, 'unknown field "think"', False),
        ):
            with self.subTest(code=code, error=error):
                bodies = []

                def respond(request):
                    body = json.loads(request.content)
                    bodies.append(body)
                    if len(bodies) == 1:
                        return httpx.Response(code, json={"error": error})
                    return self.respond(request)

                self.handler.side_effect = respond
                if retries:
                    self.assertEqual(GemmaTranslator(URL, MODEL).translate_batch(["a"]), ["translation"])
                    self.assertEqual(bodies, [dict(bodies[1], think=False), bodies[1]])
                    self.assertNotIn("think", bodies[1])
                else:
                    with self.assertRaises(RuntimeError):
                        GemmaTranslator(URL, MODEL).translate_batch(["a"])
                    self.assertEqual(len(bodies), 1)

    def test_warmup_requires_boolean_done_and_uses_same_compatibility_retry(self):
        def respond(request):
            if request.url.path == "/api/ps":
                return self.respond(request)
            body = json.loads(request.content)
            self.calls.append((request.url.path, body))
            if "think" in body:
                return httpx.Response(422, json={"error": "think is not supported"})
            return httpx.Response(200, json={"done": 1})

        self.handler.side_effect = respond
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertEqual([path for path, _ in self.calls], ["/api/ps", "/api/generate", "/api/generate"])
        self.assertEqual(self.calls[1][1], dict(self.calls[2][1], think=False))

    def test_cancel_interrupts_waiting_http_request(self):
        stopped = threading.Event()
        cancelled = threading.Event()

        async def respond(request):
            if request.url.path == "/api/ps":
                return httpx.Response(200, json={"models": []})
            stopped.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        self.handler.side_effect = respond
        prepare_model(URL, MODEL, "", stopped.is_set, lambda: None)
        self.assertTrue(cancelled.is_set())

    def test_compatibility_retry_shares_the_overall_deadline(self):
        timeout = asyncio.timeout
        requests = []

        async def respond(request):
            if request.url.path == "/api/ps":
                return httpx.Response(404)
            body = json.loads(request.content)
            requests.append(body)
            if "think" in body:
                return httpx.Response(400, json={"error": "unknown field think"})
            await asyncio.Future()

        self.handler.side_effect = respond
        with patch("app.translation.ollama.asyncio.timeout",
                   side_effect=lambda seconds: timeout(0.2 if seconds == 90.0 else seconds)) as deadlines:
            with self.assertRaises(TimeoutError):
                self.prepare()
        self.assertEqual([call.args for call in deadlines.call_args_list], [(90.0,), (3.0,)])
        self.assertEqual(requests[0], dict(requests[1], think=False))


class WorkerPreparationTests(unittest.TestCase):
    old_target = Rect(0, 0, 64, 64)
    new_target = Rect(64, 64, 64, 64)

    def wait_for_cancel(self, cancelled, started, interrupted):
        started.set()
        deadline = time.monotonic() + 2
        while not cancelled() and time.monotonic() < deadline:
            time.sleep(0.005)
        if cancelled():
            interrupted.set()

    def make_worker(self, route, *, manual=False):
        config = AppConfig(automatic_translation=not manual, debounce_ms=0, embedded_local=route != "ollama")
        self.calls = []
        pipeline = Mock(spec=TranslationPipeline)
        pipeline.config = config
        pipeline.embedded = Mock() if route in ("embedded", "parallel") else None
        pipeline.preparation_key.side_effect = lambda: (route, pipeline.config.model_name)
        pipeline.update_config.side_effect = lambda config: setattr(pipeline, "config", config)
        pipeline.load_auto_ocr_for_frame.return_value = False
        pipeline.ensure_loaded.side_effect = lambda: self.calls.append("ocr")
        if pipeline.embedded is not None:
            pipeline.embedded.prepare.side_effect = lambda *, cancelled: self.calls.append("parallel prepare")
        capturer = Mock()
        capturer.grab.side_effect = self.capture
        with (
            patch("app.worker.TranslationPipeline", return_value=pipeline),
            patch("app.worker.ScreenCapturer", return_value=capturer) as capture_factory,
            patch("app.worker.monitor_scale_for_rect", return_value=1) as scale,
        ):
            worker = MonitorWorker(config)
            pipeline.config = worker._config
        for name, mock in (("ScreenCapturer", capture_factory), ("monitor_scale_for_rect", scale)):
            context = patch(f"app.worker.{name}", mock)
            context.start()
            self.addCleanup(context.stop)
        worker.configure_region(self.old_target)
        self.pipeline, self.capturer = pipeline, capturer

        def process(frame, cancelled, dpr):
            self.calls.append(("frame", int(frame[0, 0, 0])))
            worker.stop()

        pipeline.process_frame.side_effect = process
        return worker

    def capture(self, rect):
        self.calls.append(("capture", rect))
        return np.full((64, 64, 3), 20 if rect == self.old_target else 200, dtype=np.uint8)

    def run_in_thread(self, worker):
        thread = threading.Thread(target=worker.run)
        thread.start()

        def finish():
            worker.stop()
            thread.join(3)
            self.assertFalse(thread.is_alive())

        self.addCleanup(finish)
        return thread

    def test_embedded_waits_before_ocr_and_captures_latest_target(self):
        worker = self.make_worker("embedded")
        started, release = threading.Event(), threading.Event()

        def prepare(*, cancelled):
            started.set()
            release.wait(2)
            self.calls.append(("health", cancelled()))

        self.pipeline.embedded.prepare.side_effect = prepare
        thread = self.run_in_thread(worker)
        self.assertTrue(started.wait(1))
        self.pipeline.ensure_loaded.assert_not_called()
        self.pipeline.process_frame.assert_not_called()
        self.capturer.grab.assert_not_called()
        worker.configure_region(self.new_target)
        release.set()
        thread.join(3)
        self.assertEqual(self.calls[-3:], ["ocr", ("capture", self.new_target), ("frame", 200)])
        self.assertEqual(self.calls[0], ("health", False))
        self.pipeline.embedded.prepare.assert_called_once()

    def test_window_switch_reuses_prepared_model_for_both_backends(self):
        for route in ("embedded", "ollama"):
            with self.subTest(route=route), (
                patch("app.worker.is_foreground_window", return_value=True)
            ), patch("app.worker.get_window_rect", return_value=self.new_target):
                worker = self.make_worker(route)
                warmups = []
                checked = []
                self.capturer.grab_selected_window.side_effect = lambda hwnd, rect: self.capture(rect)

                def prepare(cancelled, status=None):
                    if not warmups:
                        warmups.append(route)
                        worker.configure_window(123)
                        checked.append(cancelled())
                    elif route == "embedded":
                        warmups.append(route)

                if route == "embedded":
                    self.pipeline.embedded.prepare.side_effect = prepare
                else:
                    # Later /api/ps checks find the same model already resident.
                    self.pipeline.prepare_ollama.side_effect = prepare
                thread = self.run_in_thread(worker)
                thread.join(3)
                self.assertEqual(checked, [False])
                self.assertEqual(warmups, [route])
                self.capturer.grab.assert_not_called()
                self.capturer.grab_selected_window.assert_called_with(123, self.new_target)
                self.assertEqual(self.calls[-1], ("frame", 200))

    def test_manual_ollama_uses_new_model_after_switch_during_preparation(self):
        worker = self.make_worker("ollama", manual=True)
        worker.request_refresh(retry_preparation=True)
        old_model = self.pipeline.config.model_name
        new_model = "new:latest"
        started, interrupted = threading.Event(), threading.Event()

        def prepare(cancelled, status):
            model = self.pipeline.config.model_name
            self.calls.append(("ps", model))
            if model == old_model:
                self.wait_for_cancel(cancelled, started, interrupted)

        self.pipeline.prepare_ollama.side_effect = prepare
        thread = self.run_in_thread(worker)
        self.assertTrue(started.wait(1))
        self.pipeline.ensure_loaded.assert_not_called()
        self.pipeline.process_frame.assert_not_called()
        worker.update_config(replace(self.pipeline.config, model_name=new_model))
        self.assertTrue(interrupted.wait(1))
        thread.join(3)
        self.assertEqual(self.calls, [
            ("ps", old_model), ("ps", new_model), "ocr", ("capture", self.old_target),
            ("ps", new_model), ("capture", self.old_target), ("frame", 20),
        ])

    def test_stop_during_preparation_discards_response(self):
        worker = self.make_worker("ollama")
        started, interrupted = threading.Event(), threading.Event()

        def prepare(cancelled, status):
            self.wait_for_cancel(cancelled, started, interrupted)

        self.pipeline.prepare_ollama.side_effect = prepare
        thread = self.run_in_thread(worker)
        self.assertTrue(started.wait(3))
        worker.stop()
        self.assertTrue(interrupted.wait(1))
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(self.calls, [])

    def test_disabling_overlay_during_preparation_discards_response(self):
        worker = self.make_worker("ollama")
        started, interrupted = threading.Event(), threading.Event()

        def prepare(cancelled, status):
            self.wait_for_cancel(cancelled, started, interrupted)

        self.pipeline.prepare_ollama.side_effect = prepare
        thread = self.run_in_thread(worker)
        self.assertTrue(started.wait(1))
        worker.set_overlay_enabled(False)
        self.assertTrue(interrupted.wait(1))
        worker.stop()
        thread.join(3)
        self.assertEqual(self.calls, [])

    def test_probe_again_after_lazy_auto_ocr_and_before_each_submitted_frame(self):
        worker = self.make_worker("ollama")
        self.pipeline.prepare_ollama.side_effect = lambda *_: self.calls.append("ps")

        def load_auto(frame):
            first = self.pipeline.load_auto_ocr_for_frame.call_count == 1
            if first:
                self.calls.append("auto ocr")
            return first

        def process(frame, cancelled, dpr):
            self.calls.append("frame")
            if self.pipeline.process_frame.call_count == 1:
                worker.request_refresh()
            else:
                worker.stop()

        self.pipeline.load_auto_ocr_for_frame.side_effect = load_auto
        self.pipeline.process_frame.side_effect = process
        thread = self.run_in_thread(worker)
        thread.join(3)
        self.assertEqual([step for step in self.calls if isinstance(step, str)],
                         ["ps", "ocr", "ps", "auto ocr", "ps", "frame", "ps", "frame"])

    def test_failed_frame_releases_ocr_on_language_switch_while_running(self):
        worker = self.make_worker("ollama", manual=True)
        worker.configure_region(self.old_target, refresh=True)
        failed, changed = threading.Event(), threading.Event()
        pipeline = self.pipeline
        class OCR:
            def recognize(self, frame):
                raise RuntimeError("OCR failed")

        pipeline.ocr = OCR()
        old_ocr = ref(pipeline.ocr)
        language = next(lang for lang in SOURCE_LANGUAGES if lang != pipeline.config.source_language)

        def process(frame, cancelled, dpr):
            ocr = pipeline.ocr  # The failed Future's traceback keeps this local alive.
            ocr.recognize(frame)

        def update(config):
            pipeline.config = config
            if config.source_language == language:
                pipeline.ocr = None
                gc.collect()
                changed.set()

        # A recording Mock would itself retain the exception and traceback.
        def log_error(stage, exc):
            if stage == "pipeline_result" and str(exc) == "OCR failed":
                failed.set()

        pipeline.process_frame.side_effect = process
        pipeline.update_config.side_effect = update
        self.enterContext(patch("app.worker.diag.exception", new=log_error))
        thread = self.run_in_thread(worker)
        self.assertTrue(failed.wait(3))
        self.assertIsNotNone(old_ocr())
        worker.update_config(replace(pipeline.config, source_language=language))
        self.assertTrue(changed.wait(3))
        self.assertTrue(thread.is_alive())
        self.assertIsNone(old_ocr())

    def test_switch_waits_for_running_frame_even_after_its_cancellation(self):
        worker = self.make_worker("ollama")
        started, release = threading.Event(), threading.Event()
        new_model = "new:latest"
        self.pipeline.prepare_ollama.side_effect = lambda *_: self.calls.append(
            ("ps", self.pipeline.config.model_name)
        )

        def process(frame, cancelled, dpr):
            if self.pipeline.process_frame.call_count == 1:
                started.set()
                release.wait(3)
                self.calls.append("old frame finished")
            else:
                worker.stop()

        self.pipeline.process_frame.side_effect = process
        thread = self.run_in_thread(worker)
        try:
            self.assertTrue(started.wait(3))
            worker.update_config(replace(self.pipeline.config, model_name=new_model))
            self.pipeline.update_config.assert_not_called()
        finally:
            release.set()
        thread.join(3)
        self.assertLess(self.calls.index("old frame finished"), self.calls.index(("ps", new_model)))
        self.assertEqual(self.pipeline.process_frame.call_count, 2)

    def test_failed_preparation_retries_only_on_f10(self):
        worker = self.make_worker("ollama")
        self.pipeline.prepare_ollama.side_effect = [TimeoutError(), None, None]
        waits = 0
        errors = []
        worker.error_occurred.connect(errors.append)

        def wait(_):
            nonlocal waits
            waits += 1
            if waits <= 2:
                self.pipeline.prepare_ollama.assert_called_once()
                self.pipeline.ensure_loaded.assert_not_called()
                if waits == 1:
                    worker.request_refresh()
                else:
                    worker.request_refresh(retry_preparation=True)
            if waits > 5:
                worker.stop()

        with patch.object(worker._wake, "wait", side_effect=wait):
            worker.run()
        self.assertEqual(len(errors), 1)
        self.assertEqual(self.calls[-1], ("frame", 20))

    def test_parallel_cancel_reason_before_and_during_load(self):
        for phase, reason in (("before", "cancelled"), ("stop", "cancelled"), ("hide", "invalidated")):
            with self.subTest(phase=phase), patch("app.worker.diag.event") as event:
                worker = self.make_worker("parallel")
                if phase == "before":
                    worker.status_changed.connect(lambda text: worker.stop())
                elif phase == "stop":
                    self.pipeline.ensure_loaded.side_effect = worker.stop
                else:
                    self.pipeline.ensure_loaded.side_effect = lambda: worker.set_overlay_enabled(False)
                with patch.object(worker._wake, "wait", side_effect=lambda timeout: worker.stop()):
                    worker.run()
                reasons = [c.args[0] for c in event.call_args_list
                           if c.args[0] in ("prepare.cancelled", "prepare.invalidated")]
                self.assertEqual(reasons, ["prepare." + reason])
                self.assertEqual(self.pipeline.ensure_loaded.call_count, int(phase != "before"))
                self.pipeline.process_frame.assert_not_called()

    def test_parallel_diagnostic_attempt_survives_future_error(self):
        import tempfile
        from app import diagnostics as diag

        worker = self.make_worker("parallel")
        self.pipeline.embedded.prepare.side_effect = RuntimeError("PRIVATE_MODEL_KEY")
        with tempfile.TemporaryDirectory() as root:
            session = diag.initialize(root)
            try:
                with patch.object(worker._wake, "wait", side_effect=lambda timeout: worker.stop()):
                    worker.run()
                self.pipeline.process_frame.assert_not_called()
                data = session.log_path.read_text(encoding="utf8")
            finally:
                session.close()
        self.assertNotIn("PRIVATE_MODEL_KEY", data)
        rows = [json.loads(line) for line in data.splitlines()]
        events = {row["event"]: row for row in rows}
        names = ("load.begin", "pool.begin", "pool.end", "ocr.begin", "ocr.end", "exception")
        self.assertEqual(len({events[name]["attempt"] for name in names}), 1)
        self.assertNotEqual(events["pool.begin"]["thread_id"], events["ocr.begin"]["thread_id"])
        self.assertEqual(events["exception"]["stage"], "pool.result")

    def test_first_ocr_failure_waits_for_retry_and_records_last_step(self):
        import tempfile
        from app import diagnostics as diag

        worker = self.make_worker("embedded")
        self.pipeline.embedded.prepare.side_effect = None
        self.pipeline.ensure_loaded.side_effect = [RuntimeError("PRIVATE_OCR"), None]
        errors = []
        worker.error_occurred.connect(errors.append)

        waits = []

        def retry(timeout):
            if len(waits) < 3:
                waits.append((timeout, self.pipeline.ensure_loaded.call_count))
                worker.request_refresh(retry_preparation=len(waits) == 3)
            else:
                worker.stop()

        with tempfile.TemporaryDirectory() as root:
            session = diag.initialize(root)
            try:
                with patch.object(worker._wake, "wait", side_effect=retry):
                    worker.run()
                self.assertEqual(waits, [(0.2, 1)] * 3)
                self.assertEqual(self.pipeline.ensure_loaded.call_count, 2)
                self.assertEqual(len(errors), 1)
                data = session.log_path.read_text(encoding="utf8")
            finally:
                session.close()
        self.assertNotIn("PRIVATE_OCR", data)
        rows = [json.loads(line) for line in data.splitlines()]
        events = {row["event"]: row for row in rows}
        self.assertEqual(events["prepare.success"]["attempt"], events["exception"]["attempt"])
        self.assertIn("ocr.end", events)
        self.assertEqual(events["exception"]["stage"], "ocr.prepare")
        self.assertIn("load.failed", events)

    def test_auto_ocr_failure_waits_for_f10(self):
        worker = self.make_worker("ollama")
        self.pipeline.load_auto_ocr_for_frame.side_effect = [RuntimeError(), False]
        errors = []
        worker.error_occurred.connect(errors.append)
        waits = []

        def retry(timeout):
            if errors and self.pipeline.load_auto_ocr_for_frame.call_count == 1:
                waits.append(timeout)
                worker.request_refresh(retry_preparation=len(waits) == 2)
            if len(waits) > 2 or self.pipeline.load_auto_ocr_for_frame.call_count > 1:
                worker.stop()

        with patch.object(worker._wake, "wait", side_effect=retry):
            worker.run()
        self.assertEqual(waits, [0.2, 0.2])
        self.assertEqual(len(errors), 1)
        self.assertEqual(self.pipeline.load_auto_ocr_for_frame.call_count, 2)
        self.pipeline.ensure_loaded.assert_called_once()

    def test_parallel_ocr_failure_stops_and_restarts_monitoring(self):
        worker = self.make_worker("parallel")
        self.pipeline.ensure_loaded.side_effect = ValueError()
        errors = []
        worker.error_occurred.connect(errors.append)
        with patch.object(worker._wake, "wait", side_effect=lambda _: worker.stop()):
            worker.run()
        self.assertEqual(len(errors), 1)
        self.pipeline.ensure_loaded.assert_called_once()
        restarted = self.make_worker("parallel")
        thread = self.run_in_thread(restarted)
        thread.join(3)
        self.assertIn(("frame", 20), self.calls)

    def test_parallel_failure_waits_for_explicit_retry(self):
        worker = self.make_worker("parallel")
        errors = []
        worker.error_occurred.connect(errors.append)
        self.pipeline.embedded.prepare.side_effect = [OSError(), None]
        waits = []
        wait = worker._wake.wait

        def retry(timeout):
            if len(waits) >= 2:
                if timeout == 0.2:
                    worker.stop()
                return wait(timeout)
            waits.append(self.pipeline.embedded.prepare.call_count)
            worker.request_refresh(retry_preparation=len(waits) == 2)

        with patch.object(worker._wake, "wait", side_effect=retry):
            worker.run()
        self.assertEqual(waits[:2], [1, 1])
        self.assertEqual(len(errors), 1)
        self.assertEqual(self.pipeline.embedded.prepare.call_count, 2)
        self.pipeline.process_frame.assert_called_once()

    def test_frame_changes_keep_engine_preparation(self):
        for route in ("parallel", "embedded"):
            for action in ("region", "font"):
                with self.subTest(route=route, action=action):
                    worker = self.make_worker(route)
                    checks = []

                    def prepare(*, cancelled):
                        if action == "region":
                            worker.configure_region(self.new_target)
                        else:
                            worker.update_config(replace(worker._config, max_font_size=31))
                        checks.append(cancelled())

                    self.pipeline.embedded.prepare.side_effect = prepare
                    worker.run()
                    self.assertEqual(checks, [False])
                    target = self.new_target if action == "region" else self.old_target
                    self.assertIn(("capture", target), self.calls)
                    self.pipeline.process_frame.assert_called_once()

    def test_engine_failure_during_region_change_waits_for_retry(self):
        for route in ("parallel", "embedded"):
            with self.subTest(route=route):
                worker = self.make_worker(route)
                errors = []
                worker.error_occurred.connect(errors.append)

                def prepare(*, cancelled):
                    if self.pipeline.embedded.prepare.call_count > 1:
                        worker.stop()
                    worker.configure_region(self.new_target)
                    raise RuntimeError()

                self.pipeline.embedded.prepare.side_effect = prepare
                with patch.object(worker._wake, "wait", side_effect=lambda timeout: worker.stop()):
                    worker.run()
                self.pipeline.embedded.prepare.assert_called_once()
                self.assertEqual(len(errors), 1)
                self.pipeline.process_frame.assert_not_called()

    def test_engine_cancel_is_silent(self):
        for route in ("parallel", "embedded"):
            for action in ("hide", "settings", "stop"):
                with self.subTest(route=route, action=action):
                    self.check_engine_cancel(route, action)

    def check_engine_cancel(self, route, action):
        worker = self.make_worker(route)
        errors, checks = [], []
        worker.error_occurred.connect(errors.append)

        def prepare(*, cancelled):
            checks.append(cancelled())
            if action == "hide":
                worker.set_overlay_enabled(False)
            elif action == "settings":
                worker.update_config(replace(worker._config, embedded_model="changed"))
            else:
                worker.stop()
            checks.append(cancelled())
            worker.stop()
            raise RuntimeError()

        self.pipeline.embedded.prepare.side_effect = prepare
        worker.run()
        self.assertEqual(checks, [False, True])
        self.assertFalse(errors)
        self.pipeline.process_frame.assert_not_called()

    def test_parallel_path_keeps_old_order_and_does_not_warm_ollama(self):
        worker = self.make_worker("parallel")
        thread = self.run_in_thread(worker)
        thread.join(3)
        self.assertCountEqual(self.calls[:2], ["parallel prepare", "ocr"])
        self.assertEqual(self.calls[2:], [("capture", self.old_target), ("frame", 20)])
        self.pipeline.prepare_ollama.assert_not_called()

    def test_gpu_route_respects_saver_directml_cpu_and_cloud(self):
        for mode, cuda, directml, compute, ocr, endpoint, expected in (
            ("saver", True, 0, "auto", "auto", URL, "parallel"),
            ("auto", False, None, "auto", "auto", URL, "parallel"),
            ("auto", False, 0, "auto", "auto", URL, "ollama"),
            ("auto", True, 0, "auto", "cpu", URL, "parallel"),
            ("auto", True, 0, "auto", "auto", "https://ollama.com", "parallel"),
            ("auto", True, 0, "auto", "auto", "http://192.168.0.20:11434", "parallel"),
            ("auto", True, 0, "cpu", "auto", None, "parallel"),
            ("auto", True, 0, "gpu", "auto", None, "embedded"),
        ):
            with (
                self.subTest(mode=mode, cuda=cuda, directml=directml, ocr=ocr, endpoint=endpoint),
                patch("app.pipeline.torch.cuda.is_available", return_value=cuda),
                patch("app.pipeline.directml_device_id", return_value=directml),
                patch("app.pipeline.translation_gpu_candidates", return_value=[object()]),
                patch("app.pipeline.translation_hardware_profile", return_value=SimpleNamespace(gpu=None)),
            ):
                cfg = AppConfig(
                    embedded_local=endpoint is None, embedded_compute=compute,
                    embedded_memory_mode=mode, ocr_compute=ocr, use_gpu=False, fast_text_overlay=True,
                )
                embedded = Mock() if endpoint is None else None
                pipeline = TranslationPipeline(cfg, translation_factory=lambda _: (
                    GemmaTranslator(endpoint or URL, MODEL, embedded=embedded), embedded,
                ))
                self.assertEqual(pipeline.preparation_key()[0], expected)

    def test_config_updates_saver_and_ocr_devices(self):
        gpu = GpuDevice("Vulkan0", "Test GPU", 12)
        config = AppConfig()
        with (
            patch("app.pipeline.torch.cuda.is_available", return_value=True),
            patch("app.pipeline.translation_gpu_candidates", return_value=[gpu]),
            patch("app.pipeline.translation_hardware_profile", return_value=SimpleNamespace(gpu=gpu)),
        ):
            pipeline = TranslationPipeline(config, translation_factory=lambda _: (Mock(), Mock()))
            initial_key = pipeline.preparation_key()
            self.assertEqual(initial_key[0], "embedded")
            self.assertEqual((pipeline.device, pipeline.ocr_device), ("cuda", "cuda"))
            pipeline.detector = Mock()
            pipeline.manga_ocr = Mock()
            pipeline.rapid_ocrs["cached"] = Mock()
            pipeline.inpainter = Mock()
            saver = replace(config, embedded_memory_mode="saver")
            pipeline.update_config(saver)
            self.assertTrue(pipeline.low_vram)
            self.assertEqual((pipeline.device, pipeline.ocr_device), ("cpu", "cpu"))
            self.assertEqual(pipeline.preparation_key()[0], "parallel")
            self.assertIsNone(pipeline.detector)
            self.assertIsNone(pipeline.manga_ocr)
            self.assertIsNone(pipeline.inpainter)
            self.assertEqual(pipeline.rapid_ocrs, {})
            pipeline.update_config(config)
            self.assertFalse(pipeline.low_vram)
            self.assertEqual((pipeline.device, pipeline.ocr_device), ("cuda", "cuda"))
            self.assertEqual(pipeline.preparation_key(), initial_key)


class MonitoringLifecycleTests(unittest.TestCase):
    def test_embedded_cancellation_stops_loading_process_without_fallback(self):
        engine = EmbeddedEngine("mock", "auto")
        cancelled = threading.Event()
        gpu = GpuDevice("Vulkan0", "Test GPU", 12)
        process = Mock()
        process.poll.return_value = None
        job = Mock()
        with (
            patch("app.embedded_engine.model_available", return_value=True),
            patch("app.embedded_engine.translation_gpu_candidates", return_value=[gpu]),
            patch("app.embedded_engine.model_path"),
            patch("app.embedded_engine.Path.is_file", return_value=True),
            patch("app.embedded_engine.socket.socket") as socket,
            patch("app.embedded_engine.subprocess.Popen", return_value=process) as start,
            patch("app.embedded_engine._attach_kill_on_close_job", return_value=job),
            patch("app.embedded_engine.httpx.Client") as client,
        ):
            socket.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 12345)

            def health(*args, **kwargs):
                cancelled.set()
                return httpx.Response(503)

            client.return_value.__enter__.return_value.get.side_effect = health
            with self.assertRaises(RuntimeError):
                engine.prepare(cancelled=cancelled.is_set)
            start.assert_called_once()
            process.terminate.assert_called_once()
            job.Close.assert_called_once()
            self.assertIsNone(engine._process)

    def test_f9_during_stop_restarts_only_after_worker_finishes(self):
        ui = Mock()
        old_worker = ui._worker
        ui.sender.return_value = old_worker
        ui._worker_stopping = True
        ui._close_after_monitoring = False
        ui._restart_after_monitoring = False
        ui.combo_installed_dlls.count.return_value = 0
        ui._start_monitoring.side_effect = lambda: WindowMonitoringMixin._start_monitoring(ui)
        WindowMonitoringMixin._toggle_monitoring(ui)
        self.assertTrue(ui._restart_after_monitoring)
        self.assertIs(ui._worker, old_worker)
        ui._validate_monitoring_backend.assert_not_called()

        ui._start_monitoring.reset_mock()
        ui._start_monitoring.side_effect = lambda: self.assertIsNone(ui._worker)
        WindowMonitoringMixin._monitoring_finished(ui)
        ui._start_monitoring.assert_called_once()
        self.assertFalse(ui._restart_after_monitoring)

    def test_lama_alone_uses_gpu_preparation_and_updates_with_live_config(self):
        config = AppConfig(embedded_local=False, ollama_url=URL, ocr_compute="cpu",
                           use_gpu=True, fast_text_overlay=False)
        with (
            patch("app.pipeline.torch.cuda.is_available", return_value=True),
            patch("app.translation_backends.load_ollama_key", return_value=""),
        ):
            pipeline = TranslationPipeline(config, translation_factory=lambda _: (GemmaTranslator(URL, MODEL), None))
            self.assertEqual(pipeline.ocr_device, "cpu")
            self.assertEqual(pipeline.preparation_key()[0], "ollama")
            pipeline.update_config(replace(config, use_gpu=False))
            self.assertEqual(pipeline.device, "cpu")
            self.assertEqual(pipeline.preparation_key()[0], "parallel")
            pipeline.update_config(replace(config, ollama_url="http://server:11434"))
            self.assertEqual(pipeline.device, "cuda")
            self.assertEqual(pipeline.preparation_key()[0], "parallel")
