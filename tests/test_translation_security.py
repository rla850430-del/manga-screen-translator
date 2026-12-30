import asyncio
import gzip
import os
import socket
import threading
import time
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

from app import diagnostics_windows
from app.embedded_engine import EmbeddedEngine, _verify_listener
from app.translation.http_limits import BODY_LIMIT
from app.translation.ollama import _without_rejected_think, list_ollama_model_infos, prepare_model, request_chat
from app.translation.parsing import _extract_json_object


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        server = self.server
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        server.requests.append((self.path, self.headers.get("Authorization"), body))
        mode = server.mode
        server.started.set()
        try:
            if mode == "wait":
                time.sleep(1.5)
            self.send_response(400 if mode == "error" else 200)
            if mode == "gzip":
                self.send_header("Content-Encoding", "gzip")
            elif mode == "empty_encoding":
                self.send_header("Content-Encoding", "")
            self.end_headers()
            if mode == "slow":
                for _ in range(60):
                    self.wfile.write(b" ")
                    time.sleep(.04)
            elif mode in ("large", "gzip", "error"):
                size = BODY_LIMIT * (2 if self.path == "/api/tags" else 1)
                data = b"PRIVATE".ljust(size + 1)
                self.wfile.write(gzip.compress(data) if mode == "gzip" else data)
            else:
                self.wfile.write(b'{"choices":[{"message":{"content":"ok"}}],"message":{"content":"ok"}}')
        except OSError:
            pass

    do_POST = do_GET


class LimitsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, args=(.02,), daemon=True).start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)

    def setUp(self):
        self.server.requests = []
        self.server.started = threading.Event()
        self.server.mode = "ok"

    def engine(self, pid):
        engine = EmbeddedEngine(compute="cpu")
        engine._url = self.url
        engine._process = Mock(pid=pid)
        engine._process.poll.return_value = None
        return engine

    def test_empty_content_encoding(self):
        self.server.mode = "empty_encoding"
        self.assertEqual(request_chat(self.url, {}, "", timeout=3), "ok")

    def test_deep_error_and_model_status(self):
        nested = "[" * 5000 + "]" * 5000
        self.assertIsNone(_without_rejected_think(httpx.Response(400, text=nested), {"think": False}))
        req = httpx.Request("GET", self.url + "/api/ps")
        warmup = Mock()
        with patch("app.translation.ollama.bounded_request", side_effect=[
            httpx.Response(200, text=nested, request=req),
            httpx.Response(200, json={"done": True}, request=httpx.Request("POST", self.url + "/api/generate")),
        ]):
            prepare_model(self.url, "gemma", "", lambda: False, warmup)
        warmup.assert_called_once_with()

    def test_deadline_during_slow_body(self):
        self.server.mode = "slow"
        start = time.monotonic()
        with self.assertRaises(httpx.TimeoutException):
            request_chat(self.url, {}, "", timeout=.3)
        self.assertTrue(self.server.started.is_set())
        self.assertLess(time.monotonic() - start, 1.2)

    @unittest.skipUnless(os.name == "nt", "Windows TCP table")
    def test_list_and_embedded_deadlines(self):
        self.server.mode = "slow"
        timeout = asyncio.timeout
        with patch("asyncio.timeout", side_effect=lambda seconds: timeout(.2)) as deadline:
            with self.assertRaises(httpx.TimeoutException):
                list_ollama_model_infos(self.url, raise_errors=True)
            deadline.assert_called_once_with(5.0)
            deadline.reset_mock()
            with self.assertRaises(httpx.TimeoutException):
                self.engine(os.getpid()).chat([], json_result=True)
            deadline.assert_called_once_with(90)

    def test_cancel_before_headers_and_during_body(self):
        for mode in ("wait", "slow"):
            self.server.mode = mode
            self.server.started.clear()
            start = time.monotonic()
            self.assertEqual(request_chat(self.url, {}, "", timeout=3,
                                          cancelled=self.server.started.is_set), "")
            self.assertLess(time.monotonic() - start, .8)

    def test_connect_cancellation(self):
        started = threading.Event()
        closed = threading.Event()

        async def pending(*args, **kwargs):
            started.set()
            try:
                await asyncio.sleep(2)
            finally:
                closed.set()

        with patch("httpx.AsyncHTTPTransport.handle_async_request", pending):
            self.assertEqual(request_chat(self.url, {}, "", timeout=3, cancelled=started.is_set), "")
        self.assertTrue(closed.is_set())

    @contextmanager
    def candidate(self, pid):
        engine = EmbeddedEngine(compute="cpu")
        process = Mock(pid=pid, stdout=None)
        process.poll.return_value = None
        # Substitute only the port-selection socket, leaving HTTP sockets intact.
        with (
            patch("app.embedded_engine.socket") as sockets,
            patch("app.embedded_engine.model_available", return_value=True),
            patch("app.embedded_engine.Path.is_file", return_value=True),
            patch("app.embedded_engine.model_path"),
            patch("app.embedded_engine.subprocess.Popen", return_value=process),
            patch("app.embedded_engine.ServerOutput"),
            patch("app.embedded_engine._attach_kill_on_close_job"),
        ):
            sockets.AF_INET = socket.AF_INET
            sockets.inet_aton = socket.inet_aton
            sockets.socket.return_value.__enter__.return_value.getsockname.return_value = self.server.server_address
            yield engine, process

    @unittest.skipUnless(os.name == "nt", "Windows TCP table")
    def test_health_wrong_owner_stops_candidate_without_credentials(self):
        with self.candidate(os.getppid()) as (engine, process):
            with self.assertRaises(RuntimeError):
                engine._start_process(None)
        self.assertEqual(self.server.requests, [])
        process.terminate.assert_called_once()
        self.assertIsNone(engine._process)

    def test_restart_waits_for_listener_despite_screen_change(self):
        changed = threading.Event()
        with self.candidate(os.getpid()) as (engine, process):
            def wait(seconds):
                self.assertEqual(seconds, .2)
                self.assertEqual(self.server.requests, [])
                changed.set()

            with (patch.object(engine._closed, "wait", side_effect=wait),
                  patch("app.embedded_engine._listener_pids",
                        side_effect=[set(), {process.pid}, {process.pid}]) as owners):
                self.assertEqual(engine.chat([{"content": "PRIVATE"}], json_result=False,
                                             cancelled=changed.is_set), "")
            self.assertEqual(owners.call_count, 3)
            self.assertIs(engine._process, process)
            self.assertEqual(engine.active_backend, "CPU")
            self.assertEqual(self.server.requests, [("/health", None, b"")])

    def test_stop_during_restart(self):
        with self.candidate(os.getpid()) as (engine, process):
            with (patch.object(engine._closed, "wait", side_effect=lambda _: engine.request_stop()),
                  patch("app.embedded_engine._listener_pids", side_effect=[set()])):
                self.assertEqual(engine.chat([], json_result=False), "")
            process.terminate.assert_called_once()
            self.assertEqual(self.server.requests, [])

    def test_health_table_failure_does_not_connect(self):
        with self.candidate(os.getpid()) as (engine, process):
            with (patch("app.embedded_engine._listener_pids", side_effect=OSError),
                  self.assertRaises(RuntimeError)):
                engine._start_process(None)
            process.terminate.assert_called_once()
            self.assertEqual(self.server.requests, [])

    def test_limits(self):
        for mode in ("large", "error", "gzip"):
            self.server.mode = mode
            with self.assertRaises(httpx.DecodingError) as error:
                request_chat(self.url, {}, "", timeout=3)
            self.assertNotIn("PRIVATE", str(error.exception))
        with self.assertRaises(httpx.DecodingError):
            list_ollama_model_infos(self.url, raise_errors=True)
        with self.assertRaises(httpx.DecodingError):
            prepare_model(self.url, "demo", "", lambda: False, lambda: None)
        with self.assertRaises(httpx.DecodingError):
            self.engine(os.getpid()).chat([], json_result=True)

    @unittest.skipUnless(os.name == "nt", "Windows TCP table")
    def test_owner_checked_for_every_chat(self):
        engine = self.engine(os.getpid())
        self.assertEqual(engine.chat([], json_result=True), "ok")
        self.assertEqual(self.server.requests[0][1], engine._headers["Authorization"])
        engine._process.pid = os.getppid()
        with self.assertRaises(RuntimeError):
            engine.chat([{"content": "PRIVATE"}], json_result=True)
        self.assertEqual(len(self.server.requests), 1)
        for owners in ({os.getppid(), os.getpid()}, set()):
            with patch("app.embedded_engine._listener_pids", return_value=owners):
                with self.assertRaises(RuntimeError):
                    _verify_listener(engine._process, self.server.server_port)

    @unittest.skipUnless(os.name == "nt", "Windows TCP table")
    def test_stop_before_headers(self):
        engine = self.engine(os.getpid())
        self.server.mode = "wait"

        def stop():
            if self.server.started.wait(1):
                engine.request_stop()

        threading.Thread(target=stop, daemon=True).start()
        start = time.monotonic()
        self.assertEqual(engine.chat([], json_result=True), "")
        self.assertLess(time.monotonic() - start, .8)

    @unittest.skipUnless(os.name == "nt", "Windows system directory")
    def test_driver_path(self):
        with patch("app.diagnostics_windows.subprocess.run", return_value=Mock(stdout="[]")) as run:
            diagnostics_windows.query_gpu_drivers()
        directory = Path(run.call_args.kwargs["cwd"])
        self.assertTrue(directory.is_absolute())
        self.assertEqual(Path(run.call_args.args[0][0]), directory / "WindowsPowerShell/v1.0/powershell.exe")

    def test_deep_json(self):
        nested = "[" * 5000 + "]" * 5000 + "}"
        self.assertIsNone(_extract_json_object('{"0":' + nested))
        self.assertEqual(_extract_json_object('{"0":"ok","1":' + nested), {"0": "ok"})
        self.assertIsNone(_extract_json_object('{"0":"ok","0":' + nested))
