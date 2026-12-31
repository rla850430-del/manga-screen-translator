import asyncio
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from types import SimpleNamespace
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import httpx
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkProxy, QNetworkReply
from PySide6.QtWidgets import QApplication, QPushButton

from app import ollama_connection as keys

from app.config import AppConfig
from app.embedded_engine import download_verified_model_file
from app.translation.ollama import _without_rejected_think
from app.translation.parsing import _strip_thinking
from app.ui import updates
from deployment import update_helper as helper
from deployment.create_update import create_update


class ResponseTests(unittest.TestCase):
    def test_tags_and_large_inputs(self):
        self.assertEqual(_strip_thinking("  \u0130<THink>a<think>b</THINK>c</think><think>x "),
                         "\u0130c</think><think>x")
        for token in ("<think>", "think:", "unknown field " + " " * 8192):
            text = (token * (2**21 // len(token) + 1))[:2**21]
            response = httpx.Response(400, text=text)
            start = time.perf_counter()
            self.assertEqual(_strip_thinking(text), text.strip())
            self.assertIsNone(_without_rejected_think(response, {"think": False}))
            self.assertLess(time.perf_counter() - start, 1)

    def test_rejections(self):
        for error in ('unknown field: "think"', 'thinking is not supported', 'think: value invalid'):
            self.assertEqual(_without_rejected_think(httpx.Response(422, json={"error": error}),
                                                     {"think": False, "a": 1}), {"a": 1})
        self.assertIsNone(_without_rejected_think(httpx.Response(400, text="think:" + "x"*513 + "invalid"), {}))


    def test_large_nested_error(self):
        for prefix, expected in (("", {"a": 1}), (" " * 8192, None)):
            response = httpx.Response(400, json={"error": {"message": prefix + "Unknown parameter: 'think'"},
                                                 "padding": "x" * 9000})
            self.assertEqual(_without_rejected_think(response, {"think": False, "a": 1}), expected)


class AddressTests(unittest.TestCase):
    def test_saved_defaults_and_credentials(self):
        old = "http://localhost:11434"
        new = "http://127.0.0.1:11434"
        with tempfile.TemporaryDirectory() as tmp, patch("app.ollama_connection._load_key") as load, \
                patch("app.ollama_connection._save_key") as save:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps(dict(ollama_url=old, local_ollama_url=old+"/",
                                            user_presets={"a": {"ollama_url": old}})))
            load.return_value = ""
            cfg = AppConfig.load(path)
            self.assertEqual((cfg.ollama_url, cfg.local_ollama_url, cfg.user_presets["a"]["ollama_url"]),
                             (new, new, new))
            path.write_text("{}")
            self.assertEqual(AppConfig.load(path).local_ollama_url, new)
            for url in (old + "/api", old + "0", old + "/path"):
                path.write_text(json.dumps(dict(ollama_url=url, local_ollama_url=url)))
                cfg = AppConfig.load(path)
                self.assertEqual((cfg.ollama_url, cfg.local_ollama_url), (url, url))
            load.assert_not_called()
            save.assert_not_called()
            self.assertEqual(AppConfig(ollama_url=old).ollama_url, old)


    def test_key_fallback_and_failures(self):
        url = AppConfig.local_ollama_url
        old = keys._credential_target("http://localhost:11434")
        new = keys._credential_target(url)
        other = "https://other.invalid"
        store = {old: "legacy"}

        def write(target, value, service):
            if target == failing:
                raise OSError
            if value:
                store[target] = value
            else:
                store.pop(target, None)

        failing = None
        with patch.object(keys, "_load_key", side_effect=lambda t: store.get(t, "")), \
                patch.object(keys, "_save_key", side_effect=write):
            keys.save_google_key("google")
            keys.save_ollama_key(other, "other")
            self.assertEqual(keys.load_ollama_key(url), "legacy")
            failing = new
            keys.save_ollama_key(url, "")
            self.assertEqual(keys.load_ollama_key(url), "")
            store[old] = "legacy"
            for failing, value, expected in ((new, "new", "legacy"), (old, "new", "new"),
                                             (old, "", "new"), (new, "", "new")):
                with self.assertRaises(OSError):
                    keys.save_ollama_key(url, value)
                self.assertEqual(keys.load_ollama_key(url), expected)
            failing = None
            store[old] = "legacy"
            keys.save_ollama_key(url, "replacement")
            self.assertNotIn(old, store)
            self.assertEqual(keys.load_ollama_key(url), "replacement")
            store[old] = "legacy"
            keys.save_ollama_key(url, "")
            self.assertEqual(keys.load_ollama_key(url), "")
            self.assertNotIn(old, store)
            self.assertEqual(keys.load_google_key(), "google")
            self.assertEqual(keys.load_ollama_key(other), "other")


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.target = Path(self.enterContext(tempfile.TemporaryDirectory())) / "model"
        self.meta = dict(url="https://test.invalid/start", bytes=4, sha256=hashlib.sha256(b"data").hexdigest())
        self.progress = []

    def run_download(self, handler, cancelled=lambda: False):
        client = httpx.AsyncClient

        def factory(**kwargs):
            self.assertEqual(kwargs["timeout"].read, 30)
            return client(transport=httpx.MockTransport(handler), **kwargs)

        with patch("httpx.AsyncClient", factory):
            download_verified_model_file(self.meta, self.target, self.progress.append, cancelled)

    def test_cancel_slow_and_stalled(self):
        for stall in (True, False):
            started = []

            async def body():
                started.append(time.monotonic())
                while True:
                    yield b"x"
                    await asyncio.sleep(2 if stall else .02)

            self.meta["bytes"] = 1000
            self.run_download(lambda req: httpx.Response(200, content=body()), lambda: bool(started))
            self.assertLess(time.monotonic() - started[0], 1)
            self.assertEqual(list(self.target.parent.iterdir()), [])

    def test_redirect_encoding_size_and_hash(self):
        def handler(req):
            self.assertEqual(req.headers["accept-encoding"], "identity")
            if req.url.path == "/start":
                return httpx.Response(302, headers={"location": location, "Content-Encoding": "gzip"})
            self.assertEqual(req.url.scheme, "https")
            return httpx.Response(200, headers={"Content-Encoding": encoding}, stream=httpx.ByteStream(data))

        location = "https://cdn.invalid/end"
        encoding, data = "identity", b"data"
        self.run_download(handler)
        self.assertEqual(self.progress, [100])
        encoding = ""
        self.run_download(handler)
        with self.assertRaises(httpx.HTTPStatusError):
            self.run_download(lambda req: httpx.Response(503, headers={"Content-Encoding": "gzip"}))
        for encoding, data, location in (("gzip", b"data", location), ("identity", b"extra", location),
                                         ("identity", b"xxxx", location), ("identity", b"data", "http://test.invalid/end")):
            with self.assertRaises(RuntimeError):
                self.run_download(handler)
            self.assertEqual(self.target.read_bytes(), b"data")
            self.assertEqual(list(self.target.parent.iterdir()), [self.target])


class UpdateLimitTests(unittest.TestCase):
    def test_actual_read_limit(self):
        reply = Mock()
        reply.bytesAvailable.return_value = 0
        reply.read.return_value = b"{}".ljust(updates.UPDATE_FEED_LIMIT + 1)
        with self.assertRaises(ValueError):
            updates._read_feed(reply)

    def test_both_feed_limits(self):
        # Earlier window tests can leave Qt callbacks pending in the parent.
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, LOCALAPPDATA=tmp, MANGA_TRANSLATOR_CONFIG_DIR=tmp,
                       QT_QPA_PLATFORM="offscreen")
            result = subprocess.run(
                [sys.executable, "-c",
                 "import sys; sys.path.insert(0, 'tests'); "
                 "from test_security_limits import UpdateLimitTests; "
                 "UpdateLimitTests()._check_both_feed_limits(); print('feed limits verified')"],
                cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"feed limits verified", result.stdout.splitlines(), result.stderr)

    def _check_both_feed_limits(self):
        limit = updates.UPDATE_FEED_LIMIT

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                body = gzip.compress(b"{}".ljust(int(self.path[1:])), 1)
                self.send_response(200)
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        app = QApplication.instance() or QApplication([])
        manager = QNetworkAccessManager()
        manager.setProxy(QNetworkProxy(QNetworkProxy.NoProxy))
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, args=(.02,), daemon=True)
            thread.start()
            try:
                for repository in (True, False):
                    for size in (limit, limit + 1):
                        loop = QEventLoop()
                        timer = QTimer()
                        timer.setSingleShot(True)
                        timer.timeout.connect(loop.quit)
                        window = SimpleNamespace(_update_network=manager, btn_check_update=QPushButton(),
                                                 _tr=str, _show_repository_result=lambda *_: loop.quit(),
                                                 _show_update_result=lambda *_: loop.quit())
                        url = f"http://127.0.0.1:{server.server_port}/{size}"
                        edition = SimpleNamespace(feed_url=url, latest_release_api=url)
                        with patch.object(updates, "update_edition", return_value=edition):
                            updates.WindowUpdateMixin._request_update_feed(window, False, repository=repository)
                        reply = window._update_reply
                        self.assertEqual(reply.readBufferSize(), limit + 1)
                        timer.start(2000)
                        loop.exec()
                        self.assertTrue(timer.isActive())
                        timer.stop()
                        if size == limit:
                            self.assertEqual(reply.error(), QNetworkReply.NoError)
                            self.assertEqual(updates._read_feed(reply), {})
                        else:
                            self.assertEqual(reply.error(), QNetworkReply.OperationCanceledError)
                        reply.deleteLater()
            finally:
                server.shutdown()
                thread.join(1)

    def test_archive_preflight_and_actual_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, new = root / "old", root / "new"
            for folder, version in ((old, "v1.0.0"), (new, "v1.0.1")):
                folder.mkdir()
                (folder / helper.EXE).write_bytes(b"exe")
                (folder / helper.MARKER).write_text(json.dumps(dict(version=version, edition="cuda")))
            archive = create_update(old, new, root / "out")
            sha = helper.digest(archive)
            before = (old / helper.MARKER).read_bytes()
            for attr in ("MAX_MANIFEST_BYTES", "MAX_UNPACKED_BYTES"):
                with patch.object(helper, attr, 1), patch.object(helper.tempfile, "mkdtemp") as stage:
                    with self.assertRaisesRegex(ValueError, "size limit"):
                        helper.apply_update(old, archive, sha, "v1.0.1")
                    stage.assert_not_called()
            original = ZipFile.open

            def oversized(package, info):
                if info.filename.startswith("files/"):
                    return io.BytesIO(b"x" * (info.file_size + 1))
                return original(package, info)

            with patch.object(ZipFile, "open", oversized), self.assertRaisesRegex(ValueError, "file size"):
                helper.apply_update(old, archive, sha, "v1.0.1")
            self.assertEqual((old / helper.MARKER).read_bytes(), before)
