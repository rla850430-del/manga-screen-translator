import asyncio
import gzip
import hashlib
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from app.embedded_engine import download_verified_model_file
from app.translation import dll_download as dll
from app.ui.downloads import UpdateDownloadThread


URL = "https://test.invalid/start"
DATA = b"data" * 100


class VerifiedDownloads(unittest.TestCase):
    def fetch(self, kind, handler, cancelled=lambda: False, urls=URL):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        digest = hashlib.sha256(DATA).hexdigest()
        client = httpx.AsyncClient
        progress, errors = [], []

        def factory(**kwargs):
            self.assertEqual(kwargs["timeout"].read, 30)
            return client(transport=httpx.MockTransport(handler), **kwargs)

        with patch("httpx.AsyncClient", factory), patch.object(tempfile, "tempdir", str(root)):
            if kind == "dll":
                spec = ("test", URL, digest, len(DATA), "installed")
                with patch.dict(dll.ENGINES, test=spec):
                    try:
                        result = dll.download_dll_engine("test", progress.append, cancelled, root)
                    except (ValueError, httpx.HTTPStatusError) as exc:
                        errors.append(str(exc))
                        result = None
            else:
                job = UpdateDownloadThread((urls, digest, len(DATA)))
                job.failed.connect(errors.append)
                job.progress.connect(progress.append)
                with patch.object(job, "isInterruptionRequested", cancelled):
                    job.run()
                result = job.archive
        if result is None:
            self.assertEqual(list(root.iterdir()), [])
        else:
            self.assertEqual(result.read_bytes(), DATA)
        self.assertEqual(progress, sorted(set(progress)))
        return result, errors, progress

    def test_redirect_and_empty_encoding(self):
        async def chunks():
            for byte in DATA:
                yield bytes([byte])

        def handler(req):
            self.assertEqual(req.headers["accept-encoding"], "identity")
            if req.url.path == "/start":
                return httpx.Response(302, headers={"Location": "/end", "Content-Encoding": "gzip"})
            return httpx.Response(200, headers={"Content-Encoding": ""}, content=chunks())

        for kind in ("dll", "update"):
            result, errors, progress = self.fetch(kind, handler)
            self.assertIsNotNone(result)
            self.assertEqual(errors, [])
            self.assertEqual(progress[-2:], [99, 100])

    def test_rejections(self):
        for kind in ("dll", "update"):
            for status, headers, data, message in (
                (503, {"Content-Encoding": "gzip"}, DATA, "503"),
                (200, {"Content-Encoding": "gzip"}, gzip.compress(DATA), "checksum"),
                (302, {"Location": "http://test.invalid/end"}, DATA, "checksum"),
                (200, {}, DATA + b"x", "size"),
                (200, {}, DATA[:-1], "checksum"),
                (200, {}, DATA[::-1], "checksum"),
            ):
                def handler(req):
                    self.assertEqual(req.url.scheme, "https")
                    return httpx.Response(status, headers=headers, stream=httpx.ByteStream(data))

                with self.subTest(kind=kind, status=status, message=message):
                    result, errors, _ = self.fetch(kind, handler)
                    self.assertIsNone(result)
                    self.assertEqual(len(errors), 1)
                    self.assertIn(message, errors[0])

    def test_empty_errors(self):
        for error, message in ((httpx.ReadTimeout, "서버 응답을 확인하세요."),
                               (httpx.ConnectError, "ConnectError")):
            def handler(req):
                raise error("", request=req)

            with self.subTest(error=error):
                self.assertEqual(self.fetch("update", handler)[1], [message])
                with self.assertRaises(error) as caught:
                    self.fetch("dll", handler)
                self.assertEqual(str(caught.exception), message)

    def test_update_failure_during_cancel_and_locked_cleanup(self):
        for cancel in (True, False):
            with self.subTest(cancel=cancel), tempfile.TemporaryDirectory() as root:
                job = UpdateDownloadThread((URL, "", len(DATA)))
                errors = []
                job.failed.connect(errors.append)
                with patch.object(tempfile, "tempdir", root), patch.object(
                    job, "isInterruptionRequested", return_value=cancel
                ), patch("app.ui.downloads.download_verified", side_effect=ValueError("bad")), patch.object(
                    Path, "unlink", side_effect=PermissionError("locked")
                ) as unlink:
                    job.run()
                unlink.assert_called_once()
                self.assertEqual(errors, [] if cancel else ["bad"])
                self.assertIsNone(job.archive)

    def test_locked_model_cleanup_preserves_failure(self):
        metadata = {"url": URL, "bytes": len(DATA), "sha256": ""}
        with tempfile.TemporaryDirectory() as root, patch(
            "app.embedded_engine.download_verified", side_effect=ValueError("bad")
        ), patch.object(Path, "unlink", side_effect=PermissionError("locked")) as unlink:
            with self.assertRaisesRegex(ValueError, "bad"):
                download_verified_model_file(metadata, Path(root) / "model", lambda _: None, lambda: False)
            unlink.assert_called_once()

    def test_update_parts(self):
        def handler(req):
            data = DATA[:123] if req.url.path == "/start" else DATA[123:]
            return httpx.Response(200, stream=httpx.ByteStream(data))

        result, errors, progress = self.fetch("update", handler, urls=(URL, URL + "2"))
        self.assertIsNotNone(result)
        self.assertEqual(errors, [])
        self.assertEqual(progress, [30, 100])

    def test_cancel_slow_and_stalled(self):
        for kind, urls in (("dll", URL), ("update", URL), ("update", (URL, URL + "2"))):
            for stalled in (False, True):
                started = []

                async def chunks():
                    started.append(time.monotonic())
                    for _ in range(100):
                        yield b"x"
                        await asyncio.sleep(2 if stalled else .02)

                def handler(req):
                    if urls != URL and req.url.path == "/start":
                        return httpx.Response(200, stream=httpx.ByteStream(DATA[:123]))
                    return httpx.Response(200, content=chunks())

                with self.subTest(kind=kind, urls=urls, stalled=stalled):
                    result, errors, progress = self.fetch(kind, handler, lambda: bool(started), urls)
                    self.assertLess(time.monotonic() - started[0], 1)
                    self.assertIsNone(result)
                    self.assertEqual(errors, [])
                    self.assertNotIn(100, progress)
                    if urls != URL:
                        self.assertEqual(progress[0], 30)
