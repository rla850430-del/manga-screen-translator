import asyncio
import hashlib
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import httpx
from PySide6.QtWidgets import QApplication, QMainWindow, QPushButton

from app import machine_translation as machine
from app.config import AppConfig
from app.installation import publish_installation
from app.main_window import MainWindow
from app.translation import dll_download as dll
from app.translation.llm import GemmaTranslator


class PriorityFixes(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "settings.json"

    def test_broken_settings_survive_next_save(self):
        self.path.write_bytes(b"{")
        with patch("app.config.diag.event") as event:
            config = AppConfig.load(self.path)
        event.assert_called_once_with("config.parse_failed")
        self.assertEqual(config, AppConfig())
        self.assertTrue(config.load_notice)
        config.save(self.path)
        self.assertFalse(AppConfig.load(self.path).load_notice)
        self.assertEqual(next(self.root.glob("settings.json.broken-*")).read_bytes(), b"{")

    def test_backup_failure_blocks_overwrite(self):
        self.path.write_bytes(b"\xff")
        with patch.object(Path, "rename", side_effect=PermissionError):
            AppConfig.load(self.path).save(self.path)
        self.assertEqual(self.path.read_bytes(), b"\xff")

    def test_failed_replace_preserves_original(self):
        self.path.write_bytes(b"{}")
        with patch("app.config.os.replace", side_effect=PermissionError), patch("app.config.diag.event") as event:
            self.assertFalse(AppConfig().save(self.path))
        event.assert_called_once_with("config.save_failed")
        self.assertEqual(self.path.read_bytes(), b"{}")
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_ollama_connection_save_notice_and_live_config(self):
        app = QApplication.instance() or QApplication([])
        cfg = AppConfig(embedded_local=False, ollama_url="http://localhost:11434")
        save = AppConfig.save
        with (
            patch.object(AppConfig, "load", return_value=cfg),
            patch.object(AppConfig, "save", lambda config: save(config, self.path)),
            patch.object(MainWindow, "_register_hotkeys"),
            patch.object(MainWindow, "_setup_tray"),
            patch.object(MainWindow, "_refresh_windows"),
            patch.object(MainWindow, "_refresh_models", return_value=True),
            patch("app.ui.backend.load_ollama_key", return_value=""),
            patch("app.ui.backend.load_google_key", return_value=""),
        ):
            window = MainWindow()
            window._worker = Mock()
            window.edit_ollama_url.setText("http://localhost:11435")
            window._connect_ollama()
            self.assertNotIn("저장하지 못했습니다", window.lbl_ollama_status.text())
            self.assertIn(b"http://localhost:11435", self.path.read_bytes())
            original = self.path.read_bytes()
            window.edit_ollama_url.setText("http://localhost:11436")
            window._worker.reset_mock()
            with patch("app.config.os.replace", side_effect=PermissionError) as replace:
                window._connect_ollama()
            replace.assert_called_once()
            self.assertIn("연결 설정을 저장하지 못했습니다", window.lbl_ollama_status.text())
            self.assertTrue(window.btn_refresh_models.isEnabled())
            self.assertEqual(self.path.read_bytes(), original)
            window._worker.update_config.assert_called_once_with(cfg)
            self.assertEqual(cfg.ollama_url, "http://localhost:11436")
            window._worker = None
            window.deleteLater()

    def test_invalid_mutable_defaults_are_independent(self):
        self.path.write_text("""{"dll_translation_paths": false, "user_presets": {
            "a": {"dll_translation_paths": [1], "user_presets": null},
            "b": {"dll_translation_paths": null, "user_presets": []}}}""")
        cfg = AppConfig.load(self.path)
        a, b = cfg.user_presets.values()
        a["dll_translation_paths"].append("one")
        a["user_presets"]["one"] = {}
        self.assertEqual(cfg.dll_translation_paths, [])
        self.assertEqual(b["dll_translation_paths"], [])
        self.assertEqual(b["user_presets"], {})
        self.assertIsNot(cfg.dll_translation_paths, b["dll_translation_paths"])

    def test_save_failure_still_hides_and_quits(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow.__new__(MainWindow)
        QMainWindow.__init__(window)
        window.config = AppConfig(close_to_tray=True)
        window._exit_requested = window._initial_size_pending = False
        window._tray = Mock()
        window._selector = window._model_download = window._worker = window._update_job = None
        window._pending_update = None
        window._unregister_hotkeys = Mock()
        window.overlay, window.region_outline = Mock(), Mock()
        window._collect_config = lambda: window.config.save(self.path)
        with patch("app.config.os.replace", side_effect=OSError), patch("app.main_window.QCoreApplication.quit") as quit_app:
            window.show()
            self.assertFalse(window.close())
            self.assertFalse(window.isVisible())
            quit_app.assert_not_called()
            window._quit_from_tray()
            window._tray.hide.assert_called_once()
            quit_app.assert_called_once()

    @unittest.skipUnless(os.name == "nt", "Windows ACL")
    def test_save_write_denied_returns_promptly(self):
        sid = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"])
        user = "*" + sid.strip().split(b'"')[-2].decode("ascii")
        self.path.write_bytes(b"{}")
        results = []
        writer = threading.Thread(target=lambda: results.append(AppConfig().save(self.path)), daemon=True)
        with patch("app.config.diag.event") as event:
            subprocess.run(["icacls", self.root, "/deny", user + ":(W)"], check=True, capture_output=True)
            try:
                writer.start()
                writer.join(2)
                self.assertEqual(len(results), 1)
                self.assertIs(results[0], False)
                event.assert_called_once_with("config.save_failed")
            finally:
                subprocess.run(["icacls", self.root, "/remove:d", user], check=True, capture_output=True)
                if writer.is_alive():
                    writer.join(2)
        self.assertEqual(self.path.read_bytes(), b"{}")
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_save_collision_preserves_existing_temp_file(self):
        existing = self.root / "same.tmp"
        existing.write_bytes(b"original")
        with patch("app.config.uuid4", return_value=Mock(hex="same")) as uuid, \
                patch("app.config.diag.event") as event:
            self.assertIs(AppConfig().save(self.path), False)
        uuid.assert_called_once_with()
        event.assert_called_once_with("config.save_failed")
        self.assertEqual(existing.read_bytes(), b"original")
        self.assertFalse(self.path.exists())

    def test_save_io_failures_return_false(self):
        for target in ("Path.mkdir", "Path.open", "os.fsync"):
            with self.subTest(target=target), patch("app.config." + target, side_effect=OSError), \
                    patch("app.config.diag.event") as event:
                self.assertFalse(AppConfig().save(self.path))
                event.assert_called_once_with("config.save_failed")
            self.assertFalse(list(self.root.iterdir()))

    def test_invalid_settings_and_presets_recover_individually(self):
        self.path.write_text("""{"capture_interval_ms": null, "min_font_size": "10",
            "max_font_size": true, "horizontal_expand_ratio": "2", "diff_threshold": NaN,
            "debounce_ms": 999999999999, "ui_language": "en",
            "user_presets": {"bad": null, "ok": {"diff_threshold": Infinity,
                "horizontal_expand_ratio": 2, "max_font_size": false, "allow_font_overflow": true}}}""")
        cfg = AppConfig.load(self.path)
        self.assertEqual(cfg.ui_language, "en")
        for key in ("capture_interval_ms", "min_font_size", "max_font_size",
                    "horizontal_expand_ratio", "diff_threshold", "debounce_ms"):
            self.assertEqual(getattr(cfg, key), getattr(AppConfig(), key))
        self.assertNotIn("bad", cfg.user_presets)
        preset = cfg.user_presets["ok"]
        self.assertEqual(preset["diff_threshold"], AppConfig.diff_threshold)
        self.assertEqual(preset["max_font_size"], AppConfig.max_font_size)
        self.assertEqual(preset["horizontal_expand_ratio"], 2)
        self.assertFalse(preset["ellipsize_long_text"])
        self.path.write_text('{"user_presets": null, "diff_threshold": 3}')
        cfg = AppConfig.load(self.path)
        self.assertEqual((cfg.user_presets, cfg.diff_threshold), ({}, 3))

    def test_retry_timeout_continues_next_batch(self):
        engine = Mock()
        engine.chat.side_effect = ["{}", TimeoutError(), '{"0":"z"}', '{"0":"x"}']
        translator = GemmaTranslator(embedded=engine)
        self.assertEqual(translator.translate_batch(["a", "b", "c"], max_blocks=2), ["a", "b", "z"])
        self.assertEqual(translator.translate_batch(["a", "c"]), ["x", "z"])
        self.assertEqual(engine.chat.call_count, 4)

    def test_google_error_row_recovers_on_validation(self):
        from PySide6.QtWidgets import QFormLayout, QLabel, QLineEdit
        from app.ui.backend import WindowBackendMixin

        app = QApplication.instance() or QApplication([])
        window = WindowBackendMixin()
        window._tr = lambda text: text
        window._google, window._machine, window._j2k = True, False, False
        window.edit_google_key = QLineEdit()
        window.lbl_ollama_status = QLabel()
        form = window.llm_form = QFormLayout()
        form.addRow(window.lbl_ollama_status)
        form.setRowVisible(window.lbl_ollama_status, False)
        with patch("app.ui.backend.load_google_key", return_value=""), patch("app.ui.backend.save_google_key") as save:
            self.assertFalse(window._validate_monitoring_backend())
            self.assertTrue(form.isRowVisible(window.lbl_ollama_status))
            save.assert_not_called()
            window.edit_google_key.setText("test")
            self.assertTrue(window._validate_monitoring_backend())
            save.assert_called_once_with("test")
            self.assertFalse(form.isRowVisible(window.lbl_ollama_status))
            self.assertFalse(window.lbl_ollama_status.text())

    def test_fallback_retries_both_engines(self):
        for embedded in (None, Mock()):
            for failure in (RuntimeError(), ""):
                translator = GemmaTranslator(embedded=embedded)
                with patch("app.translation.llm.request_chat") as chat:
                    request = embedded.chat if embedded else chat
                    request.side_effect = ["{}", failure, '{"0":"y"}']
                    self.assertEqual(translator.translate_batch(["x"]), ["x"])
                    self.assertEqual(translator.translate_batch(["x"]), ["y"])
                    self.assertEqual(translator.translate_batch(["x"]), ["y"])

    def test_model_reinstall_and_reuse(self):
        target = self.root / "model"
        target.mkdir()
        (target / machine.MODEL_FILES[0]).write_bytes(b"partial")

        def download(_, archive, *args):
            with ZipFile(archive, "w") as package:
                for name in (*machine.MODEL_FILES, "LICENSE", "NOTICE.txt"):
                    package.writestr(name, b"test")

        with patch.object(machine, "MODEL_DIR", target), patch.object(
            machine, "download_verified_model_file", side_effect=download
        ) as fetch:
            machine.download_machine_model(Mock(), lambda: False)
            self.assertTrue(machine.model_ready())
            self.assertEqual(list(self.root.glob("*.incomplete-*")), [])
            machine.download_machine_model(Mock(), lambda: False)
            fetch.assert_called_once()

    def test_rollback_on_publish_failure(self):
        target = self.root / "old"
        target.mkdir()
        (target / "original").touch()
        with self.assertRaises(OSError):
            publish_installation(self.root / "missing", target)
        self.assertTrue((target / "original").is_file())

    def test_dll_reinstall_and_verified_reuse(self):
        payload = b"good"
        spec = ("test", "https://test.invalid", hashlib.sha256(payload).hexdigest(), 4, "engine")
        target = self.root / "engine"
        target.mkdir()
        (target / "partial.dat").touch()
        stream = Mock(side_effect=lambda req: httpx.Response(200, stream=httpx.ByteStream(payload)))
        client = httpx.AsyncClient
        with patch.dict(dll.ENGINES, test=spec), patch(
            "httpx.AsyncClient", lambda **kw: client(transport=httpx.MockTransport(stream), **kw)
        ):
            for content in (None, b"bad!", b"x", payload):
                if content:
                    (target / "J2KEngine.dll").write_bytes(content)
                path = dll.download_dll_engine("test", Mock(), lambda: False, self.root)
                self.assertEqual(path.read_bytes(), payload)
                self.assertEqual(list(self.root.glob("*.incomplete-*")), [])
            self.assertEqual(stream.call_count, 3)

    def test_close_cancels_partial_update_then_closes_window(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow.__new__(MainWindow)
        QMainWindow.__init__(window)
        window._initial_size_pending = False
        window.config = AppConfig(close_to_tray=False)
        window._exit_requested = False
        window._tray = window._selector = window._model_download = window._worker = None
        window._pending_update = None
        window._ui_language = "ko"
        window._collect_config = Mock()
        window._unregister_hotkeys = Mock()
        window.overlay, window.region_outline = Mock(), Mock()
        window.btn_check_update = QPushButton(window)
        ready, resume = threading.Event(), threading.Event()

        async def chunks():
            yield b"a"
            ready.set()
            for _ in range(300):
                if resume.is_set():
                    break
                await asyncio.sleep(.01)
            yield b"b"

        transport = httpx.MockTransport(lambda req: httpx.Response(200, content=chunks()))
        client = httpx.AsyncClient
        with patch("httpx.AsyncClient", lambda **kw: client(transport=transport, **kw)), patch.object(
            tempfile, "tempdir", str(self.root)
        ):
            window.show()
            window._download_incremental(self.root, "tag", ("https://test.invalid", "", 2))
            job = window._update_job
            try:
                self.assertTrue(ready.wait(3))
                self.assertFalse(window.close())
                self.assertTrue(job.isInterruptionRequested())
                self.assertTrue(window.isVisible())
            finally:
                resume.set()
                self.assertTrue(job.wait(3000))
            app.processEvents()
            self.assertFalse(window.isVisible())
            self.assertIsNone(window._update_job)
            self.assertFalse(list(self.root.glob("mst-update-*")))

    def test_close_after_last_chunk_discards_completed_archive(self):
        window = Mock(_exit_requested=True, _pending_update=None)
        archive = self.root / "completed.zip"
        archive.write_bytes(b"done")
        job = Mock(archive=archive)
        with patch("app.ui.updates.shutil.copy2") as copy, patch("app.ui.updates.QMessageBox.warning") as warning:
            MainWindow._incremental_finished(window, self.root, "tag", ("mock", "", 4), job)
            copy.assert_not_called()
            warning.assert_not_called()
        self.assertIsNone(window._pending_update)
        self.assertIsNone(window._update_job)
        self.assertFalse(archive.exists())
        window.close.assert_called_once_with()
