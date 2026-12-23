import hashlib
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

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
        with patch("app.config.os.replace", side_effect=PermissionError), self.assertRaises(OSError):
            AppConfig().save(self.path)
        self.assertEqual(self.path.read_bytes(), b"{}")
        self.assertEqual(list(self.root.iterdir()), [self.path])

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
        spec = ("test", "mock", hashlib.sha256(payload).hexdigest(), 4, "engine")
        target = self.root / "engine"
        target.mkdir()
        (target / "partial.dat").touch()
        with patch.dict(dll.ENGINES, test=spec), patch.object(dll.httpx, "stream") as stream:
            stream.return_value.__enter__.return_value.iter_bytes.return_value = [payload]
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

        def chunks(_):
            yield b"a"
            ready.set()
            resume.wait(3)
            yield b"b"

        with patch("app.ui.downloads.httpx.stream") as stream, patch.object(tempfile, "tempdir", str(self.root)):
            stream.return_value.__enter__.return_value.iter_bytes.side_effect = chunks
            window.show()
            window._download_incremental(self.root, "tag", ("mock", "", 2))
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
