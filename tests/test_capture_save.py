import errno
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch

from PySide6.QtGui import QImage

from app.capture_save import CaptureSaver, save_png
from app.config import AppConfig
from app.ui.monitoring import WindowMonitoringMixin
from app.ui.settings import WindowSettingsMixin


class CaptureTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = str(self.root)
        self.when = datetime(2026, 12, 30, 12, 34, 56, 123456)
        self.image = QImage(13, 7, QImage.Format.Format_RGB32)
        self.image.fill(0xffaabbcc)
        self.image.setText("private", "private-text")

    def test_config(self):
        path = self.root / "config.json"
        cfg = AppConfig.load(path)
        self.assertFalse(cfg.capture_save_enabled or cfg.capture_notice_seen or cfg.capture_save_folder)
        valid = dict(capture_save_enabled=True, capture_save_folder=str(self.root / "missing"),
                     capture_notice_seen=True)
        for key, bad in (("capture_save_enabled", 1), ("capture_notice_seen", "true"),
                         ("capture_save_folder", 42), ("capture_save_folder", "relative")):
            path.write_text(json.dumps({**valid, key: bad, "max_font_size": 32}))
            cfg = AppConfig.load(path)
            self.assertFalse(cfg.capture_save_enabled)
            self.assertEqual(cfg.max_font_size, 32)
        path.write_text(json.dumps(dict(valid, user_presets={"test": valid})))
        cfg = AppConfig.load(path)
        self.assertTrue(cfg.capture_save_enabled)
        self.assertFalse(valid.keys() & cfg.user_presets["test"].keys())

    def test_collision_pixels_and_metadata(self):
        existing = self.root / "2026-12-30_123456.png"
        existing.write_bytes(b"original")
        for suffix in ("_123", "_123_2", "_123_3"):
            self.assertEqual(save_png(self.image, self.folder, self.when), "saved")
            path = self.root / (existing.stem + suffix + ".png")
            saved = QImage(str(path))
            self.assertEqual(saved.textKeys(), [])
            self.assertEqual(saved.convertToFormat(self.image.format()), self.image)
        self.assertEqual(existing.read_bytes(), b"original")

    @unittest.skipUnless(os.name == "nt", "Windows ACL")
    def test_write_denied_returns_promptly(self):
        sid = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"])
        user = "*" + sid.strip().split(b'"')[-2].decode("ascii")
        folder = self.root / "deny"
        folder.mkdir()
        results = []
        writer = Thread(target=lambda: results.append(save_png(self.image, str(folder), self.when)),
                        daemon=True)
        subprocess.run(["icacls", folder, "/deny", user + ":(W)"], check=True, capture_output=True)
        try:
            writer.start()
            writer.join(2)
            self.assertEqual(results, ["denied"])
        finally:
            subprocess.run(["icacls", folder, "/remove:d", user], check=True, capture_output=True)
            writer.join(2)
        self.assertEqual(list(folder.iterdir()), [])
        self.assertEqual(save_png(self.image, str(folder), self.when), "saved")

    def test_failures_clean_only_own_temp(self):
        other = self.root / "other.tmp"
        other.touch()
        self.assertEqual(save_png(self.image, str(self.root / "missing"), self.when), "missing")
        for target, exc, expected in (
            ("os.fsync", OSError(errno.ENOSPC, "private"), "full"),
            ("os.fsync", PermissionError(), "denied"),
            ("Image.Image.save", ValueError(), "encode"),
            ("os.fsync", OSError(), "error"),
        ):
            with patch("app.capture_save." + target, side_effect=exc):
                self.assertEqual(save_png(self.image, self.folder, self.when), expected)
            self.assertEqual(list(self.root.iterdir()), [other])

    def test_fifo_limit_and_shutdown(self):
        entered, release = Event(), Event()
        folders = []

        def write(image, folder, when):
            entered.set()
            release.wait(3)
            folders.append(folder)
            return "saved"

        saver = CaptureSaver()
        with patch("app.capture_save.save_png", side_effect=write):
            self.assertTrue(saver.submit(self.image, "0", self.when))
            self.assertTrue(entered.wait(2))
            for i in range(1, 5):
                self.assertTrue(saver.submit(self.image, str(i), self.when))
            self.assertFalse(saver.submit(self.image, "5", self.when))
            saver.close(timeout=0.01)
            self.assertFalse(saver.submit(self.image, "6", self.when))
            release.set()
            saver._thread.join(2)
            self.assertFalse(saver._thread.is_alive())
        self.assertEqual(folders, list("01234"))

    def test_settings_cancel_confirm_once_and_rollback(self):
        w = WindowSettingsMixin()
        w.config = AppConfig()
        w.config.save = Mock(return_value=True)
        w._tr = str
        w.chk_capture_save = Mock()
        w.capture_folder = Mock()
        w._capture_result = Mock()
        w._choose_capture_folder = Mock(return_value="")
        with patch("app.ui.settings.QMessageBox") as box:
            w._toggle_capture_save(True)
            box.assert_not_called()
            w._choose_capture_folder.return_value = self.folder
            cancel, accept = Mock(), Mock()
            box.return_value.addButton.side_effect = [cancel, accept, cancel, accept]
            box.return_value.clickedButton.side_effect = [cancel, accept]
            w._toggle_capture_save(True)
            self.assertFalse(w.config.capture_save_enabled)
            self.assertFalse(w.config.capture_notice_seen)
            w.config.save.assert_not_called()
            w._toggle_capture_save(True)
            self.assertTrue(w.config.capture_save_enabled)
            w._toggle_capture_save(False)
            w._toggle_capture_save(True)
            self.assertEqual(box.call_count, 2)
            w.config.save.return_value = False
            w._save_capture_settings(False, "")
            self.assertTrue(w.config.capture_save_enabled)
            self.assertEqual(w.config.capture_save_folder, self.folder)
            w._capture_result.assert_called_once_with("settings", "")

    @patch("app.ui.monitoring.QGuiApplication.clipboard")
    def test_copy_and_save_share_one_image(self, clipboard):
        w = WindowMonitoringMixin()
        w._exit_requested = False
        w.config = AppConfig(capture_save_folder=self.folder, capture_notice_seen=True)
        w._capture_saver = Mock()
        w._target_is_active = Mock(return_value=True)
        w.overlay = Mock()
        w.overlay.translated_image.return_value = self.image
        w.lbl_status = Mock()
        w.lbl_capture_result = Mock()
        w.btn_capture_open = Mock()
        w._tr = str
        w._copy_translated_image()
        w._capture_result("saved", self.folder)
        w.lbl_capture_result.clear.reset_mock()
        w._copy_translated_image()
        w.lbl_capture_result.clear.assert_called_once()
        w.btn_capture_open.setVisible.assert_called_with(False)
        self.assertEqual(w._capture_result_folder, "")
        w._capture_saver.submit.assert_not_called()
        w.config.capture_save_enabled = True
        w.overlay.translated_image.reset_mock()
        w._copy_translated_image()
        w.overlay.translated_image.assert_called_once()
        self.assertIs(w._capture_saver.submit.call_args.args[0], clipboard.return_value.setImage.call_args.args[0])
        w._target_is_active.return_value = False
        w._capture_result("saved", self.folder)
        w.lbl_capture_result.clear.reset_mock()
        w._copy_translated_image()
        w.lbl_capture_result.clear.assert_called_once()
        w.btn_capture_open.setVisible.assert_called_with(False)
        self.assertEqual(w._capture_result_folder, "")
        w._capture_saver.submit.assert_called_once()
