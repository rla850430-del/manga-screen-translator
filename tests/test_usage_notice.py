"""Exercise the startup gate with isolated settings and a real Qt event loop."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from app.config import AppConfig
from app.localization import localize
from app.ui.updates import AboutDialog
from app.ui.usage_notice import PARAGRAPHS, UsageNotice


class NoticeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "config.json"

    def test_version_and_presets(self):
        self.assertEqual(AppConfig.notice_settings(self.path), (0, "ko"))
        for value in (-1, True, "1", 1.5, None, 0, 1, 9):
            data = dict(usage_notice_version=value, ui_language="zh",
                        user_presets={"x": {"usage_notice_version": 8}})
            self.path.write_text(json.dumps(data))
            expected = value if type(value) is int and value > 0 else 0
            self.assertEqual(AppConfig.notice_settings(self.path), (expected, "zh"))
            config = AppConfig.load(self.path)
            self.assertEqual(config.usage_notice_version, expected)
            self.assertEqual(config.user_presets["x"], {})

    def test_only_two_keys_change(self):
        data = dict(ui_language="zh", future={"x": 3}, click_through=False, min_font_size=2)
        self.path.write_text(json.dumps(data))
        with patch.object(AppConfig, "load", wraps=AppConfig.load) as load:
            config, saved = AppConfig.acknowledge_notice("en", self.path)
            load.assert_called_once()
        self.assertTrue(saved)
        self.assertEqual(config.ui_language, "en")
        self.assertEqual(json.loads(self.path.read_text()), dict(data, ui_language="en", usage_notice_version=1))
        with patch("app.config.USAGE_NOTICE_VERSION", 2):
            self.assertLess(AppConfig.notice_settings(self.path)[0], 2)
            AppConfig.acknowledge_notice("en", self.path)
            self.assertEqual(AppConfig.notice_settings(self.path), (2, "en"))

    def test_broken_and_protected(self):
        self.path.write_bytes(b"{")
        with patch.object(Path, "rename", side_effect=PermissionError):
            config, saved = AppConfig.acknowledge_notice("zh", self.path)
            self.assertFalse(saved)
            self.assertTrue(config.load_notice)
            self.assertEqual(config.ui_language, "zh")
            self.assertEqual(self.path.read_bytes(), b"{")
            self.assertEqual(AppConfig.notice_settings(self.path), (0, "ko"))
        config, saved = AppConfig.acknowledge_notice("en", self.path)
        self.assertTrue(saved)
        self.assertTrue(config.load_notice)
        self.assertEqual(next(self.root.glob("*.broken-*")).read_bytes(), b"{")

    def test_languages_and_read_only(self):
        app = QApplication.instance() or QApplication([])
        dialog = UsageNotice("ko")
        dialog.resize(410, 220)
        dialog.show()
        for index, code in enumerate(("ko", "en", "zh")):
            dialog.languages.setCurrentIndex(index)
            dialog.body.document().size()
            self.assertEqual(dialog.body.toPlainText(), "\n\n".join(localize(code, p) for p in PARAGRAPHS))
            self.assertGreater(dialog.body.verticalScrollBar().maximum(), 0)
            self.assertFalse(dialog.start_button.isDefault())
            QTest.keyClick(dialog.start_button, Qt.Key.Key_Return)
            self.assertTrue(dialog.isVisible())
        dialog.close()
        for code, message in (("ko", "앱을 불러오는 중입니다. 잠시 기다려 주세요."),
                              ("en", "Loading the app. Please wait."),
                              ("zh", "正在加载应用，请稍候。")):
            notice = UsageNotice(code)
            notice.start_button.click()
            self.assertEqual(notice.status.text(), message)
        about = AboutDialog(lambda text: text)
        with patch.object(AppConfig, "save") as save:
            next(b for b in about.findChildren(QPushButton) if b.text() == "이용 안내").click()
            viewer = about.findChild(UsageNotice)
            self.assertTrue(viewer.body.isReadOnly())
            self.assertEqual(viewer.body.toPlainText(), "\n\n".join(PARAGRAPHS))
            self.assertFalse(hasattr(viewer, "start_button"))
            viewer.close()
            save.assert_not_called()
        about.close()

    def launch(self, action):
        (self.root / "sitecustomize.py").write_text(DRIVER, encoding="utf-8")
        env = dict(os.environ, LOCALAPPDATA=str(self.root), MANGA_TRANSLATOR_CONFIG_DIR=str(self.root),
                   QT_QPA_PLATFORM="offscreen", NOTICE_ACTION=action,
                   PYTHONPATH=os.pathsep.join((str(self.root), os.environ.get("PYTHONPATH", ""))))
        args = [sys.executable, "main.py"]
        if action == "smoke":
            args.extend(["--smoke-test", str(self.root / "result")])
        result = subprocess.run(args, cwd=Path(__file__).resolve().parents[1], env=env,
                                capture_output=True, timeout=30)
        if action in ("import_error", "constructor_error"):
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"LookupError: " + action.encode(), result.stderr)
            self.assertTrue(any(b"LookupError" in f.read_bytes() for f in self.root.rglob("app.jsonl")))
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"verified", result.stdout, result.stderr)

    def test_cancel_paths(self):
        self.path.write_bytes(b"broken")
        for action in ("exit", "escape", "close"):
            self.launch(action)
            self.assertEqual(self.path.read_bytes(), b"broken")
            self.assertFalse(list(self.root.glob("*.broken-*")))
            self.assertFalse(list(self.root.glob("*.tmp")))
        self.assertEqual(sum(b"session.clean_exit" in f.read_bytes()
                             for f in self.root.rglob("app.jsonl")), 3)

    def test_start_duplicate_and_restart(self):
        self.launch("start")
        self.assertEqual(AppConfig.notice_settings(self.path), (1, "en"))
        self.launch("again")

    def test_failed_save_and_smoke(self):
        self.launch("fail")
        self.assertFalse(self.path.exists())
        self.launch("smoke")
        self.assertFalse(self.path.exists())

    def test_import_error(self):
        self.launch("import_error")

    def test_constructor_error(self):
        self.launch("constructor_error")


# Loaded only by the child interpreter. Leave main.py and QApplication.exec intact.
DRIVER = r"""
import builtins, os, sys, threading, time
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest

action = os.environ["NOTICE_ACTION"]
original = QApplication.__init__

def initialize(self, *args):
    original(self, *args)
    from app.config import AppConfig
    from app.ui.usage_notice import UsageNotice, SAVE_FAILED
    from app.localization import localize
    from app.single_instance import SingleInstance
    from app.capture import ScreenCapturer
    from PySide6.QtNetwork import QNetworkAccessManager
    from contextlib import ExitStack
    from unittest.mock import patch
    from pathlib import Path
    loaded = []
    activated = []
    guards = ExitStack()
    calls = [guards.enter_context(patch(target)) for target in (
        "socket.socket.connect", "urllib.request.urlopen",
    )]
    for owner, name in ((ScreenCapturer, "grab"), (ScreenCapturer, "grab_selected_window"),
                        (QNetworkAccessManager, "get"), (QNetworkAccessManager, "post")):
        calls.append(guards.enter_context(patch.object(owner, name)))
    load = AppConfig.load
    def track(*args, **kwargs):
        loaded.append(True)
        return load(*args, **kwargs)
    AppConfig.load = staticmethod(track)
    restore = UsageNotice.restore
    def activate(dialog):
        activated.append(True)
        restore(dialog)
    UsageNotice.restore = activate

    def ready():
        from app.main_window import MainWindow
        prepare(MainWindow)

    def prepare(MainWindow):
        MainWindow._register_hotkeys = MainWindow._setup_tray = lambda self: None
        MainWindow._refresh_windows = lambda self: None
        init = MainWindow.__init__
        def construct(window, *args):
            assert threading.current_thread() is threading.main_thread()
            if action == "constructor_error":
                raise LookupError(action)
            init(window, *args)
            QTimer.singleShot(350, check)
        MainWindow.__init__ = construct

    def check():
        window = next(w for w in self.topLevelWidgets() if type(w).__name__ == "MainWindow")
        assert window.isVisible() and len(loaded) == 1
        assert window._ui_language == "en"
        assert self.quitOnLastWindowClosed() and not self.activeModalWidget()
        if action == "fail":
            assert localize("en", SAVE_FAILED) in window.lbl_status.text()
        if action == "start":
            assert len(ticks) >= 5 and activated == [True, True]
            assert handoff == [True]
            window.hide()
            duplicate = SingleInstance(Path(os.environ["MANGA_TRANSLATOR_CONFIG_DIR"]))
            assert not duplicate.acquire()
            QTest.qWait(150)
            assert window.isVisible()
        assert window.close()
        print("verified", flush=True)

    ticks, handoff = [], []
    importing = threading.Event()
    def delayed_import(name, *args, **kwargs):
        if name != "app.main_window":
            return real_import(name, *args, **kwargs)
        builtins.__import__ = real_import
        assert threading.current_thread() is not threading.main_thread()
        if action == "import_error":
            raise LookupError(action)
        if action == "start":
            importing.set()
            time.sleep(1)
            importing.clear()
        module = real_import(name, *args, **kwargs)
        prepare(module.MainWindow)
        return module
    real_import = builtins.__import__

    def interact():
        dialog = self.activeModalWidget()
        assert isinstance(dialog, UsageNotice) and not loaded
        assert not {"app.main_window", "app.worker", "app.ui.downloads"}.intersection(sys.modules)
        for call in calls:
            call.assert_not_called()
        guards.close()
        if action == "start":
            duplicate = SingleInstance(Path(os.environ["MANGA_TRANSLATOR_CONFIG_DIR"]))
            assert not duplicate.acquire()
            QTest.qWait(150)
            assert activated == [True] and self.activeModalWidget() is dialog
        if action in ("start", "fail", "import_error", "constructor_error"):
            builtins.__import__ = delayed_import
            if action == "fail":
                AppConfig._write = lambda *args: False
            dialog.languages.setCurrentIndex(1)
            dialog.start_button.click()
            assert dialog.status.isVisible() and dialog.status.text() == "Loading the app. Please wait."
            if action == "start":
                hide = dialog.hideEvent
                def hidden(event):
                    handoff.append(any(type(w).__name__ == "MainWindow" and w.isVisible()
                                       for w in self.topLevelWidgets()))
                    hide(event)
                dialog.hideEvent = hidden
                def tick():
                    if importing.is_set():
                        assert not any(w.isEnabled() for w in (dialog.languages, dialog.start_button, dialog.exit_button))
                        QTest.keyClick(dialog, Qt.Key.Key_Escape)
                        assert not dialog.close() and dialog.isVisible()
                        if not ticks:
                            duplicate = SingleInstance(Path(os.environ["MANGA_TRANSLATOR_CONFIG_DIR"]))
                            assert not duplicate.acquire()
                        ticks.append(True)
                timer = QTimer(dialog)
                timer.timeout.connect(tick)
                timer.start(75)
        else:
            if action == "escape":
                QTest.keyClick(dialog, Qt.Key.Key_Escape)
            elif action == "close":
                dialog.close()
            else:
                dialog.exit_button.click()
            print("verified", flush=True)

    if action in ("again", "smoke"):
        guards.close()
        ready()
        if action == "smoke":
            import deployment.smoke_test
            deployment.smoke_test.run_smoke_test = lambda *args: print("verified", flush=True) or 0
            AppConfig.notice_settings = lambda: sys.exit(9)
    else:
        QTimer.singleShot(1650 if action == "start" else 50, interact)

QApplication.__init__ = initialize
"""
