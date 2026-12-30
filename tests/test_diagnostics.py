"""Exercise diagnostic files with isolated child processes and synthetic inputs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from app import diagnostics


def records(folder):
    return [json.loads(line) for line in (folder / "app.jsonl").read_bytes().splitlines()]


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.stamp = diagnostics._timestamp().strftime("%Y%m%dT%H%M%S%fZ")

    def test_log_button_notice(self):
        from PySide6.QtWidgets import QApplication, QStyle
        from app.ui.layout import WindowLayoutMixin
        from app.localization import retranslate_ui_text

        app = QApplication.instance() or QApplication([])
        window = Mock(_tr=lambda text: text)
        window.style.return_value = app.style()
        icons = {}
        for notice, prefix in (
            (None, ""),
            ("native", "지난번에 프로그램이 오류로 종료되었습니다.\n"),
            ("unclean", "지난번에 프로그램이 비정상적으로 종료되었습니다.\n"),
        ):
            with self.subTest(notice=notice), patch.object(diagnostics, "current") as session:
                session.take_notice.return_value = notice
                button = WindowLayoutMixin._build_log_button(window)
                self.assertEqual(button.text(), "")
                self.assertEqual(button.toolTip(), prefix + "로그 폴더 열기")
                self.assertFalse(button.icon().isNull())
                icons[notice] = button.icon().pixmap(16, 16).toImage()
                expected = QStyle.StandardPixmap.SP_MessageBoxWarning if prefix else QStyle.StandardPixmap.SP_FileIcon
                self.assertEqual(icons[notice], app.style().standardIcon(expected).pixmap(16, 16).toImage())
                for lang in ("en", "zh"):
                    tooltip = retranslate_ui_text(button.toolTip(), "ko", lang, fragments=True)
                    self.assertEqual(tooltip, "\n".join(
                        retranslate_ui_text(line, "ko", lang) for line in button.toolTip().splitlines()))
                session.take_notice.assert_called_once()
        self.assertNotEqual(icons[None], icons["native"])
        self.assertEqual(icons["native"], icons["unclean"])

    def start(self, limit=diagnostics.LOG_LIMIT):
        session = diagnostics.DiagnosticSession(self.root, log_limit=limit)
        self.addCleanup(session.close)
        return session

    def child(self, body):
        return subprocess.run(
            [sys.executable, "-c", body, str(self.root)],
            capture_output=True, timeout=20,
        )

    def test_shutdown_once_and_startup_failure(self):
        import main
        app, instance, session, install = Mock(), Mock(), Mock(), Mock()
        calls = []
        install.side_effect = lambda handler: calls.append("restore" if handler is None else "install")
        instance.close.side_effect = lambda: calls.append("release")
        session.finish.side_effect = lambda: calls.append("finish")

        def run_loop():
            quit_slot = app.aboutToQuit.connect.call_args.args[0]
            quit_slot()
            quit_slot()
            self.assertEqual(calls, ["install", "restore", "finish", "release"])
            return 0

        app.exec.side_effect = run_loop
        modules = {name: Mock() for name in (
            "app.rocm_runtime", "app.capture", "app.config", "app.single_instance",
            "app.updates", "app.main_window", "PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets",
        )}
        modules["app.config"].CONFIG_PATH = self.root / "config.json"
        modules["app.config"].AppConfig.notice_settings.return_value = (1, "ko")
        modules["app.config"].USAGE_NOTICE_VERSION = 1
        modules["app.single_instance"].SingleInstance.return_value = instance
        modules["PySide6.QtWidgets"].QApplication.return_value = app
        modules["PySide6.QtCore"].qInstallMessageHandler = install
        modules["deployment.smoke_test"] = Mock()
        with patch.dict(sys.modules, modules), patch.object(diagnostics, "current", session), \
                patch("app.retention.start") as cleanup, patch.dict(os.environ):
            self.assertEqual(main._run(session, None), 0)
            cleanup.assert_called_once_with(self.root)
            session._write.assert_called_with("event_loop.return", return_code=0, return_hex="0x00000000")
            calls.clear()
            session.inspect_previous.side_effect = SystemExit(1)
            with self.assertRaises(SystemExit):
                main._run(session, None)
            self.assertEqual(calls, ["install", "release", "restore"])
            instance.acquire.return_value = False
            main._run(None, None)
            main._run(None, self.root / "smoke")
            cleanup.assert_called_once_with(self.root)

    def old_folder(self, index, terminal=None):
        folder = self.root / f"{self.stamp}-{index}"
        folder.mkdir()
        (folder / ".active").touch()
        if terminal:
            (folder / "app.jsonl").write_text(json.dumps({"event": terminal}))
        return folder

    def test_latest_engine_exit_has_priority_without_app_notice(self):
        session = self.start()
        folders = [self.old_folder(i, "session.clean_exit") for i in range(6)]
        for folder in folders[:2]:
            log = folder / "app.jsonl"
            log.write_text('{"event":"child.unexpected_exit"}\n' + log.read_text())
        session._prune(notify=True)
        self.assertIsNone(session.notice)
        self.assertEqual([f for f in folders if f.exists()], [folders[1], *folders[-2:]])
        with patch.object(diagnostics, "TOTAL_LIMIT", session.size):
            session._prune()
        self.assertFalse(folders[1].exists())

    def test_missing_log_and_failed_replace_still_notify_and_count(self):
        session = self.start()
        old = self.old_folder(1, "session.clean_exit")
        crash = self.old_folder(2)
        fault = crash / "fault.txt"
        fault.write_bytes(b'  File "C:/private/example.py", line 3\n')
        with patch.object(Path, "replace", side_effect=PermissionError) as replace, \
                patch.object(diagnostics, "SESSION_LIMIT", 2):
            session.inspect_previous()
            replace.assert_called_once()
        self.assertEqual(session.take_notice(), "native")
        self.assertEqual(session.share_folder(), crash)
        self.assertFalse(old.exists())
        self.assertFalse((crash / "fault.tmp").exists())
        session.inspect_previous()
        self.assertNotIn(b"private", fault.read_bytes())
        with patch.object(diagnostics, "_replace") as write:
            session.inspect_previous()
            write.assert_not_called()

    def test_notice_marker_failure_still_shares_crash(self):
        session = self.start()
        crash = self.old_folder(1)
        session.inspect_previous()
        with patch.object(Path, "touch", side_effect=PermissionError):
            self.assertEqual(session.take_notice(), "unclean")
        self.assertEqual(session.share_folder(), crash)

    def test_noticed_crash_kept_but_shares_current_folder(self):
        session = self.start()
        crash = self.old_folder(1)
        (crash / ".noticed").touch()
        session.inspect_previous()
        self.assertIsNone(session.take_notice())
        self.assertEqual(session.share_folder(), session.folder)
        self.assertTrue(crash.exists())

    def test_failed_fault_rewrite_counts_original_bytes(self):
        session = self.start()
        old = self.old_folder(1, "session.clean_exit")
        crash = self.old_folder(2)
        (crash / "fault.txt").write_bytes(b'  File "C:/private/example.py", line 3\n' * 10)
        with patch.object(diagnostics, "_replace", side_effect=PermissionError), \
                patch.object(diagnostics, "TOTAL_LIMIT", session.size + 100):
            session.inspect_previous()
        self.assertTrue(crash.exists())
        self.assertFalse(old.exists())

    def test_init_rollback_and_old_folder_without_lock(self):
        with patch.object(diagnostics.faulthandler, "enable", side_effect=ValueError):
            self.assertIsNone(diagnostics.initialize(self.root))
        self.assertEqual(list(self.root.iterdir()), [])
        with patch.object(diagnostics, "log_root", side_effect=RuntimeError):
            self.assertIsNone(diagnostics.initialize())
        folder = self.root / "20260101T000000000000Z-1"
        folder.mkdir()
        with diagnostics._inactive(folder) as inactive:
            self.assertFalse(inactive)
        os.utime(folder, (100, 100))
        with diagnostics._inactive(folder) as inactive:
            self.assertTrue(inactive)

    def test_duplicate_does_not_displace_real_session(self):
        session = self.start()
        real = self.old_folder(1, "session.clean_exit")
        duplicate = self.old_folder(2, "duplicate_exit")
        with patch.object(diagnostics, "SESSION_LIMIT", 2):
            session.inspect_previous()
        self.assertTrue(real.exists())
        self.assertFalse(duplicate.exists())

    def test_partial_dll_lookup(self):
        with patch.object(diagnostics.diagnostics_windows, "snapshot_modules",
                          return_value=(["ok.dll"], 2)):
            session = self.start()
            entry = records(session.folder)[-1]
            self.assertEqual(entry["modules"], ["ok.dll"])
            self.assertEqual(entry["failures"], 2)
            session.snapshot("first_load")
            self.assertEqual(records(session.folder)[-1]["failures"], 2)

    def test_import_does_not_create_session(self):
        result = self.child(
            "import os, sys; os.environ['LOCALAPPDATA'] = sys.argv[1]; import main; "
            "assert 'PySide6' not in sys.modules"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_native_crash_is_shared_and_notified_once(self):
        result = self.child("""
import faulthandler, sys, threading
from app import diagnostics
s = diagnostics.initialize(sys.argv[1])
thread = threading.Thread(target=threading.Event().wait, daemon=True)
thread.start()
s.stage('qt.application', True)
exec(compile('faulthandler._sigsegv()', r'C:\\PRIVATE_PROFILE\\synthetic.py', 'exec'))
""")
        self.assertNotEqual(result.returncode, 0)
        previous, = self.root.iterdir()
        log, fault = previous / "app.jsonl", previous / "fault.txt"
        self.assertTrue(log.is_file())
        self.assertIn(b"PRIVATE_PROFILE", fault.read_bytes())
        self.assertIn(b"Thread", fault.read_bytes())
        with log.open("ab") as stream:
            stream.write(b'{"event":')
        restart = """
import sys
from app import diagnostics
s = diagnostics.initialize(sys.argv[1])
s.inspect_previous()
print(s.take_notice(), "current" if s.share_folder() == s.folder else s.share_folder().name)
s.finish()
"""
        first = self.child(restart)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout.decode().strip(), f"native {previous.name}")
        self.assertNotIn(b"PRIVATE_PROFILE", fault.read_bytes())
        self.assertIn(b"synthetic.py", fault.read_bytes())
        second = self.child(restart)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(second.stdout.decode().strip(), "None current")

    def test_rotation_preserves_anchors_and_dll_failure_keeps_base(self):
        with patch.object(diagnostics.diagnostics_windows, "snapshot_modules",
                          return_value=(["first.dll"], 0)) as probe:
            session = self.start(2600)
            session.stage("qt.application", True)
            probe.return_value = (["first.dll", "second.dll"], 0)
            session.snapshot("qt.application.before")
            probe.side_effect = OSError("PRIVATE_ERROR")
            session.snapshot("qt.application.after")
            entries = records(session.folder)
            self.assertEqual(entries[-1]["event"], "dll.partial")
            self.assertEqual(entries[-2]["added"], ["second.dll"])
            for index in range(100):
                session.stage("event_loop", False, return_code=index)
            entries = records(session.folder)
            self.assertLessEqual(session.log_path.stat().st_size, 2600)
            self.assertEqual(entries[0]["event"], "session.start")
            self.assertIn(["first.dll"], [e.get("modules") for e in entries])
            self.assertIn(["first.dll", "second.dll"], [e.get("modules") for e in entries])
            self.assertTrue(any(e["event"] == "stage.begin" for e in entries))
            self.assertEqual(entries[-1]["return_code"], 99)
            self.assertNotIn(b"PRIVATE_ERROR", session.log_path.read_bytes())

    def test_hooks_record_only_allowed_fields(self):
        with patch("sys.excepthook"), patch("threading.excepthook"):
            session = self.start()
            try:
                exec(compile("raise OSError(7, 'PRIVATE_URL', 'PRIVATE_KEY')",
                             r"C:\\PRIVATE_PROFILE\\synthetic.py", "exec"))
            except OSError:
                sys.excepthook(*sys.exc_info())
            session.qt_message("QtWarningMsg", "PRIVATE_QT_CATEGORY")
            entries = records(session.folder)
            self.assertEqual(entries[-2]["file"], "synthetic.py")
            self.assertEqual(entries[-2]["errno"], 7)
            self.assertEqual(entries[-1]["category"], "other")
            self.assertNotIn(b"PRIVATE_", session.log_path.read_bytes())

    def test_retention_prefers_latest_crash_and_skips_active(self):
        active = self.start()
        # A separate process owns each subsequent session and releases its lock on exit.
        for index in range(6):
            ending = "s.finish(duplicate=True)" if index == 5 else "s.finish()" if index else "os._exit(1)"
            result = self.child(
                "import os, sys; from app import diagnostics; "
                "s = diagnostics.initialize(sys.argv[1]); " + ending
            )
            self.assertEqual(result.returncode, 0 if index else 1, result.stderr)
        result = self.child(
            "import sys; from app import diagnostics; s = diagnostics.initialize(sys.argv[1]); "
            "s.inspect_previous(); print(s.take_notice()); s.finish()"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), b"unclean")
        self.assertTrue(active.folder.is_dir())
        self.assertEqual(len(list(self.root.iterdir())), diagnostics.SESSION_LIMIT + 1)


if __name__ == "__main__":
    unittest.main()
