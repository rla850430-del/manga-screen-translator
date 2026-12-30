import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import diagnostics, machine_translation, ocr_assets, retention

NOW = 1800000000
BOUNDARY = NOW - 7 * 86400
OLD = BOUNDARY - 1


def stamp(path, when=OLD):
    os.utime(path, (when, when))
    return path


class RetentionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "base"
        self.temp = self.root / "temp"
        self.temp.mkdir()
        self.base.mkdir()
        clock = patch("time.time", return_value=NOW)
        clock.start()
        self.addCleanup(clock.stop)

    def file(self, name, when=OLD):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return stamp(path, when)

    def clean(self):
        retention._clean(self.base, self.temp)

    def test_updates(self):
        old, exact, recent, future = [
            self.file(f"temp/mst-update-abc_123{i}.zip", when)
            for i, when in enumerate((OLD, BOUNDARY, BOUNDARY + 1, NOW + 1))
        ]
        helper = "MangaScreenTranslatorUpdater.exe"
        fresh = self.file("temp/mst-updater-abcdefgh/" + helper)
        stamp(fresh.parent, NOW)
        expired = self.file("temp/mst-updater-abc_1234/" + helper, NOW)
        stamp(expired.parent)
        extra = self.file("temp/mst-updater-12345678/other")
        protected = self.file(extra.parent / helper)
        stamp(extra.parent)
        empty = self.temp / "mst-updater-87654321"
        empty.mkdir()
        stamp(empty)
        others = [self.file("temp/" + name) for name in (
            ".mst-update-abcdefgh.zip", "mst-update-ABCDEFGH.zip", "mst-update-abcdefg.zip",
        )]
        self.clean()
        for path in (old, expired.parent, empty):
            self.assertFalse(path.exists())
        for path in (exact, recent, future, fresh, extra, protected, *others):
            self.assertTrue(path.exists(), path)

    def test_download_layout_matches_model_constants(self):
        self.assertEqual(
            set(retention._MACHINE["model"]),
            {*machine_translation.MODEL_FILES, "LICENSE", "NOTICE.txt"},
        )
        directml = (
            f"hayai-directml-{ocr_assets.HAYAI_DML_VERSION}",
            *ocr_assets.HAYAI_DML_LEGACY_FOLDERS,
        )
        self.assertCountEqual(retention._DIRECTML, directml)
        root = self.base / ocr_assets.OCR_MODEL_DIR.name
        parts = [
            self.file(root / name / "tmpabcdefgh.part")
            for name in (*ocr_assets.ASSETS, *directml)
        ]
        self.clean()
        for path in parts:
            self.assertFalse(path.exists(), path)

    def test_downloads(self):
        part = "tmpab_12345.part"
        parts = [self.file(f"base/{name}/{part}") for name in (
            "translation-models", "ocr-models", "ocr-models/hayai-supernova", "ocr-models/pp-v6-medium",
        )]
        dml = "base/ocr-models/hayai-directml-fp32-v1"
        folders = [
            self.file("base/tmp12345678/model/model.bin").parent.parent,
            self.file(f"{dml}/tmp12345678/upstream.onnx").parent,
            self.file("base/dll-engines/engine-abcd1234/installed/J2KEngine.dll").parent.parent,
            self.file("base/tmp87654321/" + part).parent,
        ]
        active = self.file("base/tmpabcdef12/model/model.bin", NOW)
        unknown = self.file("base/tmpabcdef13/picture.png")
        archive = self.file(unknown.parent / "model.zip")
        protected = [self.file("base/" + name) for name in (
            "config.json", "config.json.broken-1", "machine-translation-model/model.bin",
            "translation-models/model.gguf", "ocr-models/custom/" + part, "custom/" + part,
            "model.incomplete-1/model.bin", ".mst-update-old/original", "google-usage.json",
        )]
        for folder in (*folders, active.parent.parent, unknown.parent):
            for child in folder.iterdir():
                if child.is_dir():
                    stamp(child)
            stamp(folder)
        self.clean()
        for path in (*parts, *folders):
            self.assertFalse(path.exists(), path)
        for path in (active, unknown, archive, *protected):
            self.assertTrue(path.exists(), path)

    def test_failure_continues(self):
        blocked = self.file("temp/mst-update-abcd1234.zip")
        other = self.file("base/ocr-models/tmpabcdefgh.part")
        unlink = Path.unlink

        def remove(path):
            if path == blocked:
                raise PermissionError
            unlink(path)

        with patch.object(Path, "unlink", remove):
            self.clean()
        self.assertTrue(blocked.exists())
        self.assertFalse(other.exists())

    def test_junction_above_logs_and_downloads(self):
        alias = self.root / "alias"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(self.base), str(alias))
            self.addCleanup(alias.rmdir)
        else:
            alias.symlink_to(self.base, target_is_directory=True)
        part = self.file("base/ocr-models/pp-v6-medium/tmpabcdefgh.part")
        update = self.file("base/temp/mst-update-abcdefgh.zip")
        retention._clean(alias, alias / "temp")
        self.assertFalse(part.exists())
        self.assertFalse(update.exists())

        logs = alias / "logs"
        for i in range(8):
            folder = logs / f"20260101T000000000000Z-{i}"
            self.file(folder / "app.jsonl", NOW)
            self.file(folder / ".active", NOW)
        session = diagnostics.DiagnosticSession(logs)
        self.addCleanup(session.close)
        session.inspect_previous()
        self.assertEqual(len(list(logs.iterdir())), 4)
        self.assertEqual(session.notice, "unclean")

    def test_unreadable_scan_reserves_space(self):
        session = diagnostics.DiagnosticSession(self.base)
        self.addCleanup(session.close)
        blocked, other = [
            self.file(f"base/20260101T000000000000Z-{i}/app.jsonl", NOW)
            for i in range(2)
        ]
        for log in (blocked, other):
            self.file(log.parent / ".active", NOW)
            log.write_text('{"event":"session.clean_exit"}')
            stamp(log, NOW)
        scan = os.scandir

        def guarded(path):
            if path == blocked.parent:
                raise PermissionError
            return scan(path)

        with patch.object(os, "scandir", guarded):
            session.inspect_previous()
        self.assertTrue(blocked.exists())
        self.assertFalse(other.exists())

    def test_links(self):
        target = self.file("original/tmpabcdefgh.part")
        nested = self.file("original/pp-v6-medium/tmpabcdefgh.part")
        link = self.base / "ocr-models"
        try:
            link.symlink_to(target.parent, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                raise
            import _winapi
            _winapi.CreateJunction(str(target.parent), str(link))
        self.clean()
        self.assertTrue(target.exists())
        self.assertTrue(nested.exists())
        self.assertTrue(link.exists())

    def test_diagnostic_age_and_notice(self):
        session = diagnostics.DiagnosticSession(self.base)
        self.addCleanup(session.close)
        crash = self.file("base/20260101T000000000000Z-1/app.jsonl").parent
        self.file(crash / ".active")
        self.file(crash / "fault.txt", NOW).write_bytes(b"fault")
        stamp(crash, NOW)
        missing = self.file("base/20260101T000000000000Z-2/.active").parent
        self.file(missing / ".noticed", NOW)
        stamp(missing, NOW)
        invalid = self.file("base/other/app.jsonl")
        for i, when in enumerate((BOUNDARY, NOW + 1)):
            log = self.file(f"base/20260101T000000000000Z-{i+3}/app.jsonl")
            log.write_text('{"event":"session.clean_exit"}')
            stamp(log, when)
            self.file(log.parent / ".active")
        session.inspect_previous()
        self.assertIsNone(session.previous)
        self.assertIsNone(session.notice)
        self.assertFalse(crash.exists())
        self.assertFalse(missing.exists())
        self.assertTrue(invalid.exists())
        self.assertEqual(len(list(self.base.iterdir())), 4)

    def test_locked_and_failed_sessions(self):
        session = diagnostics.DiagnosticSession(self.base)
        self.addCleanup(session.close)
        folder = self.file("base/20260101T000000000000Z-1/app.jsonl").parent
        lock = self.file(folder / ".active")
        with lock.open("r+b") as handle:
            diagnostics._lock_file(handle)
            session.inspect_previous()
        self.assertTrue(folder.exists())
        with patch("app.diagnostics.shutil.rmtree", side_effect=PermissionError) as remove:
            session.inspect_previous()
            remove.assert_called_once_with(folder)
        self.assertIsNone(session.notice)
        session.inspect_previous()
        self.assertFalse(folder.exists())

    def test_expired_engine_skips_size_check(self):
        session = diagnostics.DiagnosticSession(self.base)
        self.addCleanup(session.close)
        log = self.file("base/20260101T000000000000Z-1/app.jsonl")
        log.write_text('{"event":"child.unexpected_exit"}\n{"event":"session.clean_exit"}')
        stamp(log)
        self.file(log.parent / ".active")
        original = Path.iterdir

        def unreadable(path):
            if path == log.parent:
                raise PermissionError
            return original(path)

        with patch.object(Path, "iterdir", unreadable):
            session.inspect_previous()
        self.assertFalse(log.parent.exists())
        self.assertIsNone(session.previous)

    def test_worker_is_detached(self):
        with patch.object(retention.threading, "Thread") as thread:
            retention.start(self.base)
            self.assertTrue(thread.call_args.kwargs["daemon"])
            thread.return_value.start.assert_called_once_with()
            thread.return_value.join.assert_not_called()
            with patch.object(tempfile, "gettempdir", return_value=str(self.temp)), \
                    patch.object(retention, "_clean", side_effect=PermissionError) as clean:
                thread.call_args.kwargs["target"]()
                clean.assert_called_once_with(self.base, self.temp)
