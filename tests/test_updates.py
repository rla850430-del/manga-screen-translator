import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from app.updates import available_update, incremental_asset

from deployment.create_update import create_update
from deployment.update_helper import apply_update, digest, safe_path


class UpdateTests(unittest.TestCase):
    def make_bundle(self, root, version, edition="standard"):
        root.mkdir()
        (root/"_internal").mkdir()
        (root/"release-info.json").write_text(json.dumps({"version": version, "edition": edition}),encoding="utf-8")
        (root/"MangaScreenTranslator.exe").write_bytes(b"executable")

    @patch("app.updates.APP_VERSION", "0.8.3")
    @patch("app.updates.APP_REVISION", 1)
    def test_matching_asset_and_notice(self):
        tag="v0.8.4"
        p=f"MangaScreenTranslator-Standard-{tag}-windows-x64-update-from-v0.8.3.zip"
        release={"tag_name":tag,"assets":[{"name":p,"state":"uploaded","digest":"sha256:"+"a"*64,"size":100},
                {"name":f"MangaScreenTranslator-NVIDIA-{tag}-windows-x64-setup-1.bin","state":"uploaded"}]}
        self.assertIn("setup_data_01", available_update(release,"cuda")[1])
        self.assertEqual(incremental_asset(release,tag,"standard")[1],"a"*64)
        self.assertIsNone(incremental_asset(release,tag,"cuda"))

    @patch("app.updates.APP_VERSION", "0.8.6")
    def test_each_edition_sees_only_its_own_files_and_repository(self):
        tag="v0.8.7"
        names=[f"MangaScreenTranslator-{e}-{tag}-windows-x64-{kind}"
               for e in ("Standard","NVIDIA","AMD-ROCm")
               for kind in ("setup.exe","setup-1.bin","setup-2.bin","portable.zip","portable-part2.zip")]
        release={"tag_name":tag,"assets":[{"name":n,"state":"uploaded"} for n in names]}
        for edition,marker in (("standard","Standard"),("cuda","NVIDIA"),("rocm","AMD-ROCm")):
            urls=available_update(release,edition)[1]
            self.assertEqual(set(urls),{"setup","setup_data_01","setup_data_02","portable_01","portable_02"})
            self.assertTrue(all(f"/MangaScreenTranslator-{marker}-" in u for u in urls.values()))
        self.assertIn("/manga-screen-translator/releases/",available_update(release,"standard")[1]["setup"])
        self.assertIn("/manga-screen-translator-nvidia/releases/",available_update(release,"cuda")[1]["setup"])
        self.assertIn("/manga-screen-translator-amd-rocm/releases/",available_update(release,"rocm")[1]["setup"])
        with self.assertRaises(ValueError):
            available_update(release,"vulkan")

    @patch("app.updates.APP_VERSION", "0.8.5")
    def test_pre_split_names_are_not_offered(self):
        # Pre-0.8.7 apps look for "...-v0.8.7-windows-x64-standard-setup.exe"; the split
        # releases must not match that, so an old CUDA app never offers the Standard installer.
        from app.editions import lookup
        tag="v0.8.7"
        name=lookup("standard").setup_name(tag)
        self.assertNotEqual(name,f"MangaScreenTranslator-{tag}-windows-x64-standard-setup.exe")
        legacy={"tag_name":tag,"assets":[{"name":f"MangaScreenTranslator-{tag}-windows-x64-standard-setup.exe","state":"uploaded"}]}
        self.assertEqual(available_update(legacy,"standard"),(tag,{}))

    def test_helper_accepts_rocm_and_keeps_edition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); old=root/"old"; new=root/"new"; other=root/"other"
            self.make_bundle(old,"v0.8.7","rocm");self.make_bundle(new,"v0.8.8","rocm")
            self.make_bundle(other,"v0.8.8","cuda")
            (old/"_internal/a.dll").write_bytes(b"old");(new/"_internal/a.dll").write_bytes(b"new")
            (other/"_internal/a.dll").write_bytes(b"new")
            with self.assertRaises(ValueError):
                create_update(old,other,root/"bad")  # never across editions
            package=create_update(old,new,root/"out")
            apply_update(old,package,digest(package),"v0.8.8")
            self.assertEqual(json.loads((old/"release-info.json").read_text()),{"version":"v0.8.8","edition":"rocm"})

    def test_patch_replaces_adds_deletes_and_preserves_user_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); old=root/"old"; new=root/"new"
            self.make_bundle(old,"v0.8.2");self.make_bundle(new,"v0.8.3")
            (old/"_internal/a.dll").write_bytes(b"old")
            (old/"_internal/rem.dll").write_bytes(b"remove")
            (new/"_internal/a.dll").write_bytes(b"new")
            (new/"_internal/add.dll").write_bytes(b"add")
            (old/"config.json").write_bytes(b"keep")
            package=create_update(old,new,root/"out")
            apply_update(old,package,digest(package),"v0.8.3")
            self.assertEqual((old/"_internal/a.dll").read_bytes(),b"new")
            self.assertEqual((old/"_internal/add.dll").read_bytes(),b"add")
            self.assertFalse((old/"_internal/rem.dll").exists())
            self.assertEqual((old/"config.json").read_bytes(),b"keep")
            self.assertEqual(json.loads((old/"release-info.json").read_text())["version"],"v0.8.3")

    def test_wrong_hash_and_modified_base_refuse_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); old=root/"old";new=root/"new"
            self.make_bundle(old,"v0.8.2");self.make_bundle(new,"v0.8.3")
            (old/"_internal/a.dll").write_bytes(b"old")
            (new/"_internal/a.dll").write_bytes(b"new")
            package=create_update(old,new,root/"out")
            with self.assertRaises(ValueError):
                apply_update(old,package,"0"*64,"v0.8.3")
            (old/"_internal/a.dll").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                apply_update(old,package,digest(package),"v0.8.3")
            self.assertEqual((old/"_internal/a.dll").read_bytes(),b"tampered")

    def test_reject_outside_application(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("../outside", "_internal/../../outside", "C:/Windows/foo", "config.json"):
                with self.assertRaises(ValueError):
                    safe_path(Path(tmp),name)


class AboutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def dialog(self, language="ko"):
        from app.localization import localize
        from app.ui.updates import AboutDialog
        from PySide6.QtWidgets import QPushButton
        dialog = AboutDialog(lambda key: localize(language, key))
        self.addCleanup(dialog.close)
        dialog.show()
        return dialog, {b.text(): b for b in dialog.findChildren(QPushButton)}

    def test_about_offline_and_translated(self):
        from app.i18n import en, zh
        from app.ui.updates import AboutDialog
        from app.localization import localize
        from PySide6.QtWidgets import QPushButton
        keys = set()
        with patch("socket.socket.connect") as connect, patch("PySide6.QtNetwork.QNetworkAccessManager.get") as get, \
                patch("PySide6.QtGui.QDesktopServices.openUrl") as opened:
            for lang in ("ko", "en", "zh"):
                dialog = AboutDialog(lambda key: keys.add(key) or localize(lang, key))
                dialog.show()
                self.assertEqual(dialog.windowTitle(), localize(lang, "앱 정보"))
                self.assertIn(localize(lang, "닫기"), [b.text() for b in dialog.findChildren(QPushButton)])
                dialog.close()
            connect.assert_not_called()
            get.assert_not_called()
            opened.assert_not_called()
        for key in keys | {"정보"}:
            self.assertEqual(localize("ko", key), key)
            for messages in (en.MESSAGES, zh.MESSAGES):
                self.assertTrue(messages[key])

    def test_about_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch("app.ui.updates.PROJECT_ROOT", Path(tmp)):
            dialog, buttons = self.dialog()
            for name in ("라이선스 전문 보기", "서드파티 고지 보기", "라이선스 폴더 열기"):
                self.assertFalse(buttons[name].isEnabled())
            with patch("PySide6.QtGui.QDesktopServices.openUrl", return_value=False):
                next(b for text, b in buttons.items() if text.startswith("https://")).click()
                self.assertTrue(dialog.error.isVisible())

    def test_about_unreadable_text(self):
        with tempfile.TemporaryDirectory() as tmp, patch("app.ui.updates.PROJECT_ROOT", Path(tmp)), \
                patch("PySide6.QtGui.QDesktopServices.openUrl") as opened:
            path = Path(tmp) / "LICENSE"
            path.write_bytes(b"\xff")
            dialog, buttons = self.dialog()
            buttons["라이선스 전문 보기"].click()
            self.assertTrue(dialog.error.isVisible())
            dialog.error.hide()
            with patch.object(Path, "read_text", side_effect=PermissionError):
                buttons["라이선스 전문 보기"].click()
            self.assertTrue(dialog.error.isVisible())
            opened.assert_not_called()

    def test_about_frozen_without_valid_marker(self):
        from app.updates import APP_VERSION, MARKER_FILE, REVISION_FILE
        from PySide6.QtWidgets import QLabel
        with tempfile.TemporaryDirectory() as tmp, patch("sys.frozen", True, create=True), \
                patch("sys.executable", str(Path(tmp) / "app.exe")), \
                patch("PySide6.QtGui.QDesktopServices.openUrl") as opened:
            revision = Path(tmp) / REVISION_FILE
            revision.parent.mkdir()
            for rev, suffix in ((1, ""), (2, "-r2")):
                if rev == 2:
                    (Path(tmp) / MARKER_FILE).write_text("{", encoding="utf-8")
                revision.write_text(json.dumps({"revision": rev}), encoding="utf-8")
                dialog, buttons = self.dialog()
                header = dialog.findChildren(QLabel)[0].text()
                self.assertTrue(header.endswith(f"v{APP_VERSION} (r{rev})"), header)
                tag = f"v{APP_VERSION}{suffix}"
                buttons[tag].click()
                self.assertTrue(opened.call_args.args[0].toString().endswith("/tree/" + tag))

    def test_about_source_and_distribution(self):
        from PySide6.QtWidgets import QPlainTextEdit
        from app.editions import SOURCE_REPOSITORY
        from app.updates import APP_VERSION
        from PySide6.QtWidgets import QLabel
        repo = "https://github.com/" + SOURCE_REPOSITORY
        tag = "v" + APP_VERSION
        with tempfile.TemporaryDirectory() as tmp, patch("PySide6.QtGui.QDesktopServices.openUrl") as opened:
            source, build = Path(tmp) / "src", Path(tmp) / "dist"
            for root in (source, build):
                (root / "licenses").mkdir(parents=True)
                for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
                    (root / name).write_text(f"전문 <{root.name}> {name}", encoding="utf-8")
            for edition, label in ((None, ""), ("standard", "Standard"), ("cuda", "NVIDIA"), ("rocm", "AMD ROCm")):
                root = build if edition else source
                (build / "release-info.json").write_text(json.dumps({"version": tag, "edition": edition}))
                with patch("sys.frozen", bool(edition), create=True), patch("sys.executable", str(build / "app.exe")), \
                        patch("app.ui.updates.PROJECT_ROOT", source):
                    dialog, buttons = self.dialog()
                buttons[repo].click()
                self.assertEqual(opened.call_args.args[0].toString(), repo)
                if edition:
                    self.assertTrue(any(label in item.text() for item in dialog.findChildren(QLabel)))
                    buttons[tag].click()
                    self.assertEqual(opened.call_args.args[0].toString(), repo + "/tree/" + tag)
                else:
                    self.assertNotIn(tag, buttons)
                opened.reset_mock()
                for title, path in (("라이선스 전문 보기", "LICENSE"), ("서드파티 고지 보기", "THIRD_PARTY_NOTICES.md")):
                    buttons[title].click()
                    editor = next(e for e in dialog.findChildren(QPlainTextEdit) if e.isVisible())
                    self.assertTrue(editor.isReadOnly())
                    self.assertEqual(editor.toPlainText(), f"전문 <{root.name}> {path}")
                    editor.window().close()
                opened.assert_not_called()
                buttons["라이선스 폴더 열기"].click()
                self.assertEqual(Path(opened.call_args.args[0].toLocalFile()), root / "licenses")


if __name__=="__main__":
    unittest.main()
