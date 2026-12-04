import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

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
        p=f"MangaScreenTranslator-{tag}-from-v0.8.3-windows-x64-standard-update.zip"
        release={"tag_name":tag,"assets":[{"name":p,"state":"uploaded","digest":"sha256:"+"a"*64,"size":100},
                {"name":f"MangaScreenTranslator-{tag}-windows-x64-nvidia-cuda-setup-1.bin","state":"uploaded"}]}
        self.assertIn("cuda_data_1", available_update(release)[1])
        self.assertEqual(incremental_asset(release,tag,"standard")[1],"a"*64)
        self.assertIsNone(incremental_asset(release,tag,"cuda"))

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


if __name__=="__main__":
    unittest.main()
