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


if __name__=="__main__":
    unittest.main()
