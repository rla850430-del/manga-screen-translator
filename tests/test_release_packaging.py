"""Small, synthetic release trees; no real model or installer build required."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from deployment.create_update import create_update
from deployment.package_release import compile_installer, package_release
from deployment.release_bundle import (
    APP_FOLDER, REQUIRED_FILES, PortableSizeError, package_portable,
    stage_release, validate_tree,
)
from deployment.update_helper import apply_update, digest


def write_file(root: Path, name: str, data: bytes = b"test") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def make_build(root: Path, edition: str = "standard", version: str = "v1.0.0") -> Path:
    for name in REQUIRED_FILES:
        write_file(root, name)
    write_file(root, "release-info.json", json.dumps({"version": version, "edition": edition}).encode())
    for name in ("DirectML.dll", "_sqlite3.pyd", "win32job.pyd"):
        write_file(root, f"_internal/{name}")
    if edition == "rocm":
        write_file(root, "_internal/torch/lib/torch_hip.dll", b"rocm")
    if edition == "cuda":
        write_file(root, "_internal/torch/lib/torch_cuda.dll", b"cuda")
        write_file(root, "_internal/torch_cuda.dll", b"cuda")
        write_file(root, "_internal/torch/lib/c10.dll", b"nested")
        write_file(root, "_internal/c10.dll", b"not identical")
    return root


class ReleasePackagingTests(unittest.TestCase):
    def test_canonical_cuda_stage_keeps_source_and_only_exact_duplicates_removed(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            build = make_build(root / "build", "cuda")
            with self.assertRaisesRegex(ValueError, "canonical release stage"):
                validate_tree(build, require_canonical=True)
            stage = stage_release(build, root / "stage")
            self.assertTrue((build / "_internal/torch_cuda.dll").is_file())
            self.assertFalse((stage / "_internal/torch_cuda.dll").exists())
            self.assertTrue((stage / "_internal/torch/lib/torch_cuda.dll").is_file())
            self.assertTrue((stage / "_internal/c10.dll").is_file())
            self.assertTrue((stage / "_internal/torch/lib/c10.dll").is_file())
            with self.assertRaises(FileExistsError):
                stage_release(build, stage)

    def test_private_files_and_incorrect_edition_are_refused(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            build = make_build(root / "build")
            with self.assertRaisesRegex(ValueError, "edition mismatch"):
                validate_tree(build, edition="cuda")
            write_file(build, "_internal/translation-models/personal.gguf")
            with self.assertRaisesRegex(ValueError, "private file"):
                stage_release(build, root / "stage")

    def test_portable_parts_contain_canonical_tree_without_duplicate_members(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            stage = stage_release(make_build(root / "build", "cuda"), root / "stage")
            paths = package_portable(stage, root / "outputs")
            self.assertEqual([path.name for path in paths], [
                "MangaScreenTranslator-NVIDIA-v1.0.0-windows-x64-portable-part1.zip",
                "MangaScreenTranslator-NVIDIA-v1.0.0-windows-x64-portable-part2.zip",
            ])
            names = set()
            for index, path in enumerate(paths):
                with ZipFile(path) as archive:
                    self.assertIsNone(archive.testzip())
                    members = set(archive.namelist())
                    if index == 0:
                        self.assertIn(f"{APP_FOLDER}/MangaScreenTranslator.exe", members)
                    self.assertFalse(members & names)
                    names.update(members)
            self.assertEqual(names, {f"{APP_FOLDER}/{name}" for name in validate_tree(stage)})

    def test_over_limit_output_does_not_replace_existing_asset(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            build = make_build(root / "build")
            output = root / "outputs"
            name = "MangaScreenTranslator-Standard-v1.0.0-windows-x64-portable.zip"
            existing = write_file(output, name, b"existing output")
            with patch("deployment.release_bundle.PORTABLE_LIMIT", 128):
                with self.assertRaises(PortableSizeError):
                    package_portable(build, output)
            self.assertEqual(existing.read_bytes(), b"existing output")

    def test_full_packaging_uses_same_tree_for_portable_and_delta(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            before = stage_release(make_build(root / "old", version="v1.0.0"), root / "before")
            after = make_build(root / "new", version="v1.0.1")
            write_file(after, "MangaScreenTranslator.exe", b"changed")
            stage = root / "after"
            assets = package_release(after, root / "output", stage, previous_build=before)
            self.assertEqual(len(assets), 2)
            patch_path = next(path for path in assets if "-update-from-" in path.name)
            # Copying here avoids modifying the retained canonical baseline.
            installed = root / "installed"
            for name, source in validate_tree(before).items():
                write_file(installed, name, source.read_bytes())
            apply_update(installed, patch_path, digest(patch_path), "v1.0.1")
            self.assertEqual(
                {name: digest(path) for name, path in validate_tree(installed).items()},
                {name: digest(path) for name, path in validate_tree(stage).items()},
            )

    def test_installer_compiler_receives_canonical_stage_and_marker(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            stage = stage_release(make_build(root / "build", "cuda"), root / "stage")
            iscc = write_file(root, "ISCC.exe")

            def fake_compiler(command, *, check):
                self.assertIn("/DEdition=cuda", command)
                self.assertIn("/DVersion=1.0.0", command)
                self.assertIn(f"/DAppSource={stage}", command)
                self.assertIn("/DOutputBase=MangaScreenTranslator-NVIDIA-v1.0.0-windows-x64-setup", command)
                output_arg = next(arg for arg in command if arg.startswith("/DOutputDir="))
                output = Path(output_arg.split("=", 1)[1])
                base = "MangaScreenTranslator-NVIDIA-v1.0.0-windows-x64-setup"
                for name in (f"{base}.exe", f"{base}-1.bin", f"{base}-2.bin"):
                    write_file(output, name)

            with patch("deployment.package_release.subprocess.run", side_effect=fake_compiler):
                assets = compile_installer(stage, root / "output", iscc)
            self.assertEqual(len(assets), 3)
            self.assertTrue(all(path.is_file() for path in assets))

    def test_rocm_portable_splits_into_as_many_parts_as_needed(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            build = make_build(root / "build", "rocm")
            for index in range(6):
                write_file(build, f"_internal/rocm/lib{index}.dll", os.urandom(16_384))  # incompressible
            stage = stage_release(build, root / "stage")
            with patch("deployment.release_bundle.PORTABLE_TARGET", 20_000):
                paths = package_portable(stage, root / "outputs")
            self.assertGreaterEqual(len(paths), 3)
            self.assertEqual([path.name for path in paths], [
                f"MangaScreenTranslator-AMD-ROCm-v1.0.0-windows-x64-portable-part{index}.zip"
                for index in range(1, len(paths) + 1)
            ])
            names = set()
            for path in paths:
                with ZipFile(path) as archive:
                    names.update(archive.namelist())
            self.assertEqual(names, {f"{APP_FOLDER}/{name}" for name in validate_tree(stage)})

    def test_wrong_pytorch_variant_is_refused_for_rocm(self):
        with tempfile.TemporaryDirectory() as work:
            build = make_build(Path(work) / "build", "rocm")
            (build / "_internal/torch/lib/torch_hip.dll").unlink()
            with self.assertRaisesRegex(ValueError, "wrong PyTorch variant"):
                validate_tree(build)

    def test_rocm_installer_is_spanned_and_named_for_its_edition(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            stage = stage_release(make_build(root / "build", "rocm"), root / "stage")
            iscc = write_file(root, "ISCC.exe")
            base = "MangaScreenTranslator-AMD-ROCm-v1.0.0-windows-x64-setup"

            def fake_compiler(command, *, check):
                self.assertIn("/DEdition=rocm", command)
                self.assertIn(f"/DOutputBase={base}", command)
                output = Path(next(arg for arg in command if arg.startswith("/DOutputDir=")).split("=", 1)[1])
                for name in (f"{base}.exe", f"{base}-1.bin"):
                    write_file(output, name)

            with patch("deployment.package_release.subprocess.run", side_effect=fake_compiler):
                assets = compile_installer(stage, root / "output", iscc)
            self.assertEqual([path.name for path in assets], [f"{base}.exe", f"{base}-1.bin"])

    def test_legacy_patch_name_matches_what_pre_split_apps_look_for(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            old = stage_release(make_build(root / "b1", "cuda", "v0.8.5"), root / "old")
            new_build = make_build(root / "b2", "cuda", "v0.8.7")
            write_file(new_build, "MangaScreenTranslator.exe", b"new")
            new = stage_release(new_build, root / "new")
            patch_path = create_update(old, new, root / "out", legacy_name=True)
            # v0.8.2-v0.8.6 apps: f"MangaScreenTranslator-{tag}-from-v{APP_VERSION}-windows-x64-{suffix}-update.zip"
            self.assertEqual(patch_path.name, "MangaScreenTranslator-v0.8.7-from-v0.8.5-windows-x64-nvidia-cuda-update.zip")
            with ZipFile(patch_path) as archive:
                self.assertNotIn("product", json.loads(archive.read("manifest.json")))
            rocm_old = stage_release(make_build(root / "b3", "rocm", "v0.8.6"), root / "rocm-old")
            rocm_new = stage_release(make_build(root / "b4", "rocm", "v0.8.7"), root / "rocm-new")
            with self.assertRaises(ValueError):
                create_update(rocm_old, rocm_new, root / "out", legacy_name=True)


if __name__ == "__main__":
    unittest.main()
