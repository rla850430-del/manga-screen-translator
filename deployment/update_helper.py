"""Apply a verified incremental release to an installed or portable app."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_UNPACKED_BYTES = 32 * 1024**3
MARKER = "release-info.json"
REVISION_FILE = "_internal/update-revision.json"
EXE = "MangaScreenTranslator.exe"
VERSION = re.compile(r"v\d+\.\d+\.\d+")
ROOT_FILES = {MARKER, EXE, "MangaScreenTranslatorUpdater.exe", "README.md", "README.en.md",
              "LICENSE", "THIRD_PARTY_NOTICES.md"}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_path(root: Path, value: str) -> Path:
    path = PurePosixPath(value)
    if (not value or not path.parts or path.is_absolute() or path.as_posix() != value
            or any(part in (".", "..") or ":" in part or "\\" in part or part.endswith((" ", ".")) for part in path.parts)
            or (value not in ROOT_FILES and path.parts[0] not in ("_internal", "docs", "licenses"))):
        raise ValueError(f"Unsafe update path: {value}")
    result = root.joinpath(*path.parts)
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Update path leaves application directory: {value}")
    return result


# Kept in step with app/editions.py. This helper runs as its own small executable, so it
# does not import the app package. The helper that applies an update is the one already
# installed, so older helpers (standard/cuda only, no "product") must keep accepting the
# markers that new builds of those editions write: main-app markers stay {"version", "edition"}.
EDITIONS = {"main": ("standard", "cuda", "rocm")}


def read_marker(root: Path) -> dict:
    value = json.loads((root / MARKER).read_text(encoding="utf-8"))
    if (not VERSION.fullmatch(value.get("version", ""))
            or value.get("edition") not in EDITIONS.get(value.get("product", "main"), ())):
        raise ValueError("Invalid installed release information.")
    return value


def read_revision(root: Path) -> int:
    path = root / REVISION_FILE
    if not path.exists():
        return 1
    value = json.loads(path.read_text(encoding="utf-8"))
    revision = value.get("revision")
    if type(revision) is not int or not 1 <= revision <= 999999:
        raise ValueError("Invalid update revision.")
    return revision


def version_key(version: str, revision: int = 1) -> tuple[int, ...]:
    return (*map(int, version[1:].split(".")), revision)


def apply_update(root: Path, archive: Path, expected_sha: str, target_version: str) -> None:
    target_version, sep, revision_text = target_version.partition("-r")
    target_revision = int(revision_text) if sep else 1
    if not 1 <= target_revision <= 999999:
        raise ValueError("Invalid target revision.")
    root = root.resolve()
    if not (root / EXE).is_file() or digest(archive) != expected_sha:
        raise ValueError("Update package verification failed.")
    old = read_marker(root)
    with ZipFile(archive) as package:
        info = package.getinfo("manifest.json")
        if (info.file_size > MAX_MANIFEST_BYTES
                or sum(entry.file_size for entry in package.infolist()) > MAX_UNPACKED_BYTES):
            raise ValueError("Update package exceeds size limit.")
        with package.open(info) as src:
            raw = src.read(info.file_size + 1)
        if len(raw) != info.file_size:
            raise ValueError("Invalid manifest size.")
        manifest = json.loads(raw)
        if not sep:
            target_revision = manifest.get("target_revision", 1)
            if type(target_revision) is not int or not 1 <= target_revision <= 999999:
                raise ValueError("Invalid target revision.")
        if (manifest.get("base") != old["version"] or manifest.get("edition") != old["edition"]
                or manifest.get("product", "main") != old.get("product", "main")
                or manifest.get("target") != target_version or not VERSION.fullmatch(target_version)
                or manifest.get("base_revision", 1) != read_revision(root)
                or manifest.get("target_revision", 1) != target_revision
                or version_key(target_version, target_revision) <= version_key(old["version"], read_revision(root))):
            raise ValueError("Update is not for this installed version or edition.")
        entries = manifest["files"]
        names = [item["path"] for item in entries]
        version_changed = target_version != old["version"]
        if (len(set(n.casefold() for n in names)) != len(names)
                or (version_changed and MARKER not in names)
                or (target_revision != read_revision(root) and REVISION_FILE not in names)):
            raise ValueError("Invalid update manifest.")
        expected_names = {"manifest.json"} | {"files/" + e["path"] for e in entries if e.get("new")}
        if set(package.namelist()) != expected_names or len(package.namelist()) != len(expected_names):
            raise ValueError("Unexpected files in update package.")
        work = Path(tempfile.mkdtemp(prefix=".mst-update-", dir=root.parent))
        keep_recovery = False
        try:
            stage = work / "stage"
            backup = work / "backup"
            for item in entries:
                name = item["path"]
                destination = safe_path(root, name)
                previous = item.get("old")
                new = item.get("new")
                if previous:
                    if not destination.is_file() or digest(destination) != previous:
                        raise ValueError(f"Installed file changed: {name}. Use the full installer.")
                elif destination.exists():
                    raise ValueError(f"Unexpected existing file: {name}. Use the full installer.")
                if new:
                    pending = safe_path(stage, name)
                    pending.parent.mkdir(parents=True, exist_ok=True)
                    info = package.getinfo("files/" + name)
                    remaining = info.file_size
                    with package.open(info) as src, pending.open("wb") as dst:
                        while chunk := src.read(min(1024 * 1024, remaining + 1)):
                            if len(chunk) > remaining:
                                raise ValueError("Invalid update file size.")
                            dst.write(chunk)
                            remaining -= len(chunk)
                        if remaining:
                            raise ValueError("Incomplete update file.")
                    if digest(pending) != new:
                        raise ValueError(f"Invalid update file: {name}")
            updated = read_marker(stage) if MARKER in names else old
            updated_revision = read_revision(stage) if REVISION_FILE in names else read_revision(root)
            # Only the version may change; the edition (and product) must stay the same.
            if updated != {**old, "version": target_version} or updated_revision != target_revision:
                raise ValueError("Invalid updated release information.")
            # Verify everything before changing files. Move backups onto the same drive.
            changed = []
            try:
                for item in sorted(entries, key=lambda e: e["path"] in (MARKER, REVISION_FILE)):
                    name = item["path"]
                    destination = safe_path(root, name)
                    saved = safe_path(backup, name)
                    if item.get("old"):
                        saved.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(destination, saved)
                    changed.append((destination, saved, bool(item.get("old"))))
                    if item.get("new"):
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(safe_path(stage, name), destination)
            except BaseException:
                try:
                    for destination, saved, existed in reversed(changed):
                        if destination.is_file():
                            destination.unlink()
                        if existed:
                            os.replace(saved, destination)
                except BaseException as rollback_error:
                    keep_recovery = True
                    raise RuntimeError(f"Update rollback failed; preserved backup: {backup}") from rollback_error
                raise
        finally:
            if not keep_recovery:
                shutil.rmtree(work, ignore_errors=True)


def wait_for_exit(pid: int) -> None:
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if not handle and kernel.GetLastError() != 87:
            raise RuntimeError("Could not verify that the running app has closed.")
        if handle:
            try:
                if kernel.WaitForSingleObject(ctypes.c_void_p(handle), 120000) != 0:
                    raise RuntimeError("The running app did not close.")
            finally:
                kernel.CloseHandle(ctypes.c_void_p(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--pid", type=int, required=True)
    args = parser.parse_args()
    try:
        wait_for_exit(args.pid)
        apply_update(args.root, args.archive, args.sha256, args.target)
        args.archive.unlink(missing_ok=True)
        env = os.environ.copy()
        env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
        subprocess.Popen([str(args.root / EXE)], cwd=args.root, env=env,
                         creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
        return 0
    except Exception as exc:
        if os.name == "nt":
            ctypes.windll.user32.MessageBoxW(None, str(exc), "MangaScreenTranslator update failed", 0x10)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
