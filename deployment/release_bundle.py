"""Create one verified, normalized release tree and package its portable ZIPs."""
from __future__ import annotations

import filecmp
import math
import os
import shutil
import tempfile
import zlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from app.editions import lookup

from .build_assets import STOCK_OCR_MODELS
from .update_helper import EXE, ROOT_FILES, read_marker, safe_path

APP_FOLDER = "MangaScreenTranslator"
PORTABLE_LIMIT = 2_000_000_000  # Headroom below GitHub's per-asset 2 GiB limit.
PORTABLE_TARGET = 1_800_000_000  # Planned part size; estimates leave room below the limit.
COMPRESSION_LEVEL = 3

REQUIRED_FILES = ROOT_FILES | {
    "_internal/python312.dll",
    "_internal/models/big-lama.pt",
    "_internal/models/comictextdetector.pt",
    "_internal/llama-engine/llama-server.exe",
    "_internal/llama-engine-vulkan/llama-server.exe",
    "docs/USER_GUIDE.md",
    "docs/USER_GUIDE.en.md",
} | {f"_internal/rapidocr/models/{name}" for name in STOCK_OCR_MODELS[:2]}
REQUIRED_RUNTIME_NAMES = {"directml.dll", "_sqlite3.pyd", "win32job.pyd"}
CUDA_DUPLICATE_DIR = Path("_internal/torch/lib")


def is_private_file(relative: Path) -> bool:
    """User data and downloaded model weights must never enter a release."""
    name = relative.name.lower()
    return (
        relative.suffix.lower() in {".gguf", ".part", ".key", ".sqlite3"}
        or name.endswith((".sqlite3-wal", ".sqlite3-shm"))
        or relative.as_posix() in {"config.json", "_internal/config.json"}
        or any(part.lower() in {"ocr-models", "translation-models", "machine-translation-model", "dll-engines", "j2k", "hdtrans"}
               for part in relative.parts)
        or name == ".env" or name.startswith(".env.")
    )


def release_files(root: Path, *, omit_cuda_duplicates: bool = False) -> dict[str, Path]:
    """Enumerate allowed application files; reject private or out-of-tree paths.

    The only deduplication is a root-level torch DLL whose matching copy under
    torch/lib has exactly the same contents. The Python/torch loader already
    knows about torch/lib, as in the published CUDA packages.
    """
    root = root.resolve()
    files: dict[str, Path] = {}
    names = set()
    for file in sorted(root.rglob("*")):
        if not file.is_file() or "__pycache__" in file.parts:
            continue
        relative = file.relative_to(root)
        name = relative.as_posix()
        if is_private_file(relative):
            raise ValueError(f"Unexpected private file: {name}")
        safe_path(root, name)
        if file.is_symlink():
            raise ValueError(f"Unexpected symbolic link in build: {name}")
        if name.casefold() in names:
            raise ValueError(f"Duplicate case-insensitive path: {name}")
        names.add(name.casefold())
        if omit_cuda_duplicates and relative.parent == Path("_internal") and file.suffix.lower() == ".dll":
            duplicate = root / CUDA_DUPLICATE_DIR / file.name
            if duplicate.is_file() and filecmp.cmp(file, duplicate, shallow=False):
                continue
        files[name] = file
    return files


def validate_tree(root: Path, *, version: str | None = None, edition: str | None = None,
                  omit_cuda_duplicates: bool = False,
                  require_canonical: bool = False) -> dict[str, Path]:
    """Validate the version/edition marker and essential runtime components."""
    root = root.resolve()
    marker = read_marker(root)
    if version is not None and marker["version"] != version:
        raise ValueError(f"Build version mismatch: {marker['version']} != {version}")
    if edition is not None and marker["edition"] != edition:
        raise ValueError(f"Build edition mismatch: {marker['edition']} != {edition}")
    files = release_files(root, omit_cuda_duplicates=omit_cuda_duplicates)
    missing = REQUIRED_FILES - files.keys()
    if missing:
        raise ValueError(f"Missing release files: {', '.join(sorted(missing))}")
    runtime_names = {Path(name).name.lower() for name in files}
    missing_runtime = REQUIRED_RUNTIME_NAMES - runtime_names
    if missing_runtime:
        raise ValueError(f"Missing release runtime: {', '.join(sorted(missing_runtime))}")
    if (("torch_cuda.dll" in runtime_names) != (marker["edition"] == "cuda")
            or ("torch_hip.dll" in runtime_names) != (marker["edition"] == "rocm")):
        raise ValueError("Release contains the wrong PyTorch variant")
    if require_canonical and marker["edition"] == "cuda":
        filtered = release_files(root, omit_cuda_duplicates=True)
        if files.keys() != filtered.keys():
            raise ValueError("Use a canonical release stage, not a raw CUDA build")
    return files


def _link_or_copy(source: Path, destination: Path) -> None:
    """Save space on the same volume; otherwise make an ordinary copy."""
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def stage_release(build: Path, stage: Path) -> Path:
    """Create a new canonical tree shared by ZIP, installer and incremental update.

    Never overwrite or mutate the original build. The destination must not
    exist, and must not be nested in the build. Hard links are used where
    possible, so callers must treat both trees as immutable after staging.
    """
    build = build.resolve()
    stage = stage.resolve()
    if stage == build or stage.is_relative_to(build):
        raise ValueError("The stage must be outside the build directory")
    if stage.exists():
        raise FileExistsError(f"Choose a new stage directory: {stage}")
    edition = read_marker(build)["edition"]
    files = validate_tree(build, omit_cuda_duplicates=edition == "cuda")
    stage.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mst-stage-", dir=stage.parent) as temporary:
        pending = Path(temporary) / APP_FOLDER
        pending.mkdir()
        for relative, source in files.items():
            destination = pending / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            _link_or_copy(source, destination)
        validate_tree(pending, require_canonical=True)
        pending.rename(stage)
    return stage


def _old_compressed_sizes(previous_zips: list[Path]) -> dict[str, tuple[int, int]]:
    estimates = {}
    for archive_path in previous_zips:
        with ZipFile(archive_path) as archive:
            for info in archive.infolist():
                prefix = APP_FOLDER + "/"
                if not info.is_dir() and info.filename.startswith(prefix):
                    estimates[info.filename[len(prefix):]] = (info.file_size, info.compress_size)
    return estimates


def _compressed_size(path: Path) -> int:
    # ZipFile's ZIP_DEFLATED uses raw DEFLATE with the same compression level.
    compressor = zlib.compressobj(COMPRESSION_LEVEL, zlib.DEFLATED, -15)
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(compressor.compress(chunk))
    return size + len(compressor.flush())


def _entry_sizes(files: dict[str, Path], previous_zips: list[Path]) -> dict[str, int]:
    estimates = _old_compressed_sizes(previous_zips)
    sizes = {}
    for name, path in files.items():
        previous = estimates.get(name)
        compressed = previous[1] if previous and path.stat().st_size == previous[0] else _compressed_size(path)
        # Allow for local/central ZIP headers, filename and extra data.
        sizes[name] = compressed + 256 + 2 * len(name.encode("utf-8"))
    return sizes


def split_portable(files: dict[str, Path], edition: str, previous_zips: list[Path]) -> list[list[str]]:
    """Standard ships one ZIP; GPU editions are balanced across two or more parts.

    Every part extracts into the same folder; the first one carries the executable.
    """
    if edition == "standard":
        return [sorted(files)]
    sizes = _entry_sizes(files, previous_zips)
    count = max(2, math.ceil(sum(sizes.values()) / PORTABLE_TARGET))
    groups = [[EXE]] + [[] for _ in range(count - 1)]
    totals = [sizes[EXE]] + [0] * (count - 1)
    for name in sorted((name for name in files if name != EXE), key=lambda item: (-sizes[item], item)):
        index = totals.index(min(totals))
        groups[index].append(name)
        totals[index] += sizes[name]
    print("Estimated ZIP sizes:", totals, flush=True)
    return [sorted(group) for group in groups]


class PortableSizeError(ValueError):
    pass


def package_portable(root: Path, output: Path, *, version: str | None = None,
                     edition: str | None = None, previous_zips: list[Path] | None = None,
                     omit_cuda_duplicates: bool = False) -> list[Path]:
    """Write validated ZIPs atomically; use compressed sizes to balance GPU parts."""
    marker = read_marker(root)
    files = validate_tree(root, version=version, edition=edition,
                          omit_cuda_duplicates=omit_cuda_duplicates)
    version, edition = marker["version"], marker["edition"]
    previous_zips = previous_zips or []
    info = lookup(edition, marker.get("product", "main"))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    def write(groups: list[list[str]]) -> list[Path]:
        targets = [output / name for name in info.portable_names(version, len(groups))]
        stale = set(output.glob(info.portable_prefix(version) + "*.zip")) - set(targets)
        if stale:
            raise ValueError("Stale portable parts in output directory; use a clean release output")
        with tempfile.TemporaryDirectory(prefix=".mst-portable-", dir=output) as temporary:
            pending = []
            found = set()
            for target, group in zip(targets, groups, strict=True):
                archive_path = Path(temporary) / target.name
                with ZipFile(archive_path, "w", ZIP_DEFLATED, compresslevel=COMPRESSION_LEVEL) as archive:
                    for name in group:
                        archive.write(files[name], f"{APP_FOLDER}/{name}")
                if archive_path.stat().st_size >= PORTABLE_LIMIT:
                    raise PortableSizeError(f"Release asset exceeds the size limit: {target.name}")
                with ZipFile(archive_path) as archive:
                    expected = {f"{APP_FOLDER}/{name}" for name in group}
                    names = set(archive.namelist())
                    if names != expected or names & found or archive.testzip() is not None:
                        raise ValueError(f"ZIP integrity or membership check failed: {target.name}")
                    found.update(names)
                pending.append(archive_path)
            if found != {f"{APP_FOLDER}/{name}" for name in files}:
                raise ValueError("Missing packaged files")
            for archive_path, target in zip(pending, targets, strict=True):
                archive_path.replace(target)
                print(f"{target.name}: {target.stat().st_size:,} bytes", flush=True)
        return targets

    try:
        return write(split_portable(files, edition, previous_zips))
    except PortableSizeError:
        if not previous_zips or edition == "standard":
            raise
        # Old archive estimates can become inaccurate after dependency changes.
        return write(split_portable(files, edition, []))
