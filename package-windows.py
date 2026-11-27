"""Package the verified Windows build and keep every GitHub asset under 2 GiB."""
from __future__ import annotations

import argparse
import filecmp
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def package(root: Path, output: Path, version: str, cuda: bool) -> None:
    selected = []
    for file in sorted(root.rglob("*")):
        if not file.is_file() or "__pycache__" in file.parts:
            continue
        relative = file.relative_to(root)
        if file.suffix.lower() in {".gguf", ".part"} or relative.name == "config.json":
            raise ValueError(f"Unexpected private file: {relative}")
        if cuda and relative.parent == Path("_internal") and file.suffix.lower() == ".dll":
            duplicate = root / "_internal" / "torch" / "lib" / file.name
            if duplicate.is_file() and filecmp.cmp(file, duplicate, shallow=False):
                continue
        selected.append((file.stat().st_size, file, relative))

    groups = [[], []] if cuda else [[]]
    sizes = [0] * len(groups)
    # Keep the launcher and instructions together in the first ZIP.
    for size, file, name in sorted(selected, reverse=True):
        group = sizes.index(min(sizes)) if len(name.parts) > 1 and name.parts[0] == "_internal" else 0
        groups[group].append((file, name))
        sizes[group] += size

    output.mkdir(parents=True, exist_ok=True)
    entries = set()
    for index, group in enumerate(groups, start=1):
        suffix = f"nvidia-cuda-part{index}" if cuda else "standard"
        target = output / f"MangaScreenTranslator-{version}-windows-x64-{suffix}.zip"
        pending = target.with_suffix(".partial")
        try:
            with ZipFile(pending, "w", ZIP_DEFLATED, compresslevel=3) as archive:
                for file, relative in group:
                    archive.write(file, Path("MangaScreenTranslator") / relative)
            if pending.stat().st_size >= 2 * 1024**3:
                raise ValueError(f"Release asset exceeds the GitHub limit: {target.name}")
            with ZipFile(pending) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"ZIP integrity check failed: {target.name}")
                names = set(archive.namelist())
                if entries & names:
                    raise ValueError(f"Duplicate paths across archives: {target.name}")
                entries.update(names)
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
        print(f"{target.name}: {target.stat().st_size / 1024**2:.0f} MiB", flush=True)

    required = {
        "MangaScreenTranslator/MangaScreenTranslator.exe",
        "MangaScreenTranslator/_internal/llama-engine/llama-server.exe",
        "MangaScreenTranslator/_internal/llama-engine-vulkan/llama-server.exe",
        "MangaScreenTranslator/_internal/models/big-lama.pt",
        "MangaScreenTranslator/docs/USER_GUIDE.md",
    }
    if not required.issubset(entries) or not any(name.endswith("/DirectML.dll") for name in entries):
        raise ValueError("Release assets are missing dependencies")
    if cuda != any(name.endswith("/torch_cuda.dll") for name in entries):
        raise ValueError("Release contains the wrong PyTorch variant")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("version")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    package(args.build, args.output, args.version, args.cuda)
