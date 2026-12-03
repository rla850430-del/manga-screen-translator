"""Discover official Windows release assets without executing anything automatically."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

APP_VERSION = "0.8.3"
REPOSITORY = "rla850430-del/manga-screen-translator"
LATEST_RELEASE_API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
WINDOWS_ASSETS = (
    ("standard", "windows-x64-standard.zip"),
    ("cuda1", "windows-x64-nvidia-cuda-part1.zip"),
    ("cuda2", "windows-x64-nvidia-cuda-part2.zip"),
    ("standard_setup", "windows-x64-standard-setup.exe"),
    ("cuda_setup", "windows-x64-nvidia-cuda-setup.exe"),
)


def installed_release() -> tuple[Path, str] | None:
    if not getattr(sys, "frozen", False):
        return None
    root = Path(sys.executable).resolve().parent
    try:
        info = json.loads((root / "release-info.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if info.get("version") != "v" + APP_VERSION or info.get("edition") not in ("standard", "cuda"):
        return None
    if not (root / "MangaScreenTranslatorUpdater.exe").is_file():
        return None
    return root, info["edition"]


def available_update(release: dict) -> tuple[str, dict[str, str]] | None:
    tag = release.get("tag_name")
    if not isinstance(tag, str) or not re.fullmatch(r"v[0-9]{1,6}\.[0-9]{1,6}\.[0-9]{1,6}", tag):
        raise ValueError("Unexpected release tag.")
    if release.get("draft") or release.get("prerelease"):
        raise ValueError("Expected a public stable release.")
    if tuple(map(int, tag[1:].split("."))) <= tuple(map(int, APP_VERSION.split("."))):
        return None
    assets = {a["name"]: a for a in release.get("assets", []) if a.get("state") == "uploaded"}
    downloads = {}
    for key, suffix in WINDOWS_ASSETS:
        name = f"MangaScreenTranslator-{tag}-{suffix}"
        if name in assets:
            downloads[key] = f"https://github.com/{REPOSITORY}/releases/download/{tag}/{name}"
    for name in sorted(assets):
        if re.fullmatch(re.escape(f"MangaScreenTranslator-{tag}-windows-x64-nvidia-cuda-setup-") + r"([1-9]\d*)\.bin", name):
            downloads["cuda_data_" + name.rsplit("-",1)[1].removesuffix(".bin")] = f"https://github.com/{REPOSITORY}/releases/download/{tag}/{name}"
    return tag, downloads


def incremental_asset(release: dict, tag: str, edition: str) -> tuple[str, str, int] | None:
    suffix = "standard" if edition == "standard" else "nvidia-cuda"
    name = f"MangaScreenTranslator-{tag}-from-v{APP_VERSION}-windows-x64-{suffix}-update.zip"
    for asset in release.get("assets", []):
        if asset.get("name") != name or asset.get("state") != "uploaded":
            continue
        digest = asset.get("digest", "")
        size = asset.get("size", 0)
        if isinstance(digest, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", digest) and isinstance(size, int) and 0 < size < 2_000_000_000:
            return f"https://github.com/{REPOSITORY}/releases/download/{tag}/{name}", digest[7:], size
    return None
