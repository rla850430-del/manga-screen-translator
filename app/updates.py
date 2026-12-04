"""Discover official Windows release assets without executing anything automatically."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

APP_VERSION = "0.8.6"
APP_REVISION = 2
REPOSITORY = "rla850430-del/manga-screen-translator"
UPDATE_BRANCH = "update-feed"
FEED_BASE = f"https://raw.githubusercontent.com/{REPOSITORY}/{UPDATE_BRANCH}"
UPDATE_FEED_URL = FEED_BASE + "/manifest.json"
REVISION_FILE = "_internal/update-revision.json"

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
    if current_revision() != 1:
        return None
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


def current_revision() -> int:
    if getattr(sys, "frozen", False):
        try:
            value = json.loads((Path(sys.executable).resolve().parent / REVISION_FILE).read_text(encoding="utf-8"))
            revision = value["revision"]
            if type(revision) is int and 1 <= revision <= 999999:
                return revision
        except (OSError, ValueError, KeyError, TypeError):
            return 1
    return APP_REVISION


def version_label() -> str:
    from app.embedded_engine import ROCM_BINARY
    suffix = " · AMD ROCm Test" if ROCM_BINARY.is_file() else ""
    return f"v{APP_VERSION} (r{current_revision()}){suffix}"


def identity_key(identity: str) -> tuple[int, int, int, int]:
    match = re.fullmatch(r"v([0-9]{1,6})\.([0-9]{1,6})\.([0-9]{1,6})(?:-r([0-9]{1,6}))?", identity)
    if not match:
        raise ValueError("Invalid update identity")
    major, minor, patch, revision = match.groups()
    return int(major), int(minor), int(patch), int(revision or 1)


def repository_update(feed: dict, edition: str, revision: int | None = None):
    """Select an exact-base, edition-compatible patch from the repository feed."""
    if feed.get("schema") != 1 or not isinstance(feed.get("updates"), list):
        raise ValueError("Invalid update feed")
    if edition not in ("standard", "cuda"):
        raise ValueError("Invalid edition")
    base = f"v{APP_VERSION}-r{current_revision() if revision is None else revision}"
    candidates = []
    for entry in feed["updates"]:
        if entry.get("base") != base or entry.get("edition") != edition:
            continue
        target = entry["target"]
        if identity_key(target) <= identity_key(base):
            continue
        checksum, size, parts = entry["sha256"], entry["size"], entry["parts"]
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("Invalid update hash")
        if type(size) is not int or not 0 < size < 2_000_000_000:
            raise ValueError("Invalid update size")
        if not isinstance(parts, list) or not 1 <= len(parts) <= 40:
            raise ValueError("Invalid update parts")
        # Paths are restricted to this repository's update branch. Names are
        # content-addressed so previously published payloads stay immutable.
        urls = []
        for part in parts:
            if not isinstance(part, str) or not re.fullmatch(r"packages/[0-9a-f]{64}\.part[0-9]{2}", part):
                raise ValueError("Invalid update part path")
            if not part.startswith(f"packages/{checksum}.part"):
                raise ValueError("Invalid update part checksum prefix")
            urls.append(f"{FEED_BASE}/{part}")
        expected = [f"packages/{checksum}.part{i:02d}" for i in range(len(parts))]
        if parts != expected:
            raise ValueError("Update parts out of order")
        candidates.append((target, (tuple(urls), checksum, size)))
    return max(candidates, key=lambda item: identity_key(item[0]), default=None)
