"""Discover official Windows release assets without executing anything automatically.

Each edition (Standard / NVIDIA / AMD ROCm) is published from its own repository, so an
installed app only ever looks at the repository of its own edition (see app/editions.py).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from app.editions import DEFAULT_PRODUCT, Edition, EDITIONS, lookup

APP_VERSION = "0.8.7"
APP_REVISION = 2
REVISION_FILE = "_internal/update-revision.json"
MARKER_FILE = "release-info.json"
UPDATER_EXE = "MangaScreenTranslatorUpdater.exe"
DEFAULT_EDITION = "standard"


def app_root() -> Path:
    return Path(sys.executable).resolve().parent


def read_release_info(root: Path) -> dict | None:
    """Return the build marker if it describes this version and a known edition."""
    try:
        info = json.loads((root / MARKER_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict) or info.get("version") != "v" + APP_VERSION:
        return None
    product, edition = info.get("product", DEFAULT_PRODUCT), info.get("edition")
    if not isinstance(product, str) or not isinstance(edition, str) or (product, edition) not in EDITIONS:
        return None
    return info


def installed_edition() -> Edition | None:
    """The edition this frozen build was made as, or None when running from source."""
    if not getattr(sys, "frozen", False):
        return None
    info = read_release_info(app_root())
    return lookup(info["edition"], info.get("product", DEFAULT_PRODUCT)) if info else None


def update_edition() -> Edition:
    """Edition whose repository the update check should ask (Standard when unknown)."""
    return installed_edition() or lookup(DEFAULT_EDITION)


def installed_release() -> tuple[Path, str] | None:
    """Root and edition of a build that can apply incremental updates by itself."""
    edition = installed_edition()
    if edition is None or not (app_root() / UPDATER_EXE).is_file():
        return None
    return app_root(), edition.edition


def available_update(release: dict, edition: str = DEFAULT_EDITION) -> tuple[str, dict[str, str]] | None:
    """Pick this edition's downloads from its repository's latest release."""
    info = lookup(edition)
    tag = release.get("tag_name")
    if not isinstance(tag, str) or not re.fullmatch(r"v[0-9]{1,6}\.[0-9]{1,6}\.[0-9]{1,6}", tag):
        raise ValueError("Unexpected release tag.")
    if release.get("draft") or release.get("prerelease"):
        raise ValueError("Expected a public stable release.")
    if tuple(map(int, tag[1:].split("."))) <= tuple(map(int, APP_VERSION.split("."))):
        return None
    assets = {a["name"]: a for a in release.get("assets", []) if a.get("state") == "uploaded"}
    downloads = {}
    if info.setup_name(tag) in assets:
        downloads["setup"] = info.download_url(tag, info.setup_name(tag))
    data = re.escape(info.setup_data_prefix(tag)) + r"([1-9]\d*)\.bin"
    portable = re.escape(info.portable_prefix(tag)) + r"(?:-part([1-9]\d*))?\.zip"
    for name in sorted(assets):
        if match := re.fullmatch(data, name):
            downloads[f"setup_data_{int(match[1]):02d}"] = info.download_url(tag, name)
        elif match := re.fullmatch(portable, name):
            downloads[f"portable_{int(match[1] or 1):02d}"] = info.download_url(tag, name)
    return tag, downloads


def incremental_asset(release: dict, tag: str, edition: str) -> tuple[str, str, int] | None:
    if current_revision() != 1:
        return None
    info = lookup(edition)
    name = info.update_name(tag, "v" + APP_VERSION)
    for asset in release.get("assets", []):
        if asset.get("name") != name or asset.get("state") != "uploaded":
            continue
        digest = asset.get("digest", "")
        size = asset.get("size", 0)
        if isinstance(digest, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", digest) and isinstance(size, int) and 0 < size < 2_000_000_000:
            return info.download_url(tag, name), digest[7:], size
    return None


def current_revision() -> int:
    if getattr(sys, "frozen", False):
        try:
            value = json.loads((app_root() / REVISION_FILE).read_text(encoding="utf-8"))
            revision = value["revision"]
            if type(revision) is int and 1 <= revision <= 999999:
                return revision
        except (OSError, ValueError, KeyError, TypeError):
            return 1
    return APP_REVISION


def source_tag() -> str:
    revision = current_revision()
    return f"v{APP_VERSION}" + (f"-r{revision}" if revision >= 2 else "")


def version_label() -> str:
    edition = installed_edition()
    suffix = f" · {edition.label}" if edition else ""
    return f"v{APP_VERSION} (r{current_revision()}){suffix}"


def identity_key(identity: str) -> tuple[int, int, int, int]:
    match = re.fullmatch(r"v([0-9]{1,6})\.([0-9]{1,6})\.([0-9]{1,6})(?:-r([0-9]{1,6}))?", identity)
    if not match:
        raise ValueError("Invalid update identity")
    major, minor, patch, revision = match.groups()
    return int(major), int(minor), int(patch), int(revision or 1)


def repository_update(feed: dict, edition: str, revision: int | None = None):
    """Select an exact-base, edition-compatible patch from this edition's repository feed."""
    if feed.get("schema") != 1 or not isinstance(feed.get("updates"), list):
        raise ValueError("Invalid update feed")
    info = lookup(edition)
    base = f"v{APP_VERSION}-r{current_revision() if revision is None else revision}"
    candidates = []
    for entry in feed["updates"]:
        if (entry.get("base") != base or entry.get("edition") != edition
                or entry.get("product", DEFAULT_PRODUCT) != info.product):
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
        # Paths are restricted to this edition's update branch. Names are
        # content-addressed so previously published payloads stay immutable.
        urls = []
        for part in parts:
            if not isinstance(part, str) or not re.fullmatch(r"packages/[0-9a-f]{64}\.part[0-9]{2}", part):
                raise ValueError("Invalid update part path")
            if not part.startswith(f"packages/{checksum}.part"):
                raise ValueError("Invalid update part checksum prefix")
            urls.append(f"{info.feed_base}/{part}")
        expected = [f"packages/{checksum}.part{i:02d}" for i in range(len(parts))]
        if parts != expected:
            raise ValueError("Update parts out of order")
        candidates.append((target, (tuple(urls), checksum, size)))
    return max(candidates, key=lambda item: identity_key(item[0]), default=None)
