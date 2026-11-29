"""Identify downloadable Windows packages in the public GitHub release."""
import re

APP_VERSION = "0.7.4"
REPOSITORY = "rla850430-del/manga-screen-translator"
LATEST_RELEASE_API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"

WINDOWS_ASSETS = (
    ("standard", "windows-x64-standard.zip"),
    ("cuda1", "windows-x64-nvidia-cuda-part1.zip"),
    ("cuda2", "windows-x64-nvidia-cuda-part2.zip"),
)


def available_update(release: dict) -> tuple[str, dict[str, str]] | None:
    tag = release.get("tag_name")
    if not isinstance(tag, str) or not re.fullmatch(r"v[0-9]{1,6}\.[0-9]{1,6}\.[0-9]{1,6}", tag):
        raise ValueError("Unexpected release tag.")
    if release.get("draft") or release.get("prerelease"):
        raise ValueError("Expected a public stable release.")
    if tuple(map(int, tag[1:].split("."))) <= tuple(map(int, APP_VERSION.split("."))):
        return None
    filenames = {asset["name"] for asset in release.get("assets", []) if asset.get("state") == "uploaded"}
    downloads = {}
    for key, suffix in WINDOWS_ASSETS:
        name = f"MangaScreenTranslator-{tag}-{suffix}"
        if name in filenames:
            downloads[key] = f"https://github.com/{REPOSITORY}/releases/download/{tag}/{name}"
    return tag, downloads
