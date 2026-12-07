"""Distribution editions: which repository publishes each build and how its assets are named.

The source repository doubles as the Standard distribution repository. Every other edition
has a release-only repository, so each one gets its own "Latest" release and update feed.
Installed apps pick the repository from this table, never from a path or URL on disk.
"""
from __future__ import annotations

from dataclasses import dataclass

OWNER = "rla850430-del"
SOURCE_REPOSITORY = f"{OWNER}/manga-screen-translator"
UPDATE_BRANCH = "update-feed"
DEFAULT_PRODUCT = "main"  # release-info.json without "product" is the main app


@dataclass(frozen=True)
class Edition:
    product: str
    edition: str       # value stored in release-info.json
    label: str         # public name shown to users
    repository: str    # GitHub repository that publishes releases and the update feed
    asset_name: str    # edition part of every published file name

    @property
    def asset_prefix(self) -> str:
        return f"MangaScreenTranslator-{self.asset_name}"

    @property
    def feed_base(self) -> str:
        return f"https://raw.githubusercontent.com/{self.repository}/{UPDATE_BRANCH}"

    @property
    def feed_url(self) -> str:
        return self.feed_base + "/manifest.json"

    @property
    def latest_release_api(self) -> str:
        return f"https://api.github.com/repos/{self.repository}/releases/latest"

    def release_page(self, tag: str) -> str:
        return f"https://github.com/{self.repository}/releases/tag/{tag}"

    def download_url(self, tag: str, name: str) -> str:
        return f"https://github.com/{self.repository}/releases/download/{tag}/{name}"

    # Published file names. The edition comes first so people can tell the files apart,
    # and so pre-0.8.7 apps (which look for "...-v0.8.6-windows-x64-standard..." names)
    # never offer another edition's installer by mistake.
    def setup_basename(self, tag: str) -> str:
        return f"{self.asset_prefix}-{tag}-windows-x64-setup"

    def setup_name(self, tag: str) -> str:
        return self.setup_basename(tag) + ".exe"

    def setup_data_prefix(self, tag: str) -> str:
        return f"{self.asset_prefix}-{tag}-windows-x64-setup-"  # + "<n>.bin"

    def portable_prefix(self, tag: str) -> str:
        return f"{self.asset_prefix}-{tag}-windows-x64-portable"  # + ".zip" or "-part<n>.zip"

    def portable_names(self, tag: str, count: int) -> list[str]:
        prefix = self.portable_prefix(tag)
        if count == 1:
            return [prefix + ".zip"]
        return [f"{prefix}-part{index}.zip" for index in range(1, count + 1)]

    def update_name(self, tag: str, base_version: str) -> str:
        return f"{self.asset_prefix}-{tag}-windows-x64-update-from-{base_version}.zip"


EDITIONS: dict[tuple[str, str], Edition] = {
    ("main", "standard"): Edition("main", "standard", "Standard", SOURCE_REPOSITORY, "Standard"),
    ("main", "cuda"): Edition("main", "cuda", "NVIDIA", f"{OWNER}/manga-screen-translator-nvidia", "NVIDIA"),
    ("main", "rocm"): Edition("main", "rocm", "AMD ROCm", f"{OWNER}/manga-screen-translator-amd-rocm", "AMD-ROCm"),
}

MAIN_EDITIONS = tuple(key[1] for key in EDITIONS if key[0] == "main")


def lookup(edition: str, product: str = DEFAULT_PRODUCT) -> Edition:
    try:
        return EDITIONS[(product, edition)]
    except KeyError:
        raise ValueError(f"Unknown edition: {product}/{edition}") from None
