"""Create a verified incremental ZIP from two canonical release trees."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

# Preserve the original direct-file invocation as well as python -m.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.editions import DEFAULT_PRODUCT, lookup
from deployment.release_bundle import COMPRESSION_LEVEL, PORTABLE_LIMIT, is_private_file
from deployment.update_helper import digest, read_marker, read_revision, version_key, safe_path


def files(root: Path) -> dict[str, str]:
    """Collect only application paths that the updater can legally apply."""
    root = root.resolve()
    result = {}
    names = set()
    for path in root.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(root)
        name = relative.as_posix()
        if is_private_file(relative):
            continue
        try:
            safe_path(root, name)
        except ValueError:
            continue  # e.g. the installer's uninstaller or user-created files
        if path.is_symlink() or name.casefold() in names:
            raise ValueError(f"Unexpected linked or duplicate release path: {name}")
        names.add(name.casefold())
        result[name] = digest(path)
    return result


LEGACY_SUFFIX = {"standard": "standard", "cuda": "nvidia-cuda"}


def legacy_update_name(target: str, base: str, edition: str) -> str:
    """The name v0.8.2-v0.8.6 apps look for in the source repository's latest release.

    Those apps never learned the per-edition names, so a patch attached under this name is
    their one-click route to the first per-edition release.
    """
    if edition not in LEGACY_SUFFIX:
        raise ValueError(f"No legacy update name for edition: {edition}")
    return f"MangaScreenTranslator-{target}-from-{base}-windows-x64-{LEGACY_SUFFIX[edition]}-update.zip"


def create_update(old: Path, new: Path, output: Path, *, legacy_name: bool = False) -> Path:
    """Write a delta from an older release of the same edition, atomically."""
    old, new, output = old.resolve(), new.resolve(), output.resolve()
    old_info, new_info = read_marker(old), read_marker(new)
    old_revision, new_revision = read_revision(old), read_revision(new)
    if (old_info["edition"] != new_info["edition"]
            or version_key(old_info["version"], old_revision) >= version_key(new_info["version"], new_revision)):
        raise ValueError("Updates need an older version of the same edition.")
    if any(output == tree or output.is_relative_to(tree) for tree in (old, new)):
        raise ValueError("Update output must be outside both release trees.")
    before, after = files(old), files(new)
    entries = [
        {"path": name, "old": before.get(name), "new": after.get(name)}
        for name in sorted(set(before) | set(after))
        if before.get(name) != after.get(name)
    ]
    product = new_info.get("product", DEFAULT_PRODUCT)
    if product != old_info.get("product", DEFAULT_PRODUCT):
        raise ValueError("Updates need an older version of the same product.")
    new_label, old_label = new_info["version"], old_info["version"]
    if new_label == old_label:
        new_label += f"-r{new_revision}"
        old_label += f"-r{old_revision}"
    if legacy_name:
        if product != DEFAULT_PRODUCT or new_label != new_info["version"]:
            raise ValueError("Legacy names exist only for main-app updates between versions.")
        filename = legacy_update_name(new_label, old_label, new_info["edition"])
    else:
        filename = lookup(new_info["edition"], product).update_name(new_label, old_label)
    manifest = {
        "base": old_info["version"],
        "target": new_info["version"],
        "edition": new_info["edition"],
        "base_revision": old_revision,
        "target_revision": new_revision,
        "files": entries,
    }
    if product != DEFAULT_PRODUCT:
        manifest["product"] = product  # main-app manifests stay readable by pre-0.8.7 helpers
    output.mkdir(parents=True, exist_ok=True)
    path = output / filename
    with tempfile.TemporaryDirectory(prefix=".mst-delta-", dir=output) as temporary:
        pending = Path(temporary) / filename
        with ZipFile(pending, "w", ZIP_DEFLATED, compresslevel=COMPRESSION_LEVEL) as archive:
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
            for entry in entries:
                if entry["new"]:
                    archive.write(new / entry["path"], "files/" + entry["path"])
        if pending.stat().st_size >= PORTABLE_LIMIT:
            raise ValueError("Update too large; offer the full installer instead.")
        with ZipFile(pending) as archive:
            if archive.testzip() is not None:
                raise ValueError("Update ZIP integrity check failed")
        pending.replace(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--legacy-name", action="store_true",
                        help="Name the patch as pre-0.8.7 apps expect (for the source repository's latest release)")
    args = parser.parse_args()
    print(create_update(args.old, args.new, args.output, legacy_name=args.legacy_name))


if __name__ == "__main__":
    main()
