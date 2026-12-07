"""Prepare content-addressed repository patches without creating a GitHub release.

Run from the source tree:
    python -m deployment.repository_feed FEED_CHECKOUT OLD_STAGE NEW_STAGE
Each edition has its own feed (the update-feed branch of its distribution repository);
publish-repository-update.ps1 checks that the checkout belongs to the right one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from .create_update import create_update
from .release_bundle import validate_tree
from .update_helper import digest, read_marker, read_revision

PART_SIZE = 50 * 1024 * 1024


def identity(root: Path) -> str:
    return f"{read_marker(root)['version']}-r{read_revision(root)}"


def route(entry: dict) -> tuple:
    """One published route per base, target, edition and product (main when absent)."""
    return entry["base"], entry["target"], entry["edition"], entry.get("product", "main")


def add_patch(feed_root: Path, old: Path, new: Path) -> dict:
    """Build a verified delta and add it to the feed; retain older base routes."""
    feed_root, old, new = feed_root.resolve(), old.resolve(), new.resolve()
    validate_tree(old, require_canonical=True)
    validate_tree(new, require_canonical=True)
    feed_root.mkdir(parents=True, exist_ok=True)
    manifest_path = feed_root / "manifest.json"
    feed = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"schema": 1, "updates": []}
    if feed.get("schema") != 1 or not isinstance(feed.get("updates"), list):
        raise ValueError("Invalid existing repository feed")
    packages = feed_root / "packages"
    packages.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mst-feed-") as temp:
        patch = create_update(old, new, Path(temp))
        sha = digest(patch)
        marker = read_marker(new)
        entry = {
            "base": identity(old), "target": identity(new),
            "edition": marker["edition"],
            "sha256": sha, "size": patch.stat().st_size, "parts": [],
        }
        if marker.get("product", "main") != "main":
            entry["product"] = marker["product"]
        with patch.open("rb") as stream:
            index = 0
            while chunk := stream.read(PART_SIZE):
                name = f"{sha}.part{index:02d}"
                dest = packages / name
                if dest.exists():
                    if dest.read_bytes() != chunk:
                        raise ValueError("Existing update part has different content")
                else:
                    with tempfile.NamedTemporaryFile(dir=packages, delete=False) as pending:
                        pending.write(chunk)
                        pending_path = Path(pending.name)
                    pending_path.replace(dest)
                entry["parts"].append("packages/" + name)
                index += 1
        existing = [item for item in feed["updates"] if route(item) == route(entry)]
        if existing and existing != [entry]:
            raise ValueError("A published update route is immutable. Increment the target revision.")
        if not existing:
            feed["updates"].append(entry)
        pending = manifest_path.with_suffix(".tmp")
        pending.write_text(json.dumps(feed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        pending.replace(manifest_path)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feed", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    print(json.dumps(add_patch(args.feed, args.old, args.new), ensure_ascii=False))


if __name__ == "__main__":
    main()
