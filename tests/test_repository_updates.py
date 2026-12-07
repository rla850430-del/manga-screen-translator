import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.updates import repository_update
from deployment.create_update import create_update
from deployment.repository_feed import add_patch, route
from deployment.update_helper import apply_update, digest, read_revision
from test_release_packaging import make_build, write_file


class RepositoryUpdateTests(unittest.TestCase):
    @patch("app.updates.APP_VERSION", "0.8.6")
    def test_same_version_revision_and_content_addressed_feed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = make_build(root / "old", version="v0.8.6")
            new = make_build(root / "new", version="v0.8.6")
            write_file(old, "_internal/update-revision.json", b'{"revision":1}')
            write_file(new, "_internal/update-revision.json", b'{"revision":2}')
            write_file(new, "MangaScreenTranslator.exe", b"new executable")
            with patch("deployment.repository_feed.PART_SIZE", 128):
                entry = add_patch(root / "feed", old, new)
            feed = json.loads((root / "feed/manifest.json").read_text())
            self.assertEqual(entry["base"], "v0.8.6-r1")
            self.assertEqual(entry["target"], "v0.8.6-r2")
            self.assertGreater(len(entry["parts"]), 1)
            self.assertEqual(repository_update(feed, "standard", 1)[0], "v0.8.6-r2")
            self.assertIsNone(repository_update(feed, "cuda", 1))
            self.assertIsNone(repository_update(feed, "standard", 2))
            package = root / "joined.zip"
            with package.open("wb") as stream:
                for part in entry["parts"]:
                    stream.write((root / "feed" / part).read_bytes())
            self.assertEqual(digest(package), entry["sha256"])
            write_file(old, "config.json", b"keep")
            apply_update(old, package, entry["sha256"], entry["target"])
            self.assertEqual(read_revision(old), 2)
            self.assertEqual((old / "config.json").read_bytes(), b"keep")
            self.assertEqual((old / "MangaScreenTranslator.exe").read_bytes(), b"new executable")
            with self.assertRaises(ValueError):
                apply_update(old, package, entry["sha256"], entry["target"])

    def test_feed_urls_follow_edition_repository_and_product(self):
        sha = "b" * 64
        entry = dict(base="v0.8.6-r1", target="v0.8.6-r2", edition="rocm",
                     sha256=sha, size=100, parts=[f"packages/{sha}.part00"])
        feed = {"schema": 1, "updates": [entry]}
        with patch("app.updates.APP_VERSION", "0.8.6"):
            urls = repository_update(feed, "rocm", 1)[1][0]
            self.assertTrue(urls[0].startswith(
                "https://raw.githubusercontent.com/rla850430-del/manga-screen-translator-amd-rocm/update-feed/"))
            self.assertIsNone(repository_update(feed, "cuda", 1))
            entry["product"] = "lite"  # another product's patch is never applied to the main app
            self.assertIsNone(repository_update(feed, "rocm", 1))

    @patch("app.updates.APP_VERSION", "0.8.6")
    def test_rejects_malformed_and_external_part_paths(self):
        sha = "a" * 64
        entry = dict(base="v0.8.6-r1", target="v0.8.6-r2", edition="standard",
                     sha256=sha, size=100, parts=["https://example.com/payload"])
        with self.assertRaises(ValueError):
            repository_update({"schema": 1, "updates": [entry]}, "standard", 1)
        entry["parts"] = [f"packages/{sha}.part01", f"packages/{sha}.part00"]
        with self.assertRaises(ValueError):
            repository_update({"schema": 1, "updates": [entry]}, "standard", 1)

    def test_feed_routes_of_different_products_do_not_collide(self):
        main = dict(base="v0.8.7-r1", target="v0.8.7-r2", edition="standard")
        self.assertEqual(route(main), route({**main, "product": "main"}))
        self.assertNotEqual(route(main), route({**main, "product": "lite"}))

    def test_revision_patch_refuses_modified_base(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = make_build(root / "old", version="v0.8.6")
            new = make_build(root / "new", version="v0.8.6")
            write_file(new, "_internal/update-revision.json", b'{"revision":2}')
            write_file(new, "MangaScreenTranslator.exe", b"new executable")
            package = create_update(old, new, root / "patches")
            write_file(old, "MangaScreenTranslator.exe", b"modified")
            with self.assertRaises(ValueError):
                apply_update(old, package, digest(package), "v0.8.6-r2")
            self.assertEqual(read_revision(old), 1)
            self.assertEqual((old / "MangaScreenTranslator.exe").read_bytes(), b"modified")


if __name__ == "__main__":
    unittest.main()
