"""Compatibility command for packaging a portable Windows release.

For a complete release (with a shared installer/update tree), use
python -m deployment.package_release instead.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from deployment.release_bundle import package_portable


def package(root: Path, output: Path, version: str, cuda: bool) -> None:
    package_portable(root, output, version=version, edition="cuda" if cuda else "standard",
                     omit_cuda_duplicates=cuda)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("version", help="Version including v prefix (for example v0.8.4)")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--previous-zip", type=Path, action="append", default=[])
    args = parser.parse_args()
    package_portable(args.build, args.output, version=args.version,
                     edition="cuda" if args.cuda else "standard",
                     previous_zips=args.previous_zip, omit_cuda_duplicates=args.cuda)
