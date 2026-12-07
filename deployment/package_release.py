"""Stage a frozen application and create portable, installer and update assets.

Run from the repository root with Python 3.12:
    python -m deployment.package_release <build> <output> --stage <directory>

Pass --iscc for an installer, --previous-build for an incremental update, and
--previous-zip (repeatable) to speed up portable CUDA size estimation.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

from app.editions import lookup

from .create_update import create_update
from .release_bundle import package_portable, stage_release, validate_tree
from .update_helper import read_marker

ROOT = Path(__file__).resolve().parents[1]
INSTALLER_LIMIT = 2 * 1024**3


def compile_installer(stage: Path, output: Path, iscc: Path) -> list[Path]:
    """Compile Inno Setup with the canonical stage, never the raw build."""
    validate_tree(stage, require_canonical=True)
    marker = read_marker(stage)
    version, edition = marker["version"], marker["edition"]
    basename = lookup(edition, marker.get("product", "main")).setup_basename(version)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mst-installer-", dir=output) as temporary:
        subprocess.run([
            str(iscc.resolve()),
            f"/DEdition={edition}",
            f"/DVersion={version[1:]}",
            # absolute(), not resolve(): keep a short alias (subst drive) the caller chose.
            # ISCC cannot read files past 260 characters, and ROCm adds 174-character paths.
            f"/DAppSource={stage.absolute()}",
            f"/DOutputDir={temporary}",
            f"/DOutputBase={basename}",
            f"/DIconFile={ROOT / 'assets/app-icon.ico'}",
            str(ROOT / "deployment/installer.iss"),
        ], check=True)
        results = Path(temporary)
        exe = results / f"{basename}.exe"
        data = sorted(results.glob(f"{basename}-*.bin"))
        paths = [exe, *data]
        # GPU editions exceed one GitHub asset, so Inno Setup spans them into .bin files.
        if not exe.is_file() or bool(data) != (edition != "standard"):
            raise ValueError("Unexpected installer output")
        if any(not 0 < path.stat().st_size < INSTALLER_LIMIT for path in paths):
            raise ValueError("Installer asset exceeds the size limit or is empty")
        targets = [output / path.name for path in paths]
        if any(path not in targets for path in output.glob(f"{basename}-*.bin")):
            raise ValueError("Stale installer data in output directory; use a clean release output")
        for path, target in zip(paths, targets, strict=True):
            path.replace(target)
        return targets


def package_release(build: Path, output: Path, stage: Path, *, iscc: Path | None = None,
                    previous_build: Path | None = None,
                    previous_zips: list[Path] | None = None) -> list[Path]:
    build, output, stage = build.resolve(), output.resolve(), stage.resolve()
    if any(output == tree or output.is_relative_to(tree) for tree in (build, stage)):
        raise ValueError("Package output must be outside the build and the canonical stage")
    if iscc is not None and not iscc.is_file():
        raise FileNotFoundError(f"Inno Setup compiler not found: {iscc}")
    if previous_build is not None:
        validate_tree(previous_build, require_canonical=True)
        previous = read_marker(previous_build)
        current = read_marker(build)
        if previous["edition"] != current["edition"]:
            raise ValueError("The previous stage must have the same edition")
        if tuple(map(int, previous["version"][1:].split("."))) >= tuple(map(int, current["version"][1:].split("."))):
            raise ValueError("The previous stage must have an older version")

    stage = stage_release(build, stage)
    artifacts = package_portable(stage, output, previous_zips=previous_zips)
    if iscc is not None:
        artifacts.extend(compile_installer(stage, output, iscc))
    if previous_build is not None:
        artifacts.append(create_update(previous_build, stage, output))
    for path in artifacts:
        print(path, flush=True)
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="PyInstaller MangaScreenTranslator application directory")
    parser.add_argument("output", type=Path, help="Destination for release assets")
    parser.add_argument("--stage", type=Path, required=True, help="A new directory to retain as the canonical release tree")
    parser.add_argument("--iscc", type=Path, help="Optional Inno Setup ISCC.exe path")
    parser.add_argument("--previous-build", type=Path, help="Canonical tree of an older release (same edition)")
    parser.add_argument("--previous-zip", type=Path, action="append", default=[], help="Previous portable ZIP (repeatable)")
    args = parser.parse_args()
    package_release(args.build, args.output, args.stage, iscc=args.iscc,
                    previous_build=args.previous_build, previous_zips=args.previous_zip)


if __name__ == "__main__":
    main()
