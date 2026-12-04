"""Reduce a Windows ROCm test bundle to RX 6000+ and corresponding APUs.

Remove only explicitly excluded architecture resources and byte-identical
root-level DLLs whose canonical copies are in the runtime search directories.
Do not remove duplicates from separate llama.cpp server directories: those
executables must locate their private DLLs before the system DLL search path.
"""
from pathlib import Path
import argparse
import filecmp
import os
import re
import shutil

GPU_TARGETS = tuple(f"gfx{code}" for code in (
    *range(1030, 1037), *range(1100, 1104), *range(1150, 1154), 1200, 1201
))
EXCLUDED = re.compile(r"(?<![a-z0-9])gfx(?:101[012]|908|90a|942|950)(?![a-z0-9])", re.I)
CANONICAL_DLL_DIRS = ("torch/lib", "_rocm_sdk_core/bin", "_rocm_sdk_libraries/bin")
# App only starts llama-server.exe. Keep DLLs, architecture probes and the
# compiler/linker binaries needed for runtime GPU kernel compilation.
LLVM_DEVELOPER_TOOLS = frozenset({
    "clang-apply-replacements.exe", "clang-change-namespace.exe", "clang-doc.exe",
    "clang-include-cleaner.exe", "clang-include-fixer.exe", "clang-move.exe",
    "clang-query.exe", "clang-reorder-fields.exe", "clang-scan-deps.exe",
    "clang-tidy.exe", "clang-tblgen.exe", "find-all-symbols.exe",
    "modularize.exe", "pp-trace.exe", "llvm-cov.exe", "llvm-profdata.exe",
    "llvm-test-mustache-spec.exe", "llvm-perfectshuffle.exe", "yaml-bench.exe",
    "unicodeNameMappingGenerator.exe".lower(), "nvptx-arch.exe", "flang.exe",
    "amdflang.exe",
})
# These executables are alternate frontends, unused by Windows HIP kernels.
# Only drop the aliases when their bytes match the retained counterpart.
LLVM_TOOL_ALIASES = {
    "clang-cl.exe": "clang.exe", "clang-cpp.exe": "clang.exe",
    "ld64.lld.exe": "lld.exe", "wasm-ld.exe": "lld.exe",
    "llvm-dlltool.exe": "llvm-ar.exe", "llvm-lib.exe": "llvm-ar.exe",
    "llvm-ranlib.exe": "llvm-ar.exe", "llvm-install-name-tool.exe": "llvm-objcopy.exe",
    "llvm-otool.exe": "llvm-objdump.exe", "llvm-strip.exe": "llvm-objcopy.exe",
    "llvm-addr2line.exe": "llvm-symbolizer.exe", "llvm-readelf.exe": "llvm-readobj.exe",
}


def omit(relative: Path, internal: Path) -> bool:
    # Filename conventions include both underscores and hyphens.
    if EXCLUDED.search(relative.as_posix()):
        return True
    parent = relative.parent.as_posix().lower()
    name = relative.name.lower()
    if parent == "llama-engine-rocm" and name == "llama.exe":
        return True
    if parent == "_rocm_sdk_core/bin" and name in {"clinfo.exe", "hipify-clang.exe", "hrr-playback.exe"}:
        return True
    if parent == "_rocm_sdk_core/lib/llvm/bin":
        if name in LLVM_DEVELOPER_TOOLS:
            return True
        canonical_name = LLVM_TOOL_ALIASES.get(name)
        if canonical_name:
            canonical = internal / relative.parent / canonical_name
            if canonical.is_file() and filecmp.cmp(internal / relative, canonical, shallow=False):
                return True
    if len(relative.parts) == 1 and relative.suffix.lower() == ".dll":
        f = internal / relative
        for directory in CANONICAL_DLL_DIRS:
            canonical = internal / directory / f.name
            if canonical.is_file() and filecmp.cmp(f, canonical, shallow=False):
                return True
    return False


def optimize(root: Path, destination: Path | None = None) -> tuple[int, int]:
    root = root.resolve()
    internal = root / "_internal"
    if not (root / "MangaScreenTranslator.exe").is_file() or not (internal / "torch/lib/torch_hip.dll").is_file():
        raise ValueError(f"Not an AMD ROCm portable tree: {root}")
    if destination is not None:
        destination = destination.resolve()
        if destination.exists() or destination == root or root in destination.parents:
            raise ValueError("Choose a new sibling output directory")
        destination.mkdir(parents=True)
    count = saved = 0
    for file in list(root.rglob("*")):
        if not file.is_file():
            continue
        rel = file.relative_to(root)
        excluded = rel.parts[0] == "_internal" and omit(file.relative_to(internal), internal)
        if excluded:
            count += 1
            saved += file.stat().st_size
            if destination is None:
                file.unlink()
            continue
        if destination is not None:
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(file, target)
            except OSError:
                shutil.copy2(file, target)
    return count, saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    count, saved = optimize(args.root, args.destination)
    print(f"Removed {count:,} files ({saved / 1e9:.2f} GB)")
