"""Set process-local DLL search paths for the optional bundled HIP runtime."""
import os
import sys
from pathlib import Path

_handles = []


def prepare_rocm_runtime():
    if os.name != "nt":
        return
    roots = [Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))]
    roots.extend(Path(p) for p in sys.path if p)
    for root in roots:
        dirs = [root / package / "bin" for package in ("_rocm_sdk_core", "_rocm_sdk_libraries")]
        if not all(d.is_dir() for d in dirs):
            continue
        # Keep MIOpen's writable caches out of the installation directory.
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "MangaScreenTranslator-ROCm-Test"
        for key, name in (("MIOPEN_USER_DB_PATH", "miopen-db"), ("MIOPEN_CUSTOM_CACHE_DIR", "miopen-cache")):
            if key not in os.environ:
                folder = base / name
                try:
                    folder.mkdir(parents=True, exist_ok=True)
                    os.environ[key] = str(folder)
                except OSError:
                    pass
        os.environ["PATH"] = os.pathsep.join([*(str(d) for d in dirs), os.environ.get("PATH", "")])
        for folder in dirs:
            _handles.append(os.add_dll_directory(str(folder)))
        return
