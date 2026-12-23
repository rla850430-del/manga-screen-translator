"""Download pinned, compatible Japanese-to-Korean DLL engine releases."""
from __future__ import annotations

import hashlib
from pathlib import Path
import ssl
import tempfile

import httpx
import truststore

from app.config import CONFIG_PATH
from app.installation import publish_installation

ENGINES = {
    "j2k": (
        "jakoTrans J2K (x86)",
        "https://github.com/rla850430-del/manga-screen-translator/releases/download/v0.8.5/jakoTrans-J2KEngine-x86.dll",
        "a0e744b2645168555d81ee009a72fac438d76b884526e43cf04ab1d5b3c0241b",
        59005952, "jakotrans-x86",
    ),

}


def installed_dlls(config, root=None) -> list[tuple[str, Path]]:
    """List installed catalog engines and DLLs previously selected by the user."""
    base = Path(root) if root is not None else CONFIG_PATH.parent
    candidates = [(label, base / "dll-engines" / folder / "J2KEngine.dll")
                  for label, _, _, _, folder in ENGINES.values()]
    candidates.append(("jakoTrans J2K (x86)", base / "j2k" / "J2KEngine.dll"))
    remembered = config.dll_translation_paths if isinstance(config.dll_translation_paths, list) else []
    for value in [config.dll_translation_path, *remembered]:
        if isinstance(value, str) and value:
            path = Path(value)
            candidates.append((f"{path.parent.name} / {path.name}", path))
    installed = []
    seen = set()
    for label, path in candidates:
        try:
            path = path.resolve()
            key = str(path).casefold()
            if key not in seen and path.is_file() and path.suffix.lower() == ".dll":
                installed.append((label, path))
                seen.add(key)
        except (OSError, ValueError):
            continue
    return installed


def remember_dll(config, path: Path) -> None:
    """Persist a selection, including earlier manually chosen DLLs."""
    previous = config.dll_translation_path
    paths = config.dll_translation_paths if isinstance(config.dll_translation_paths, list) else []
    values = [str(path.resolve()), previous, *paths]
    config.dll_translation_paths = list(dict.fromkeys(value for value in values if isinstance(value, str) and value))
    config.dll_translation_path = str(path.resolve())


def download_dll_engine(selection, progress, cancelled, root=None):
    _, url, expected_hash, expected_size, folder = ENGINES[selection]
    base = Path(root) if root is not None else CONFIG_PATH.parent / "dll-engines"
    target = base / folder
    dll = target / "J2KEngine.dll"

    def verified(path):
        if not path.is_file() or path.stat().st_size != expected_size:
            return False
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == expected_hash

    if verified(dll):
        progress(100)
        return dll
    if selection == "j2k" and root is None:
        # Reuse the known local engine while testing source builds.
        local = CONFIG_PATH.parent / "j2k" / "J2KEngine.dll"
        if verified(local):
            progress(100)
            return local
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="engine-", dir=base) as temp:
        staging = Path(temp) / "installed"
        staging.mkdir()
        archive = Path(temp) / "download"
        received = 0
        digest = hashlib.sha256()
        with archive.open("wb") as output, httpx.stream(
            "GET", url, follow_redirects=True, timeout=30,
            verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        ) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes(1024 * 1024):
                if cancelled():
                    return None
                received += len(chunk)
                if received > expected_size:
                    raise ValueError("Unexpected engine download size")
                digest.update(chunk)
                output.write(chunk)
                progress(min(99, received * 100 // expected_size))
        if received != expected_size or digest.hexdigest() != expected_hash:
            raise ValueError("Engine download checksum mismatch")
        archive.replace(staging / "J2KEngine.dll")
        if cancelled():
            return None
        # Keep existing user installations intact.
        if not verified(dll):
            publish_installation(staging, target)
        progress(100)
        return dll
