"""Download pinned, compatible Japanese-to-Korean DLL engine releases."""
from __future__ import annotations

import hashlib
from pathlib import Path
import ssl
import tempfile

import httpx
import truststore

from app.config import CONFIG_PATH

ENGINES = {
    "j2k": (
        "jakoTrans J2K (x86)",
        "https://github.com/rla850430-del/manga-screen-translator/releases/download/v0.8.5/jakoTrans-J2KEngine-x86.dll",
        "a0e744b2645168555d81ee009a72fac438d76b884526e43cf04ab1d5b3c0241b",
        59005952, "jakotrans-x86",
    ),

}


def download_dll_engine(selection, progress, cancelled, root=None):
    _, url, expected_hash, expected_size, folder = ENGINES[selection]
    base = Path(root) if root is not None else CONFIG_PATH.parent / "dll-engines"
    target = base / folder
    dll = target / "J2KEngine.dll"
    if dll.is_file():
        progress(100)
        return dll
    if selection == "j2k" and root is None:
        # Reuse the known local engine while testing source builds.
        local = CONFIG_PATH.parent / "j2k" / "J2KEngine.dll"
        if local.is_file() and local.stat().st_size == expected_size:
            with local.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == expected_hash:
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
        staging.rename(target)
        progress(100)
        return dll
