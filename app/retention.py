"""Best-effort cleanup limited to known app staging layouts."""
import re
import stat
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path

MAX_AGE = 7 * 24 * 60 * 60
_TOKEN = r"[a-z0-9_]{8}"
_PART = re.compile(rf"tmp{_TOKEN}\.part")
_TEMP = re.compile(rf"tmp{_TOKEN}")
_ENGINE = re.compile(rf"engine-{_TOKEN}")
_ZIP = re.compile(rf"mst-update-{_TOKEN}\.zip")
_UPDATER = re.compile(rf"mst-updater-{_TOKEN}")
_HELPER = "MangaScreenTranslatorUpdater.exe"
_DIRECTML = ("hayai-directml-fp32-v1", "hayai-directml-fp16")

# Mirror the downloaders without importing model runtimes at startup.
_MACHINE = {"model.zip": None, "model": dict.fromkeys((
    "config.json", "model.bin", "sentencepiece.bpe.model", "shared_vocabulary.json",
    "special_tokens_map.json", "tokenizer_config.json", "vocab.json", "LICENSE", "NOTICE.txt",
))}
_HAYAI = {"result": None, "upstream.onnx": None}
_DLL = {"download": None, "installed": {"J2KEngine.dll": None}}


def plain_stat(path, *, directory=False):
    info = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError("Unexpected file type")
    return info


def _plan(folder, layout, cutoff, *, partials=False):
    """Validate the entire bounded layout before removing even one entry."""
    if plain_stat(folder, directory=True).st_mtime >= cutoff:
        return None
    plan = []
    for child in folder.iterdir():
        if child.name not in layout and not (partials and _PART.fullmatch(child.name)):
            return None
        nested = layout.get(child.name)
        if nested is None:
            if plain_stat(child).st_mtime >= cutoff:
                return None
            plan.append(child.unlink)
        else:
            contents = _plan(child, nested, cutoff)
            if contents is None:
                return None
            plan.extend(contents)
    plan.append(folder.rmdir)
    return plan


def _updater(folder, cutoff):
    if plain_stat(folder, directory=True).st_mtime >= cutoff:
        return
    children = list(folder.iterdir())
    if children:
        if len(children) != 1 or children[0].name != _HELPER:
            return
        plain_stat(children[0])
        children[0].unlink()
    folder.rmdir()


def _clean(base, temp):
    cutoff = time.time() - MAX_AGE
    ocr = Path("ocr-models")
    locations = [
        (None, _ZIP, _UPDATER, None),
        (Path("."), None, _TEMP, _MACHINE),
        (Path("dll-engines"), None, _ENGINE, _DLL),
        (Path("translation-models"), _PART, None, None),
        (ocr, _PART, None, None),
        (ocr / "hayai-supernova", _PART, None, None),
        (ocr / "pp-v6-medium", _PART, None, None),
        *((ocr / name, _PART, _TEMP, _HAYAI) for name in _DIRECTML),
    ]
    for relative, files, folders, layout in locations:
        with suppress(OSError):
            # Only app-owned components below the configured roots must be plain.
            root = temp if relative is None else base
            if relative is not None:
                for part in relative.parts:
                    root /= part
                    plain_stat(root, directory=True)
            for path in root.iterdir():
                with suppress(OSError):
                    if files and files.fullmatch(path.name):
                        if plain_stat(path).st_mtime < cutoff:
                            path.unlink()
                    elif folders and folders.fullmatch(path.name):
                        if layout is None:
                            _updater(path, cutoff)
                        else:
                            plan = _plan(path, layout, cutoff, partials=layout is not _DLL)
                            for remove in plan or ():
                                remove()


def start(base):
    def worker():
        # Never send cleanup errors through the diagnostic exception hook.
        with suppress(Exception):
            _clean(base, Path(tempfile.gettempdir()))

    with suppress(RuntimeError, OSError):
        threading.Thread(target=worker, daemon=True).start()
