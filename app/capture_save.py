"""One FIFO writer for user-requested screenshots. Never log image or path data."""
from __future__ import annotations

from contextlib import suppress
from datetime import datetime
import errno
from itertools import count
import os
from pathlib import Path
from queue import Queue, Full
from threading import Thread
from uuid import uuid4

from PIL import Image
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage


def _names(when: datetime):
    base = when.strftime("%Y-%m-%d_%H%M%S")
    yield base + ".png"
    base += f"_{when.microsecond // 1000:03d}"
    yield base + ".png"
    for index in count(2):
        yield f"{base}_{index}.png"


def save_png(image: QImage, folder: str, when: datetime) -> str:
    # Only transfer pixels. In particular, do not copy QImage text keys or profiles.
    try:
        rgba = image.convertToFormat(QImage.Format.Format_RGBA8888)
        pixels = Image.frombytes("RGBA", (rgba.width(), rgba.height()), bytes(rgba.constBits()))
    except Exception:
        return "encode"

    temp = None
    try:
        # Windows tempfile may retry access denials as name collisions.
        candidate = Path(folder) / f"{uuid4().hex}.tmp"
        with candidate.open("xb") as stream:
            temp = candidate
            try:
                pixels.save(stream, format="PNG")
            except OSError:
                raise
            except Exception:
                return "encode"
            stream.flush()
            os.fsync(stream.fileno())
        for name in _names(when):
            try:
                target = Path(folder) / name
                if os.name == "nt":
                    os.rename(temp, target)  # Windows refuses an existing destination.
                    temp = None
                else:
                    os.link(temp, target)
                return "saved"
            except FileExistsError:
                continue
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    except PermissionError:
        return "denied"
    except OSError as exc:
        if exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) in (39, 112):
            return "full"
        return "error"
    finally:
        if temp is not None:
            with suppress(OSError):
                temp.unlink()


class CaptureSaver(QObject):
    finished = Signal(str, str)

    def __init__(self):
        super().__init__()
        self._jobs = Queue(maxsize=4)
        self._thread = None
        self._closing = False

    def submit(self, image: QImage, folder: str, when: datetime) -> bool:
        # Only the GUI thread submits and initiates shutdown.
        if self._closing or self._jobs.full():
            return False
        if self._thread is None:
            thread = Thread(target=self._run, daemon=True)
            thread.start()
            self._thread = thread
        self._jobs.put_nowait((QImage(image), folder, when))
        return True

    def _run(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                result = save_png(*job)
            except Exception:
                result = "error"
            self.finished.emit(result, job[1])
            del job
            if self._closing and self._jobs.empty():
                return

    def close(self, timeout=10.0):
        self._closing = True
        if self._thread is not None:
            with suppress(Full):
                self._jobs.put_nowait(None)
            # Five 4K images took ~5 s locally. Allow twice that, never wait forever on SMB.
            self._thread.join(timeout)
