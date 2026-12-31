"""Background Qt jobs for model and update downloads."""
from __future__ import annotations

from contextlib import suppress
from pathlib import Path
import tempfile

from PySide6.QtCore import QThread, Signal

from app.verified_download import download_verified
from app.embedded_engine import download_model
from app.machine_translation import download_machine_model


class ModelDownloadThread(QThread):
    progress = Signal(int)
    failed = Signal(str)

    def __init__(self, selection: str, parent=None, *, machine: bool = False) -> None:
        super().__init__(parent)
        self.selection = selection
        self.machine = machine

    def run(self) -> None:
        try:
            if self.machine:
                download_machine_model(self.progress.emit, self.isInterruptionRequested)
            else:
                download_model(self.selection, self.progress.emit, self.isInterruptionRequested)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(f"모델 다운로드 실패: {exc}")


class DllDownloadThread(ModelDownloadThread):
    """Reuse the model download lifecycle for DLL engines."""

    def __init__(self, selection, parent=None):
        super().__init__(selection, parent)
        self.dll_path = None

    def run(self):
        from app.translation.dll_download import download_dll_engine
        try:
            self.dll_path = download_dll_engine(self.selection, self.progress.emit, self.isInterruptionRequested)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(f"DLL 다운로드 실패: {exc}")


class UpdateDownloadThread(QThread):
    progress = Signal(int)
    failed = Signal(str)

    def __init__(self, asset, parent=None):
        super().__init__(parent)
        self.asset = asset
        self.archive = None

    def run(self):
        url, expected_hash, expected_size = self.asset
        path = None
        try:
            with tempfile.NamedTemporaryFile(prefix="mst-update-", suffix=".zip", delete=False) as f:
                path = Path(f.name)
                urls = (url,) if isinstance(url, str) else url
                if not download_verified(
                    urls, f, expected_size, expected_hash, self.progress.emit, self.isInterruptionRequested,
                    size_error=ValueError("Unexpected update size"),
                    integrity_error=ValueError("Update checksum mismatch"),
                ):
                    return
            if self.isInterruptionRequested():
                return
            self.archive = path
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))
        finally:
            if path is not None and self.archive is None:
                with suppress(OSError):
                    path.unlink(missing_ok=True)
