from __future__ import annotations

import os
import sys
from pathlib import Path

from app.rocm_runtime import prepare_rocm_runtime

prepare_rocm_runtime()

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QIcon

from app.capture import enable_dpi_awareness
from app.config import APP_ICON, CONFIG_PATH
from app.single_instance import SingleInstance
from app.main_window import MainWindow


def main() -> int:
    smoke_output = Path(sys.argv[2]) if len(sys.argv) == 3 and sys.argv[1] == "--smoke-test" else None
    if smoke_output is not None:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    enable_dpi_awareness()
    app = QApplication(sys.argv)
    app.setApplicationName("MangaScreenTranslator")
    app.setWindowIcon(QIcon(str(APP_ICON)))
    instance = None
    if smoke_output is None:
        instance = SingleInstance(CONFIG_PATH.parent)
        if not instance.acquire():
            return 0
    win = MainWindow()
    if instance is not None:
        instance.activated.connect(win._restore_from_tray)
        app.aboutToQuit.connect(instance.close)
    if smoke_output is not None:
        from deployment.smoke_test import run_smoke_test

        return run_smoke_test(win, smoke_output)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
