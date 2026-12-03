"""Offline smoke checks of the public MainWindow and its UI components.

Run from the repository root using the prepared Python environment:
    python tests/verify_ui.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    # Select an isolated settings path before importing any application modules.
    with TemporaryDirectory(prefix="mst-ui-test-") as temp:
        os.environ["MANGA_TRANSLATOR_CONFIG_DIR"] = temp

        from PySide6.QtWidgets import QApplication
        from app.localization import localize
        from app.main_window import MainWindow

        app = QApplication([])
        window = MainWindow()
        try:
            window.show()
            app.processEvents()
            assert window.chk_watch_region.isChecked()
            assert window.windowTitle() == localize("ko", "실시간 다국어 화면 번역기")

            # Basic/advanced controls and layouts must remain functional.
            window.btn_advanced.setChecked(True)
            app.processEvents()
            window.btn_horizontal_layout.setChecked(True)
            app.processEvents()
            assert window.centralWidget().horizontal_layout

            # Backend visibility must follow the selected service.
            window.combo_ollama_mode.setCurrentIndex(window.combo_ollama_mode.findData("google"))
            assert window.google_key_controls.isVisible()
            window.combo_ollama_mode.setCurrentIndex(window.combo_ollama_mode.findData("embedded"))
            assert window.embedded_model_controls.isVisible()

            # Live localization must not recreate the window/worker or lose selections.
            window.combo_target_lang.setCurrentIndex(window.combo_target_lang.findData("한국어"))
            window.combo_ocr_profile.setCurrentIndex(window.combo_ocr_profile.findData("legacy"))
            window.txt_log.setPlainText("untranslated user OCR log")
            worker = Mock()
            window._worker = worker
            for language in ("en", "zh", "ko", "en", "ko"):
                window.combo_ui_language.setCurrentIndex(
                    window.combo_ui_language.findData(language)
                )
                app.processEvents()
                app.processEvents()
                assert window.windowTitle() == localize(language, "실시간 다국어 화면 번역기")
                assert window.btn_check_update.text() == localize(language, "업데이트 확인")
                assert window.combo_ocr_profile.currentData() == "legacy"
                assert window.txt_log.toPlainText() == "untranslated user OCR log"
                assert not window.lbl_ui_language_note.isVisible()
                worker.set_ui_language.assert_called_with(language)
                assert window._worker is worker
            window._worker = None
            assert window._collect_config().ocr_profile == "legacy"
            assert window._launch_pending_update()
            print("MainWindow UI smoke test PASSED")
        finally:
            window._worker = None
            window._exit_requested = True
            window.close()
            app.processEvents()


if __name__ == "__main__":
    main()
