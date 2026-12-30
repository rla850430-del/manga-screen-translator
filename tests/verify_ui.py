"""Offline smoke checks of the public MainWindow and its UI components.

Run from the repository root using the prepared Python environment:
    python tests/verify_ui.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_capture(window):
    import ctypes
    from ctypes import wintypes
    from PySide6.QtGui import QImage
    from app.config import AppConfig
    from app.ui.hotkeys import HOTKEY_COPY_TRANSLATED_IMAGE, WM_HOTKEY

    image = QImage(12, 8, QImage.Format.Format_RGB32)
    image.fill(0xff336699)
    msg = wintypes.MSG(message=WM_HOTKEY, wParam=HOTKEY_COPY_TRANSLATED_IMAGE)
    with (
        patch.object(window, "_registered_hotkeys", {HOTKEY_COPY_TRANSLATED_IMAGE}),
        patch.object(window, "_target_is_active", return_value=True),
        patch.object(window.overlay, "isVisible", return_value=True),
        patch.object(window.overlay, "translated_image", return_value=image),
        patch("app.ui.monitoring.QGuiApplication.clipboard") as clipboard,
    ):
        for enabled in (False, True):
            for button in (True, False):
                with TemporaryDirectory() as folder, patch.object(window, "_capture_saver", None), patch.object(
                    window, "config", AppConfig(capture_save_enabled=enabled, capture_notice_seen=True,
                                                capture_save_folder=folder)
                ):
                    clipboard.reset_mock()
                    if button:
                        window.btn_copy_image.click()
                    else:
                        assert window._dispatch_native_hotkey(b"windows_generic_MSG", ctypes.addressof(msg))
                    if window._capture_saver is not None:
                        window._capture_saver.close()
                    clipboard.return_value.setImage.assert_called_once_with(image)
                    files = list(Path(folder).glob("*.png"))
                    assert len(files) == int(enabled)
                    if enabled:
                        assert QImage(str(files[0])).convertToFormat(image.format()) == image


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
            check_capture(window)
            assert window.chk_capture_save.isVisible() and not window.chk_capture_save.isChecked()
            assert window.capture_folder.isVisible() and window.capture_folder.isReadOnly()
            window._capture_result("saved", temp)
            window.lbl_status.setText("monitoring")
            assert window.btn_capture_open.isVisible()
            assert window.lbl_capture_result.text() == "번역 화면을 복사하고 PNG로 저장했습니다."
            assert window.windowTitle() == localize("ko", "실시간 다국어 화면 번역기")

            # Basic/advanced controls and layouts must remain functional.
            window.btn_advanced.setChecked(True)
            assert [window.opt_form.getWidgetPosition(w)[0] for w in (window.chk_show_overlay, window.chk_background_translation, window.chk_capture_save, window.capture_controls)] == list(range(window.opt_form.rowCount() - 4, window.opt_form.rowCount()))
            app.processEvents()
            window.btn_horizontal_layout.setChecked(True)
            app.processEvents()
            assert window.centralWidget().horizontal_layout

            # Backend visibility must follow the selected service.
            window.combo_ollama_mode.setCurrentIndex(window.combo_ollama_mode.findData("google"))
            assert window.google_key_controls.isVisible()
            window.combo_ollama_mode.setCurrentIndex(window.combo_ollama_mode.findData("embedded"))
            assert window.embedded_model_controls.isVisible()

            # Installed DLLs are selectable and previously chosen external paths remain.
            from app.ui.downloads import DllDownloadThread
            managed = Path(temp) / "dll-engines" / "jakotrans-x86" / "J2KEngine.dll"
            managed.parent.mkdir(parents=True)
            managed.write_bytes(b"test")
            external = Path(temp) / "custom-engine" / "J2KEngine.dll"
            external.parent.mkdir()
            external.write_bytes(b"test")
            # Reproduce the report: source Auto and target Korean.
            window.combo_source_lang.setCurrentIndex(0)
            window.combo_target_lang.setCurrentIndex(window.combo_target_lang.findData("영어"))
            dll_index = window.combo_ollama_mode.findData("j2k")
            assert not window.combo_ollama_mode.model().item(dll_index).isEnabled()
            window.combo_target_lang.setCurrentIndex(window.combo_target_lang.findData("한국어"))
            assert window.combo_ollama_mode.model().item(dll_index).isEnabled()
            window.combo_ollama_mode.setCurrentIndex(dll_index)
            from app.languages import SOURCE_LANGUAGES
            assert window.combo_source_lang.currentData() == SOURCE_LANGUAGES[1]
            assert not window.combo_source_lang.isEnabled()
            assert not window.combo_target_lang.isEnabled()
            assert window.combo_installed_dlls.isVisible()
            assert window.combo_installed_dlls.currentData() == str(managed.resolve())
            window._select_translation_dll(external)
            window._sync_translation_backend()
            assert window.combo_installed_dlls.count() == 2
            assert window.combo_installed_dlls.currentData() == str(external.resolve())
            window.combo_installed_dlls.setCurrentIndex(window.combo_installed_dlls.findData(str(managed.resolve())))
            assert window.config.dll_translation_path == str(managed.resolve())
            # Simulate a completed DLL download and verify the saved selection refreshes.
            job = DllDownloadThread("j2k", window)
            job.dll_path = managed
            window._model_download = job
            window._on_model_download_finished()
            assert window.combo_installed_dlls.currentData() == str(managed.resolve())
            assert str(external.resolve()) in window.config.dll_translation_paths
            window.combo_ollama_mode.setCurrentIndex(window.combo_ollama_mode.findData("embedded"))
            assert not window.combo_installed_dlls.isVisible()
            assert window.combo_source_lang.isEnabled() and window.combo_target_lang.isEnabled()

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
