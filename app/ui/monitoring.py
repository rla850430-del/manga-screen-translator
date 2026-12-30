"""Screen-region/window selection, monitoring worker and overlay/clipboard results."""
from __future__ import annotations

from datetime import datetime
import os
import time

from PySide6.QtGui import QGuiApplication
from app.ui.messages import QMessageBox

from app.capture_save import CaptureSaver
from app.capture import Rect, is_foreground_window, list_capturable_windows
from app.embedded_engine import model_path
from app.machine_translation import MODEL_NAME as MACHINE_MODEL_NAME
from app.overlay import RegionSelectorOverlay
from app.pipeline import PipelineResult
from app.worker import MonitorWorker


CAPTURE_MESSAGES = {
    "saved": "번역 화면을 복사하고 PNG로 저장했습니다.",
    "missing": "복사했습니다. 저장 폴더를 찾을 수 없습니다.",
    "denied": "복사했습니다. 선택한 폴더에 쓰기 권한이 없습니다.",
    "full": "복사했습니다. 저장 공간이 부족합니다.",
    "encode": "복사했습니다. PNG 이미지 변환에 실패했습니다.",
    "busy": "복사했습니다. 저장 대기 중인 이미지가 많아 이번 그림은 저장하지 못했습니다.",
    "error": "복사했습니다. 그림을 저장하지 못했습니다. 저장 폴더를 확인해 주세요.",
    "settings": "설정을 저장하지 못했습니다. 이전 설정을 유지합니다.",
    "open": "저장 폴더를 열 수 없습니다.",
    "clipboard": "번역 화면을 클립보드에 복사하지 못했습니다.",
}


class WindowMonitoringMixin:
    """Coordinate capture/translation lifecycle and present worker results."""

    _capture_saver = None
    _overlay_frame_event = None
    _restart_after_monitoring = False
    _retry_outline = False

    def _on_watch_mode_toggled(self, _button, checked: bool) -> None:
        if checked:
            self._on_mode_changed()

    def _on_mode_changed(self) -> None:
        win_mode = self.chk_watch_window.isChecked()
        self.window_target_controls.setVisible(win_mode)
        self.region_target_controls.setVisible(not win_mode)
        self.combo_windows.setEnabled(win_mode)
        self.btn_refresh_windows.setEnabled(win_mode)
        self.btn_select_region.setEnabled(not win_mode)
        self._sync_region_outline()
        self._sync_region_hotkeys()

    def _sync_region_outline(self) -> None:
        self.region_outline.set_active(self._worker is not None and not self._worker_stopping)
        rect = self._selected_region
        show_outline = (rect is not None and self.chk_watch_region.isChecked()
                        and self.chk_show_overlay.isChecked() and self._selector is None)
        self.chk_region_outline.setEnabled(rect is not None and self.chk_watch_region.isChecked())
        self._retry_outline = False
        if show_outline and self.chk_region_outline.isChecked():
            self.region_outline.update_geometry_physical(rect)
            self._retry_outline = not self.region_outline.screen_matched
            if self.region_outline.screen_matched:
                self.region_outline.raise_()
                self.region_outline.show()
        else:
            self.region_outline.hide()

    def _refresh_windows(self) -> None:
        current_hwnd = self.combo_windows.currentData()
        self._windows = list_capturable_windows(exclude_pids={os.getpid()})
        self.combo_windows.clear()
        for w in self._windows:
            label = f"{w.title} ({w.rect.width}x{w.rect.height})"
            self.combo_windows.addItem(label, w.hwnd)
        if current_hwnd is not None:
            idx = self.combo_windows.findData(current_hwnd)
            if idx >= 0:
                self.combo_windows.setCurrentIndex(idx)

    def _open_region_selector(self) -> None:
        if not self.chk_watch_region.isChecked() or self._selector is not None:
            return
        self._selector = RegionSelectorOverlay(self._ui_language)
        self._selector.region_selected.connect(self._on_region_selected)
        self._sync_region_outline()
        selector = self._selector
        selector.show()
        selector.raise_()
        selector.activateWindow()

    def _on_region_selected(self, rect: Rect | None) -> None:
        open_failed = self._selector is not None and self._selector.open_failed
        if self._selector is not None:
            self._selector.close()
            self._selector.deleteLater()
            self._selector = None
        if rect is None:
            if open_failed:
                self.lbl_status.setText(self._tr("화면 정보를 읽지 못해 영역 선택을 열지 못했습니다. 다시 시도하세요."))
            self._sync_region_outline()
            return
        target_changed = self._watched_hwnd is not None or rect != self._selected_region
        if target_changed:
            self._overlay_frame_event = None
            self.overlay.clear_patch(reset_expansion=True)
        self._selected_region = rect
        self.btn_clear_region.setEnabled(True)
        self.chk_watch_region.setChecked(True)
        if self._worker is not None and not self._worker_stopping and self._worker.isRunning():
            self._watched_hwnd = None
            self._foreground_timer.stop()
            if not target_changed:
                self.overlay.clear_patch()
            # Match F10 for user-selected regions when background translation
            # is enabled, even in manual mode; avoid refreshing on mere motion.
            refresh = not self.combo_translation_mode.currentData() and self.chk_background_translation.isChecked()
            self._worker.configure_region(rect, refresh=refresh)
        self._sync_region_outline()

    def _clear_region(self) -> None:
        self._selected_region = None
        if self._selector is not None:
            self._selector.close()
            self._selector.deleteLater()
            self._selector = None
        self.btn_clear_region.setEnabled(False)
        self._sync_region_outline()
        if self._watched_hwnd is not None:
            return
        self._overlay_frame_event = None
        self.overlay.clear_patch(reset_expansion=True)
        self.overlay.hide()
        if self._worker is not None and self._worker.isRunning():
            self._worker.configure_region(None)
            self.lbl_status.setText(self._tr("새 감시 영역을 선택하세요."))

    def _start_monitoring(self) -> None:
        if self._worker_stopping:
            if not self._close_after_monitoring:
                self._restart_after_monitoring = True
            return
        if not self._validate_monitoring_backend():
            return
        cfg = self._collect_config()
        if self.chk_watch_window.isChecked():
            hwnd = self.combo_windows.currentData()
            if not hwnd:
                QMessageBox.warning(self, self._tr("알림"), self._tr("감시할 창을 선택해 주세요."))
                return
        else:
            if self._selected_region is None:
                QMessageBox.warning(self, self._tr("알림"), self._tr("먼저 [영역 드래그 선택]으로 번역할 영역을 지정해 주세요."))
                return

        if self._worker is None:
            self._worker = MonitorWorker(cfg, ui_language=self._ui_language)
            self._worker.frame_translated.connect(self._on_frame_translated)
            self._worker.rect_updated.connect(self._on_rect_updated)
            self._worker.frame_invalidated.connect(self._on_frame_invalidated)
            self._worker.status_changed.connect(self._on_status_changed)
            self._worker.error_occurred.connect(self._on_error)
            self._worker.finished.connect(self._monitoring_finished)
        else:
            self._worker.update_config(cfg)

        if self.chk_watch_window.isChecked():
            self._watched_hwnd = int(self.combo_windows.currentData())
            self._foreground_timer.start()
            self._worker.configure_window(self._watched_hwnd)
        else:
            self._watched_hwnd = None
            self._foreground_timer.stop()
            assert self._selected_region is not None
            self._worker.configure_region(self._selected_region)

        if not self._worker.isRunning():
            self._worker.start()

        self.combo_preset.setEnabled(False)
        self.btn_save_preset.setEnabled(False)
        self.btn_delete_preset.setEnabled(False)
        self.combo_ollama_mode.setEnabled(False)
        self.edit_ollama_url.setEnabled(False)
        self.combo_embedded_compute.setEnabled(False)
        self.combo_memory_mode.setEnabled(False)
        self.combo_machine_compute.setEnabled(False)
        self.combo_embedded_model.setEnabled(False)
        self.btn_pick_model.setEnabled(False)
        self.btn_pick_dll.setEnabled(False)
        self.combo_installed_dlls.setEnabled(False)
        self.btn_download_dll.setEnabled(False)
        self.btn_download_model.setEnabled(False)
        self.btn_download_machine_model.setEnabled(False)
        self.chk_fast_text_overlay.setEnabled(False)
        self.chk_fast_general_ocr.setEnabled(False)
        self.combo_ocr_compute.setEnabled(False)
        self.combo_ocr_profile.setEnabled(False)
        self.google_key_controls.setEnabled(False)
        self.spin_google_limit.setEnabled(False)
        self.chk_watch_window.setEnabled(False)
        self.chk_watch_region.setEnabled(False)
        self.btn_start.setText(self._tr("⏹ 감시 중지 (F9)"))
        self._sync_region_outline()
        self.btn_refresh_now.setEnabled(cfg.show_overlay or cfg.background_translation)
        if not cfg.show_overlay:
            self.lbl_status.setText(self._tr("오버레이 꺼짐 · 번역 대기 중"))
        if cfg.show_overlay and self._target_is_active():
            self.overlay.show()

    def _stop_monitoring(self) -> None:
        if self._worker is None or self._worker_stopping:
            return
        self._worker_stopping = True
        self._sync_region_outline()
        self.btn_start.setEnabled(False)
        self.btn_refresh_now.setEnabled(False)
        self.lbl_status.setText(self._tr("감시 중지 중…"))
        self._overlay_frame_event = None
        self.overlay.clear_patch(reset_expansion=True)
        self.overlay.hide()
        self._worker.stop()

    def _monitoring_finished(self) -> None:
        if self.sender() is not self._worker:
            return
        self._worker = None
        self._worker_stopping = False
        self._watched_hwnd = None
        self._foreground_timer.stop()
        self._overlay_frame_event = None
        self.overlay.clear_patch(reset_expansion=True)
        self.overlay.hide()
        self.combo_preset.setEnabled(True)
        self.btn_save_preset.setEnabled(True)
        self.btn_delete_preset.setEnabled(True)
        self.combo_ollama_mode.setEnabled(True)
        self.edit_ollama_url.setEnabled(True)
        self.combo_embedded_compute.setEnabled(True)
        self.combo_memory_mode.setEnabled(True)
        self.combo_machine_compute.setEnabled(True)
        self.combo_embedded_model.setEnabled(True)
        self.btn_pick_model.setEnabled(True)
        self.btn_pick_dll.setEnabled(True)
        self.combo_installed_dlls.setEnabled(self.combo_installed_dlls.count() > 0)
        self.btn_download_dll.setEnabled(True)
        if self._embedded or self._machine:
            self._sync_translation_backend()
        self.chk_fast_text_overlay.setEnabled(True)
        self.chk_fast_general_ocr.setEnabled(True)
        self.combo_ocr_compute.setEnabled(True)
        self.combo_ocr_profile.setEnabled(True)
        self.google_key_controls.setEnabled(True)
        self.spin_google_limit.setEnabled(True)
        self.chk_watch_window.setEnabled(True)
        self.chk_watch_region.setEnabled(True)
        self.btn_start.setEnabled(True)
        self.btn_start.setText(self._tr("▶ 감시 시작 (F9)"))
        self._sync_region_outline()
        self.btn_refresh_now.setEnabled(False)
        self.lbl_status.setText(self._tr("중지됨"))
        restart = self._restart_after_monitoring
        self._restart_after_monitoring = False
        if self._close_after_monitoring:
            self.close()
        elif restart:
            self._start_monitoring()

    def _toggle_monitoring(self) -> None:
        if self._worker_stopping:
            self._start_monitoring()
            return
        if not self.btn_start.isEnabled():
            return
        if self._worker is None:
            self._start_monitoring()
        else:
            self._stop_monitoring()

    def _force_refresh(self) -> None:
        if self._worker is not None and not self._worker_stopping and (self.chk_show_overlay.isChecked() or self.chk_background_translation.isChecked()):
            self._worker.update_config(self._collect_config())
            self._worker.request_refresh(retry_preparation=True)

    def _target_is_active(self, rect: Rect | None = None) -> bool:
        if self._worker is None or self._worker_stopping:
            return False
        if self._watched_hwnd is not None:
            return is_foreground_window(self._watched_hwnd)
        return self._selected_region is not None and (rect is None or rect == self._selected_region)

    def _hide_inactive_overlay(self) -> None:
        if not self._target_is_active() and self.overlay.isVisible():
            self.overlay.hide()
            if self._worker is not None and self.config.automatic_translation:
                self._worker.request_refresh()

    def _on_background_translation_changed(self, checked: bool) -> None:
        self.config.background_translation = checked
        self._on_toggle_overlay(self.chk_show_overlay.isChecked())

    def _on_toggle_overlay(self, checked: bool) -> None:
        self.config.show_overlay = checked
        if not checked:
            self.overlay.reset_expansion()
        self._sync_region_outline()
        background = self.config.background_translation
        if not background:
            self.overlay.clear_patch()
        if checked and self._target_is_active():
            self.overlay.show()
            self._refresh_overlay_reference()
        else:
            self.overlay.hide()
        self.btn_refresh_now.setEnabled((checked or background) and self._worker is not None and not self._worker_stopping)
        if self._worker is not None and not self._worker_stopping:
            self._worker.set_overlay_enabled(checked or background)
            self._on_status_changed(self._tr("감시 중..."))

    def _on_toggle_click_through(self, checked: bool) -> None:
        self.config.click_through = checked
        self.overlay.set_click_through(checked)

    def _on_rect_updated(self, rect: Rect | None) -> None:
        if rect is None or not self._target_is_active(rect):
            self._overlay_frame_event = None
            self.overlay.clear_patch(forget_rect=rect is None)
            self.overlay.hide()
            return
        if self._selected_region is not None:
            self._sync_region_outline()
        if self.overlay.update_geometry_physical(rect):
            self._refresh_overlay_reference()
        if self.chk_show_overlay.isChecked() and not self.overlay.isVisible():
            self.overlay.show()

    def _on_frame_invalidated(self) -> None:
        if self.sender() is self._worker:
            self._overlay_frame_event = None
            self.overlay.clear_patch()
            self.txt_log.clear()

    def _on_frame_translated(self, rect: Rect, result: PipelineResult, cancelled=None, source_frame=None) -> None:
        sender = self.sender()
        if (sender is not None and sender is not self._worker) or not self._target_is_active(rect):
            return
        if (not self.chk_show_overlay.isChecked() and not self.config.background_translation) or (cancelled is not None and cancelled.is_set()):
            return
        display_started = time.perf_counter()
        if self._retry_outline:
            self._sync_region_outline()
        if result.text_overlay:
            self.overlay.set_text(
                rect, result.blocks, auto=self.config.auto_font_size,
                minimum=self.config.min_font_size, maximum=self.config.max_font_size,
                font_path=self.config.overlay_font_path,
                allow_overflow=not self.config.ellipsize_long_text,
                source_frame=source_frame,
            )
        elif result.patch is None:
            self.overlay.clear_patch()
            self.overlay.update_geometry_physical(rect)
        else:
            self.overlay.set_patch(rect, result.patch, source_frame=source_frame)
        self._overlay_frame_event = cancelled
        self._refresh_overlay_reference()
        if self.chk_show_overlay.isChecked():
            self.overlay.show()
        else:
            self.overlay.hide()

        display_ms = (time.perf_counter() - display_started) * 1000.0
        lines = []
        t = result.timings_ms
        model = self._tr("DLL 번역") if self._j2k else MACHINE_MODEL_NAME if self._machine else "Google Cloud Translation" if self._google else (
            model_path(self.config.embedded_model).name if self.config.embedded_local else self.config.model_name
        )
        if self._machine and "machine_cuda" in t:
            model += " · " + ("CUDA" if t["machine_cuda"] else "CPU")
        if "detect_ocr" in t:
            device = "DirectML" if t.get("ocr_directml") else "CPU"
            ocr_timing = self._tr('감지·OCR ') + f"{t['detect_ocr']:.0f}" + 'ms (' + f'{device}' + ')'
        else:
            ocr_timing = self._tr('감지 ') + f"{t.get('detect', 0):.0f}" + 'ms | OCR ' + f"{t.get('ocr', 0):.0f}" + 'ms'
        if "ocr_manga_cuda" in t:
            device = "ROCm" if t.get("ocr_manga_rocm") else "CUDA" if t["ocr_manga_cuda"] else "DirectML" if t.get("ocr_hayai_directml") else "CPU"
            engine_label = "Hayai OCR" if t.get("ocr_hayai") else "Manga OCR"
            ocr_timing += f" ({engine_label} · {device})"
        if "ocr_gpu_blocks" in t:
            ocr_timing += (
                ' (GPU ' + f"{t['ocr_gpu_blocks']:.0f}" + self._tr('개/') + f"{t['ocr_gpu']:.0f}" + 'ms, CPU ' + f"{t['ocr_cpu_blocks']:.0f}" + self._tr('개/') + f"{t['ocr_cpu']:.0f}" + 'ms)'
            )
        ai_backend = " (ROCm)" if t.get("llm_rocm") else " (CPU)" if t.get("llm_cpu") else ""
        title = self._tr("[처리 시간 · ")
        compositing = self._tr("ms | 합성 ")
        display = self._tr("ms | 화면 갱신 요청 ")
        lines.append(
            f"{title}{model}] {ocr_timing} | AI {t.get('translate', 0):.0f}ms{ai_backend} | "
            f"LaMa {t.get('inpaint', 0):.0f}{compositing}{t.get('render', 0):.0f}"
            f"{display}{display_ms:.1f}ms"
        )
        for idx, b in enumerate(result.blocks, start=1):
            lines.append(f"{idx}. {b.source_text}  →  {b.translated_text}")
        translated = "\n".join(block.translated_text.strip() for block in result.blocks if block.translated_text.strip())
        if translated:
            self._latest_translation = translated
        original = "\n".join(block.source_text.strip() for block in result.blocks if block.source_text.strip())
        if original:
            self._latest_source = original
        if not result.blocks:
            lines.append(self._tr("감지된 텍스트가 없습니다."))
        self.txt_log.setPlainText("\n".join(lines))

    def _on_status_changed(self, text: str) -> None:
        if self._worker_stopping:
            return
        if self._worker is not None:
            if not self.chk_show_overlay.isChecked() and not self.config.background_translation:
                text = self._tr("오버레이 꺼짐 · 번역 대기 중")
            elif self._watched_hwnd is None and self._selected_region is None:
                text = self._tr("새 감시 영역을 선택하세요.")
        self.lbl_status.setText(text)

    def _on_error(self, msg: str) -> None:
        self.txt_log.append(self._tr("\n[오류] ") + msg)

    def _toggle_overlay_hotkey(self) -> None:
        self.chk_show_overlay.toggle()

    def _copy_latest_translation(self) -> None:
        if not self._latest_translation:
            self.lbl_status.setText(self._tr("복사할 번역문이 없습니다."))
            return
        QGuiApplication.clipboard().setText(self._latest_translation)
        self.lbl_status.setText(self._tr("최근 번역문을 클립보드에 복사했습니다."))

    def _copy_latest_source(self) -> None:
        if not self._latest_source:
            self.lbl_status.setText(self._tr("복사할 원문이 없습니다."))
            return
        QGuiApplication.clipboard().setText(self._latest_source)
        self.lbl_status.setText(self._tr("최근 OCR 원문을 클립보드에 복사했습니다."))

    def _refresh_overlay_reference(self) -> None:
        event = self._overlay_frame_event
        if (event is None or event.is_set() or self._watched_hwnd is not None
                or not self.chk_show_overlay.isChecked() or not self._target_is_active()):
            return
        translated_frame = self.overlay.translated_frame()
        if translated_frame is not None:
            self._worker.set_overlay_reference(event, translated_frame)

    def _toggle_translation_expansion(self) -> None:
        if not self.overlay.isVisible() or not self._target_is_active():
            return
        if self.overlay.toggle_expansion():
            self._refresh_overlay_reference()
        if self.overlay.reading_unavailable:
            self.lbl_status.setText(self._tr("읽기 공간이 부족합니다. Alt+1로 번역 전문을 복사하세요."))

    def _open_capture_folder(self):
        try:
            os.startfile(self._capture_result_folder, "explore")
        except OSError:
            self._capture_result("open", self._capture_result_folder)

    def _capture_result(self, result, folder):
        self._capture_result_folder = folder
        self.lbl_capture_result.setText(self._tr(CAPTURE_MESSAGES[result]))
        self.btn_capture_open.setVisible(bool(folder))

    def _copy_translated_image(self) -> None:
        self._capture_result_folder = ""
        self.lbl_capture_result.clear()
        self.btn_capture_open.setVisible(False)
        when = datetime.now()
        image = self.overlay.translated_image() if self.overlay.isVisible() and self._target_is_active() else None
        if image is None:
            self.lbl_status.setText(self._tr("복사할 번역 화면이 없습니다."))
            return
        try:
            QGuiApplication.clipboard().setImage(image)
        except RuntimeError:
            self._capture_result("clipboard", "")
            return
        if self.config.capture_save_enabled and not self._exit_requested:
            folder = self.config.capture_save_folder
            try:
                if self._capture_saver is None:
                    self._capture_saver = CaptureSaver()
                    self._capture_saver.finished.connect(self._capture_result)
                if not self._capture_saver.submit(image, folder, when):
                    self._capture_result("busy", folder)
            except (RuntimeError, MemoryError):
                self._capture_result("error", folder)
        self.lbl_status.setText(self._tr("번역 화면을 클립보드에 복사했습니다."))
