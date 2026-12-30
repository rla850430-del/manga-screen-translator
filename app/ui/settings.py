"""Live UI localization, preset handling, and settings persistence."""
from __future__ import annotations

from pathlib import Path
import os
import sys

from PIL import ImageFont
from PySide6.QtCore import QSignalBlocker, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractButton,
    QCheckBox,
    QComboBox,
    QColorDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QInputDialog,
    QLabel,
    QLineEdit,
    QSpinBox,
    QWidget,
)

from app.ui.messages import QMessageBox
from app.config import AppConfig
from app.languages import AUTO_DETECTION_MODE, SOURCE_LANGUAGES
from app.embedded_engine import translation_hardware_profile, model_manifest
from app.local_hardware import hardware_profile
from app.localization import localize_error, retranslate_ui_text
from app.machine_translation import language_pair
from app.ui.presets import builtin_presets
from app.updates import installed_edition, version_label


class WindowSettingsMixin:
    """Translate between widgets and AppConfig while preserving live settings."""

    def _on_ui_language_changed(self) -> None:
        self.config.ui_language = self.combo_ui_language.currentData()
        self.config.save()
        if not self._language_refresh_pending:
            self._language_refresh_pending = True
            # Let the combo popup close before changing its surrounding layout.
            QTimer.singleShot(0, self._apply_language_change)

    def _apply_language_change(self) -> None:
        self._language_refresh_pending = False
        old, new = self._ui_language, self.config.ui_language
        if new == old or new not in ("ko", "en", "zh"):
            return
        self._ui_language = new
        area = self.centralWidget()
        central = area.widget()
        def tr(text, fragments=False):
            return retranslate_ui_text(text, old, new, fragments=fragments)
        self.setUpdatesEnabled(False)
        try:
            self.setWindowTitle(self._tr("실시간 다국어 화면 번역기"))
            for widget in central.findChildren(QLabel):
                # Dynamic UI components are translated explicitly; never rewrite logs or user data.
                if widget is self.lbl_google_links:
                    widget.setText(tr(widget.text(), True))
                elif (widget is self.lbl_ollama_status and getattr(self, "_backend_exception", None)
                      and widget.text() == localize_error(old, self._backend_exception)):
                    widget.setText(localize_error(new, self._backend_exception))
                elif widget in (self.lbl_ollama_status, self.lbl_status):
                    widget.setText(tr(widget.text(), True))
                elif widget is not self.lbl_hardware:
                    widget.setText(tr(widget.text()))
            for button in central.findChildren(QAbstractButton):
                dynamic = button in (self.chk_show_overlay, self.btn_select_region, self.btn_clear_region,
                                     self.btn_copy_translation, self.btn_copy_source)
                button.setText(tr(button.text(), dynamic))
            for group in central.findChildren(QGroupBox):
                group.setTitle(tr(group.title()))
            skip = (self.combo_windows, self.combo_models, self.combo_target_lang, self.combo_ui_language)
            for combo in central.findChildren(QComboBox):
                if combo in skip:
                    continue
                blocker = QSignalBlocker(combo)
                for index in range(combo.count()):
                    data = combo.itemData(index)
                    if combo is self.combo_preset and isinstance(data, str) and data.startswith("user:"):
                        continue
                    if combo is self.combo_embedded_model and data:
                        continue
                    if combo in (self.combo_source_lang, self.combo_detection_mode):
                        combo.setItemText(index, self._tr(data))
                    elif combo is self.combo_ocr_compute and data == "auto":
                        combo.setItemText(index, self._tr("자동 · GPU 우선"))
                    elif combo in (self.combo_embedded_compute, self.combo_machine_compute) and data == "auto":
                        combo.setItemText(index, self._tr("자동 (GPU 우선)"))
                    else:
                        combo.setItemText(index, tr(combo.itemText(index)))
                del blocker
            self.combo_embedded_model.setToolTip(self.combo_embedded_model.currentText())
            for field in central.findChildren(QLineEdit):
                field.setPlaceholderText(tr(field.placeholderText()))
            self.txt_log.setPlaceholderText(tr(self.txt_log.placeholderText()))
            for widget in central.findChildren(QWidget):
                if widget in (self.combo_models, self.combo_embedded_model, self.capture_folder, self.edit_model_folder):
                    continue
                if widget.toolTip():
                    widget.setToolTip(tr(widget.toolTip(), widget in (self.lbl_status, self.btn_open_logs)))
            self._refresh_dll_hint()
            self._fit_translation_fields()
            self.lbl_version.setText(self._version_text())
            self.lbl_version.setToolTip(self._version_tooltip())
            self.lbl_update_available.setText(tr(self.lbl_update_available.text()))
            self.btn_advanced.setText(self._tr("기본 모드") if self.config.advanced_mode else self._tr("고급 모드"))
            self._update_overlay_font_label()
            self._update_text_color()
            if self._embedded:
                self._show_hardware_recommendation(model_manifest().get(self._selected_embedded_model()), self._selected_embedded_model())
            if self._google:
                self._refresh_google_usage()
            if self._tray is not None:
                self._tray.setToolTip(self.windowTitle())
                for action in self._tray.contextMenu().actions():
                    action.setText(tr(action.text()))
            if self._worker is not None:
                self._worker.set_ui_language(new)
            self.language_form.setRowVisible(self.lbl_ui_language_note, False)
            central.layout().invalidate()
            central.layout().activate()
            area.update_minimum_width()
        finally:
            self.setUpdatesEnabled(True)
            central.updateGeometry()
            central.update()
            self.update()

    def _version_text(self) -> str:
        version = self._tr("현재 버전 {version}").format(version=version_label())
        if not getattr(sys, "frozen", False):
            version += " · " + self._tr("로컬 테스트")
        return version

    def _version_tooltip(self) -> str:
        # Since v0.8.7 every edition updates from its own repository; say where, without a popup.
        edition = installed_edition()
        if edition is None:
            return ""
        return self._tr("{edition} 판의 업데이트는 전용 저장소 {repository}에서 확인합니다.").format(
            edition=edition.label, repository=edition.repository)

    def _builtin_presets(self) -> dict[str, tuple[str, dict[str, object]]]:
        return {key: (self._tr(label), settings)
                for key, (label, settings) in builtin_presets().items()}

    def _preset_controls(self):
        return {
            "source_language": self.combo_source_lang, "detection_mode": self.combo_detection_mode,
            "ocr_compute": self.combo_ocr_compute, "ocr_profile": self.combo_ocr_profile,
            "embedded_compute": self.combo_embedded_compute, "embedded_memory_mode": self.combo_memory_mode, "machine_compute": self.combo_machine_compute,
            "fast_text_overlay": self.chk_fast_text_overlay, "fast_general_ocr": self.chk_fast_general_ocr,
            "auto_font_size": self.chk_auto_font, "ellipsize_long_text": self.chk_ellipsize_long_text,
            "preserve_source_color": self.chk_preserve_color, "force_horizontal_translation": self.chk_force_horizontal,
            "horizontal_expand_ratio": self.spin_horizontal_expand, "horizontal_expand_auto": self.chk_horizontal_auto,
            "horizontal_text_alignment": self.combo_horizontal_align, "vertical_rtl": self.combo_vertical_direction,
            "capture_interval_ms": self.spin_interval, "debounce_ms": self.spin_debounce,
            "diff_threshold": self.spin_diff, "min_font_size": self.spin_min_font, "max_font_size": self.spin_max_font,
            "background_translation": self.chk_background_translation, "show_region_outline": self.chk_region_outline,
        }

    def _populate_presets(self):
        blocker = QSignalBlocker(self.combo_preset)
        self.combo_preset.clear()
        self.combo_preset.addItem(self._tr("현재 설정"), "")
        for key, (name, _) in self._builtin_presets().items():
            self.combo_preset.addItem(name, key)
        for name in self.config.user_presets:
            self.combo_preset.addItem(name, "user:" + name)
        self.combo_preset.setCurrentIndex(max(0, self.combo_preset.findData(self.config.selected_preset)))
        del blocker

    def _apply_preset(self, *_):
        key = self.combo_preset.currentData()
        if not key or self._worker is not None:
            return
        values = self.config.user_presets.get(key[5:], {}) if key.startswith("user:") else self._builtin_presets().get(key, ("", {}))[1]
        values = dict(values)
        if key == "low_spec":
            # M2M100 needs a concrete supported language pair.
            self.combo_ollama_mode.setCurrentIndex(self.combo_ollama_mode.findData("machine"))
            previous = self.combo_source_lang.currentData()
            try:
                language_pair(previous, self._selected_target_language())
                values["source_language"] = previous
            except ValueError:
                values["source_language"] = SOURCE_LANGUAGES[1] if self._selected_target_language() == "한국어" else SOURCE_LANGUAGES[4]
        controls = self._preset_controls()
        blockers = [QSignalBlocker(widget) for widget in controls.values()]
        for name, value in values.items():
            widget = controls.get(name)
            if isinstance(widget, QComboBox):
                index = widget.findData(value)
                if index >= 0:
                    widget.setCurrentIndex(index)
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.setValue(value)
        del blockers
        for spin in (self.spin_min_font, self.spin_max_font):
            spin.setDisabled(self.chk_auto_font.isChecked())
        for control in (self.spin_horizontal_expand, self.chk_horizontal_auto, self.combo_horizontal_align):
            control.setEnabled(self.chk_force_horizontal.isChecked())
        if "overlay_font_path" in values:
            self.config.overlay_font_path = values["overlay_font_path"]
            self._update_overlay_font_label()
        self.config.custom_text_color = values.get("custom_text_color", "")
        self._update_text_color()
        self.config.selected_preset = key
        self._configure_gpu_choices(warn=True)
        self._sync_j2k_availability()
        self._sync_translation_backend()
        self._sync_region_outline()
        self._collect_config()

    def _save_preset(self):
        name, ok = QInputDialog.getText(self, self._tr("프리셋 저장"), self._tr("프리셋 이름"))
        name = name.strip()
        if not ok or not name:
            return
        if name in self.config.user_presets and QMessageBox.question(self, self._tr("프리셋 저장"), self._tr("기존 프리셋을 덮어쓸까요?")) != QMessageBox.StandardButton.Yes:
            return
        cfg = self._collect_config()
        self.config.user_presets[name] = {key: getattr(cfg, key) for key in self._preset_controls()}
        self.config.user_presets[name]["overlay_font_path"] = cfg.overlay_font_path
        self.config.user_presets[name]["custom_text_color"] = cfg.custom_text_color
        self.config.selected_preset = "user:" + name
        self._populate_presets()
        self.config.save()

    def _delete_preset(self):
        key = self.combo_preset.currentData() or ""
        if not key.startswith("user:"):
            return
        if QMessageBox.question(self, self._tr("프리셋 삭제"),
                                self._tr('"{name}" 프리셋을 삭제하겠습니까?').format(name=key[5:])) != QMessageBox.StandardButton.Yes:
            return
        self.config.user_presets.pop(key[5:], None)
        self.config.selected_preset = ""
        self._populate_presets()
        self.config.save()

    def _configure_gpu_choices(self, warn=False):
        if not hasattr(self, "_gpu_capabilities"):
            from app.ocr.acceleration import directml_device_id
            from app.machine_translation import _cuda_runtime_available
            import torch
            try:
                machine_gpu = _cuda_runtime_available()
            except Exception:
                machine_gpu = False
            self._gpu_capabilities = (
                translation_hardware_profile(hardware_profile).gpu is not None,
                machine_gpu, torch.cuda.is_available() or directml_device_id() is not None,
            )
        changed = False
        for combo, supported, relevant in zip((self.combo_embedded_compute, self.combo_machine_compute, self.combo_ocr_compute), self._gpu_capabilities, (self._embedded, self._machine, True)):
            for index in range(combo.count()):
                if combo.itemData(index) != "cpu":
                    combo.model().item(index).setEnabled(supported)
            if not supported and combo.currentData() != "cpu":
                with QSignalBlocker(combo):
                    combo.setCurrentIndex(combo.findData("cpu"))
                changed = changed or relevant
        if changed and warn:
            QMessageBox.warning(self, self._tr("알림"), self._tr("지원되는 GPU가 감지되지 않았습니다. CPU 모드로 전환합니다."))

    def _on_language_or_mode_changed(self, source_lang: str) -> None:
        if (self._tr("일본어") in source_lang
                and self.combo_detection_mode.currentData() != AUTO_DETECTION_MODE):
            self.combo_detection_mode.setCurrentIndex(0)
        self._on_live_setting_changed()

    def _update_text_color(self) -> None:
        color = QColor(self.config.custom_text_color)
        valid = color.isValid()
        self.btn_text_color.setText(color.name().upper() if valid else self._tr("색상 선택…"))
        if valid:
            foreground = "#111111" if color.lightness() >= 128 else "#FFFFFF"
            self.btn_text_color.setStyleSheet(f"background-color: {color.name()}; color: {foreground};")
        else:
            self.btn_text_color.setStyleSheet("")
        self.btn_text_color_reset.setEnabled(valid)
        self.chk_preserve_color.setEnabled(not valid)

    def _select_text_color(self) -> None:
        initial = QColor(self.config.custom_text_color)
        selected = QColorDialog.getColor(initial if initial.isValid() else QColor("white"),
                                         self, self._tr("번역 글자 색상"))
        if selected.isValid():
            self._set_text_color(selected.name())

    def _set_text_color(self, value: str) -> None:
        self.config.custom_text_color = value
        self._update_text_color()
        self.config.save()
        self._on_live_setting_changed()

    def _choose_capture_folder(self):
        return QFileDialog.getExistingDirectory(self, self._tr("저장 폴더 선택"), self.config.capture_save_folder)

    def _change_capture_folder(self):
        folder = self._choose_capture_folder()
        if folder:
            self._save_capture_settings(self.config.capture_save_enabled, folder)

    def _toggle_capture_save(self, enabled):
        self.chk_capture_save.setChecked(self.config.capture_save_enabled)
        folder = self.config.capture_save_folder
        if enabled:
            folder = folder or self._choose_capture_folder()
            if not folder:
                return
            if not self.config.capture_notice_seen:
                box = QMessageBox(self)
                box.setWindowTitle(self._tr("캡처 시 즉시 저장"))
                box.setText(self._tr("저장한 그림에는 다른 사람의 저작물이 들어 있을 수 있습니다. 공유하거나 배포하려면 권리자의 허락이 필요할 수 있습니다."))
                cancel = box.addButton(self._tr("취소"), QMessageBox.ButtonRole.RejectRole)
                accept = box.addButton(self._tr("확인하고 켜기"), QMessageBox.ButtonRole.AcceptRole)
                box.setDefaultButton(cancel)
                box.setEscapeButton(cancel)
                box.exec()
                if box.clickedButton() != accept:
                    return
        self._save_capture_settings(enabled, folder)

    def _save_capture_settings(self, enabled, folder):
        cfg = self.config
        previous = cfg.capture_save_enabled, cfg.capture_save_folder, cfg.capture_notice_seen
        cfg.capture_save_enabled = enabled
        cfg.capture_save_folder = folder
        cfg.capture_notice_seen = cfg.capture_notice_seen or enabled
        if not cfg.save():
            cfg.capture_save_enabled, cfg.capture_save_folder, cfg.capture_notice_seen = previous
            self._capture_result("settings", "")
        self.chk_capture_save.setChecked(cfg.capture_save_enabled)
        self.capture_folder.setText(cfg.capture_save_folder)

    def _update_overlay_font_label(self) -> None:
        path = self.config.overlay_font_path
        self.lbl_overlay_font.setText(Path(path).name if path else self._tr("자동 (번역 언어에 맞춤)"))
        self.lbl_overlay_font.setToolTip(path)
        self.btn_reset_overlay_font.setEnabled(bool(path))

    def _select_overlay_font(self) -> None:
        directory = Path(self.config.overlay_font_path).parent if self.config.overlay_font_path else (
            Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        )
        path, _ = QFileDialog.getOpenFileName(
            self, self._tr("글꼴 선택…"), str(directory),
            self._tr("글꼴 파일") + " (*.ttf *.otf *.ttc)",
        )
        if not path:
            return
        try:
            ImageFont.truetype(path, 12)
        except (OSError, ValueError):
            QMessageBox.warning(self, self._tr("번역 글꼴"), self._tr("이 글꼴 파일을 열 수 없습니다."))
            return
        self._set_overlay_font(path)

    def _set_overlay_font(self, path: str) -> None:
        self.config.overlay_font_path = path
        self._update_overlay_font_label()
        if self._worker is not None and self._worker.isRunning():
            self._on_live_setting_changed()
        else:
            self.config.save()

    def _on_min_font_changed(self, value: int) -> None:
        if value > self.spin_max_font.value():
            with QSignalBlocker(self.spin_max_font):
                self.spin_max_font.setValue(value)
        self._on_live_setting_changed()

    def _on_max_font_changed(self, value: int) -> None:
        if value < self.spin_min_font.value():
            with QSignalBlocker(self.spin_min_font):
                self.spin_min_font.setValue(value)
        self._on_live_setting_changed()

    def _selected_target_language(self) -> str:
        target = self.combo_target_lang.currentText().strip()
        index = self.combo_target_lang.findText(target)
        if index >= 0:
            return self.combo_target_lang.itemData(index)
        return self._target_language_aliases.get(target.casefold(), target or "한국어")

    def _on_target_language_changed(self) -> None:
        if self._selected_target_language() != self.config.target_language:
            self._on_live_setting_changed()

    def _on_ellipsize_changed(self, checked: bool) -> None:
        self.overlay.reset_expansion()
        self._refresh_overlay_reference()
        self._on_live_setting_changed()

    def _on_live_setting_changed(self, *_args) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.update_config(self._collect_config())

    def _collect_config(self) -> AppConfig:
        self.config.embedded_local = self._embedded
        self.config.google_translation = self._google
        self.config.hdtrans_translation = self._hdtrans
        self.config.j2k_translation = self._j2k and not self._hdtrans
        self.config.vertical_rtl = self.combo_vertical_direction.currentData()
        self.config.machine_translation = self._machine
        self.config.google_monthly_limit = self.spin_google_limit.value()
        self.config.embedded_model = self._selected_embedded_model()
        self.config.embedded_compute = self.combo_embedded_compute.currentData()
        self.config.embedded_memory_mode = self.combo_memory_mode.currentData()
        self.config.machine_compute = self.combo_machine_compute.currentData()
        self.config.fast_text_overlay = self.chk_fast_text_overlay.isChecked()
        self.config.fast_general_ocr = self.chk_fast_general_ocr.isChecked()
        self.config.ocr_compute = self.combo_ocr_compute.currentData()
        self.config.ocr_profile = self.combo_ocr_profile.currentData()
        if not (self._embedded or self._google or self._machine or self._j2k):
            self.config.ollama_url = self._ollama_url()
            if not self._use_cloud:
                self.config.local_ollama_url = self.config.ollama_url
            self.config.model_name = self._selected_model_name() or AppConfig().model_name
        self.config.detection_mode = self.combo_detection_mode.currentData()
        self.config.automatic_translation = self.combo_translation_mode.currentData()
        self.config.source_language = self.combo_source_lang.currentData()
        self.config.target_language = self._selected_target_language()
        self.config.capture_interval_ms = self.spin_interval.value()
        self.config.debounce_ms = self.spin_debounce.value()
        self.config.diff_threshold = self.spin_diff.value()
        self.config.auto_font_size = self.chk_auto_font.isChecked()
        self.config.ellipsize_long_text = self.chk_ellipsize_long_text.isChecked()
        self.config.force_horizontal_translation = self.chk_force_horizontal.isChecked()
        self.config.horizontal_expand_ratio = self.spin_horizontal_expand.value()
        self.config.horizontal_expand_auto = self.chk_horizontal_auto.isChecked()
        self.config.horizontal_text_alignment = self.combo_horizontal_align.currentData()
        self.config.preserve_source_color = self.chk_preserve_color.isChecked()
        self.config.min_font_size = self.spin_min_font.value()
        self.config.max_font_size = max(self.spin_min_font.value(), self.spin_max_font.value())
        self.config.show_overlay = self.chk_show_overlay.isChecked()
        self.config.background_translation = self.chk_background_translation.isChecked()
        self.config.show_region_outline = self.chk_region_outline.isChecked()
        self.config.click_through = True
        if self._embedded or self._google or self._machine or self._j2k:
            self.config.ollama_url = ""
        self.config.selected_preset = self.combo_preset.currentData() or ""
        self._last_collect_saved = self.config.save()
        return self.config
