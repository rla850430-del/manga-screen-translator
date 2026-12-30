"""Translation backend selection, model management and credential controls."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit
import sqlite3

from PySide6.QtCore import QSignalBlocker, QUrl, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QInputDialog
from app.localization import localize_error
from pywintypes import error as WindowsCredentialError
import httpx

from app.config import AppConfig
from app.embedded_engine import (
    ENGINE_DIR,
    MODEL_DIR,
    translation_hardware_profile,
    model_available,
    model_manifest,
    model_path,
    use_vram_saver,
)
from app.google_translation import monthly_usage
from app.local_hardware import hardware_profile
from app.machine_translation import language_pair, model_ready as machine_model_ready
from app.ollama_connection import (
    load_google_key,
    load_ollama_key,
    ollama_base_url,
    save_google_key,
    save_ollama_key,
)
from app.translation.ollama import OllamaModelInfo, list_ollama_model_infos, verify_ollama_cloud_chat
from app.ui.downloads import ModelDownloadThread, DllDownloadThread


OLLAMA_CLOUD_URL = "https://ollama.com"


class WindowBackendMixin:
    """Manage the UI adapters for local and remote translation services."""

    def _selected_model_name(self) -> str:
        idx = self.combo_models.currentIndex()
        if idx >= 0 and self.combo_models.currentText() == self.combo_models.itemText(idx):
            data = self.combo_models.itemData(idx)
            if isinstance(data, str) and data.strip():
                return data.strip()
        raw = self.combo_models.currentText().strip()
        # Strip optional display suffix if user edited around it
        return raw.split("  (", 1)[0].strip()

    def _sync_j2k_availability(self, *_args):
        from app.languages import SOURCE_LANGUAGES
        # A DLL is a Japanese-to-Korean engine. Let users select it from Auto
        # source mode (including Basic mode where source language is hidden).
        # While selected, keep both controls consistent with the engine.
        if self._j2k:
            source_blocked = QSignalBlocker(self.combo_source_lang)
            target_blocked = QSignalBlocker(self.combo_target_lang)
            self.combo_source_lang.setCurrentIndex(self.combo_source_lang.findData(SOURCE_LANGUAGES[1]))
            self.combo_target_lang.setCurrentIndex(self.combo_target_lang.findData("한국어"))
            del source_blocked, target_blocked
        index = self.combo_ollama_mode.findData("j2k")
        item = self.combo_ollama_mode.model().item(index)
        item.setEnabled(self._selected_target_language() == "한국어")
        self._refresh_dll_hint()
        for combo in (self.combo_source_lang, self.combo_target_lang):
            combo.setEnabled(not self._j2k)

    def _refresh_dll_hint(self):
        index = self.combo_ollama_mode.findData("j2k")
        item = self.combo_ollama_mode.model().item(index)
        hint = self._tr("DLL 번역은 일본어 → 한국어 전용입니다. 다른 언어는 번역 엔진을 변경한 후 선택하세요.")
        item.setToolTip(hint)
        for combo in (self.combo_source_lang, self.combo_target_lang):
            combo.setToolTip(hint if self._j2k else "")

    def _on_ollama_mode_changed(self) -> None:
        if not (self._embedded or self._google or self._machine or self._j2k):
            self._server_models[self._use_cloud] = self._selected_model_name()
            if not self._use_cloud:
                self.config.local_ollama_url = self._ollama_url()
        selection = self.combo_ollama_mode.currentData()
        self._embedded = selection == "embedded"
        self._google = selection == "google"
        self._hdtrans = False
        self._j2k = selection in ("j2k", "hdtrans")
        self._machine = selection == "machine"
        self._use_cloud = selection is True
        if not (self._embedded or self._google or self._machine or self._j2k):
            address = OLLAMA_CLOUD_URL if self._use_cloud else self.config.local_ollama_url
            self.edit_ollama_url.setReadOnly(self._use_cloud)
            self.edit_ollama_url.setText(address)
            self._on_ollama_url_changed()
            default_model = "" if self._use_cloud else AppConfig().model_name
            self._set_ollama_models([], self._server_models.get(self._use_cloud, default_model))
            self.lbl_ollama_status.setText(self._tr("연결 안 됨 · 서버 주소를 입력하고 연결 및 모델 확인을 누르세요."))
        self._sync_translation_backend()

    def _pick_translation_dll(self):
        filename, _ = QFileDialog.getOpenFileName(self, self._tr("DLL 파일 선택"), "", "J2KEngine.dll (*.dll)")
        if filename:
            self._select_translation_dll(Path(filename))
            self._sync_translation_backend()

    def _select_translation_dll(self, path: Path) -> None:
        from app.translation.dll_download import remember_dll
        remember_dll(self.config, path)
        self.config.save()

    def _on_dll_selection_changed(self) -> None:
        path = self.combo_installed_dlls.currentData()
        if path:
            self._select_translation_dll(Path(path))
            self.lbl_ollama_status.setText(path)

    def _populate_installed_dlls(self) -> None:
        from app.translation.dll_download import installed_dlls
        from app.translation.j2k import selected_dll
        combo = self.combo_installed_dlls
        blocked = combo.blockSignals(True)
        try:
            combo.clear()
            choices = installed_dlls(self.config)
            current = selected_dll(self.config)
            for label, path in choices:
                combo.addItem(label, str(path))
                combo.setItemData(combo.count() - 1, str(path), Qt.ItemDataRole.ToolTipRole)
            selected = next((i for i, (_, path) in enumerate(choices)
                             if str(path).casefold() == str(current.resolve()).casefold()), -1)
            if selected < 0 and not self.config.dll_translation_path and choices:
                selected = 0
                self._select_translation_dll(choices[0][1])
            combo.setCurrentIndex(selected)
            combo.setPlaceholderText(self._tr("설치된 DLL 없음") if not choices else self._tr("DLL 선택"))
            combo.setEnabled(bool(choices) and self._worker is None and self._model_download is None)
        finally:
            combo.blockSignals(blocked)

    def _populate_embedded_models(self, selected: str) -> None:
        combo = self.combo_embedded_model
        blocked = combo.blockSignals(True)
        combo.clear()
        combo.addItem(self._tr("건너뛰기"), "")
        catalog = model_manifest()
        bundled_names = {model["name"].lower() for model in catalog.values()}
        for key, model in catalog.items():
            combo.addItem(model["label"], key)
        for path in sorted(MODEL_DIR.glob("*.gguf")):
            if path.name.lower() not in bundled_names:
                combo.addItem(path.name, str(path))
        if selected and combo.findData(selected) < 0 and Path(selected).suffix.lower() == ".gguf":
            combo.addItem(Path(selected).name, selected)
        combo.setCurrentIndex(max(0, combo.findData(selected)))
        combo.blockSignals(blocked)
        combo.setToolTip(combo.currentText())

    def _selected_embedded_model(self) -> str:
        return self.combo_embedded_model.currentData() or ""

    def _pick_embedded_model(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, self._tr("GGUF 모델 선택"), str(MODEL_DIR), "GGUF (*.gguf)")
        if filename:
            filename = str(Path(filename).resolve())
            if not model_available(filename):
                self._show_ollama_error(self._tr("선택한 파일은 읽을 수 있는 GGUF 모델이 아닙니다."))
                return
            self._populate_embedded_models(filename)
            self._sync_translation_backend()

    def _open_model_folder(self) -> None:
        try:
            folder = Path(self.edit_model_folder.text())
            if folder == MODEL_DIR:
                folder.mkdir(parents=True, exist_ok=True)
            if not folder.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                self._show_ollama_error(self._tr("모델 폴더를 열 수 없습니다."))
        except OSError:
            self._show_ollama_error(self._tr("모델 폴더를 만들 수 없습니다."))

    def _sync_translation_backend(self) -> None:
        self._sync_j2k_availability()
        for field in (self.edit_ollama_url, self.ollama_key_controls, self.ollama_model_controls):
            self.llm_form.setRowVisible(field, not (self._embedded or self._google or self._machine or self._j2k))
        for field in (self.embedded_model_controls, self.embedded_folder_controls,
                      self.combo_embedded_compute, self.combo_memory_mode, self.lbl_hardware):
            self.llm_form.setRowVisible(field, self._embedded and (field is self.embedded_model_controls or self.config.advanced_mode))
        for field in (self.google_key_controls, self.lbl_google_links, self.spin_google_limit,
                      self.lbl_google_usage, self.lbl_google_note):
            self.llm_form.setRowVisible(field, self._google)
        self.llm_form.setRowVisible(self.combo_installed_dlls, self._j2k)
        self.llm_form.setRowVisible(self.btn_pick_dll, self._j2k)
        self.llm_form.setRowVisible(self.btn_download_dll, self._j2k)
        self.llm_form.setRowVisible(self.lbl_ollama_status, not self._google)
        if self._google:
            self.lbl_ollama_status.clear()
            self._refresh_google_usage()
            self._google_usage_timer.start()
        else:
            self._google_usage_timer.stop()
        if self._j2k:
            from app.translation.j2k import selected_dll
            self._populate_installed_dlls()
            self.lbl_ollama_status.setText(str(selected_dll(self.config)))
        if self._machine:
            self.lbl_ollama_status.setText(self._tr("영어·일본어·중국어 ↔ 한국어 · 원본 언어를 직접 선택하세요."))
            self.lbl_ollama_status.setStyleSheet("color: #9aa4b2; font-size: 11px;")
            self.btn_download_machine_model.setEnabled(not machine_model_ready())
        self.llm_form.setRowVisible(self.combo_machine_compute, self._machine and self.config.advanced_mode)
        self.llm_form.setRowVisible(self.btn_download_machine_model, self._machine)
        if not self._embedded:
            return
        selected = self._selected_embedded_model()
        metadata = model_manifest().get(selected)
        self._show_hardware_recommendation(metadata, selected)
        available = model_available(selected)
        folder = model_path(selected).parent if selected and not metadata else MODEL_DIR
        self.edit_model_folder.setText(str(folder))
        self.edit_model_folder.setToolTip(str(folder))
        self.btn_download_model.setEnabled(metadata is not None and not available)
        if not selected:
            self.lbl_ollama_status.setText(self._tr("다운로드를 건너뛰었습니다. 번역할 때 모델을 선택하세요."))
        elif available:
            self.lbl_ollama_status.setText(model_path(selected).name + self._tr(" · 준비 완료"))
        elif metadata:
            size = metadata["bytes"] / 1e9
            self.lbl_ollama_status.setText(metadata["label"] + self._tr(" · 다운로드 ") + f"{size:.2f} GB")
        else:
            self.lbl_ollama_status.setText(self._tr("선택한 GGUF 파일을 찾을 수 없습니다."))
        self.lbl_ollama_status.setStyleSheet("color: #9aa4b2; font-size: 11px;")

    def _show_hardware_recommendation(self, metadata: dict | None, selected: str) -> None:
        profile = translation_hardware_profile(hardware_profile)
        compute = self.combo_embedded_compute.currentData()
        gpu = profile.gpu
        ram = f"RAM {profile.ram_gib:.0f}GB" if profile.ram_gib else self._tr("RAM 확인 불가")
        gpu_info = gpu.name + self._tr(" · 전용 VRAM ") + f"{gpu.dedicated_gib:.0f}GB" if gpu else self._tr("지원 GPU 감지 안 됨")
        lines = [self._tr("이 PC · ") + f"{ram} · {gpu_info}"]
        if metadata:
            ram_min = metadata["ram_gib"]
            vram_min = metadata["vram_gib"]
            requirements = self._tr("권장 · RAM ") + f"{ram_min}GB"
            if compute != "cpu":
                requirements += self._tr(" / 전용 VRAM ") + f"{vram_min}GB (GPU)"
            lines.append(requirements)
            if compute == "gpu" and not gpu:
                lines.append(self._tr("GPU를 감지하지 못했습니다. 자동 또는 CPU를 선택하세요."))
            elif profile.ram_gib and profile.ram_gib + 0.5 < ram_min:
                lines.append(self._tr("이 PC의 RAM이 권장 용량보다 적습니다."))
            elif gpu and compute != "cpu" and gpu.dedicated_gib + 0.25 < vram_min:
                lines.append(self._tr("전용 VRAM이 권장 용량보다 적습니다. 느려질 수 있습니다."))
            elif profile.ram_gib:
                device = "CPU" if compute == "cpu" or not gpu else "GPU"
                lines.append(device + self._tr(" 실행 기준 권장 메모리 충족"))
        elif selected:
            lines.append(self._tr("직접 선택한 모델의 권장 사양은 모델 배포 페이지를 확인하세요."))
        if compute != "cpu" and use_vram_saver(self.combo_memory_mode.currentData(), gpu):
            lines.append(self._tr("VRAM 절약 적용 · OCR/배경 복원 CPU · 짧은 번역 문맥"))
        self.lbl_hardware.setText("\n".join(lines))

    def _toggle_model_download(self) -> None:
        button = self.btn_download_dll if self._j2k else self.btn_download_machine_model if self._machine else self.btn_download_model
        if self._model_download is not None:
            self._model_download.requestInterruption()
            button.setEnabled(False)
            self.lbl_ollama_status.setText(self._tr("다운로드를 취소하는 중…"))
            return
        if self._j2k:
            from app.translation.dll_download import ENGINES
            labels = [entry[0] for entry in ENGINES.values()]
            choice, ok = QInputDialog.getItem(self, self._tr("DLL 다운로드"), self._tr("번역 엔진 선택"), labels, 0, False)
            if not ok:
                return
            selection = next(key for key, entry in ENGINES.items() if entry[0] == choice)
            job = DllDownloadThread(selection, self)
        else:
            selected = self._selected_embedded_model()
            if self._machine and machine_model_ready():
                return
            if not self._machine and (selected not in model_manifest() or model_available(selected)):
                return
            job = ModelDownloadThread(selected, self, machine=self._machine)
        self._begin_model_download(job, button)

    def _begin_model_download(self, job, button) -> None:
        self._download_error = ""
        self._model_download = job
        job.progress.connect(self._on_model_progress)
        job.failed.connect(self._on_model_failed)
        job.finished.connect(self._on_model_download_finished)
        self.combo_preset.setEnabled(False)
        self.btn_save_preset.setEnabled(False)
        self.btn_delete_preset.setEnabled(False)
        self.combo_ollama_mode.setEnabled(False)
        self.combo_embedded_compute.setEnabled(False)
        self.combo_memory_mode.setEnabled(False)
        self.combo_machine_compute.setEnabled(False)
        self.combo_embedded_model.setEnabled(False)
        self.btn_pick_model.setEnabled(False)
        self.btn_pick_dll.setEnabled(False)
        self.combo_installed_dlls.setEnabled(False)
        self.btn_start.setEnabled(False)
        button.setText(self._tr("다운로드 취소"))
        self.lbl_ollama_status.setText(self._tr("모델 다운로드 준비 중…"))
        job.start()

    def _on_model_progress(self, percent: int) -> None:
        if self._model_download and not self._model_download.isInterruptionRequested():
            self.lbl_ollama_status.setText(self._tr('모델 다운로드 중 · ') + f'{percent}' + '%')

    def _on_model_failed(self, message: str) -> None:
        self._download_error = message

    def _on_model_download_finished(self) -> None:
        if self._model_download is not None:
            if isinstance(self._model_download, DllDownloadThread) and self._model_download.dll_path is not None:
                self._select_translation_dll(self._model_download.dll_path)
            self._model_download.deleteLater()
            self._model_download = None
        self.btn_download_dll.setText(self._tr("DLL 다운로드"))
        self.btn_download_dll.setEnabled(True)
        self.btn_pick_dll.setEnabled(True)
        self.btn_download_model.setText(self._tr("모델 다운로드"))
        self.btn_download_machine_model.setText(self._tr("모델 다운로드"))
        self.combo_preset.setEnabled(True)
        self.btn_save_preset.setEnabled(True)
        self.btn_delete_preset.setEnabled(True)
        self.combo_ollama_mode.setEnabled(True)
        self.combo_embedded_compute.setEnabled(True)
        self.combo_memory_mode.setEnabled(True)
        self.combo_machine_compute.setEnabled(True)
        self.combo_embedded_model.setEnabled(True)
        self.btn_pick_model.setEnabled(True)
        self.btn_start.setEnabled(True)
        self._sync_translation_backend()
        if self._download_error:
            self._show_backend_exception(self._download_error)
        if self._close_after_download:
            self.close()

    def _ollama_url(self) -> str:
        return ollama_base_url(self.edit_ollama_url.text())

    def _validate_local_ollama(self) -> bool:
        try:
            address = urlsplit(self._ollama_url())
            hostname = address.hostname or ""
            if address.scheme not in ("http", "https") or not hostname:
                raise ValueError()
        except ValueError:
            self._show_ollama_error(self._tr("Ollama 서버 주소를 확인하세요."))
            return False
        if hostname == "ollama.com" or hostname.endswith(".ollama.com"):
            self._show_ollama_error(self._tr("Ollama Cloud는 지원하지 않습니다. 로컬 서버 주소를 입력하세요."))
            return False
        return True

    def _on_ollama_url_changed(self) -> None:
        self.edit_ollama_key.clear()
        self.edit_ollama_key.setPlaceholderText(
            self._tr("Ollama Cloud에서 발급한 키") if self._use_cloud else self._tr("서버에서 요구할 때 입력")
        )
        self.lbl_ollama_status.setText(self._tr("주소가 변경되었습니다 · 연결 및 모델 확인"))

    def _connect_ollama(self) -> None:
        if not self._validate_local_ollama():
            return
        self.btn_refresh_models.setEnabled(False)
        self.lbl_ollama_status.setText(self._tr("Ollama 연결 확인 중…"))
        self.lbl_ollama_status.repaint()
        try:
            if self._refresh_models():
                config = self._collect_config()
                if not self._last_collect_saved:
                    self._show_ollama_error(self._tr("연결 설정을 저장하지 못했습니다. 사용자 폴더의 쓰기 권한을 확인하세요."))
                # Reuse the collected values even if persistence failed, without saving twice.
                if self._worker is not None and self._worker.isRunning():
                    self._worker.update_config(config)
        finally:
            self.btn_refresh_models.setEnabled(True)

    def _show_backend_exception(self, message: str) -> None:
        self._show_ollama_error(localize_error(self._ui_language, message))
        self._backend_exception = message

    def _show_ollama_error(self, message: str) -> None:
        self._backend_exception = None
        if self._google:
            self.llm_form.setRowVisible(self.lbl_ollama_status, True)
        self.lbl_ollama_status.setText(message)
        self.lbl_ollama_status.setStyleSheet("color: #f78166; font-size: 11px;")

    def _refresh_google_usage(self) -> None:
        try:
            used, resets_at = monthly_usage()
        except (OSError, sqlite3.Error, RuntimeError):
            self.lbl_google_usage.setText(self._tr("월간 사용량을 읽을 수 없습니다."))
            return
        limit = self.spin_google_limit.value()
        self.lbl_google_usage.setText(
            self._tr("이번 달 전송 시도 {used:,} / {limit:,}자 · 남은 한도 {remaining:,}자").format(
                used=used, limit=limit, remaining=max(0, limit - used),
            )
            + "\n"
            + self._tr("다음 집계 시작 {date} (PC 시간)").format(date=resets_at.toString("yyyy-MM-dd HH:mm"))
        )

    def _delete_google_key(self) -> None:
        try:
            save_google_key("")
        except WindowsCredentialError:
            self._show_ollama_error(self._tr("Windows에 저장된 API 키를 삭제하지 못했습니다."))
            return
        self.edit_google_key.clear()
        self._clear_google_error()

    def _clear_google_error(self) -> None:
        self.lbl_ollama_status.clear()
        self.llm_form.setRowVisible(self.lbl_ollama_status, False)

    def _delete_ollama_key(self) -> None:
        url = self._ollama_url()
        if not url:
            self._show_ollama_error(self._tr("Ollama 서버 주소를 입력하세요."))
            return
        try:
            save_ollama_key(url, "")
        except WindowsCredentialError:
            self._show_ollama_error(self._tr("Windows에 저장된 API 키를 삭제하지 못했습니다."))
            return
        self.edit_ollama_key.clear()
        self._refresh_models()
        self._on_live_setting_changed()

    def _refresh_models(self) -> bool:
        url = self._ollama_url()
        if not url:
            self._show_ollama_error(self._tr("Ollama 서버 주소를 입력하세요."))
            return False
        new_key = self.edit_ollama_key.text().strip()
        prev = self._selected_model_name() or self.config.model_name
        stage = self._tr("모델 목록 조회")
        try:
            is_cloud = urlsplit(url).hostname == "ollama.com"
            key = new_key or load_ollama_key(url)
            if is_cloud and not key:
                self._show_ollama_error(self._tr("Ollama Cloud에서 발급한 API 키를 입력하세요."))
                return False
            infos = list_ollama_model_infos(url, key, raise_errors=True)
            self._set_ollama_models(infos, prev)
            if is_cloud:
                if not infos:
                    self._show_ollama_error(self._tr("Cloud에서 선택할 번역 모델을 찾지 못했습니다."))
                    return False
                model = self._selected_model_name()
                stage = self._tr('Cloud 번역 확인 · ') + f'{model}'
                verify_ollama_cloud_chat(url, key, model)
            if new_key:
                save_ollama_key(url, new_key)
                self.edit_ollama_key.clear()
        except ValueError as exc:
            self._show_backend_exception(str(exc))
            return False
        except WindowsCredentialError:
            self._show_ollama_error(self._tr("Windows 자격 증명에 API 키를 저장하거나 읽지 못했습니다."))
            return False
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            hints = {
                400: self._tr("서버가 요청 형식을 거부했습니다. 다른 모델을 선택해 보세요."),
                401: self._tr("API 키를 확인하세요."),
                402: self._tr("Ollama 계정의 요금제 또는 결제 상태를 확인하세요."),
                403: self._tr("API 키와 모델 접근 권한을 확인하세요."),
                404: self._tr("서버 주소 또는 선택한 모델을 확인하세요."),
                429: self._tr("서버 요청 한도에 도달했습니다."),
            }
            hint = hints.get(code, self._tr("서버 응답을 확인하세요."))
            self._show_ollama_error(f'{stage}' + self._tr(' 실패 (HTTP ') + f'{code}' + ') · ' + f'{hint}')
            return False
        except httpx.TimeoutException:
            self._show_ollama_error(f'{stage}' + self._tr(' 응답 시간 초과'))
            return False
        except httpx.RequestError:
            self._show_ollama_error(f'{stage}' + self._tr(' 통신 오류 · Ollama 실행 상태와 서버 주소를 확인하세요.'))
            return False
        except Exception as exc:
            self._show_ollama_error(f'{stage}' + self._tr(' 실패 (') + f'{type(exc).__name__}' + ')')
            return False

        self.edit_ollama_key.setPlaceholderText(
            self._tr("키 저장됨 · 변경할 때 새 키 입력") if key else self._tr("서버에서 요구할 때 입력")
        )
        status = self._tr("Cloud 번역 인증 성공") if is_cloud else self._tr("Ollama 연결됨")
        self.lbl_ollama_status.setText(f'{status}' + self._tr(' · 모델 ') + f'{len(infos)}' + self._tr('개 선택 가능'))
        self.lbl_ollama_status.setStyleSheet("color: #7ee787; font-size: 11px;")
        return True

    def _set_ollama_models(self, infos: list[OllamaModelInfo], previous: str) -> None:
        was_blocked = self.combo_models.blockSignals(True)
        self.combo_models.clear()
        for info in infos:
            self.combo_models.addItem(info.display_label, info.name)
        if infos:
            self.combo_models.setCurrentIndex(max(0, self.combo_models.findData(previous)))
        else:
            self.combo_models.setEditText(previous)
        self.combo_models.blockSignals(was_blocked)
        self.combo_models.setToolTip(self.combo_models.currentText())

    def _validate_monitoring_backend(self) -> bool:
        """Check engine/model readiness and store credentials when needed."""
        if self._j2k:
            from app.translation.j2k import selected_dll, HOST, supported
            if not supported(self.combo_source_lang.currentData(), self._selected_target_language()):
                self._show_ollama_error(self._tr("DLL 번역은 일본어 → 한국어 전용입니다. 다른 언어는 번역 엔진을 변경한 후 선택하세요."))
                return False
            DLL = selected_dll(self.config)
            if not DLL.is_file() or not HOST.is_file():
                self._show_ollama_error(str(DLL if HOST.is_file() else HOST))
                return False
            return True
        if self._machine:
            try:
                language_pair(self.combo_source_lang.currentData(), self._selected_target_language())
            except ValueError:
                self._show_ollama_error(self._tr("한국어와 영어·일본어·중국어 간체 중 하나를 원본·번역 언어로 선택하세요."))
                return False
            if not machine_model_ready():
                self._show_ollama_error(self._tr("기계번역 모델 다운로드를 먼저 눌러 주세요."))
                return False
        elif self._google:
            try:
                entered = self.edit_google_key.text().strip()
                if entered:
                    save_google_key(entered)
                    self.edit_google_key.clear()
                elif not load_google_key():
                    self._show_ollama_error(self._tr("Google API 키를 입력하세요."))
                    self.edit_google_key.setFocus()
                    return False
                self._clear_google_error()
            except WindowsCredentialError:
                self._show_ollama_error(self._tr("Windows 자격 증명에 API 키를 저장하거나 읽지 못했습니다."))
                return False
        elif self._embedded:
            if not (ENGINE_DIR / "llama-server.exe").is_file():
                self._show_ollama_error(self._tr("내장 번역 엔진을 찾을 수 없습니다. 배포 ZIP 전체를 풀어 주세요."))
                return False
            if not model_available(self._selected_embedded_model()):
                self._show_ollama_error(self._tr("준비된 모델을 선택하거나 모델 다운로드를 눌러 주세요."))
                return False
        else:
            if not self._validate_local_ollama():

                self.edit_ollama_url.setFocus()
                return False
            if self.edit_ollama_key.text().strip() and not self._refresh_models():
                return False
        return True
