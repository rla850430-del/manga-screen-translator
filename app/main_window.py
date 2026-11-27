from __future__ import annotations

import time

import os
import ctypes
from ctypes import wintypes
from urllib.parse import urlsplit
from pathlib import Path

import httpx

from PySide6.QtCore import QSignalBlocker, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.capture import Rect, WindowInfo, is_foreground_window, list_capturable_windows
from app.config import (
    DETECTION_MODES,
    SOURCE_LANGUAGES,
    TARGET_LANGUAGES,
    AppConfig,
)
from app.local_hardware import hardware_profile
from app.embedded_engine import ENGINE_DIR, MODEL_DIR, VULKAN_BINARY, download_model, model_available, model_manifest, model_path
from app.overlay import RegionOutlineWindow, RegionSelectorOverlay, TranslationOverlayWindow
from app.pipeline import PipelineResult
from pywintypes import error as WindowsCredentialError

from app.ollama_connection import load_ollama_key, ollama_base_url, save_ollama_key
from app.translator import OllamaModelInfo, list_ollama_model_infos, verify_ollama_cloud_chat
from app.worker import MonitorWorker

WM_HOTKEY = 0x0312
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
HOTKEY_TOGGLE_OVERLAY = 1
HOTKEY_TOGGLE_PAUSE = 2
HOTKEY_FORCE_REFRESH = 3
OLLAMA_CLOUD_URL = "https://ollama.com"


class ModelDownloadThread(QThread):
    progress = Signal(int)
    failed = Signal(str)

    def __init__(self, selection: str, parent=None) -> None:
        super().__init__(parent)
        self.selection = selection

    def run(self) -> None:
        try:
            download_model(self.selection, self.progress.emit, self.isInterruptionRequested)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(f"모델 다운로드 실패: {exc}")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.config = AppConfig.load()
        self._use_cloud = urlsplit(self.config.ollama_url).hostname == "ollama.com"
        if self.config.ollama_url and not self._use_cloud:
            self.config.local_ollama_url = self.config.ollama_url
        self._embedded = self.config.embedded_local or not self.config.ollama_url
        self._server_models = {self._use_cloud: self.config.model_name}
        self._model_download: ModelDownloadThread | None = None
        self._download_error = ""
        self._close_after_download = False
        self.overlay = TranslationOverlayWindow()
        self.overlay.set_click_through(self.config.click_through)
        self.region_outline = RegionOutlineWindow()

        self._windows: list[WindowInfo] = []
        self._selected_region: Rect | None = None
        self._selector: RegionSelectorOverlay | None = None
        self._worker: MonitorWorker | None = None
        self._is_paused = False
        self._watched_hwnd: int | None = None
        self._foreground_timer = QTimer(self)
        self._foreground_timer.setInterval(100)
        self._foreground_timer.timeout.connect(self._hide_inactive_overlay)

        self.setWindowTitle("실시간 다국어 화면 번역기")
        self.resize(560, 720)
        self._build_ui()
        self._apply_dark_theme()
        self._refresh_windows()
        self._register_hotkeys()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setSpacing(10)

        # 1. Target selection group
        target_group = QGroupBox("1. 감시 대상 (창 또는 화면 영역)")
        target_layout = QVBoxLayout(target_group)

        self.chk_watch_window = QCheckBox("특정 창 감시")
        self.chk_watch_region = QCheckBox("화면 영역 감시")
        self.watch_mode_group = QButtonGroup(self)
        self.watch_mode_group.setExclusive(True)
        self.watch_mode_group.addButton(self.chk_watch_window)
        self.watch_mode_group.addButton(self.chk_watch_region)
        self.chk_watch_window.setChecked(True)
        self.watch_mode_group.buttonToggled.connect(self._on_watch_mode_toggled)

        win_row = QHBoxLayout()
        self.combo_windows = QComboBox()
        self.btn_refresh_windows = QPushButton("창 목록 새로고침")
        self.btn_refresh_windows.clicked.connect(self._refresh_windows)
        win_row.addWidget(self.combo_windows, 1)
        win_row.addWidget(self.btn_refresh_windows)

        reg_row = QHBoxLayout()
        self.btn_select_region = QPushButton("영역 드래그 선택")
        self.btn_select_region.clicked.connect(self._open_region_selector)
        self.btn_clear_region = QPushButton("영역 해제")
        self.btn_clear_region.setEnabled(False)
        self.btn_clear_region.clicked.connect(self._clear_region)
        self.lbl_region = QLabel("선택된 영역 없음")
        reg_row.addWidget(self.btn_select_region)
        reg_row.addWidget(self.btn_clear_region)
        reg_row.addWidget(self.lbl_region, 1)

        target_layout.addWidget(self.chk_watch_window)
        target_layout.addLayout(win_row)
        target_layout.addWidget(self.chk_watch_region)
        target_layout.addLayout(reg_row)
        self.chk_region_outline = QCheckBox("선택 영역 테두리 표시")
        self.chk_region_outline.setChecked(self.config.show_region_outline)
        self.chk_region_outline.toggled.connect(self._sync_region_outline)
        target_layout.addWidget(self.chk_region_outline)
        root.addWidget(target_group)

        # 2. Local Ollama AI settings
        llm_group = QGroupBox("2. 번역 엔진")
        llm_form = QFormLayout(llm_group)

        self.combo_ollama_mode = QComboBox()
        self.combo_ollama_mode.addItem("로컬 Ollama", False)
        self.combo_ollama_mode.addItem("Ollama Cloud", True)
        self.combo_ollama_mode.addItem("내장 로컬 엔진", "embedded")
        self.combo_ollama_mode.setCurrentIndex(2 if self._embedded else int(self._use_cloud))
        self.combo_ollama_mode.currentIndexChanged.connect(self._on_ollama_mode_changed)
        self.edit_ollama_url = QLineEdit(
            OLLAMA_CLOUD_URL if self._use_cloud else self.config.local_ollama_url
        )
        self.edit_ollama_url.setReadOnly(self._use_cloud)
        self.edit_ollama_key = QLineEdit()
        self.edit_ollama_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_ollama_key.setPlaceholderText(
            "Ollama Cloud에서 발급한 키" if self._use_cloud else "서버에서 요구할 때 입력"
        )
        self.edit_ollama_url.textChanged.connect(self._on_ollama_url_changed)
        self.edit_ollama_key.returnPressed.connect(self._connect_ollama)
        self.ollama_key_controls = QWidget()
        key_row = QHBoxLayout(self.ollama_key_controls)
        key_row.setContentsMargins(0, 0, 0, 0)
        key_row.addWidget(self.edit_ollama_key, 1)
        self.btn_delete_key = QPushButton("저장된 키 삭제")
        self.btn_delete_key.clicked.connect(self._delete_ollama_key)
        key_row.addWidget(self.btn_delete_key)
        self.ollama_model_controls = QWidget()
        model_row = QHBoxLayout(self.ollama_model_controls)
        model_row.setContentsMargins(0, 0, 0, 0)
        self.combo_models = QComboBox()
        self.combo_models.setEditable(True)
        self.combo_models.setEditText(self.config.model_name)
        self.combo_models.currentIndexChanged.connect(self._on_live_setting_changed)
        self.btn_refresh_models = QPushButton("연결 및 모델 확인")
        self.btn_refresh_models.clicked.connect(self._connect_ollama)
        model_row.addWidget(self.combo_models, 1)
        model_row.addWidget(self.btn_refresh_models)

        self.lbl_ollama_status = QLabel("연결 안 됨 · 서버 주소를 입력하고 연결 및 모델 확인을 누르세요.")
        self.lbl_ollama_status.setStyleSheet("color: #9aa4b2; font-size: 11px;")

        self.combo_source_lang = QComboBox()
        self.combo_source_lang.addItems(SOURCE_LANGUAGES)
        self.combo_source_lang.setCurrentText(self.config.source_language)
        self.combo_source_lang.currentTextChanged.connect(self._on_language_or_mode_changed)

        self.combo_target_lang = QComboBox()
        self.combo_target_lang.setEditable(True)
        self.combo_target_lang.addItems(TARGET_LANGUAGES)
        self.combo_target_lang.setCurrentText(self.config.target_language)
        self.combo_target_lang.currentTextChanged.connect(self._on_live_setting_changed)

        self.combo_detection_mode = QComboBox()
        self.combo_detection_mode.addItems(DETECTION_MODES)
        self.combo_detection_mode.setCurrentText(self.config.detection_mode)
        self.combo_detection_mode.currentTextChanged.connect(self._on_live_setting_changed)

        self.embedded_model_controls = QWidget()
        embedded_row = QHBoxLayout(self.embedded_model_controls)
        embedded_row.setContentsMargins(0, 0, 0, 0)
        self.combo_embedded_model = QComboBox()
        self._populate_embedded_models(self.config.embedded_model)
        self.combo_embedded_model.currentIndexChanged.connect(self._sync_translation_backend)
        embedded_row.addWidget(self.combo_embedded_model, 1)
        self.btn_pick_model = QPushButton("GGUF 파일 선택")
        self.btn_pick_model.clicked.connect(self._pick_embedded_model)
        embedded_row.addWidget(self.btn_pick_model)
        self.btn_download_model = QPushButton("모델 다운로드")
        self.btn_download_model.clicked.connect(self._toggle_model_download)
        embedded_row.addWidget(self.btn_download_model)

        self.embedded_folder_controls = QWidget()
        folder_row = QHBoxLayout(self.embedded_folder_controls)
        folder_row.setContentsMargins(0, 0, 0, 0)
        self.edit_model_folder = QLineEdit(str(MODEL_DIR))
        self.edit_model_folder.setReadOnly(True)
        self.edit_model_folder.setToolTip(str(MODEL_DIR))
        folder_row.addWidget(self.edit_model_folder, 1)
        self.btn_open_model_folder = QPushButton("폴더 열기")
        self.btn_open_model_folder.clicked.connect(self._open_model_folder)
        folder_row.addWidget(self.btn_open_model_folder)
        llm_form.addRow("연결 방식", self.combo_ollama_mode)
        llm_form.addRow("Ollama 주소", self.edit_ollama_url)
        llm_form.addRow("API 키", self.ollama_key_controls)
        llm_form.addRow("Ollama 모델", self.ollama_model_controls)
        self.combo_embedded_compute = QComboBox()
        self.combo_embedded_compute.addItem("자동 (GPU 우선)", "auto")
        self.combo_embedded_compute.addItem("GPU (Vulkan)", "gpu")
        self.combo_embedded_compute.addItem("CPU", "cpu")
        index = self.combo_embedded_compute.findData(self.config.embedded_compute)
        self.combo_embedded_compute.setCurrentIndex(max(0, index))
        self.combo_embedded_compute.currentIndexChanged.connect(self._sync_translation_backend)
        self.lbl_hardware = QLabel()
        self.lbl_hardware.setWordWrap(True)
        llm_form.addRow("실행 장치", self.combo_embedded_compute)
        llm_form.addRow("내장 모델", self.embedded_model_controls)
        llm_form.addRow("권장 사양", self.lbl_hardware)
        llm_form.addRow("모델 폴더", self.embedded_folder_controls)
        self.llm_form = llm_form
        self._sync_translation_backend()
        llm_form.addRow("", self.lbl_ollama_status)
        llm_form.addRow("인식 모드:", self.combo_detection_mode)
        self.combo_ocr_compute = QComboBox()
        self.combo_ocr_compute.addItem("자동 · GPU 우선", "auto")
        self.combo_ocr_compute.addItem("CPU", "cpu")
        self.combo_ocr_compute.setCurrentIndex(max(0, self.combo_ocr_compute.findData(self.config.ocr_compute)))
        llm_form.addRow("OCR 실행 장치", self.combo_ocr_compute)
        llm_form.addRow("원본 언어:", self.combo_source_lang)
        llm_form.addRow("번역 언어:", self.combo_target_lang)
        root.addWidget(llm_group)

        # 3. Overlay & Monitoring tuning
        opt_group = QGroupBox("3. 감시 · LaMa 지우기 · 오버레이 옵션")
        opt_form = QFormLayout(opt_group)

        self.spin_interval = QSpinBox()
        self.spin_interval.setRange(150, 3000)
        self.spin_interval.setSingleStep(50)
        self.spin_interval.setSuffix(" ms")
        self.spin_interval.setValue(self.config.capture_interval_ms)

        self.spin_debounce = QSpinBox()
        self.spin_debounce.setRange(100, 3000)
        self.spin_debounce.setSingleStep(50)
        self.spin_debounce.setSuffix(" ms")
        self.spin_debounce.setValue(self.config.debounce_ms)

        self.spin_diff = QDoubleSpinBox()
        self.spin_diff.setRange(0.5, 20.0)
        self.spin_diff.setSingleStep(0.3)
        self.spin_diff.setValue(self.config.diff_threshold)
        self.spin_diff.setToolTip("값을 높이면 작은 화면 변화에 덜 반응합니다. 감시를 다시 시작하면 적용됩니다.")

        font_row = QHBoxLayout()
        self.spin_min_font = QSpinBox()
        self.spin_min_font.setRange(1, 120)
        self.spin_min_font.setValue(self.config.min_font_size)
        self.spin_max_font = QSpinBox()
        self.spin_max_font.setRange(1, 120)
        self.spin_max_font.setValue(max(self.config.min_font_size, self.config.max_font_size))
        self.spin_min_font.valueChanged.connect(self._on_min_font_changed)
        self.spin_max_font.valueChanged.connect(self._on_max_font_changed)
        font_hint = "최소와 최대를 같게 하면 지정 크기를 사용합니다. 공간이 부족하면 글자를 줄입니다."
        self.spin_min_font.setToolTip(font_hint)
        self.spin_max_font.setToolTip(font_hint)
        font_row.addWidget(QLabel("최소"))
        font_row.addWidget(self.spin_min_font)
        font_row.addWidget(QLabel("최대"))
        font_row.addWidget(self.spin_max_font)

        self.chk_auto_font = QCheckBox("원본 글자 크기에 자동 맞춤")
        self.chk_auto_font.setChecked(self.config.auto_font_size)
        for spin in (self.spin_min_font, self.spin_max_font):
            spin.setDisabled(self.config.auto_font_size)
            self.chk_auto_font.toggled.connect(spin.setDisabled)
        self.chk_auto_font.toggled.connect(self._on_live_setting_changed)

        self.chk_show_overlay = QCheckBox("번역 오버레이 표시 (단축키 F8)")
        self.chk_show_overlay.setChecked(self.config.show_overlay)
        self.chk_show_overlay.toggled.connect(self._on_toggle_overlay)

        self.chk_click_through = QCheckBox("마우스 클릭/스크롤 투과 (오버레이 위에서 그대로 스크롤)")
        self.chk_click_through.setChecked(self.config.click_through)
        self.chk_click_through.toggled.connect(self._on_toggle_click_through)

        opt_form.addRow("캡처 주기:", self.spin_interval)
        opt_form.addRow("스크롤 멈춤 대기:", self.spin_debounce)
        opt_form.addRow("화면 변화 감지 임계값:", self.spin_diff)
        self.chk_fast_text_overlay = QCheckBox("빠른 텍스트 · 배경색으로 덮기")
        self.chk_fast_text_overlay.setChecked(self.config.fast_text_overlay)
        opt_form.addRow("표시 방식", self.chk_fast_text_overlay)
        self.chk_fast_general_ocr = QCheckBox("일반 화면 OCR 가속")
        self.chk_fast_general_ocr.setChecked(self.config.fast_general_ocr)
        self.chk_fast_general_ocr.setToolTip("일반 화면의 글자 감지 해상도를 낮춥니다. 작은 글자가 누락될 수 있습니다.")
        opt_form.addRow("인식 속도", self.chk_fast_general_ocr)
        opt_form.addRow("번역 글자 크기:", self.chk_auto_font)
        opt_form.addRow("수동 크기 범위 (px)", font_row)
        opt_form.addRow(self.chk_show_overlay)
        opt_form.addRow(self.chk_click_through)
        root.addWidget(opt_group)

        # 4. Action buttons
        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("▶ 감시 시작")
        self.btn_start.clicked.connect(self._start_monitoring)
        self.btn_pause = QPushButton("⏸ 일시정지 (F9)")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self._toggle_pause)
        self.btn_refresh_now = QPushButton("🔄 즉시 재번역 (F10)")
        self.btn_refresh_now.setEnabled(False)
        self.btn_refresh_now.clicked.connect(self._force_refresh)
        self.btn_stop = QPushButton("⏹ 중지")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_monitoring)

        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_pause)
        btn_row.addWidget(self.btn_refresh_now)
        btn_row.addWidget(self.btn_stop)
        root.addLayout(btn_row)

        self.lbl_status = QLabel("대기 중 · 단축키: F8(오버레이 토글) / F9(일시정지) / F10(즉시 번역)")
        root.addWidget(self.lbl_status)

        # 5. Live translation preview log
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setPlaceholderText("번역된 대사와 처리 시간이 여기에 표시됩니다...")
        root.addWidget(self.txt_log, 1)

        self.setCentralWidget(central)
        self._on_mode_changed()

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #16181d; color: #e6e9ef; font-family: 'Malgun Gothic'; font-size: 12px; }
            QGroupBox { border: 1px solid #2c313c; border-radius: 6px; margin-top: 10px; padding-top: 10px; font-weight: bold; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #8ab4f8; }
            QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QTextEdit {
                background-color: #1f232b; border: 1px solid #353b48; border-radius: 4px; padding: 5px; color: #e6e9ef;
            }
            QPushButton {
                background-color: #2b3240; border: 1px solid #3f485c; border-radius: 5px; padding: 7px 12px; font-weight: bold;
            }
            QPushButton:hover { background-color: #364052; }
            QPushButton:disabled { background-color: #1b1e25; color: #6c7382; }
            """
        )

    def _on_language_or_mode_changed(self, source_lang: str) -> None:
        if "일본어" in source_lang:
            self.combo_detection_mode.setCurrentText(DETECTION_MODES[0])
        self._on_live_setting_changed()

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

    def _on_live_setting_changed(self, *_args) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.update_config(self._collect_config())
            self._worker.request_refresh()

    def _on_watch_mode_toggled(self, _button, checked: bool) -> None:
        if checked:
            self._on_mode_changed()

    def _on_mode_changed(self) -> None:
        win_mode = self.chk_watch_window.isChecked()
        self.combo_windows.setEnabled(win_mode)
        self.btn_refresh_windows.setEnabled(win_mode)
        self.btn_select_region.setEnabled(not win_mode)
        self._sync_region_outline()

    def _sync_region_outline(self) -> None:
        rect = self._selected_region
        show_outline = rect is not None and self.chk_watch_region.isChecked() and self._selector is None
        self.chk_region_outline.setEnabled(rect is not None and self.chk_watch_region.isChecked())
        if show_outline and self.chk_region_outline.isChecked():
            self.region_outline.update_geometry_physical(rect)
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

    def _selected_model_name(self) -> str:
        idx = self.combo_models.currentIndex()
        if idx >= 0 and self.combo_models.currentText() == self.combo_models.itemText(idx):
            data = self.combo_models.itemData(idx)
            if isinstance(data, str) and data.strip():
                return data.strip()
        raw = self.combo_models.currentText().strip()
        # Strip optional display suffix if user edited around it
        return raw.split("  (", 1)[0].strip()

    def _on_ollama_mode_changed(self) -> None:
        if not self._embedded:
            self._server_models[self._use_cloud] = self._selected_model_name()
            if not self._use_cloud:
                self.config.local_ollama_url = self._ollama_url()
        selection = self.combo_ollama_mode.currentData()
        self._embedded = selection == "embedded"
        self._use_cloud = selection is True
        if not self._embedded:
            address = OLLAMA_CLOUD_URL if self._use_cloud else self.config.local_ollama_url
            self.edit_ollama_url.setReadOnly(self._use_cloud)
            self.edit_ollama_url.setText(address)
            self._on_ollama_url_changed()
            default_model = "" if self._use_cloud else AppConfig().model_name
            self._set_ollama_models([], self._server_models.get(self._use_cloud, default_model))
        self._sync_translation_backend()

    def _populate_embedded_models(self, selected: str) -> None:
        combo = self.combo_embedded_model
        blocked = combo.blockSignals(True)
        combo.clear()
        combo.addItem("건너뛰기", "")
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

    def _selected_embedded_model(self) -> str:
        return self.combo_embedded_model.currentData() or ""

    def _pick_embedded_model(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "GGUF 모델 선택", str(MODEL_DIR), "GGUF (*.gguf)")
        if filename:
            filename = str(Path(filename).resolve())
            if not model_available(filename):
                self._show_ollama_error("선택한 파일은 읽을 수 있는 GGUF 모델이 아닙니다.")
                return
            self._populate_embedded_models(filename)
            self._sync_translation_backend()

    def _open_model_folder(self) -> None:
        try:
            folder = Path(self.edit_model_folder.text())
            if folder == MODEL_DIR:
                folder.mkdir(parents=True, exist_ok=True)
            if not folder.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                self._show_ollama_error("모델 폴더를 열 수 없습니다.")
        except OSError:
            self._show_ollama_error("모델 폴더를 만들 수 없습니다.")

    def _sync_translation_backend(self) -> None:
        for field in (self.edit_ollama_url, self.ollama_key_controls, self.ollama_model_controls):
            self.llm_form.setRowVisible(field, not self._embedded)
        for field in (self.embedded_model_controls, self.embedded_folder_controls,
                      self.combo_embedded_compute, self.lbl_hardware):
            self.llm_form.setRowVisible(field, self._embedded)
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
            self.lbl_ollama_status.setText("다운로드를 건너뛰었습니다. 번역할 때 모델을 선택하세요.")
        elif available:
            self.lbl_ollama_status.setText(f"{model_path(selected).name} · 준비 완료")
        elif metadata:
            size = metadata["bytes"] / 1e9
            self.lbl_ollama_status.setText(f"{metadata['label']} · 다운로드 {size:.2f} GB")
        else:
            self.lbl_ollama_status.setText("선택한 GGUF 파일을 찾을 수 없습니다.")
        self.lbl_ollama_status.setStyleSheet("color: #9aa4b2; font-size: 11px;")

    def _show_hardware_recommendation(self, metadata: dict | None, selected: str) -> None:
        profile = hardware_profile(VULKAN_BINARY)
        compute = self.combo_embedded_compute.currentData()
        gpu = profile.gpu
        ram = f"RAM {profile.ram_gib:.0f}GB" if profile.ram_gib else "RAM 확인 불가"
        gpu_info = f"{gpu.name} · 전용 VRAM {gpu.dedicated_gib:.0f}GB" if gpu else "지원 GPU 감지 안 됨"
        lines = [f"이 PC · {ram} · {gpu_info}"]
        if metadata:
            ram_min = metadata["ram_gib"]
            vram_min = metadata["vram_gib"]
            requirements = f"권장 · RAM {ram_min}GB"
            if compute != "cpu":
                requirements += f" / 전용 VRAM {vram_min}GB (GPU)"
            lines.append(requirements)
            if compute == "gpu" and not gpu:
                lines.append("GPU를 감지하지 못했습니다. 자동 또는 CPU를 선택하세요.")
            elif profile.ram_gib and profile.ram_gib + 0.5 < ram_min:
                lines.append("이 PC의 RAM이 권장 용량보다 적습니다.")
            elif gpu and compute != "cpu" and gpu.dedicated_gib + 0.25 < vram_min:
                lines.append("전용 VRAM이 권장 용량보다 적습니다. 느려질 수 있습니다.")
            elif profile.ram_gib:
                device = "CPU" if compute == "cpu" or not gpu else "GPU"
                lines.append(f"{device} 실행 기준 권장 메모리 충족")
        elif selected:
            lines.append("직접 선택한 모델의 권장 사양은 모델 배포 페이지를 확인하세요.")
        self.lbl_hardware.setText("\n".join(lines))

    def _toggle_model_download(self) -> None:
        if self._model_download is not None:
            self._model_download.requestInterruption()
            self.btn_download_model.setEnabled(False)
            self.lbl_ollama_status.setText("다운로드를 취소하는 중…")
            return
        selected = self._selected_embedded_model()
        if selected not in model_manifest() or model_available(selected):
            return
        self._download_error = ""
        job = ModelDownloadThread(selected, self)
        self._model_download = job
        job.progress.connect(self._on_model_progress)
        job.failed.connect(self._on_model_failed)
        job.finished.connect(self._on_model_download_finished)
        self.combo_ollama_mode.setEnabled(False)
        self.combo_embedded_compute.setEnabled(False)
        self.combo_embedded_model.setEnabled(False)
        self.btn_pick_model.setEnabled(False)
        self.btn_start.setEnabled(False)
        self.btn_download_model.setText("다운로드 취소")
        self.lbl_ollama_status.setText("모델 다운로드 준비 중…")
        job.start()

    def _on_model_progress(self, percent: int) -> None:
        if self._model_download and not self._model_download.isInterruptionRequested():
            self.lbl_ollama_status.setText(f"모델 다운로드 중 · {percent}%")

    def _on_model_failed(self, message: str) -> None:
        self._download_error = message

    def _on_model_download_finished(self) -> None:
        if self._model_download is not None:
            self._model_download.deleteLater()
            self._model_download = None
        self.btn_download_model.setText("모델 다운로드")
        self.combo_ollama_mode.setEnabled(True)
        self.combo_embedded_compute.setEnabled(True)
        self.combo_embedded_model.setEnabled(True)
        self.btn_pick_model.setEnabled(True)
        self.btn_start.setEnabled(True)
        self._sync_translation_backend()
        if self._download_error:
            self._show_ollama_error(self._download_error)
        if self._close_after_download:
            self.close()

    def _ollama_url(self) -> str:
        return ollama_base_url(self.edit_ollama_url.text())

    def _on_ollama_url_changed(self) -> None:
        self.edit_ollama_key.clear()
        self.edit_ollama_key.setPlaceholderText(
            "Ollama Cloud에서 발급한 키" if self._use_cloud else "서버에서 요구할 때 입력"
        )
        self.lbl_ollama_status.setText("주소가 변경되었습니다 · 연결 및 모델 확인")

    def _connect_ollama(self) -> None:
        self.btn_refresh_models.setEnabled(False)
        self.lbl_ollama_status.setText("Ollama 연결 확인 중…")
        self.lbl_ollama_status.repaint()
        try:
            if self._refresh_models():
                self._collect_config()
                self._on_live_setting_changed()
        except OSError:
            self._show_ollama_error("연결 설정을 저장하지 못했습니다. 사용자 폴더의 쓰기 권한을 확인하세요.")
        finally:
            self.btn_refresh_models.setEnabled(True)

    def _show_ollama_error(self, message: str) -> None:
        self.lbl_ollama_status.setText(message)
        self.lbl_ollama_status.setStyleSheet("color: #f78166; font-size: 11px;")

    def _delete_ollama_key(self) -> None:
        url = self._ollama_url()
        if not url:
            self._show_ollama_error("Ollama 서버 주소를 입력하세요.")
            return
        try:
            save_ollama_key(url, "")
        except WindowsCredentialError:
            self._show_ollama_error("Windows에 저장된 API 키를 삭제하지 못했습니다.")
            return
        self.edit_ollama_key.clear()
        self._refresh_models()
        self._on_live_setting_changed()

    def _refresh_models(self) -> bool:
        url = self._ollama_url()
        if not url:
            self._show_ollama_error("Ollama 서버 주소를 입력하세요.")
            return False
        new_key = self.edit_ollama_key.text().strip()
        prev = self._selected_model_name() or self.config.model_name
        stage = "모델 목록 조회"
        try:
            is_cloud = urlsplit(url).hostname == "ollama.com"
            key = new_key or load_ollama_key(url)
            if is_cloud and not key:
                self._show_ollama_error("Ollama Cloud에서 발급한 API 키를 입력하세요.")
                return False
            infos = list_ollama_model_infos(url, key, raise_errors=True)
            self._set_ollama_models(infos, prev)
            if is_cloud:
                if not infos:
                    self._show_ollama_error("Cloud에서 선택할 번역 모델을 찾지 못했습니다.")
                    return False
                model = self._selected_model_name()
                stage = f"Cloud 번역 확인 · {model}"
                verify_ollama_cloud_chat(url, key, model)
            if new_key:
                save_ollama_key(url, new_key)
                self.edit_ollama_key.clear()
        except ValueError as exc:
            self._show_ollama_error(str(exc))
            return False
        except WindowsCredentialError:
            self._show_ollama_error("Windows 자격 증명에 API 키를 저장하거나 읽지 못했습니다.")
            return False
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            hints = {
                400: "서버가 요청 형식을 거부했습니다. 다른 모델을 선택해 보세요.",
                401: "API 키를 확인하세요.",
                402: "Ollama 계정의 요금제 또는 결제 상태를 확인하세요.",
                403: "API 키와 모델 접근 권한을 확인하세요.",
                404: "서버 주소 또는 선택한 모델을 확인하세요.",
                429: "서버 요청 한도에 도달했습니다.",
            }
            hint = hints.get(code, "서버 응답을 확인하세요.")
            self._show_ollama_error(f"{stage} 실패 (HTTP {code}) · {hint}")
            return False
        except httpx.TimeoutException:
            self._show_ollama_error(f"{stage} 응답 시간 초과")
            return False
        except httpx.RequestError:
            self._show_ollama_error(f"{stage} 통신 오류 · Ollama 실행 상태와 서버 주소를 확인하세요.")
            return False
        except Exception as exc:
            self._show_ollama_error(f"{stage} 실패 ({type(exc).__name__})")
            return False

        self.edit_ollama_key.setPlaceholderText(
            "키 저장됨 · 변경할 때 새 키 입력" if key else "서버에서 요구할 때 입력"
        )
        status = "Cloud 번역 인증 성공" if is_cloud else "Ollama 연결됨"
        self.lbl_ollama_status.setText(f"{status} · 모델 {len(infos)}개 선택 가능")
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

    def _open_region_selector(self) -> None:
        self.chk_watch_region.setChecked(True)
        self._selector = RegionSelectorOverlay()
        self._selector.region_selected.connect(self._on_region_selected)
        self._sync_region_outline()
        self._selector.show()

    def _on_region_selected(self, rect: Rect | None) -> None:
        if self._selector is not None:
            self._selector.deleteLater()
            self._selector = None
        if rect is None:
            self._sync_region_outline()
            return
        self._selected_region = rect
        self.btn_clear_region.setEnabled(True)
        self.lbl_region.setText(f"({rect.left}, {rect.top}) {rect.width}x{rect.height}")
        if self._worker is not None and self._worker.isRunning():
            self._watched_hwnd = None
            self._foreground_timer.stop()
            self.overlay.clear_patch()
            self._worker.configure_region(rect)
        self._sync_region_outline()

    def _clear_region(self) -> None:
        self._selected_region = None
        self.btn_clear_region.setEnabled(False)
        self.lbl_region.setText("선택된 영역 없음")
        self._sync_region_outline()
        if self._watched_hwnd is not None:
            return
        self.overlay.clear_patch()
        self.overlay.hide()
        if self._worker is not None and self._worker.isRunning():
            self._worker.configure_region(None)
            self.lbl_status.setText("새 감시 영역을 선택하세요.")

    def _collect_config(self) -> AppConfig:
        self.config.embedded_local = self._embedded
        self.config.embedded_model = self._selected_embedded_model()
        self.config.embedded_compute = self.combo_embedded_compute.currentData()
        self.config.fast_text_overlay = self.chk_fast_text_overlay.isChecked()
        self.config.fast_general_ocr = self.chk_fast_general_ocr.isChecked()
        self.config.ocr_compute = self.combo_ocr_compute.currentData()
        if not self._embedded:
            self.config.ollama_url = self._ollama_url()
            if not self._use_cloud:
                self.config.local_ollama_url = self.config.ollama_url
            self.config.model_name = self._selected_model_name() or AppConfig().model_name
        self.config.detection_mode = self.combo_detection_mode.currentText()
        self.config.source_language = self.combo_source_lang.currentText()
        self.config.target_language = self.combo_target_lang.currentText().strip() or "한국어"
        self.config.capture_interval_ms = self.spin_interval.value()
        self.config.debounce_ms = self.spin_debounce.value()
        self.config.diff_threshold = self.spin_diff.value()
        self.config.auto_font_size = self.chk_auto_font.isChecked()
        self.config.min_font_size = self.spin_min_font.value()
        self.config.max_font_size = max(self.spin_min_font.value(), self.spin_max_font.value())
        self.config.show_overlay = self.chk_show_overlay.isChecked()
        self.config.show_region_outline = self.chk_region_outline.isChecked()
        self.config.click_through = self.chk_click_through.isChecked()
        self.config.save()
        return self.config

    def _start_monitoring(self) -> None:
        if self._embedded:
            if not (ENGINE_DIR / "llama-server.exe").is_file():
                self._show_ollama_error("내장 번역 엔진을 찾을 수 없습니다. 배포 ZIP 전체를 풀어 주세요.")
                return
            if not model_available(self._selected_embedded_model()):
                self._show_ollama_error("준비된 모델을 선택하거나 모델 다운로드를 눌러 주세요.")
                return
        else:
            if not self._ollama_url():
                self._show_ollama_error("Ollama 서버 주소를 입력하세요.")
                self.edit_ollama_url.setFocus()
                return
            if self.edit_ollama_key.text().strip() and not self._refresh_models():
                return
        cfg = self._collect_config()
        if self.chk_watch_window.isChecked():
            hwnd = self.combo_windows.currentData()
            if not hwnd:
                QMessageBox.warning(self, "알림", "감시할 창을 선택해 주세요.")
                return
        else:
            if self._selected_region is None:
                QMessageBox.warning(self, "알림", "먼저 [영역 드래그 선택]으로 번역할 영역을 지정해 주세요.")
                return

        if self._worker is None:
            self._worker = MonitorWorker(cfg)
            self._worker.frame_translated.connect(self._on_frame_translated)
            self._worker.rect_updated.connect(self._on_rect_updated)
            self._worker.frame_invalidated.connect(self._on_frame_invalidated)
            self._worker.status_changed.connect(self._on_status_changed)
            self._worker.error_occurred.connect(self._on_error)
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

        self._is_paused = False
        self._worker.set_paused(False)
        if not self._worker.isRunning():
            self._worker.start()

        self.combo_ollama_mode.setEnabled(False)
        self.edit_ollama_url.setEnabled(False)
        self.combo_embedded_compute.setEnabled(False)
        self.combo_embedded_model.setEnabled(False)
        self.btn_pick_model.setEnabled(False)
        self.btn_download_model.setEnabled(False)
        self.chk_fast_text_overlay.setEnabled(False)
        self.chk_fast_general_ocr.setEnabled(False)
        self.combo_ocr_compute.setEnabled(False)
        self.chk_watch_window.setEnabled(False)
        self.chk_watch_region.setEnabled(False)
        self.btn_start.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_pause.setText("⏸ 일시정지 (F9)")
        self.btn_refresh_now.setEnabled(True)
        self.btn_stop.setEnabled(True)
        if cfg.show_overlay and self._target_is_active():
            self.overlay.show()

    def _stop_monitoring(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop()
            self._worker.wait(3000)
        self._worker = None
        self._watched_hwnd = None
        self._foreground_timer.stop()
        self.overlay.clear_patch()
        self.overlay.hide()
        self.combo_ollama_mode.setEnabled(True)
        self.edit_ollama_url.setEnabled(True)
        self.combo_embedded_compute.setEnabled(True)
        self.combo_embedded_model.setEnabled(True)
        self.btn_pick_model.setEnabled(True)
        if self._embedded:
            self._sync_translation_backend()
        self.chk_fast_text_overlay.setEnabled(True)
        self.chk_fast_general_ocr.setEnabled(True)
        self.combo_ocr_compute.setEnabled(True)
        self.chk_watch_window.setEnabled(True)
        self.chk_watch_region.setEnabled(True)
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_refresh_now.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.lbl_status.setText("중지됨")

    def _toggle_pause(self) -> None:
        if self._worker is None:
            return
        self._is_paused = not self._is_paused
        self._worker.set_paused(self._is_paused)
        self.btn_pause.setText("▶ 재개 (F9)" if self._is_paused else "⏸ 일시정지 (F9)")

    def _force_refresh(self) -> None:
        if self._worker is not None:
            self._worker.update_config(self._collect_config())
            self._worker.request_refresh()

    def _target_is_active(self, rect: Rect | None = None) -> bool:
        if self._worker is None:
            return False
        if self._watched_hwnd is not None:
            return is_foreground_window(self._watched_hwnd)
        return self._selected_region is not None and (rect is None or rect == self._selected_region)

    def _hide_inactive_overlay(self) -> None:
        if not self._target_is_active() and self.overlay.isVisible():
            self.overlay.hide()
            if self._worker is not None:
                self._worker.request_refresh()

    def _on_toggle_overlay(self, checked: bool) -> None:
        self.config.show_overlay = checked
        if checked and self._target_is_active():
            self.overlay.show()
        else:
            self.overlay.hide()

    def _on_toggle_click_through(self, checked: bool) -> None:
        self.config.click_through = checked
        self.overlay.set_click_through(checked)

    def _on_rect_updated(self, rect: Rect | None) -> None:
        if rect is None or not self._target_is_active(rect):
            self.overlay.clear_patch()
            self.overlay.hide()
            return
        self.overlay.update_geometry_physical(rect)
        if self.chk_show_overlay.isChecked() and not self.overlay.isVisible():
            self.overlay.show()

    def _on_frame_invalidated(self) -> None:
        if self.sender() is self._worker:
            self.overlay.clear_patch()
            self.txt_log.clear()

    def _on_frame_translated(self, rect: Rect, result: PipelineResult) -> None:
        sender = self.sender()
        if (sender is not None and sender is not self._worker) or not self._target_is_active(rect):
            return
        display_started = time.perf_counter()
        if result.text_overlay:
            self.overlay.set_text(
                rect, result.blocks, auto=self.config.auto_font_size,
                minimum=self.config.min_font_size, maximum=self.config.max_font_size,
            )
        elif result.patch is None:
            self.overlay.clear_patch()
        else:
            self.overlay.set_patch(rect, result.patch)
        if self.chk_show_overlay.isChecked():
            self.overlay.show()
        else:
            self.overlay.hide()

        display_ms = (time.perf_counter() - display_started) * 1000.0
        lines = []
        t = result.timings_ms
        model = model_path(self.config.embedded_model).name if self.config.embedded_local else self.config.model_name
        if "detect_ocr" in t:
            device = "DirectML" if t.get("ocr_directml") else "CPU"
            ocr_timing = f"감지·OCR {t['detect_ocr']:.0f}ms ({device})"
        else:
            ocr_timing = f"감지 {t.get('detect', 0):.0f}ms | OCR {t.get('ocr', 0):.0f}ms"
        if "ocr_manga_cuda" in t:
            device = "CUDA" if t["ocr_manga_cuda"] else "CPU"
            ocr_timing += f" (Manga OCR · {device})"
        if "ocr_gpu_blocks" in t:
            ocr_timing += (
                f" (GPU {t['ocr_gpu_blocks']:.0f}개/{t['ocr_gpu']:.0f}ms"
                f", CPU {t['ocr_cpu_blocks']:.0f}개/{t['ocr_cpu']:.0f}ms)"
            )
        lines.append(
            f"[처리 시간 · {model}] {ocr_timing} | "
            f"AI {t.get('translate', 0):.0f}ms | LaMa {t.get('inpaint', 0):.0f}ms | 합성 {t.get('render', 0):.0f}ms | 화면 갱신 요청 {display_ms:.1f}ms"
        )
        for idx, b in enumerate(result.blocks, start=1):
            lines.append(f"{idx}. {b.source_text}  →  {b.translated_text}")
        if not result.blocks:
            lines.append("감지된 텍스트가 없습니다.")
        self.txt_log.setPlainText("\n".join(lines))

    def _on_status_changed(self, text: str) -> None:
        if self._worker is not None and self._watched_hwnd is None and self._selected_region is None:
            text = "새 감시 영역을 선택하세요."
        self.lbl_status.setText(text)

    def _on_error(self, msg: str) -> None:
        self.txt_log.append(f"\n[오류] {msg}")

    def _toggle_overlay_hotkey(self) -> None:
        self.chk_show_overlay.toggle()

    def _register_hotkeys(self) -> None:
        user32 = ctypes.windll.user32
        hwnd = wintypes.HWND(int(self.winId()))
        self._registered_hotkeys = set()
        overlay_key = "F8"
        if user32.RegisterHotKey(hwnd, HOTKEY_TOGGLE_OVERLAY, MOD_NOREPEAT, 0x77):
            self._registered_hotkeys.add(HOTKEY_TOGGLE_OVERLAY)
        elif user32.RegisterHotKey(hwnd, HOTKEY_TOGGLE_OVERLAY, MOD_CONTROL | MOD_NOREPEAT, 0x77):
            self._registered_hotkeys.add(HOTKEY_TOGGLE_OVERLAY)
            overlay_key = "Ctrl+F8"
        else:
            self._overlay_shortcut = QShortcut(QKeySequence("F8"), self)
            self._overlay_shortcut.setAutoRepeat(False)
            self._overlay_shortcut.activated.connect(self._toggle_overlay_hotkey)
            overlay_key = "F8 (앱 창 활성화 시)"
        self.chk_show_overlay.setText(f"번역 오버레이 표시 · {overlay_key}")
        shortcuts = [f"{overlay_key}(오버레이 토글)"]
        for hk, vk, label in (
            (HOTKEY_TOGGLE_PAUSE, 0x78, "F9(일시정지)"),
            (HOTKEY_FORCE_REFRESH, 0x79, "F10(즉시 번역)"),
        ):
            if user32.RegisterHotKey(hwnd, hk, MOD_NOREPEAT, vk):
                self._registered_hotkeys.add(hk)
                shortcuts.append(label)
        self.lbl_status.setText("대기 중 · 단축키 " + " / ".join(shortcuts))

    def _unregister_hotkeys(self) -> None:
        hwnd = wintypes.HWND(int(self.winId()))
        for hk in self._registered_hotkeys:
            ctypes.windll.user32.UnregisterHotKey(hwnd, hk)
        self._registered_hotkeys.clear()

    def nativeEvent(self, eventType, message):
        if eventType in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                if msg.wParam == HOTKEY_TOGGLE_OVERLAY:
                    self._toggle_overlay_hotkey()
                elif msg.wParam == HOTKEY_TOGGLE_PAUSE:
                    self._toggle_pause()
                elif msg.wParam == HOTKEY_FORCE_REFRESH:
                    self._force_refresh()
                else:
                    return super().nativeEvent(eventType, message)
                return True, 0
        return super().nativeEvent(eventType, message)

    def closeEvent(self, event) -> None:
        if self._model_download is not None:
            self._close_after_download = True
            self._model_download.requestInterruption()
            event.ignore()
            return
        self._unregister_hotkeys()
        self._stop_monitoring()
        self._collect_config()
        self.overlay.close()
        self.region_outline.close()
        super().closeEvent(event)
