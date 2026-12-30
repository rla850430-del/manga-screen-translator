"""Widget creation, layout, style, and basic/advanced display modes."""
from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QEvent, QSize, QTimer, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QBoxLayout,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QTextEdit,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from app import diagnostics
from app.config import MIN_MANUAL_FONT_SIZE
from app.languages import DETECTION_MODES, SOURCE_LANGUAGES, TARGET_LANGUAGES
from app.embedded_engine import MODEL_DIR
from app.google_translation import MAX_MONTHLY_CHARACTERS
from app.language_names import target_language_names
from app.machine_translation import MODEL_NAME as MACHINE_MODEL_NAME
from app.ui.backend import OLLAMA_CLOUD_URL


class SettingsContent(QWidget):
    def section_width(self, horizontal: bool) -> int:
        left = self.sections.itemAt(0).widget().minimumSizeHint().width()
        right = self.sections.itemAt(1).widget().minimumSizeHint().width()
        margins = self.layout().contentsMargins()
        sections_width = left + self.sections.spacing() + right if horizontal else max(left, right)
        return margins.left() + margins.right() + max(sections_width, self.header.minimumSizeHint().width())

    def heightForWidth(self, width: int) -> int:
        # The log can shrink to its minimum height before the settings need to scroll.
        return self.layout().minimumHeightForWidth(width)


class SettingsScrollArea(QScrollArea):
    horizontal_layout = False

    def resizeEvent(self, event) -> None:
        self.update_minimum_width()
        super().resizeEvent(event)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.widget() and event.type() == QEvent.Type.LayoutRequest:
            self.update_minimum_width()
        if event.type() == QEvent.Type.Wheel and isinstance(watched, (QComboBox, QAbstractSpinBox, QLineEdit)):
            QCoreApplication.sendEvent(self.viewport(), event)
            return True
        return super().eventFilter(watched, event)

    def update_minimum_width(self) -> None:
        gutter = self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent, None, self)
        content = self.widget()
        if content is None:
            return
        self.setMinimumWidth(content.section_width(False) + gutter if not self.horizontal_layout else 0)
        self.set_layout_for_width(self.width())

    def set_layout_for_width(self, width: int) -> None:
        content = self.widget()
        direction = QBoxLayout.Direction.TopToBottom
        if self.horizontal_layout:
            direction = QBoxLayout.Direction.LeftToRight
        self.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded if self.horizontal_layout else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        if content.sections.direction() != direction:
            content.sections.setDirection(direction)
            content.sections.setStretch(0, int(direction == QBoxLayout.Direction.LeftToRight))
            content.layout().invalidate()

    def horizontal_width(self) -> int:
        gutter = self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent, None, self)
        return self.widget().section_width(True) + gutter


class WindowLayoutMixin:
    """Construct widgets and manage the basic/advanced responsive layout."""

    def _build_ui(self) -> None:
        central = SettingsContent()
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 9, 12, 9)
        root.setSpacing(10)
        central.header = QWidget()
        header_layout = QVBoxLayout(central.header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        root.addWidget(central.header)
        self._build_header(header_layout)

        central.sections = QBoxLayout(QBoxLayout.Direction.TopToBottom)
        central.sections.setSpacing(12)
        left_column = QWidget()
        left_layout = QVBoxLayout(left_column)
        left_layout.setContentsMargins(0, 0, 0, 0)
        right_column = QWidget()
        right_layout = QVBoxLayout(right_column)
        right_layout.setContentsMargins(0, 0, 0, 0)
        central.sections.addWidget(left_column)
        central.sections.addWidget(right_column, 1)
        root.addLayout(central.sections, 1)
        self.combo_ui_language.currentIndexChanged.connect(self._on_ui_language_changed)

        self._build_target_controls(left_layout)
        self._build_backend_controls(left_layout)
        self._build_overlay_controls(right_layout)
        self._build_monitor_controls(right_layout)
        self._finish_ui(central)

    def _build_header(self, header_layout: QVBoxLayout) -> None:
        update_row = QHBoxLayout()
        self.btn_open_logs = self._build_log_button()
        update_row.addWidget(self.btn_open_logs)
        self.lbl_version = QLabel(self._version_text())
        self.lbl_version.setToolTip(self._version_tooltip())
        update_row.addWidget(self.lbl_version)
        self.btn_about = QPushButton(self._tr("정보"))
        self.btn_about.setStyleSheet("padding: 7px 5px;")
        self.btn_about.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.btn_about.clicked.connect(self._show_about)
        update_row.addWidget(self.btn_about)
        self.lbl_update_available = QLabel()
        self.lbl_update_available.setStyleSheet("color: #7ee787; font-weight: bold;")
        self.lbl_update_available.hide()
        update_row.addWidget(self.lbl_update_available)
        self.chk_close_to_tray = QCheckBox(self._tr("닫을 때 트레이로"))
        self.chk_close_to_tray.setChecked(self.config.close_to_tray)
        self.chk_close_to_tray.toggled.connect(self._on_close_to_tray_changed)
        update_row.addWidget(self.chk_close_to_tray)
        update_row.addStretch()
        self.btn_advanced = QPushButton(self._tr("고급 모드"))
        self.btn_advanced.setCheckable(True)
        self.btn_advanced.setChecked(self.config.advanced_mode)
        self.btn_advanced.toggled.connect(self._toggle_advanced)
        update_row.addWidget(self.btn_advanced)
        self.btn_horizontal_layout = QPushButton(self._tr("가로 배치"))
        self.btn_horizontal_layout.setCheckable(True)
        self.btn_horizontal_layout.setChecked(self.config.horizontal_layout)
        self.btn_horizontal_layout.toggled.connect(self._on_horizontal_layout_changed)
        update_row.addWidget(self.btn_horizontal_layout)
        self.btn_check_update = QPushButton(self._tr("업데이트 확인"))
        self.btn_check_update.clicked.connect(self._check_for_updates)
        update_row.addWidget(self.btn_check_update)
        header_layout.addLayout(update_row)

        language_form = QFormLayout()
        self.combo_ui_language = QComboBox()
        self.combo_ui_language.addItem("한국어", "ko")
        self.combo_ui_language.addItem("English", "en")
        self.combo_ui_language.addItem("简体中文", "zh")
        self.combo_ui_language.setCurrentIndex(max(0, self.combo_ui_language.findData(self._ui_language)))
        language_form.addRow(self._tr("화면 언어"), self.combo_ui_language)
        self.lbl_ui_language_note = QLabel(self._tr("다음 실행부터 적용됩니다."))
        self.lbl_ui_language_note.hide()
        language_form.addRow("", self.lbl_ui_language_note)
        self.combo_target_lang = QComboBox()
        self.combo_target_lang.setEditable(True)
        self.combo_target_lang.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._target_language_aliases = {}
        for language in TARGET_LANGUAGES:
            names = target_language_names(language)
            label = " · ".join(names)
            self.combo_target_lang.addItem(label, language)
            for name in (*names, language):
                self._target_language_aliases.setdefault(name.casefold(), language)
        completer = self.combo_target_lang.completer()
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        target_index = self.combo_target_lang.findData(self.config.target_language)
        if target_index >= 0:
            self.combo_target_lang.setCurrentIndex(target_index)
        else:
            self.combo_target_lang.setEditText(self.config.target_language)
        self.combo_target_lang.lineEdit().setPlaceholderText(self._tr("목록에서 선택하거나 언어 이름을 입력하세요."))
        language_form.addRow(self._tr("번역 언어:"), self.combo_target_lang)
        language_form.addRow("", QLabel(self._tr("언어 이름을 입력하면 후보가 표시됩니다.")))
        self.combo_target_lang.activated.connect(self._on_target_language_changed)
        self.combo_target_lang.lineEdit().editingFinished.connect(self._on_target_language_changed)

        self.language_form = language_form
        self.combo_preset = QComboBox()
        self.btn_save_preset = QPushButton(self._tr("프리셋 저장"))
        self.btn_delete_preset = QPushButton(self._tr("프리셋 삭제"))
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel(self._tr("프리셋")))
        preset_row.addWidget(self.combo_preset, 1)
        preset_row.addWidget(self.btn_save_preset)
        preset_row.addWidget(self.btn_delete_preset)
        header_layout.addLayout(preset_row)
        self.btn_save_preset.clicked.connect(self._save_preset)
        self.btn_delete_preset.clicked.connect(self._delete_preset)
        header_layout.addLayout(language_form)

    def _build_log_button(self) -> QPushButton:
        session = diagnostics.current
        notice = session.take_notice() if session is not None else None
        message = {
            "native": "지난번에 프로그램이 오류로 종료되었습니다.",
            "unclean": "지난번에 프로그램이 비정상적으로 종료되었습니다.",
        }.get(notice)
        button = QPushButton()
        icon = QStyle.StandardPixmap.SP_MessageBoxWarning if message else QStyle.StandardPixmap.SP_FileIcon
        button.setIcon(self.style().standardIcon(icon))
        button.setStyleSheet("padding: 7px 5px;")
        button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        action = self._tr("로그 폴더 열기")
        button.setToolTip(f"{self._tr(message)}\n{action}" if message else action)
        button.clicked.connect(self._open_diagnostic_logs)
        return button

    def _open_diagnostic_logs(self) -> None:
        session = diagnostics.current
        if session is not None:
            folder = session.share_folder()
            if folder.is_dir() and QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                return
        self._show_diagnostic_notice("로그 폴더를 열 수 없습니다.")

    def _build_target_controls(self, left_layout: QVBoxLayout) -> None:
        # 1. Target selection group
        target_group = QGroupBox(self._tr("1. 감시 대상 (창 또는 화면 영역)"))
        target_layout = QVBoxLayout(target_group)

        self.chk_watch_window = QRadioButton(self._tr("특정 창 감시"))
        self.chk_watch_region = QRadioButton(self._tr("화면 영역 감시"))
        for radio in (self.chk_watch_region, self.chk_watch_window):
            radio.setObjectName("watchModeRadio")
        self.watch_mode_group = QButtonGroup(self)
        self.watch_mode_group.setExclusive(True)
        self.watch_mode_group.addButton(self.chk_watch_window)
        self.watch_mode_group.addButton(self.chk_watch_region)
        self.chk_watch_region.setChecked(True)
        self.watch_mode_group.buttonToggled.connect(self._on_watch_mode_toggled)

        win_row = QHBoxLayout()
        self.combo_windows = QComboBox()
        self.btn_refresh_windows = QPushButton(self._tr("창 목록 새로고침"))
        self.btn_refresh_windows.clicked.connect(self._refresh_windows)
        win_row.addWidget(self.combo_windows, 1)
        win_row.addWidget(self.btn_refresh_windows)

        reg_row = QHBoxLayout()
        self.btn_select_region = QPushButton(self._tr("영역 드래그 선택"))
        self.btn_select_region.clicked.connect(self._open_region_selector)
        self.btn_clear_region = QPushButton(self._tr("영역 해제"))
        self.btn_clear_region.setEnabled(False)
        self.btn_clear_region.clicked.connect(self._clear_region)
        reg_row.addWidget(self.btn_select_region)
        reg_row.addWidget(self.btn_clear_region)
        reg_row.addStretch(1)

        mode_row = QHBoxLayout()
        mode_row.addWidget(self.chk_watch_region, 1)
        mode_row.addWidget(self.chk_watch_window, 1)
        target_layout.addLayout(mode_row)
        self.window_target_controls = QWidget()
        win_controls = QVBoxLayout(self.window_target_controls)
        win_controls.setContentsMargins(0, 0, 0, 0)
        win_controls.addLayout(win_row)
        target_layout.addWidget(self.window_target_controls)
        self.region_target_controls = QWidget()
        region_controls = QVBoxLayout(self.region_target_controls)
        region_controls.setContentsMargins(0, 0, 0, 0)
        region_controls.addLayout(reg_row)
        target_layout.addWidget(self.region_target_controls)
        self.chk_region_outline = QCheckBox(self._tr("선택 영역 테두리 표시"))
        self.chk_region_outline.setChecked(self.config.show_region_outline)
        self.chk_region_outline.toggled.connect(self._sync_region_outline)
        target_layout.addWidget(self.chk_region_outline)
        left_layout.addWidget(target_group)

    def _build_backend_controls(self, left_layout: QVBoxLayout) -> None:
        # 2. Translation engine and OCR settings
        llm_group = QGroupBox(self._tr("2. 번역 엔진"))
        llm_form = QFormLayout(llm_group)
        llm_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        llm_form.setVerticalSpacing(4)

        self.combo_ollama_mode = QComboBox()
        self.combo_ollama_mode.addItem(self._tr("내장 로컬 엔진"), "embedded")
        self.combo_ollama_mode.addItem(self._tr("로컬 Ollama"), False)
        self.combo_ollama_mode.addItem("Google Cloud Translation", "google")
        self.combo_ollama_mode.addItem(self._tr("저사양 모드 (M2M100)"), "machine")
        self.combo_ollama_mode.addItem(self._tr("DLL 번역 (日本語 → 한국어 · CPU)"), "j2k")
        backend = "j2k" if self._j2k else "machine" if self._machine else "google" if self._google else "embedded" if self._embedded else False
        self.combo_ollama_mode.setCurrentIndex(self.combo_ollama_mode.findData(backend))
        self.combo_ollama_mode.currentIndexChanged.connect(self._on_ollama_mode_changed)
        self.edit_ollama_url = QLineEdit(
            OLLAMA_CLOUD_URL if self._use_cloud else self.config.local_ollama_url
        )
        self.edit_ollama_url.setReadOnly(self._use_cloud)
        self.edit_ollama_key = QLineEdit()
        self.edit_ollama_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_ollama_key.setPlaceholderText(
            self._tr("Ollama Cloud에서 발급한 키") if self._use_cloud else self._tr("서버에서 요구할 때 입력")
        )
        self.edit_ollama_url.textChanged.connect(self._on_ollama_url_changed)
        self.edit_ollama_key.returnPressed.connect(self._connect_ollama)
        self.ollama_key_controls = QWidget()
        key_row = QHBoxLayout(self.ollama_key_controls)
        key_row.setContentsMargins(0, 0, 0, 0)
        key_row.addWidget(self.edit_ollama_key, 1)
        self.btn_delete_key = QPushButton(self._tr("저장된 키 삭제"))
        self.btn_delete_key.clicked.connect(self._delete_ollama_key)
        key_row.addWidget(self.btn_delete_key)
        self.ollama_model_controls = QWidget()
        model_row = QHBoxLayout(self.ollama_model_controls)
        model_row.setContentsMargins(0, 0, 0, 0)
        self.combo_models = QComboBox()
        self.combo_models.setEditable(True)
        self.combo_models.setEditText(self.config.model_name)
        self.combo_models.currentIndexChanged.connect(self._on_live_setting_changed)
        self.combo_models.lineEdit().editingFinished.connect(self._on_live_setting_changed)
        self.btn_refresh_models = QPushButton(self._tr("연결 및 모델 확인"))
        self.btn_refresh_models.clicked.connect(self._connect_ollama)
        model_row.addWidget(self.combo_models, 1)
        model_row.addWidget(self.btn_refresh_models)

        self.lbl_ollama_status = QLabel(self._tr("연결 안 됨 · 서버 주소를 입력하고 연결 및 모델 확인을 누르세요."))
        self.lbl_ollama_status.setWordWrap(True)
        self.lbl_ollama_status.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.lbl_ollama_status.setContentsMargins(0, 0, 0, 0)
        self.lbl_ollama_status.setStyleSheet("color: #9aa4b2; font-size: 11px;")

        self.combo_source_lang = QComboBox()
        for language in SOURCE_LANGUAGES:
            self.combo_source_lang.addItem(self._tr(language), language)
        self.combo_source_lang.setCurrentIndex(max(0, self.combo_source_lang.findData(self.config.source_language)))
        self.combo_source_lang.currentIndexChanged.connect(
            lambda: self._on_language_or_mode_changed(self.combo_source_lang.currentData())
        )

        self.combo_detection_mode = QComboBox()
        for mode in DETECTION_MODES:
            self.combo_detection_mode.addItem(self._tr(mode), mode)
        self.combo_detection_mode.setCurrentIndex(max(0, self.combo_detection_mode.findData(self.config.detection_mode)))
        self.combo_detection_mode.currentIndexChanged.connect(self._on_live_setting_changed)

        self.embedded_model_controls = QWidget()
        embedded_row = QHBoxLayout(self.embedded_model_controls)
        embedded_row.setContentsMargins(0, 0, 0, 0)
        self.combo_embedded_model = QComboBox()
        self._populate_embedded_models(self.config.embedded_model)
        self.combo_embedded_model.currentIndexChanged.connect(self._sync_translation_backend)
        embedded_row.addWidget(self.combo_embedded_model, 1)
        self.btn_pick_model = QPushButton(self._tr("GGUF 파일 선택"))
        self.btn_pick_model.clicked.connect(self._pick_embedded_model)
        embedded_row.addWidget(self.btn_pick_model)
        self.btn_download_model = QPushButton(self._tr("모델 다운로드"))
        self.btn_download_model.clicked.connect(self._toggle_model_download)
        embedded_row.addWidget(self.btn_download_model)

        self.embedded_folder_controls = QWidget()
        folder_row = QHBoxLayout(self.embedded_folder_controls)
        folder_row.setContentsMargins(0, 0, 0, 0)
        self.edit_model_folder = QLineEdit(str(MODEL_DIR))
        self.edit_model_folder.setReadOnly(True)
        self.edit_model_folder.setToolTip(str(MODEL_DIR))
        folder_row.addWidget(self.edit_model_folder, 1)
        self.btn_open_model_folder = QPushButton(self._tr("폴더 열기"))
        self.btn_open_model_folder.clicked.connect(self._open_model_folder)
        folder_row.addWidget(self.btn_open_model_folder)
        llm_form.addRow(self._tr("연결 방식"), self.combo_ollama_mode)
        llm_form.addRow(self._tr("Ollama 주소"), self.edit_ollama_url)
        llm_form.addRow(self._tr("API 키"), self.ollama_key_controls)
        llm_form.addRow(self._tr("Ollama 모델"), self.ollama_model_controls)
        self.combo_embedded_compute = QComboBox()
        self.combo_embedded_compute.addItem(self._tr("자동 (GPU 우선)"), "auto")
        self.combo_embedded_compute.addItem("GPU (Vulkan)", "gpu")
        self.combo_embedded_compute.addItem("CPU", "cpu")
        index = self.combo_embedded_compute.findData(self.config.embedded_compute)
        self.combo_embedded_compute.setCurrentIndex(max(0, index))
        self.combo_embedded_compute.currentIndexChanged.connect(self._sync_translation_backend)
        self.lbl_hardware = QLabel()
        self.lbl_hardware.setWordWrap(True)
        llm_form.addRow(self._tr("실행 장치"), self.combo_embedded_compute)
        self.combo_memory_mode = QComboBox()
        for label, value in (("자동 (VRAM 6GB 이하 절약)", "auto"), ("기본", "normal"), ("VRAM 절약", "saver")):
            self.combo_memory_mode.addItem(self._tr(label), value)
        self.combo_memory_mode.setCurrentIndex(max(0, self.combo_memory_mode.findData(self.config.embedded_memory_mode)))
        self.combo_memory_mode.setToolTip(self._tr("절약 모드는 내장 GPU 번역에 메모리를 집중하고 OCR·배경 복원을 CPU로 처리합니다."))
        self.combo_memory_mode.currentIndexChanged.connect(self._sync_translation_backend)
        llm_form.addRow(self._tr("GPU 메모리 모드"), self.combo_memory_mode)
        llm_form.addRow(self._tr("내장 모델"), self.embedded_model_controls)
        llm_form.addRow(self._tr("권장 사양"), self.lbl_hardware)
        llm_form.addRow(self._tr("모델 폴더"), self.embedded_folder_controls)
        self.edit_google_key = QLineEdit()
        self.edit_google_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_google_key.setPlaceholderText(self._tr("Google API 키를 입력하세요."))
        self.btn_delete_google_key = QPushButton(self._tr("저장된 키 삭제"))
        self.btn_delete_google_key.clicked.connect(self._delete_google_key)
        self.google_key_controls = QWidget()
        google_key_layout = QHBoxLayout(self.google_key_controls)
        google_key_layout.setContentsMargins(0, 0, 0, 0)
        google_key_layout.addWidget(self.edit_google_key, 1)
        google_key_layout.addWidget(self.btn_delete_google_key)
        self.lbl_google_links = QLabel(
            '<a href="https://console.cloud.google.com/apis/credentials" style="color:#79b8ff">'
            + self._tr("Google API 키 발급")
            + '</a> · <a href="https://docs.cloud.google.com/translate/docs/setup" style="color:#79b8ff">'
            + self._tr("프로젝트 및 결제 설정 안내") + '</a>'
        )
        self.lbl_google_links.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_google_links.setWordWrap(True)
        self.lbl_google_links.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse |
                                                      Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
        self.lbl_google_links.setOpenExternalLinks(True)
        self.spin_google_limit = QSpinBox()
        self.spin_google_limit.setRange(0, MAX_MONTHLY_CHARACTERS)
        self.spin_google_limit.setValue(self.config.google_monthly_limit)
        self.lbl_google_usage = QLabel()
        self.lbl_google_usage.setWordWrap(True)
        self.spin_google_limit.valueChanged.connect(self._refresh_google_usage)
        self._google_usage_timer = QTimer(self)
        self._google_usage_timer.setInterval(5000)
        self._google_usage_timer.timeout.connect(self._refresh_google_usage)
        self.lbl_google_note = QLabel(self._tr("OCR 텍스트만 Google로 전송합니다. 한도는 이 앱의 로컬 사용량에 적용됩니다."))
        self.lbl_google_note.setWordWrap(True)
        llm_form.addRow(self._tr("Google API 키"), self.google_key_controls)
        llm_form.addRow("", self.lbl_google_links)
        llm_form.addRow(self._tr("월간 전송 한도 (글자)"), self.spin_google_limit)
        llm_form.addRow("", self.lbl_google_usage)
        llm_form.addRow("", self.lbl_google_note)
        self.btn_download_machine_model = QPushButton(self._tr("모델 다운로드"))
        self.btn_download_machine_model.clicked.connect(self._toggle_model_download)
        self.combo_machine_compute = QComboBox()
        self.combo_machine_compute.addItem(self._tr("자동 (GPU 우선)"), "auto")
        self.combo_machine_compute.addItem("GPU (CUDA)", "gpu")
        self.combo_machine_compute.addItem("CPU", "cpu")
        self.combo_machine_compute.setCurrentIndex(max(0, self.combo_machine_compute.findData(self.config.machine_compute)))
        llm_form.addRow(self._tr("실행 장치"), self.combo_machine_compute)
        llm_form.addRow(MACHINE_MODEL_NAME, self.btn_download_machine_model)
        self.llm_form = llm_form
        self.combo_installed_dlls = QComboBox()
        self.combo_installed_dlls.setPlaceholderText(self._tr("설치된 DLL 없음"))
        self.combo_installed_dlls.currentIndexChanged.connect(self._on_dll_selection_changed)
        self.btn_pick_dll = QPushButton(self._tr("DLL 파일 선택"))
        self.btn_pick_dll.clicked.connect(self._pick_translation_dll)
        self.btn_download_dll = QPushButton(self._tr("DLL 다운로드"))
        self.btn_download_dll.clicked.connect(self._toggle_model_download)
        llm_form.addRow(self._tr("설치된 DLL"), self.combo_installed_dlls)
        llm_form.addRow(self.btn_pick_dll)
        llm_form.addRow(self.btn_download_dll)
        llm_form.addRow(self.lbl_ollama_status)
        self._sync_translation_backend()
        llm_form.addRow(self._tr("인식 모드:"), self.combo_detection_mode)
        self.combo_translation_mode = QComboBox()
        self.combo_translation_mode.addItem(self._tr("자동 번역"), True)
        self.combo_translation_mode.addItem(self._tr("수동 번역 (F10)"), False)
        self.combo_translation_mode.setCurrentIndex(0 if self.config.automatic_translation else 1)
        self.combo_translation_mode.currentIndexChanged.connect(self._on_live_setting_changed)
        llm_form.addRow(self._tr("번역 모드"), self.combo_translation_mode)
        self.combo_ocr_compute = QComboBox()
        self.combo_ocr_compute.addItem(self._tr("자동 · GPU 우선"), "auto")
        self.combo_ocr_compute.addItem("CPU", "cpu")
        self.combo_ocr_compute.setCurrentIndex(max(0, self.combo_ocr_compute.findData(self.config.ocr_compute)))
        self.combo_ocr_profile = QComboBox()
        self.combo_ocr_profile.addItem(self._tr("신 버전 (권장)"), "new")
        self.combo_ocr_profile.addItem(self._tr("구버전"), "legacy")
        self.combo_ocr_profile.setCurrentIndex(max(0, self.combo_ocr_profile.findData(self.config.ocr_profile)))
        llm_form.addRow(self._tr("OCR 방식"), self.combo_ocr_profile)
        llm_form.addRow(self._tr("OCR 실행 장치"), self.combo_ocr_compute)
        llm_form.addRow(self._tr("원본 언어:"), self.combo_source_lang)
        left_layout.addWidget(llm_group)
        left_layout.addStretch()

    def _build_overlay_controls(self, right_layout: QVBoxLayout) -> None:
        # 3. Overlay & Monitoring tuning
        opt_group = QGroupBox(self._tr("3. 감시 · LaMa 지우기 · 오버레이 옵션"))
        opt_form = QFormLayout(opt_group)
        opt_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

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
        self.spin_diff.setToolTip(self._tr("값을 높이면 작은 화면 변화에 덜 반응합니다. 감시를 다시 시작하면 적용됩니다."))

        font_choice = QHBoxLayout()
        self.lbl_overlay_font = QLabel()
        self.btn_overlay_font = QPushButton(self._tr("글꼴 선택…"))
        self.btn_reset_overlay_font = QPushButton(self._tr("자동으로 되돌리기"))
        self.btn_overlay_font.clicked.connect(self._select_overlay_font)
        self.btn_reset_overlay_font.clicked.connect(lambda: self._set_overlay_font(""))
        font_choice.addWidget(self.lbl_overlay_font, 1)
        font_choice.addWidget(self.btn_overlay_font)
        font_choice.addWidget(self.btn_reset_overlay_font)
        self._update_overlay_font_label()
        font_row = QHBoxLayout()
        self.spin_min_font = QSpinBox()
        self.spin_min_font.setRange(MIN_MANUAL_FONT_SIZE, 120)
        self.spin_min_font.setValue(self.config.min_font_size)
        self.spin_max_font = QSpinBox()
        self.spin_max_font.setRange(MIN_MANUAL_FONT_SIZE, 120)
        self.spin_max_font.setValue(max(self.config.min_font_size, self.config.max_font_size))
        self.spin_min_font.valueChanged.connect(self._on_min_font_changed)
        self.spin_max_font.valueChanged.connect(self._on_max_font_changed)
        font_hint = self._tr("최소와 최대를 같게 하면 지정 크기를 사용합니다. 공간이 부족하면 글자를 줄입니다.")
        self.spin_min_font.setToolTip(font_hint)
        self.spin_max_font.setToolTip(font_hint)
        font_row.addWidget(QLabel(self._tr("최소")))
        font_row.addWidget(self.spin_min_font)
        font_row.addWidget(QLabel(self._tr("최대")))
        font_row.addWidget(self.spin_max_font)

        self.chk_auto_font = QCheckBox(self._tr("원본 글자 크기에 자동 맞춤"))
        self.chk_auto_font.setChecked(self.config.auto_font_size)
        for spin in (self.spin_min_font, self.spin_max_font):
            spin.setDisabled(self.config.auto_font_size)
            self.chk_auto_font.toggled.connect(spin.setDisabled)
        self.chk_auto_font.toggled.connect(self._on_live_setting_changed)
        self.chk_ellipsize_long_text = QCheckBox(self._tr('텍스트 길어질 시 "…" 처리'))
        self.chk_ellipsize_long_text.setChecked(self.config.ellipsize_long_text)
        self.chk_ellipsize_long_text.setToolTip(self._tr("… 설정과 관계없이 Alt+4로 잘린 번역을 한 칸씩 읽습니다. 다시 누르면 다음 쪽, 다음 칸, 닫기 순으로 진행합니다."))
        self.chk_ellipsize_long_text.toggled.connect(self._on_ellipsize_changed)

        self.chk_show_overlay = QCheckBox(self._tr("번역 오버레이 표시 (끄면 기본적으로 일시정지)"))
        self.chk_show_overlay.setChecked(self.config.show_overlay)
        self.chk_show_overlay.toggled.connect(self._on_toggle_overlay)


        opt_form.addRow(self._tr("캡처 주기:"), self.spin_interval)
        opt_form.addRow(self._tr("스크롤 멈춤 대기:"), self.spin_debounce)
        opt_form.addRow(self._tr("화면 변화 감지 임계값:"), self.spin_diff)
        self.chk_fast_text_overlay = QCheckBox(self._tr("빠른 텍스트 · 배경색으로 덮기"))
        self.chk_fast_text_overlay.setChecked(self.config.fast_text_overlay)
        opt_form.addRow(self._tr("표시 방식"), self.chk_fast_text_overlay)
        self.chk_fast_general_ocr = QCheckBox(self._tr("일반 화면 OCR 가속"))
        self.chk_fast_general_ocr.setChecked(self.config.fast_general_ocr)
        self.chk_fast_general_ocr.setToolTip(self._tr("일반 화면의 글자 감지 해상도를 낮춥니다. 작은 글자가 누락될 수 있습니다."))
        opt_form.addRow(self._tr("인식 속도"), self.chk_fast_general_ocr)
        opt_form.addRow(self._tr("번역 글꼴"), font_choice)
        opt_form.addRow(self._tr("번역 글자 크기:"), self.chk_auto_font)
        opt_form.addRow(self._tr("수동 크기 범위 (px)"), font_row)
        opt_form.addRow(self.chk_ellipsize_long_text)
        self.chk_force_horizontal = QCheckBox(self._tr("번역문 가로쓰기 강제"))
        self.chk_force_horizontal.setChecked(self.config.force_horizontal_translation)
        self.chk_force_horizontal.toggled.connect(self._on_live_setting_changed)
        opt_form.addRow(self.chk_force_horizontal)
        self.combo_vertical_direction = QComboBox()
        self.combo_vertical_direction.addItem(self._tr("좌 → 우 / LTR"), False)
        self.combo_vertical_direction.addItem(self._tr("우 → 좌 / RTL"), True)
        self.combo_vertical_direction.setCurrentIndex(int(self.config.vertical_rtl))
        self.combo_vertical_direction.currentIndexChanged.connect(self._on_live_setting_changed)
        opt_form.addRow(self._tr("세로쓰기 방향"), self.combo_vertical_direction)
        self.spin_horizontal_expand = QDoubleSpinBox()
        self.spin_horizontal_expand.setRange(1.0, 2.5)
        self.spin_horizontal_expand.setDecimals(1)
        self.spin_horizontal_expand.setSingleStep(0.1)
        self.spin_horizontal_expand.setSuffix("×")
        self.spin_horizontal_expand.setValue(self.config.horizontal_expand_ratio)
        self.chk_horizontal_auto = QCheckBox(self._tr("자동 맞춤 (주변 영역 고려)"))
        self.chk_horizontal_auto.setChecked(self.config.horizontal_expand_auto)
        self.combo_horizontal_align = QComboBox()
        for label, value in (("왼쪽", "left"), ("가운데", "center"), ("오른쪽", "right")):
            self.combo_horizontal_align.addItem(self._tr(label), value)
        self.combo_horizontal_align.setCurrentIndex(max(0, self.combo_horizontal_align.findData(self.config.horizontal_text_alignment)))
        expand_controls = QWidget()
        expand_row = QHBoxLayout(expand_controls)
        expand_row.setContentsMargins(0, 0, 0, 0)
        expand_row.addWidget(self.spin_horizontal_expand)
        expand_row.addWidget(self.chk_horizontal_auto, 1)
        opt_form.addRow(self._tr("가로쓰기 최대 확장"), expand_controls)
        opt_form.addRow(self._tr("가로쓰기 정렬"), self.combo_horizontal_align)
        for control in (self.spin_horizontal_expand, self.chk_horizontal_auto, self.combo_horizontal_align):
            control.setEnabled(self.config.force_horizontal_translation)
            self.chk_force_horizontal.toggled.connect(control.setEnabled)
        self.spin_horizontal_expand.valueChanged.connect(self._on_live_setting_changed)
        self.chk_horizontal_auto.toggled.connect(self._on_live_setting_changed)
        self.combo_horizontal_align.currentIndexChanged.connect(self._on_live_setting_changed)
        self.chk_preserve_color = QCheckBox(self._tr("원본 글자 색상 유지"))
        self.chk_preserve_color.setChecked(self.config.preserve_source_color)
        self.chk_preserve_color.toggled.connect(self._on_live_setting_changed)
        opt_form.addRow(self.chk_preserve_color)
        color_controls = QWidget()
        color_row = QHBoxLayout(color_controls)
        color_row.setContentsMargins(0, 0, 0, 0)
        self.btn_text_color = QPushButton()
        self.btn_text_color_reset = QPushButton(self._tr("자동으로 되돌리기"))
        self.btn_text_color.clicked.connect(self._select_text_color)
        self.btn_text_color_reset.clicked.connect(lambda: self._set_text_color(""))
        color_row.addWidget(self.btn_text_color, 1)
        color_row.addWidget(self.btn_text_color_reset)
        opt_form.addRow(self._tr("번역 글자 색상"), color_controls)
        self._update_text_color()
        opt_form.addRow(self.chk_show_overlay)
        self.chk_background_translation = QCheckBox(self._tr("오버레이 숨김 상태에서도 번역 계속"))
        self.chk_background_translation.setChecked(self.config.background_translation)
        self.chk_background_translation.toggled.connect(self._on_background_translation_changed)
        opt_form.addRow(self.chk_background_translation)
        self.chk_capture_save = QCheckBox(self._tr("캡처 시 즉시 저장"))
        self.chk_capture_save.setChecked(self.config.capture_save_enabled)
        self.chk_capture_save.clicked.connect(self._toggle_capture_save)
        opt_form.addRow(self.chk_capture_save)
        self.capture_controls = QWidget()
        folder_row = QHBoxLayout(self.capture_controls)
        folder_row.setContentsMargins(0, 0, 0, 0)
        self.capture_folder = QLineEdit(self.config.capture_save_folder)
        self.capture_folder.setReadOnly(True)
        self.capture_folder.setPlaceholderText(self._tr("저장 폴더 미지정"))
        folder_row.addWidget(self.capture_folder, 1)
        change = QPushButton(self._tr("폴더 바꾸기…"))
        change.clicked.connect(self._change_capture_folder)
        folder_row.addWidget(change)
        opt_form.addRow(self.capture_controls)
        self.opt_form = opt_form
        self.opt_group = opt_group
        right_layout.addWidget(opt_group)

    def _build_monitor_controls(self, right_layout: QVBoxLayout) -> None:
        # 4. Action buttons
        btn_row = QHBoxLayout()
        self.btn_start = QPushButton(self._tr("▶ 감시 시작 (F9)"))
        self.btn_start.clicked.connect(self._toggle_monitoring)
        self.btn_refresh_now = QPushButton(self._tr("🔄 즉시 재번역 (F10)"))
        self.btn_refresh_now.setEnabled(False)
        self.btn_refresh_now.clicked.connect(self._force_refresh)

        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_refresh_now)
        right_layout.addLayout(btn_row)

        self.lbl_status = QLabel()
        self.lbl_status.setWordWrap(True)
        right_layout.addWidget(self.lbl_status)
        result_row = QHBoxLayout()
        self.lbl_capture_result = QLabel()
        self.lbl_capture_result.setWordWrap(True)
        self.btn_capture_open = QPushButton(self._tr("폴더 열기"))
        self.btn_capture_open.hide()
        self.btn_capture_open.clicked.connect(self._open_capture_folder)
        result_row.addWidget(self.lbl_capture_result, 1)
        result_row.addWidget(self.btn_capture_open)
        right_layout.addLayout(result_row)

        # 5. Live translation preview log
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setPlaceholderText(self._tr("번역된 대사와 처리 시간이 여기에 표시됩니다..."))
        copy_row = QHBoxLayout()
        self.btn_copy_translation = QPushButton(self._tr("번역문 복사"))
        self.btn_copy_translation.clicked.connect(self._copy_latest_translation)
        self.btn_copy_source = QPushButton(self._tr("OCR 원문 복사"))
        self.btn_copy_source.clicked.connect(self._copy_latest_source)
        copy_row.addWidget(self.btn_copy_translation)
        copy_row.addWidget(self.btn_copy_source)
        self.btn_copy_image = QPushButton(self._tr("번역 이미지 복사"))
        self.btn_copy_image.clicked.connect(lambda: self._copy_translated_image())
        copy_row.addWidget(self.btn_copy_image)
        right_layout.addLayout(copy_row)
        right_layout.addWidget(self.txt_log, 1)

    def _finish_ui(self, central: SettingsContent) -> None:
        scroll_area = SettingsScrollArea()
        scroll_area.horizontal_layout = self.config.horizontal_layout and self.config.advanced_mode
        scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(central)
        for combo in (self.combo_windows, self.combo_models, self.combo_embedded_model,
                      self.combo_source_lang, self.combo_detection_mode, self.combo_machine_compute, self.combo_ocr_profile):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
        for control_type in (QComboBox, QAbstractSpinBox, QLineEdit):
            for control in central.findChildren(control_type):
                control.installEventFilter(scroll_area)
        for combo in (self.combo_models, self.combo_embedded_model):
            combo.setToolTip(combo.currentText())
            combo.currentTextChanged.connect(combo.setToolTip)
        self.capture_folder.setToolTip(self.capture_folder.text())
        self.capture_folder.textChanged.connect(self.capture_folder.setToolTip)
        self.setCentralWidget(scroll_area)
        self.combo_source_lang.currentIndexChanged.connect(self._sync_j2k_availability)
        self.combo_target_lang.currentTextChanged.connect(self._sync_j2k_availability)
        self._sync_j2k_availability()
        self._on_mode_changed()
        self._populate_presets()
        self.combo_preset.activated.connect(self._apply_preset)

    def _available_client_size(self) -> QSize:
        screen = self.screen()
        if screen is None:
            return self.maximumSize()
        margins = self.windowHandle().frameMargins()
        return screen.availableGeometry().size() - QSize(
            margins.left() + margins.right(), margins.top() + margins.bottom(),
        )

    def _fit_layout_size(self, width: int, minimum_height: int = 0) -> QSize:
        area = self.centralWidget()
        available = self._available_client_size()
        width = min(width, available.width())
        area.set_layout_for_width(width)
        content = area.widget()
        height = max(minimum_height, content.minimumSizeHint().height(), content.heightForWidth(width))
        return QSize(width, min(height, available.height()))

    def _resize_for_horizontal_layout(self) -> None:
        preferred_width = self.centralWidget().horizontal_width()
        self.resize(self._fit_layout_size(max(self.width(), preferred_width)))

    def _window_layout_key(self) -> tuple[bool, bool]:
        return (self.config.advanced_mode,
                self.config.advanced_mode and self.config.horizontal_layout)

    def _remember_layout_size(self) -> None:
        if not self.isMaximized() and not self.isMinimized():
            self._mode_window_sizes[self._window_layout_key()] = QSize(self.size())

    def _fit_translation_fields(self) -> None:
        horizontal = self.centralWidget().horizontal_layout
        for controls, field in ((self.google_key_controls, self.edit_google_key),
                                (self.ollama_key_controls, self.edit_ollama_key)):
            controls.layout().setDirection(QBoxLayout.Direction.TopToBottom if horizontal
                                           else QBoxLayout.Direction.LeftToRight)
            hints = [field.placeholderText()]
            if field is self.edit_ollama_key:
                hints.extend(self._tr(key) for key in ("서버에서 요구할 때 입력", "Ollama Cloud에서 발급한 키",
                                                        "키 저장됨 · 변경할 때 새 키 입력"))
            width = max(field.fontMetrics().horizontalAdvance(t) for t in hints)
            field.setMinimumWidth(width + 24 if horizontal else 0)
        for combo in (self.combo_detection_mode, self.combo_source_lang):
            width = max(combo.fontMetrics().horizontalAdvance(combo.itemText(i)) for i in range(combo.count()))
            combo.setMinimumWidth(width + 48 if horizontal else 0)

    def _restore_layout_size(self) -> None:
        area = self.centralWidget()
        area.set_layout_for_width(self.width())
        content = area.widget()
        content.layout().invalidate()
        content.layout().activate()
        area.update_minimum_width()
        key = self._window_layout_key()
        target = self._mode_window_sizes.get(key)
        if target is None:
            width = area.horizontal_width() if key[1] else max(560, area.minimumWidth())
            target = self._fit_layout_size(width, 560 if key[0] else 420)
            self._mode_window_sizes[key] = QSize(target)
        if not self.isMaximized() and not self.isMinimized():
            self.resize(target.boundedTo(self._available_client_size()))

    def _on_horizontal_layout_changed(self, enabled: bool) -> None:
        self._remember_layout_size()
        self.config.horizontal_layout = enabled
        self.config.save()
        self.centralWidget().horizontal_layout = enabled and self.config.advanced_mode
        self._fit_translation_fields()
        self._restore_layout_size()

    def _apply_ui_mode(self):
        advanced = self.config.advanced_mode
        self.btn_advanced.setText(self._tr("기본 모드") if advanced else self._tr("고급 모드"))
        self.opt_group.setTitle(self._tr("3. 감시 · LaMa 지우기 · 오버레이 옵션") if advanced else self._tr("3. 오버레이"))
        for widget in (self.btn_horizontal_layout, self.chk_region_outline,
                       self.btn_pick_model, self.btn_save_preset, self.btn_delete_preset):
            widget.setVisible(advanced)
        self.language_form.setRowVisible(self.combo_ui_language, advanced)
        self.language_form.setRowVisible(self.lbl_ui_language_note, False)
        for field in (self.combo_detection_mode, self.combo_ocr_compute, self.combo_ocr_profile):
            self.llm_form.setRowVisible(field, advanced)
        basic = (self.chk_show_overlay, self.chk_capture_save, self.capture_controls)
        for row in range(self.opt_form.rowCount()):
            item = self.opt_form.itemAt(row, QFormLayout.ItemRole.FieldRole) or self.opt_form.itemAt(row, QFormLayout.ItemRole.SpanningRole)
            self.opt_form.setRowVisible(row, advanced or (item is not None and item.widget() in basic))
        self.txt_log.setVisible(advanced)
        self._sync_translation_backend()
        area = self.centralWidget()
        area.horizontal_layout = advanced and self.config.horizontal_layout
        self._fit_translation_fields()
        area.set_layout_for_width(self.width())
        area.widget().layout().activate()
        area.update_minimum_width()

    def _toggle_advanced(self, enabled):
        self._remember_layout_size()
        self.config.advanced_mode = enabled
        self._apply_ui_mode()
        self.config.save()
        self._restore_layout_size()

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #16181d; color: #e6e9ef; font-family: 'Malgun Gothic'; font-size: 12px; }
            QGroupBox { border: 1px solid #2c313c; border-radius: 6px; margin-top: 10px; padding-top: 10px; font-weight: bold; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #8ab4f8; }
            QComboBox,
    QCompleter, QLineEdit, QSpinBox, QDoubleSpinBox, QTextEdit {
                background-color: #1f232b; border: 1px solid #353b48; border-radius: 4px; padding: 5px; color: #e6e9ef;
            }
            QPushButton {
                background-color: #2b3240; border: 1px solid #3f485c; border-radius: 5px; padding: 7px 12px; font-weight: bold;
            }
            QPushButton:hover { background-color: #364052; }
            QPushButton:checked { background-color: #254466; border-color: #79b8ff; }
            QPushButton:disabled { background-color: #1b1e25; color: #6c7382; }
            QRadioButton#watchModeRadio {
                border: 1px solid #3f485c; border-radius: 5px; padding: 7px 10px;
                spacing: 8px; background-color: #20242c;
            }
            QRadioButton#watchModeRadio:checked {
                background-color: #254466; border: 1px solid #79b8ff; color: #e6f0ff; font-weight: bold;
            }
            QRadioButton#watchModeRadio::indicator {
                width: 12px; height: 12px; border: 2px solid #737e90;
                border-radius: 8px; background-color: #16181d;
            }
            QRadioButton#watchModeRadio::indicator:checked {
                border-color: #b7d8ff; background-color: #79b8ff;
            }
            QRadioButton#watchModeRadio:disabled { color: #8b96a5; }

            """
        )
