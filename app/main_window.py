from __future__ import annotations

import time
import sys
import hashlib
import shutil
import subprocess
import tempfile
import ssl
import truststore

import os
import sqlite3
import json
import ctypes
from ctypes import wintypes
from urllib.parse import urlsplit
from pathlib import Path

import httpx
from PIL import ImageFont

from PySide6.QtCore import QCoreApplication, QEvent, QSize, QSignalBlocker, QThread, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QAbstractButton,
    QBoxLayout,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QColorDialog,
    QCompleter,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QInputDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QSystemTrayIcon,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.capture import Rect, WindowInfo, is_foreground_window, list_capturable_windows
from app.language_names import target_language_names
from app.localization import localize, retranslate_ui_text
from app.config import (
    DETECTION_MODES,
    SOURCE_LANGUAGES,
    TARGET_LANGUAGES,
    AppConfig,
)
from app.local_hardware import hardware_profile
from app.google_translation import MAX_MONTHLY_CHARACTERS, monthly_usage
from app.machine_translation import MODEL_NAME as MACHINE_MODEL_NAME, download_machine_model, language_pair
from app.machine_translation import model_ready as machine_model_ready
from app.embedded_engine import ENGINE_DIR, MODEL_DIR, VULKAN_BINARY, download_model, model_available, model_manifest, model_path, use_vram_saver
from app.overlay import RegionOutlineWindow, RegionSelectorOverlay, TranslationOverlayWindow
from app.pipeline import PipelineResult
from pywintypes import error as WindowsCredentialError

from app.ollama_connection import load_google_key, load_ollama_key, ollama_base_url, save_google_key, save_ollama_key
from app.translator import OllamaModelInfo, list_ollama_model_infos, verify_ollama_cloud_chat
from app.updates import APP_VERSION, LATEST_RELEASE_API, REPOSITORY, available_update, installed_release, incremental_asset
from app.worker import MonitorWorker

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
HOTKEY_TOGGLE_OVERLAY = 1
HOTKEY_TOGGLE_MONITORING = 2
HOTKEY_FORCE_REFRESH = 3
HOTKEY_SELECT_REGION = 4
HOTKEY_CLEAR_REGION = 5
HOTKEY_COPY_TRANSLATION = 6
HOTKEY_COPY_TRANSLATED_IMAGE = 7
HOTKEY_COPY_SOURCE = 8
HOTKEY_COPY_TRANSLATION_NUMPAD = 9
HOTKEY_COPY_SOURCE_NUMPAD = 10
HOTKEY_COPY_TRANSLATED_IMAGE_NUMPAD = 11
VK_ADD = 0x6B
VK_SUBTRACT = 0x6D
OLLAMA_CLOUD_URL = "https://ollama.com"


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
                digest = hashlib.sha256()
                received = 0
                with httpx.stream("GET", url, follow_redirects=True, timeout=30,
                                  verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)) as response:
                    response.raise_for_status()
                    for chunk in response.iter_bytes(1024 * 1024):
                        if self.isInterruptionRequested():
                            return
                        received += len(chunk)
                        if received > expected_size:
                            raise ValueError("Unexpected update size")
                        digest.update(chunk)
                        f.write(chunk)
                        self.progress.emit(received * 100 // expected_size)
            if received != expected_size or digest.hexdigest() != expected_hash:
                raise ValueError("Update checksum mismatch")
            self.archive = path
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if path is not None and self.archive is None:
                path.unlink(missing_ok=True)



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


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.config = AppConfig.load()
        self._ui_language = self.config.ui_language
        self._language_refresh_pending = False
        self._use_cloud = urlsplit(self.config.ollama_url).hostname == "ollama.com"
        if self.config.ollama_url and not self._use_cloud:
            self.config.local_ollama_url = self.config.ollama_url
        self._machine = self.config.machine_translation
        self._google = self.config.google_translation and not self._machine
        self._embedded = not (self._google or self._machine) and (self.config.embedded_local or not self.config.ollama_url)
        self._server_models = {self._use_cloud: self.config.model_name}
        self._model_download: ModelDownloadThread | None = None
        self._download_error = ""
        self._close_after_download = False
        self.overlay = TranslationOverlayWindow()
        self.overlay.set_click_through(True)
        self.region_outline = RegionOutlineWindow()

        self._windows: list[WindowInfo] = []
        self._selected_region: Rect | None = None
        self._selector: RegionSelectorOverlay | None = None
        self._worker: MonitorWorker | None = None
        self._worker_stopping = False
        self._close_after_monitoring = False
        self._watched_hwnd: int | None = None
        self._registered_hotkeys: set[int] = set()
        self._latest_translation = ""
        self._latest_source = ""
        self._exit_requested = False
        self._tray: QSystemTrayIcon | None = None
        self._foreground_timer = QTimer(self)
        self._foreground_timer.setInterval(100)
        self._foreground_timer.timeout.connect(self._hide_inactive_overlay)
        self._update_network = QNetworkAccessManager(self)
        self._update_reply = None
        self._update_job = None
        self._pending_update = None
        self._update_error = ""

        self.setWindowTitle(self._tr("실시간 다국어 화면 번역기"))
        self._initial_size_pending = True
        self._vertical_window_size = QSize(560, 720)
        self._mode_window_sizes: dict[tuple[bool, bool], QSize] = {}
        self.resize(560, 720)
        self._build_ui()
        self._configure_gpu_choices()
        self._apply_ui_mode()
        self._apply_dark_theme()
        self._refresh_windows()
        self._register_hotkeys()
        self._setup_tray()
        if getattr(sys, "frozen", False) and "--smoke-test" not in sys.argv:
            QTimer.singleShot(1500, lambda: self._check_for_updates(manual=False))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._initial_size_pending:
            return
        self._initial_size_pending = False
        area = self.centralWidget()
        saved_horizontal = area.horizontal_layout
        area.horizontal_layout = False
        area.update_minimum_width()
        self._vertical_window_size = self._fit_layout_size(max(560, area.minimumWidth()), minimum_height=720 if self.config.advanced_mode else 420)
        self.resize(self._vertical_window_size)
        area.horizontal_layout = saved_horizontal
        if saved_horizontal:
            self._resize_for_horizontal_layout()
        self._mode_window_sizes[self._window_layout_key()] = QSize(self.size())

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
        self._restore_layout_size()

    def _setup_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self.chk_close_to_tray.setEnabled(False)
            return
        icon = self.windowIcon()
        if icon.isNull():
            icon = self.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon)
        self._tray = QSystemTrayIcon(icon, self)
        self._tray.setToolTip(self.windowTitle())
        menu = QMenu(self)
        menu.addAction(self._tr("열기"), self._restore_from_tray)
        menu.addAction(self._tr("종료"), self._quit_from_tray)
        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._on_tray_activated)
        self._tray.show()

    def _on_close_to_tray_changed(self, enabled: bool) -> None:
        self.config.close_to_tray = enabled
        self.config.save()

    def _restore_from_tray(self) -> None:
        if self.isMinimized():
            self.showNormal()
        else:
            self.show()
        self.raise_()
        self.activateWindow()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._restore_from_tray()

    def _quit_from_tray(self) -> None:
        self._exit_requested = True
        self.close()

    def _tr(self, text: str) -> str:
        return localize(self._ui_language, text)

    def _check_for_updates(self, checked=False, *, manual=True) -> None:
        if self._update_reply is not None or self._update_job is not None:
            return
        request = QNetworkRequest(QUrl(LATEST_RELEASE_API))
        request.setRawHeader(b"Accept", b"application/vnd.github+json")
        request.setRawHeader(b"User-Agent", b"MangaScreenTranslator")
        request.setTransferTimeout(10000)
        self.btn_check_update.setEnabled(False)
        self.btn_check_update.setText(self._tr("업데이트 확인 중…"))
        reply = self._update_network.get(request)
        self._update_reply = reply
        reply.finished.connect(lambda: self._show_update_result(reply, manual))

    def _show_update_result(self, reply: QNetworkReply, manual: bool=True) -> None:
        self._update_reply = None
        self.btn_check_update.setEnabled(True)
        self.btn_check_update.setText(self._tr("업데이트 확인"))
        try:
            if reply.error() != QNetworkReply.NetworkError.NoError:
                raise ValueError("Release request failed.")
            release = json.loads(bytes(reply.readAll()))
            update = available_update(release)
        except (ValueError, AttributeError, KeyError, TypeError):
            if manual:
                QMessageBox.warning(self, self._tr("업데이트 확인"), self._tr("업데이트 정보를 가져오지 못했습니다."))
            return
        finally:
            reply.deleteLater()
        if update is None:
            self.lbl_update_available.hide()
            if manual:
                QMessageBox.information(self, self._tr("업데이트 확인"), self._tr("최신 버전을 사용 중입니다."))
            return
        tag, downloads = update
        self.lbl_update_available.setText(self._tr("업데이트 있음: {version}").format(version=tag))
        self.lbl_update_available.show()
        if not manual:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self._tr("업데이트 확인"))
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(self._tr("새 버전 {version}을 다운로드할 수 있습니다.").format(version=tag)))
        installed = installed_release()
        incremental = incremental_asset(release, tag, installed[1]) if installed else None
        if incremental:
            button = QPushButton(self._tr("변경 파일만 업데이트") + f" ({incremental[2] / 1e6:.1f} MB)")
            button.clicked.connect(dialog.accept)
            layout.addWidget(button)
        buttons = [
            ("standard_setup", self._tr("Windows 기본판 설치 파일")),
            ("cuda_setup", self._tr("NVIDIA CUDA 설치 파일")),
            ("standard", self._tr("Windows 기본판 포터블 ZIP")),
            ("cuda1", self._tr("NVIDIA CUDA판 Part 1 다운로드")),
            ("cuda2", self._tr("NVIDIA CUDA판 Part 2 다운로드")),
        ]
        for key in sorted(downloads):
            if key.startswith("cuda_data_"):
                buttons.insert(2, (key, self._tr("CUDA 설치 데이터") + " " + key.rsplit("_",1)[1]))
        for key, title in buttons:
            if key in downloads:
                button = QPushButton(title)
                button.clicked.connect(lambda _checked=False, url=downloads[key]: QDesktopServices.openUrl(QUrl(url)))
                layout.addWidget(button)
        if "cuda_setup" in downloads:
            note = QLabel(self._tr("CUDA 설치 파일과 모든 데이터 파일을 같은 폴더에 받은 후 EXE를 실행하세요."))
            note.setWordWrap(True)
            layout.addWidget(note)
        if "cuda1" in downloads and "cuda2" in downloads:
            layout.addWidget(QLabel(self._tr("CUDA판은 두 파일을 받아 같은 폴더에 압축을 푸세요.")))
        release_page = QPushButton(self._tr("릴리스 페이지 열기"))
        release_page.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(f"https://github.com/{REPOSITORY}/releases/tag/{tag}"))
        )
        layout.addWidget(release_page)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        dialog.deleteLater()
        if accepted and incremental and installed:
            if QMessageBox.question(self, self._tr("업데이트 확인"),
                    self._tr("업데이트 다운로드 후 프로그램을 종료하고 새 버전으로 다시 실행할까요?")) == QMessageBox.StandardButton.Yes:
                self._download_incremental(installed[0], tag, incremental)

    def _download_incremental(self, root, tag, asset) -> None:
        self._update_error = ""
        job = UpdateDownloadThread(asset, self)
        self._update_job = job
        self.btn_check_update.setEnabled(False)
        job.progress.connect(lambda percent: self.btn_check_update.setText(f"{percent}%"))
        job.failed.connect(lambda message: setattr(self, "_update_error", message))
        job.finished.connect(lambda: self._incremental_finished(root, tag, asset, job))
        job.start()

    def _incremental_finished(self, root, tag, asset, job) -> None:
        self._update_job = None
        self.btn_check_update.setEnabled(True)
        self.btn_check_update.setText(self._tr("업데이트 확인"))
        archive = job.archive
        job.deleteLater()
        if archive is None:
            if self._update_error:
                QMessageBox.warning(self, self._tr("업데이트 확인"), self._update_error)
            return
        try:
            temporary = Path(tempfile.mkdtemp(prefix="mst-updater-"))
            helper = temporary / "MangaScreenTranslatorUpdater.exe"
            shutil.copy2(root / helper.name, helper)
            self._pending_update = (helper, root, archive, asset[1], tag)
        except OSError as exc:
            archive.unlink(missing_ok=True)
            QMessageBox.warning(self, self._tr("업데이트 확인"), str(exc))
            return
        self._exit_requested = True
        self.close()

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
            for field in central.findChildren(QLineEdit):
                field.setPlaceholderText(tr(field.placeholderText()))
            self.txt_log.setPlaceholderText(tr(self.txt_log.placeholderText()))
            for widget in central.findChildren(QWidget):
                if widget.toolTip():
                    widget.setToolTip(tr(widget.toolTip(), widget is self.lbl_status))
            self.lbl_version.setText(self._version_text())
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
        version = self._tr("현재 버전 {version}").format(version=f"v{APP_VERSION}")
        if not getattr(sys, "frozen", False):
            version += " · " + self._tr("로컬 테스트")
        return version

    def _build_ui(self) -> None:
        central = SettingsContent()
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 9, 12, 9)
        root.setSpacing(10)
        central.header = QWidget()
        header_layout = QVBoxLayout(central.header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        root.addWidget(central.header)
        update_row = QHBoxLayout()
        self.lbl_version = QLabel(self._version_text())
        update_row.addWidget(self.lbl_version)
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

        # 2. Local Ollama AI settings
        llm_group = QGroupBox(self._tr("2. 번역 엔진"))
        llm_form = QFormLayout(llm_group)
        llm_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        llm_form.setVerticalSpacing(4)

        self.combo_ollama_mode = QComboBox()
        self.combo_ollama_mode.addItem(self._tr("내장 로컬 엔진"), "embedded")
        self.combo_ollama_mode.addItem(self._tr("로컬 Ollama"), False)
        self.combo_ollama_mode.addItem("Google Cloud Translation", "google")
        self.combo_ollama_mode.addItem(self._tr("저사양 모드 (M2M100)"), "machine")
        backend = "machine" if self._machine else "google" if self._google else "embedded" if self._embedded else False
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
        self.combo_detection_mode.currentTextChanged.connect(self._on_live_setting_changed)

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
        self.spin_min_font.setRange(1, 120)
        self.spin_min_font.setValue(self.config.min_font_size)
        self.spin_max_font = QSpinBox()
        self.spin_max_font.setRange(1, 120)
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
        self.chk_font_overflow = QCheckBox(self._tr("말풍선 영역 밖 글자 허용"))
        self.chk_font_overflow.setChecked(self.config.allow_font_overflow)
        self.chk_font_overflow.toggled.connect(self._on_live_setting_changed)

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
        opt_form.addRow(self.chk_font_overflow)
        self.chk_force_horizontal = QCheckBox(self._tr("번역문 가로쓰기 강제"))
        self.chk_force_horizontal.setChecked(self.config.force_horizontal_translation)
        self.chk_force_horizontal.toggled.connect(self._on_live_setting_changed)
        opt_form.addRow(self.chk_force_horizontal)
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
        self.opt_form = opt_form
        self.opt_group = opt_group
        right_layout.addWidget(opt_group)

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
        self.btn_copy_image.clicked.connect(self._copy_translated_image)
        copy_row.addWidget(self.btn_copy_image)
        right_layout.addLayout(copy_row)
        right_layout.addWidget(self.txt_log, 1)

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
        self.setCentralWidget(scroll_area)
        self._on_mode_changed()
        self._populate_presets()
        self.combo_preset.activated.connect(self._apply_preset)

    def _builtin_presets(self):
        base = dict(ocr_compute="auto", ocr_profile="new", embedded_compute="auto", embedded_memory_mode="auto",
                    machine_compute="auto", fast_text_overlay=False, fast_general_ocr=False,
                    auto_font_size=True, allow_font_overflow=False, preserve_source_color=True,
                    capture_interval_ms=150, debounce_ms=100, diff_threshold=2.2,
                    min_font_size=12, max_font_size=40, background_translation=False,
                    show_region_outline=True, overlay_font_path="", custom_text_color="", horizontal_expand_ratio=2.5,
                    horizontal_expand_auto=True, horizontal_text_alignment="center")
        return {
            "jp_vertical": (self._tr("일본어 만화 (세로 번역)"), dict(base, source_language=SOURCE_LANGUAGES[1], detection_mode=DETECTION_MODES[0], force_horizontal_translation=False)),
            "jp_horizontal": (self._tr("일본어 만화 (가로 번역)"), dict(base, source_language=SOURCE_LANGUAGES[1], detection_mode=DETECTION_MODES[0], force_horizontal_translation=True)),
            "multilingual": (self._tr("다국어 만화·웹툰"), dict(base, source_language=SOURCE_LANGUAGES[0], detection_mode=DETECTION_MODES[0], force_horizontal_translation=False)),
            "document": (self._tr("문서 번역"), dict(base, source_language=SOURCE_LANGUAGES[0], detection_mode=DETECTION_MODES[2], force_horizontal_translation=True)),
            "low_spec": (self._tr("저사양 모드"), dict(base, source_language=SOURCE_LANGUAGES[0], detection_mode=DETECTION_MODES[2], force_horizontal_translation=True, ocr_compute="cpu", ocr_profile="legacy", embedded_compute="cpu", machine_compute="cpu", fast_text_overlay=True, fast_general_ocr=True)),
        }

    def _preset_controls(self):
        return {
            "source_language": self.combo_source_lang, "detection_mode": self.combo_detection_mode,
            "ocr_compute": self.combo_ocr_compute, "ocr_profile": self.combo_ocr_profile,
            "embedded_compute": self.combo_embedded_compute, "embedded_memory_mode": self.combo_memory_mode, "machine_compute": self.combo_machine_compute,
            "fast_text_overlay": self.chk_fast_text_overlay, "fast_general_ocr": self.chk_fast_general_ocr,
            "auto_font_size": self.chk_auto_font, "allow_font_overflow": self.chk_font_overflow,
            "preserve_source_color": self.chk_preserve_color, "force_horizontal_translation": self.chk_force_horizontal,
            "horizontal_expand_ratio": self.spin_horizontal_expand, "horizontal_expand_auto": self.chk_horizontal_auto,
            "horizontal_text_alignment": self.combo_horizontal_align,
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
        if QMessageBox.question(self, self._tr("프리셋 삭제"), key[5:]) != QMessageBox.StandardButton.Yes:
            return
        self.config.user_presets.pop(key[5:], None)
        self.config.selected_preset = ""
        self._populate_presets()
        self.config.save()

    def _configure_gpu_choices(self, warn=False):
        if not hasattr(self, "_gpu_capabilities"):
            from app.ocr_upgrade import directml_device_id
            from app.machine_translation import _cuda_runtime_available
            import torch
            try:
                machine_gpu = _cuda_runtime_available()
            except Exception:
                machine_gpu = False
            self._gpu_capabilities = (
                hardware_profile(VULKAN_BINARY).gpu is not None,
                machine_gpu, torch.cuda.is_available() or directml_device_id() is not None,
            )
        changed = False
        for combo, supported, relevant in zip((self.combo_embedded_compute, self.combo_machine_compute, self.combo_ocr_compute), self._gpu_capabilities, (self._embedded, self._machine, True)):
            for index in range(combo.count()):
                if combo.itemData(index) != "cpu":
                    combo.model().item(index).setEnabled(supported)
            if not supported and combo.currentData() != "cpu":
                blocker = QSignalBlocker(combo)
                combo.setCurrentIndex(combo.findData("cpu"))
                del blocker
                changed = changed or relevant
        if changed and warn:
            QMessageBox.warning(self, self._tr("알림"), self._tr("지원되는 GPU가 감지되지 않았습니다. CPU 모드로 전환합니다."))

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
        for row in range(self.opt_form.rowCount()):
            item = self.opt_form.itemAt(row, QFormLayout.ItemRole.FieldRole) or self.opt_form.itemAt(row, QFormLayout.ItemRole.SpanningRole)
            self.opt_form.setRowVisible(row, advanced or (item is not None and item.widget() is self.chk_show_overlay))
        self.txt_log.setVisible(advanced)
        self._sync_translation_backend()
        area = self.centralWidget()
        area.horizontal_layout = advanced and self.config.horizontal_layout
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

    def _on_language_or_mode_changed(self, source_lang: str) -> None:
        if self._tr("일본어") in source_lang:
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

    def _on_live_setting_changed(self, *_args) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.update_config(self._collect_config())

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
        rect = self._selected_region
        show_outline = (rect is not None and self.chk_watch_region.isChecked()
                        and self.chk_show_overlay.isChecked() and self._selector is None)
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
        if not (self._embedded or self._google or self._machine):
            self._server_models[self._use_cloud] = self._selected_model_name()
            if not self._use_cloud:
                self.config.local_ollama_url = self._ollama_url()
        selection = self.combo_ollama_mode.currentData()
        self._embedded = selection == "embedded"
        self._google = selection == "google"
        self._machine = selection == "machine"
        self._use_cloud = selection is True
        if not (self._embedded or self._google or self._machine):
            address = OLLAMA_CLOUD_URL if self._use_cloud else self.config.local_ollama_url
            self.edit_ollama_url.setReadOnly(self._use_cloud)
            self.edit_ollama_url.setText(address)
            self._on_ollama_url_changed()
            default_model = "" if self._use_cloud else AppConfig().model_name
            self._set_ollama_models([], self._server_models.get(self._use_cloud, default_model))
            self.lbl_ollama_status.setText(self._tr("연결 안 됨 · 서버 주소를 입력하고 연결 및 모델 확인을 누르세요."))
        self._sync_translation_backend()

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
        for field in (self.edit_ollama_url, self.ollama_key_controls, self.ollama_model_controls):
            self.llm_form.setRowVisible(field, not (self._embedded or self._google or self._machine))
        for field in (self.embedded_model_controls, self.embedded_folder_controls,
                      self.combo_embedded_compute, self.combo_memory_mode, self.lbl_hardware):
            self.llm_form.setRowVisible(field, self._embedded and (field is self.embedded_model_controls or self.config.advanced_mode))
        for field in (self.google_key_controls, self.lbl_google_links, self.spin_google_limit,
                      self.lbl_google_usage, self.lbl_google_note):
            self.llm_form.setRowVisible(field, self._google)
        self.llm_form.setRowVisible(self.lbl_ollama_status, not self._google)
        if self._google:
            self.lbl_ollama_status.clear()
            self._refresh_google_usage()
            self._google_usage_timer.start()
        else:
            self._google_usage_timer.stop()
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
        profile = hardware_profile(VULKAN_BINARY)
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
        button = self.btn_download_machine_model if self._machine else self.btn_download_model
        if self._model_download is not None:
            self._model_download.requestInterruption()
            button.setEnabled(False)
            self.lbl_ollama_status.setText(self._tr("다운로드를 취소하는 중…"))
            return
        selected = self._selected_embedded_model()
        if self._machine and machine_model_ready():
            return
        if not self._machine and (selected not in model_manifest() or model_available(selected)):
            return
        self._download_error = ""
        job = ModelDownloadThread(selected, self, machine=self._machine)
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
            self._model_download.deleteLater()
            self._model_download = None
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
            self._show_ollama_error(self._download_error)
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
                self._collect_config()
                self._on_live_setting_changed()
        except OSError:
            self._show_ollama_error(self._tr("연결 설정을 저장하지 못했습니다. 사용자 폴더의 쓰기 권한을 확인하세요."))
        finally:
            self.btn_refresh_models.setEnabled(True)

    def _show_ollama_error(self, message: str) -> None:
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
        self.lbl_ollama_status.clear()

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
            self._show_ollama_error(str(exc))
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

    def _open_region_selector(self) -> None:
        if not self.chk_watch_region.isChecked() or self._selector is not None:
            return
        self._selector = RegionSelectorOverlay()
        self._selector.region_selected.connect(self._on_region_selected)
        self._sync_region_outline()
        self._selector.show()
        self._selector.raise_()
        self._selector.activateWindow()

    def _on_region_selected(self, rect: Rect | None) -> None:
        if self._selector is not None:
            self._selector.close()
            self._selector.deleteLater()
            self._selector = None
        if rect is None:
            self._sync_region_outline()
            return
        self._selected_region = rect
        self.btn_clear_region.setEnabled(True)
        self.chk_watch_region.setChecked(True)
        if self._worker is not None and self._worker.isRunning():
            self._watched_hwnd = None
            self._foreground_timer.stop()
            self.overlay.clear_patch()
            self._worker.configure_region(rect)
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
        self.overlay.clear_patch()
        self.overlay.hide()
        if self._worker is not None and self._worker.isRunning():
            self._worker.configure_region(None)
            self.lbl_status.setText(self._tr("새 감시 영역을 선택하세요."))

    def _collect_config(self) -> AppConfig:
        self.config.embedded_local = self._embedded
        self.config.google_translation = self._google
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
        if not (self._embedded or self._google or self._machine):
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
        self.config.allow_font_overflow = self.chk_font_overflow.isChecked()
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
        if self._embedded or self._google or self._machine:
            self.config.ollama_url = ""
        self.config.selected_preset = self.combo_preset.currentData() or ""
        self.config.save()
        return self.config

    def _start_monitoring(self) -> None:
        if self._machine:
            try:
                language_pair(self.combo_source_lang.currentData(), self._selected_target_language())
            except ValueError:
                self._show_ollama_error(self._tr("한국어와 영어·일본어·중국어 간체 중 하나를 원본·번역 언어로 선택하세요."))
                return
            if not machine_model_ready():
                self._show_ollama_error(self._tr("기계번역 모델 다운로드를 먼저 눌러 주세요."))
                return
        elif self._google:
            try:
                entered = self.edit_google_key.text().strip()
                if entered:
                    save_google_key(entered)
                    self.edit_google_key.clear()
                elif not load_google_key():
                    self._show_ollama_error(self._tr("Google API 키를 입력하세요."))
                    self.edit_google_key.setFocus()
                    return
            except WindowsCredentialError:
                self._show_ollama_error(self._tr("Windows 자격 증명에 API 키를 저장하거나 읽지 못했습니다."))
                return
        elif self._embedded:
            if not (ENGINE_DIR / "llama-server.exe").is_file():
                self._show_ollama_error(self._tr("내장 번역 엔진을 찾을 수 없습니다. 배포 ZIP 전체를 풀어 주세요."))
                return
            if not model_available(self._selected_embedded_model()):
                self._show_ollama_error(self._tr("준비된 모델을 선택하거나 모델 다운로드를 눌러 주세요."))
                return
        else:
            if not self._validate_local_ollama():

                self.edit_ollama_url.setFocus()
                return
            if self.edit_ollama_key.text().strip() and not self._refresh_models():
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
        self.btn_refresh_now.setEnabled(cfg.show_overlay or cfg.background_translation)
        if not cfg.show_overlay:
            self.lbl_status.setText(self._tr("오버레이 꺼짐 · 번역 대기 중"))
        if cfg.show_overlay and self._target_is_active():
            self.overlay.show()

    def _stop_monitoring(self) -> None:
        if self._worker is None or self._worker_stopping:
            return
        self._worker_stopping = True
        self.btn_start.setEnabled(False)
        self.btn_refresh_now.setEnabled(False)
        self.lbl_status.setText(self._tr("감시 중지 중…"))
        self.overlay.clear_patch()
        self.overlay.hide()
        self._worker.stop()

    def _monitoring_finished(self) -> None:
        if self.sender() is not self._worker:
            return
        self._worker = None
        self._worker_stopping = False
        self._watched_hwnd = None
        self._foreground_timer.stop()
        self.overlay.clear_patch()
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
        self.btn_refresh_now.setEnabled(False)
        self.lbl_status.setText(self._tr("중지됨"))
        if self._close_after_monitoring:
            self.close()

    def _toggle_monitoring(self) -> None:
        if not self.btn_start.isEnabled():
            return
        if self._worker is None:
            self._start_monitoring()
        else:
            self._stop_monitoring()

    def _force_refresh(self) -> None:
        if self._worker is not None and not self._worker_stopping and (self.chk_show_overlay.isChecked() or self.chk_background_translation.isChecked()):
            self._worker.update_config(self._collect_config())
            self._worker.request_refresh()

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
        self._sync_region_outline()
        background = self.config.background_translation
        if not background:
            self.overlay.clear_patch()
        if checked and self._target_is_active():
            self.overlay.show()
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

    def _on_frame_translated(self, rect: Rect, result: PipelineResult, cancelled=None, source_frame=None) -> None:
        sender = self.sender()
        if (sender is not None and sender is not self._worker) or not self._target_is_active(rect):
            return
        if (not self.chk_show_overlay.isChecked() and not self.config.background_translation) or (cancelled is not None and cancelled.is_set()):
            return
        display_started = time.perf_counter()
        if result.text_overlay:
            self.overlay.set_text(
                rect, result.blocks, auto=self.config.auto_font_size,
                minimum=self.config.min_font_size, maximum=self.config.max_font_size,
                font_path=self.config.overlay_font_path,
                allow_overflow=self.config.allow_font_overflow,
                source_frame=source_frame,
            )
        elif result.patch is None:
            self.overlay.clear_patch()
        else:
            self.overlay.set_patch(rect, result.patch, source_frame=source_frame)
        if self.chk_show_overlay.isChecked() and self._worker is not None and self._watched_hwnd is None and cancelled is not None:
            translated_frame = self.overlay.translated_frame()
            if translated_frame is not None:
                self._worker.set_overlay_reference(cancelled, translated_frame)
        if self.chk_show_overlay.isChecked():
            self.overlay.show()
        else:
            self.overlay.hide()

        display_ms = (time.perf_counter() - display_started) * 1000.0
        lines = []
        t = result.timings_ms
        model = MACHINE_MODEL_NAME if self._machine else "Google Cloud Translation" if self._google else (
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
            device = "CUDA" if t["ocr_manga_cuda"] else "DirectML" if t.get("ocr_hayai_directml") else "CPU"
            engine_label = "Hayai OCR" if t.get("ocr_hayai") else "Manga OCR"
            ocr_timing += f" ({engine_label} · {device})"
        if "ocr_gpu_blocks" in t:
            ocr_timing += (
                ' (GPU ' + f"{t['ocr_gpu_blocks']:.0f}" + self._tr('개/') + f"{t['ocr_gpu']:.0f}" + 'ms, CPU ' + f"{t['ocr_cpu_blocks']:.0f}" + self._tr('개/') + f"{t['ocr_cpu']:.0f}" + 'ms)'
            )
        title = self._tr("[처리 시간 · ")
        compositing = self._tr("ms | 합성 ")
        display = self._tr("ms | 화면 갱신 요청 ")
        lines.append(
            f"{title}{model}] {ocr_timing} | AI {t.get('translate', 0):.0f}ms | "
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

    def _copy_translated_image(self) -> None:
        image = self.overlay.translated_image() if self.overlay.isVisible() and self._target_is_active() else None
        if image is None:
            self.lbl_status.setText(self._tr("복사할 번역 화면이 없습니다."))
            return
        QGuiApplication.clipboard().setImage(image)
        self.lbl_status.setText(self._tr("번역 화면을 클립보드에 복사했습니다."))

    def _register_hotkeys(self) -> None:
        user32 = ctypes.windll.user32
        hwnd = wintypes.HWND(int(self.winId()))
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
            overlay_key = self._tr("F8 (앱 창 활성화 시)")
        self.chk_show_overlay.setText(self._tr("번역 오버레이 표시 (끄면 기본적으로 일시정지)") + " · " + overlay_key)
        shortcuts = [overlay_key + self._tr("(오버레이 토글)")]
        for hk, vk, label in (
            (HOTKEY_TOGGLE_MONITORING, 0x78, self._tr("F9(감시 시작/중지)")),
            (HOTKEY_FORCE_REFRESH, 0x79, self._tr("F10(즉시 번역)")),
        ):
            if user32.RegisterHotKey(hwnd, hk, MOD_NOREPEAT, vk):
                self._registered_hotkeys.add(hk)
                shortcuts.append(label)
        unavailable = []
        for hk, vk, shortcut, label in (
            (HOTKEY_COPY_TRANSLATION, 0x31, "Alt+1", "Alt+1(번역문 복사)"),
            (HOTKEY_COPY_SOURCE, 0x32, "Alt+2", "Alt+2(OCR 원문 복사)"),
            (HOTKEY_COPY_TRANSLATION_NUMPAD, 0x61, "Alt+Num1", "Alt+Num1(번역문 복사)"),
            (HOTKEY_COPY_SOURCE_NUMPAD, 0x62, "Alt+Num2", "Alt+Num2(OCR 원문 복사)"),
            (HOTKEY_COPY_TRANSLATED_IMAGE, 0x33, "Alt+3", "Alt+3(번역 화면 복사)"),
            (HOTKEY_COPY_TRANSLATED_IMAGE_NUMPAD, 0x63, "Alt+Num3", "Alt+Num3(번역 화면 복사)"),
        ):
            if user32.RegisterHotKey(hwnd, hk, MOD_ALT | MOD_NOREPEAT, vk):
                self._registered_hotkeys.add(hk)
                shortcuts.append(self._tr(label))
            else:
                unavailable.append(self._tr("단축키 {shortcut}을 등록할 수 없습니다.").format(shortcut=shortcut))
        for button, label, keys in (
            (self.btn_copy_translation, "번역문 복사", ((HOTKEY_COPY_TRANSLATION, "Alt+1"), (HOTKEY_COPY_TRANSLATION_NUMPAD, "Alt+Num1"))),
            (self.btn_copy_source, "OCR 원문 복사", ((HOTKEY_COPY_SOURCE, "Alt+2"), (HOTKEY_COPY_SOURCE_NUMPAD, "Alt+Num2"))),
        ):
            registered = [key for identifier, key in keys if identifier in self._registered_hotkeys]
            button.setText(self._tr(label) + (f" ({registered[0]})" if registered else ""))
            button.setToolTip(" / ".join(registered) if registered else self._tr("단축키를 등록할 수 없어 버튼으로 복사하세요."))
        self.lbl_status.setToolTip("\n".join(unavailable))
        self.lbl_status.setText(self._tr("대기 중 · 단축키 ") + " / ".join(shortcuts))

    def _sync_region_hotkeys(self) -> None:
        user32 = ctypes.windll.user32
        hwnd = wintypes.HWND(int(self.winId()))
        for hotkey, vk, button, label, shortcut in (
            (HOTKEY_SELECT_REGION, VK_ADD, self.btn_select_region, "영역 드래그 선택", "Alt+Num+"),
            (HOTKEY_CLEAR_REGION, VK_SUBTRACT, self.btn_clear_region, "영역 해제", "Alt+Num−"),
        ):
            enabled = self.chk_watch_region.isChecked()
            if enabled and hotkey not in self._registered_hotkeys:
                if user32.RegisterHotKey(hwnd, hotkey, MOD_ALT | MOD_NOREPEAT, vk):
                    self._registered_hotkeys.add(hotkey)
            elif not enabled and hotkey in self._registered_hotkeys:
                user32.UnregisterHotKey(hwnd, hotkey)
                self._registered_hotkeys.discard(hotkey)
            registered = hotkey in self._registered_hotkeys
            button.setText(self._tr(label) + (f" ({shortcut})" if registered else ""))
            button.setToolTip(
                self._tr("단축키 {shortcut}을 등록할 수 없습니다.").format(shortcut=shortcut)
                if enabled and not registered else ""
            )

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
                elif msg.wParam == HOTKEY_TOGGLE_MONITORING:
                    self._toggle_monitoring()
                elif msg.wParam == HOTKEY_FORCE_REFRESH:
                    self._force_refresh()
                elif msg.wParam == HOTKEY_SELECT_REGION:
                    if self.chk_watch_region.isChecked() and HOTKEY_SELECT_REGION in self._registered_hotkeys:
                        self._open_region_selector()
                elif msg.wParam == HOTKEY_CLEAR_REGION:
                    if self.chk_watch_region.isChecked() and HOTKEY_CLEAR_REGION in self._registered_hotkeys:
                        self._clear_region()
                elif msg.wParam in (HOTKEY_COPY_TRANSLATION, HOTKEY_COPY_TRANSLATION_NUMPAD):
                    if msg.wParam in self._registered_hotkeys:
                        self._copy_latest_translation()
                elif msg.wParam in (HOTKEY_COPY_SOURCE, HOTKEY_COPY_SOURCE_NUMPAD):
                    if msg.wParam in self._registered_hotkeys:
                        self._copy_latest_source()
                elif msg.wParam in (HOTKEY_COPY_TRANSLATED_IMAGE, HOTKEY_COPY_TRANSLATED_IMAGE_NUMPAD):
                    if msg.wParam in self._registered_hotkeys:
                        self._copy_translated_image()
                else:
                    return super().nativeEvent(eventType, message)
                return True, 0
        return super().nativeEvent(eventType, message)

    def closeEvent(self, event) -> None:
        if not self._exit_requested and self.config.close_to_tray and self._tray is not None:
            self._collect_config()
            self.hide()
            event.ignore()
            return
        if self._update_job is not None and self._update_job.isRunning():
            self._update_job.requestInterruption()
            event.ignore()
            return
        self._exit_requested = True
        if self._model_download is not None:
            self._close_after_download = True
            self._model_download.requestInterruption()
            event.ignore()
            return
        if self._worker is not None:
            self._close_after_monitoring = True
            self._stop_monitoring()
            event.ignore()
            return
        if self._pending_update is not None:
            helper, root, archive, digest, tag = self._pending_update
            try:
                env = os.environ.copy()
                env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
                subprocess.Popen([str(helper), "--root", str(root), "--archive", str(archive),
                                  "--sha256", digest, "--target", tag, "--pid", str(os.getpid())],
                                 cwd=helper.parent, env=env,
                                 creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
            except OSError as exc:
                self._pending_update = None
                self._exit_requested = False
                QMessageBox.warning(self, self._tr("업데이트 확인"), str(exc))
                event.ignore()
                return
            self._pending_update = None
        self._unregister_hotkeys()
        if self._selector is not None:
            self._on_region_selected(None)
        self._collect_config()
        self.overlay.close()
        self.region_outline.close()
        if self._tray is not None:
            self._tray.hide()
        super().closeEvent(event)
        QCoreApplication.quit()
