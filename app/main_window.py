"""Public application window and shared Qt lifecycle.

Feature-specific widget actions live under app.ui; this module remains
the stable import location for MainWindow.
"""
from __future__ import annotations

from urllib.parse import urlsplit
import sys

from PySide6.QtCore import QCoreApplication, QSize, QTimer
from PySide6.QtNetwork import QNetworkAccessManager
from PySide6.QtWidgets import QMainWindow, QMenu, QStyle, QSystemTrayIcon

from app.capture import Rect, WindowInfo
from app.config import AppConfig
from app.localization import localize
from app.overlay import RegionOutlineWindow, RegionSelectorOverlay, TranslationOverlayWindow
from app.ui.backend import WindowBackendMixin
from app.ui.downloads import ModelDownloadThread, UpdateDownloadThread
from app.ui.hotkeys import WindowHotkeyMixin
from app.ui.layout import SettingsContent, SettingsScrollArea, WindowLayoutMixin
from app.ui.monitoring import WindowMonitoringMixin
from app.ui.settings import WindowSettingsMixin
from app.ui.updates import WindowUpdateMixin
from app.worker import MonitorWorker


__all__ = [
    "MainWindow", "ModelDownloadThread", "UpdateDownloadThread",
    "SettingsContent", "SettingsScrollArea",
]


class MainWindow(
    WindowLayoutMixin,
    WindowSettingsMixin,
    WindowBackendMixin,
    WindowMonitoringMixin,
    WindowUpdateMixin,
    WindowHotkeyMixin,
    QMainWindow,
):
    """Compose the Qt window; own shared state and native Qt lifecycle events."""

    def __init__(self, config: AppConfig | None = None) -> None:
        super().__init__()
        self.config = AppConfig.load() if config is None else config
        self._ui_language = self.config.ui_language
        self._language_refresh_pending = False
        self._use_cloud = urlsplit(self.config.ollama_url).hostname == "ollama.com"
        if self.config.ollama_url and not self._use_cloud:
            self.config.local_ollama_url = self.config.ollama_url
        if self.config.hdtrans_translation and not self.config.dll_translation_path:
            from app.translation.j2k import HDTRANS_DLL
            self.config.dll_translation_path = str(HDTRANS_DLL)
        self._hdtrans = self.config.hdtrans_translation
        self._j2k = self.config.j2k_translation or self._hdtrans
        self._machine = self.config.machine_translation
        self._google = self.config.google_translation and not self._machine
        self._embedded = not (self._j2k or self._google or self._machine) and (self.config.embedded_local or not self.config.ollama_url)
        self._server_models = {self._use_cloud: self.config.model_name}
        self._model_download: ModelDownloadThread | None = None
        self._download_error = ""
        self._close_after_download = False
        self.overlay = TranslationOverlayWindow()
        self.overlay.translate_label = self._tr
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
        if self.config.load_notice:
            self.lbl_status.setText(self._tr(self.config.load_notice))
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

    def nativeEvent(self, eventType, message):
        if self._dispatch_native_hotkey(eventType, message):
            return True, 0
        return super().nativeEvent(eventType, message)

    def closeEvent(self, event) -> None:
        if not self._exit_requested and self.config.close_to_tray and self._tray is not None:
            self._collect_config()
            self.hide()
            event.ignore()
            return
        self._exit_requested = True
        if self._update_job is not None:
            self._update_job.requestInterruption()
            event.ignore()
            return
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
        if self._capture_saver is not None:
            self._capture_saver.close()
            self._capture_saver = None
        if not self._launch_pending_update():
            event.ignore()
            return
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
