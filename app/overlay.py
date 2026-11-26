from __future__ import annotations

import ctypes
from ctypes import wintypes

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from app.capture import Rect, exclude_window_from_capture
from app.renderer import OverlayPatch

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020


def _screen_dpr_for_physical_point(px: int, py: int) -> float:
    for screen in QGuiApplication.screens():
        dpr = screen.devicePixelRatio()
        geo = screen.geometry()
        phys_left = int(geo.x() * dpr)
        phys_top = int(geo.y() * dpr)
        phys_right = phys_left + int(geo.width() * dpr)
        phys_bottom = phys_top + int(geo.height() * dpr)
        if phys_left <= px < phys_right and phys_top <= py < phys_bottom:
            return dpr
    primary = QGuiApplication.primaryScreen()
    return primary.devicePixelRatio() if primary else 1.0


class TranslationOverlayWindow(QWidget):
    """
    Transparent always-on-top overlay excluded from screen capture (WDA_EXCLUDEFROMCAPTURE)
    so continuous capture sees the original underlying window without flicker.
    """

    def __init__(self) -> None:
        super().__init__()
        self._pixmap: QPixmap | None = None
        self._dpr: float = 1.0
        self._click_through: bool = True
        self._affinity_applied: bool = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._affinity_applied:
            exclude_window_from_capture(int(self.winId()))
            self._affinity_applied = True
        self._apply_win32_click_through(self._click_through)

    def set_click_through(self, enabled: bool) -> None:
        self._click_through = enabled
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, enabled)
        if self.isVisible():
            self._apply_win32_click_through(enabled)

    def _apply_win32_click_through(self, enabled: bool) -> None:
        try:
            hwnd = wintypes.HWND(int(self.winId()))
            user32 = ctypes.windll.user32
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            if enabled:
                style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
            else:
                style &= ~WS_EX_TRANSPARENT
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        except Exception:
            pass

    def update_geometry_physical(self, rect: Rect) -> None:
        dpr = _screen_dpr_for_physical_point(rect.left + rect.width // 2, rect.top + rect.height // 2)
        self._dpr = dpr
        lx = round(rect.left / dpr)
        ly = round(rect.top / dpr)
        lw = max(1, round(rect.width / dpr))
        lh = max(1, round(rect.height / dpr))
        if self.geometry() != QRect(lx, ly, lw, lh):
            self.setGeometry(lx, ly, lw, lh)

    def set_patch(self, rect: Rect, patch: OverlayPatch | None) -> None:
        self.update_geometry_physical(rect)
        if patch is None:
            self._pixmap = None
            self.update()
            return

        rgba = np.ascontiguousarray(patch.rgba)
        h, w, _ = rgba.shape
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        pm = QPixmap.fromImage(qimg)
        pm.setDevicePixelRatio(self._dpr)
        self._pixmap = pm
        if not self.isVisible():
            self.show()
        self.update()

    def clear_patch(self) -> None:
        self._pixmap = None
        self.update()

    def paintEvent(self, event) -> None:
        if self._pixmap is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.drawPixmap(0, 0, self._pixmap)


class RegionOutlineWindow(TranslationOverlayWindow):
    """A click-through border marking the selected screen region."""

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setPen(QPen(QColor(44, 219, 205), 2))
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))


class RegionSelectorOverlay(QWidget):
    """Fullscreen drag-to-select overlay returning physical screen coordinates."""

    region_selected = Signal(object)  # Rect | None

    def __init__(self) -> None:
        super().__init__()
        self._origin: QPoint | None = None
        self._current: QPoint | None = None
        self._virtual_rect = QRect()

        for screen in QGuiApplication.screens():
            self._virtual_rect = self._virtual_rect.united(screen.geometry())

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setGeometry(self._virtual_rect)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.region_selected.emit(None)
            self.close()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self.region_selected.emit(None)
            self.close()

    def mouseMoveEvent(self, event) -> None:
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._origin is not None:
            end = event.position().toPoint()
            sel = QRect(self._origin, end).normalized()
            self.close()
            if sel.width() < 40 or sel.height() < 40:
                self.region_selected.emit(None)
                return

            global_tl = self.mapToGlobal(sel.topLeft())
            dpr = _screen_dpr_for_physical_point(global_tl.x(), global_tl.y())
            # mapToGlobal returns logical coordinates; scale by dpr for physical capture pixels
            # On multi-DPI monitors, screen local offset scaling is more accurate:
            screen = QGuiApplication.screenAt(global_tl) or QGuiApplication.primaryScreen()
            if screen is not None:
                dpr = screen.devicePixelRatio()
            rect = Rect(
                left=round(global_tl.x() * dpr),
                top=round(global_tl.y() * dpr),
                width=round(sel.width() * dpr),
                height=round(sel.height() * dpr),
            )
            self.region_selected.emit(rect)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 110))
        if self._origin is not None and self._current is not None:
            sel = QRect(self._origin, self._current).normalized()
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillRect(sel, Qt.GlobalColor.transparent)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            pen = QPen(QColor(80, 210, 255), 2)
            painter.setPen(pen)
            painter.drawRect(sel)
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(
                sel.left() + 6,
                max(20, sel.top() - 8),
                f"{sel.width()} x {sel.height()} (드래그 후 놓으면 시작 / ESC 취소)",
            )
        else:
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(
                40,
                50,
                "번역할 화면 영역을 마우스로 드래그하세요 (ESC 또는 우클릭: 취소)",
            )
