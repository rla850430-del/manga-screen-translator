from __future__ import annotations

import ctypes
from ctypes import wintypes

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QImage, QPainter, QPen, QPixmap, QRawFont
from PySide6.QtWidgets import QWidget

from app.capture import Rect, exclude_window_from_capture
from app.renderer import OverlayPatch, RenderedBlock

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
        self._source_frame: np.ndarray | None = None
        self._text_blocks: list[RenderedBlock] = []
        self._text_font: tuple[bool, int, int] = (True, 11, 28)
        self._font_path = ""
        self._font_id = -1
        self._custom_font: QFont | None = None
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
            self._affinity_applied = exclude_window_from_capture(int(self.winId()))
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

    def set_patch(self, rect: Rect, patch: OverlayPatch | None, *, source_frame: np.ndarray | None = None) -> None:
        self.update_geometry_physical(rect)
        self._text_blocks = []
        self._source_frame = source_frame if patch is not None else None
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
        self.update()

    def set_text(
        self, rect: Rect, blocks: list[RenderedBlock], *, auto: bool,
        minimum: int, maximum: int, font_path: str = "", source_frame: np.ndarray | None = None,
    ) -> None:
        self.update_geometry_physical(rect)
        self._pixmap = None
        self._text_blocks = blocks
        self._source_frame = source_frame if blocks else None
        self._text_font = (auto, minimum, max(minimum, maximum))
        if font_path != self._font_path:
            if self._font_id >= 0:
                QFontDatabase.removeApplicationFont(self._font_id)
            self._font_path = font_path
            self._font_id = QFontDatabase.addApplicationFont(font_path) if font_path else -1
            families = QFontDatabase.applicationFontFamilies(self._font_id) if self._font_id >= 0 else []
            self._custom_font = QFont(families[0]) if families else None
            if self._custom_font is not None:
                self._custom_font.setStyleName(QRawFont(font_path, 12).styleName())
        self.update()

    def clear_patch(self) -> None:
        self._pixmap = None
        self._text_blocks = []
        self._source_frame = None
        self.update()

    def translated_image(self) -> QImage | None:
        if self._source_frame is None:
            return None
        frame = np.ascontiguousarray(self._source_frame)
        height, width = frame.shape[:2]
        image = QImage(frame.data, width, height, frame.strides[0], QImage.Format.Format_BGR888)
        image = image.convertToFormat(QImage.Format.Format_RGB32)
        painter = QPainter(image)
        try:
            painter.scale(self._dpr, self._dpr)
            painter.setFont(self.font())
            self._paint_translation(painter)
        finally:
            painter.end()
        return image

    def translated_frame(self) -> np.ndarray | None:
        image = self.translated_image()
        if image is None:
            return None
        image = image.convertToFormat(QImage.Format.Format_BGR888)
        rows = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
        return rows[:, :image.width() * 3].reshape(image.height(), image.width(), 3).copy()

    def paintEvent(self, event) -> None:
        if self._pixmap is None and not self._text_blocks:
            return
        painter = QPainter(self)
        self._paint_translation(painter)

    def _paint_translation(self, painter: QPainter) -> None:
        if self._pixmap is not None:
            painter.drawPixmap(0, 0, self._pixmap)
            return
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        auto, minimum, maximum = self._text_font
        font = QFont(self._custom_font) if self._custom_font is not None else painter.font()
        for block in self._text_blocks:
            text = block.translated_text.strip()
            if not text:
                continue
            left, top, right, bottom = (round(value / self._dpr) for value in block.xyxy)
            box = QRect(left, top, max(1, right - left), max(1, bottom - top)).intersected(self.rect())
            if box.isEmpty():
                continue
            short_edge = min(box.width(), box.height())
            size = max(6, min(26, round(short_edge * 0.7))) if auto else maximum
            font.setPixelSize(size)
            align = Qt.AlignmentFlag.AlignCenter
            flags = int(align) | int(Qt.TextFlag.TextWrapAnywhere)
            if block.vertical:
                chars = [char for char in text if not char.isspace()]
                floor = 6 if auto else minimum
                while size > floor and (box.width() // size) * (box.height() // size) < len(chars):
                    size -= 1
                rows = max(1, box.height() // size)
                columns = (len(chars) + rows - 1) // rows
                if columns > 1:
                    longer_rows = (len(chars) + columns - 2) // (columns - 1)
                    compact_size = box.height() // longer_rows
                    if max(floor, round(size * 0.85)) <= compact_size < size:
                        size = compact_size
                font.setPixelSize(size)
            else:
                floor = 6 if auto else minimum
                while size > floor:
                    painter.setFont(font)
                    if painter.boundingRect(box, flags, text).height() <= box.height():
                        break
                    size -= 1
                    font.setPixelSize(size)
            painter.setFont(font)
            painter.save()
            painter.setClipRect(box)
            red, green, blue = block.bg_rgb
            painter.fillRect(box, QColor(red, green, blue))
            luminance = 0.299 * red + 0.587 * green + 0.114 * blue
            painter.setPen(QColor(20, 20, 20) if luminance >= 140 else QColor(250, 250, 250))
            if block.vertical:
                rows = max(1, box.height() // size)
                for index, char in enumerate(chars):
                    x = box.left() + (index // rows) * size
                    if x >= box.right() + 1:
                        break
                    y = box.top() + (index % rows) * size
                    painter.drawText(QRect(x, y, size, size), int(align), char)
            else:
                painter.drawText(box, flags, text)
            painter.restore()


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
