from __future__ import annotations

import ctypes
from ctypes import wintypes

import numpy as np
import win32api
import win32con
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QImage, QPainter, QPen, QPixmap, QRawFont
from PySide6.QtWidgets import QWidget

from app.capture import Rect, exclude_window_from_capture, physical_cursor_position
from app.renderer import OverlayPatch, RenderedBlock, contrast_outline

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020


def _screen_for_physical_point(px: int, py: int):
    monitor = win32api.MonitorFromPoint((px, py), win32con.MONITOR_DEFAULTTONEAREST)
    info = win32api.GetMonitorInfo(monitor)
    for screen in QGuiApplication.screens():
        if screen.name().casefold() == info["Device"].casefold():
            return screen, info["Monitor"][:2]
    screen = QGuiApplication.primaryScreen()
    return screen, (screen.geometry().x(), screen.geometry().y()) if screen else (0, 0)


def _logical_rect_for_physical(rect: Rect, screen, origin: tuple[int, int]) -> tuple[QRect, float]:
    dpr = screen.devicePixelRatio() if screen is not None else 1.0
    logical_origin = screen.geometry().topLeft() if screen is not None else QPoint()
    return QRect(
        logical_origin.x() + round((rect.left - origin[0]) / dpr),
        logical_origin.y() + round((rect.top - origin[1]) / dpr),
        max(1, round(rect.width / dpr)),
        max(1, round(rect.height / dpr)),
    ), dpr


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
        self._allow_font_overflow = False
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
        screen, origin = _screen_for_physical_point(rect.left + rect.width // 2, rect.top + rect.height // 2)
        geometry, self._dpr = _logical_rect_for_physical(rect, screen, origin)
        if self.geometry() != geometry:
            self.setGeometry(geometry)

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
        allow_overflow: bool = False,
    ) -> None:
        self.update_geometry_physical(rect)
        self._pixmap = None
        self._text_blocks = blocks
        self._source_frame = source_frame if blocks else None
        self._text_font = (auto, minimum, max(minimum, maximum))
        self._allow_font_overflow = allow_overflow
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
            if block.preserve_source or not text:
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
            background_box = box
            if block.display_bounds is not None:
                x1, y1, x2, y2 = (round(value / self._dpr) for value in block.display_bounds)
                box = QRect(x1, y1, max(1, x2 - x1), max(1, y2 - y1)).intersected(self.rect())
                horizontal = {"left": Qt.AlignmentFlag.AlignLeft, "right": Qt.AlignmentFlag.AlignRight}.get(
                    block.horizontal_alignment, Qt.AlignmentFlag.AlignHCenter)
                flags = int(horizontal | Qt.AlignmentFlag.AlignVCenter) | int(Qt.TextFlag.TextWrapAnywhere)
            if self._allow_font_overflow and not block.widen_horizontal:
                painter.setFont(font)
                canvas = self.rect()
                if block.vertical:
                    chars = [char for char in text if not char.isspace()]
                    max_columns = max(1, canvas.width() // size)
                    required_rows = (len(chars) + max_columns - 1) // max_columns
                    height = min(canvas.height(), max(box.height(), size * max(4, required_rows)))
                    rows = max(1, height // size)
                    width = min(canvas.width(), max(box.width(), ((len(chars) + rows - 1) // rows) * size))
                else:
                    width = min(canvas.width(), max(box.width(), size * 4))
                    height = min(canvas.height(), max(box.height(), painter.boundingRect(
                        QRect(0, 0, width, canvas.height()), flags, text,
                    ).height()))
                x = max(canvas.left(), min(box.center().x() - width // 2, canvas.right() - width + 1))
                y = max(canvas.top(), min(box.center().y() - height // 2, canvas.bottom() - height + 1))
                box = QRect(x, y, width, height)
            if block.vertical:
                chars = [char for char in text if not char.isspace()]
                floor = size if self._allow_font_overflow and not block.widen_horizontal else 1 if block.widen_horizontal else 6 if auto else minimum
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
                floor = size if self._allow_font_overflow and not block.widen_horizontal else 1 if block.widen_horizontal else 6 if auto else minimum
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
            painter.fillRect(background_box, QColor(red, green, blue))
            luminance = 0.299 * red + 0.587 * green + 0.114 * blue
            color = block.custom_color if block.custom_color is not None else block.fg_rgb if block.preserve_color else (
                (20, 20, 20) if luminance >= 140 else (250, 250, 250))
            outline = contrast_outline(color) if block.custom_color is not None or block.preserve_color else None

            def draw_text(rect, text_flags, value):
                if outline is not None:
                    painter.setPen(QColor(*outline))
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        painter.drawText(rect.translated(dx, dy), text_flags, value)
                painter.setPen(QColor(*color))
                painter.drawText(rect, text_flags, value)
            if block.vertical:
                rows = max(1, box.height() // size)
                for index, char in enumerate(chars):
                    column = index // rows
                    x = box.right() + 1 - (column + 1) * size if block.vertical_rtl else box.left() + column * size
                    if x < box.left() or x >= box.right() + 1:
                        break
                    y = box.top() + (index % rows) * size
                    draw_text(QRect(x, y, size, size), int(align), char)
            else:
                draw_text(box, flags, text)
            painter.restore()


class RegionOutlineWindow(TranslationOverlayWindow):
    """A click-through border marking the selected screen region."""

    active = False

    def set_active(self, active: bool) -> None:
        self.active = active
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setPen(QPen(QColor(240, 65, 65) if self.active else QColor(44, 219, 205), 2))
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))


class RegionSelectorOverlay(QWidget):
    """Fullscreen drag-to-select overlay returning physical screen coordinates."""

    region_selected = Signal(object)  # Rect | None

    def __init__(self) -> None:
        super().__init__()
        self._origin: QPoint | None = None
        self._physical_origin: tuple[int, int] | None = None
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
            try:
                self._physical_origin = physical_cursor_position()
            except OSError:
                self.region_selected.emit(None)
                self.close()
                return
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

            if self._physical_origin is None:
                self.region_selected.emit(None)
                return
            x1, y1 = self._physical_origin
            try:
                x2, y2 = physical_cursor_position()
            except OSError:
                self.region_selected.emit(None)
                return
            rect = Rect(min(x1, x2), min(y1, y2), abs(x2 - x1) + 1, abs(y2 - y1) + 1)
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
