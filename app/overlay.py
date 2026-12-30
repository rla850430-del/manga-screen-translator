from __future__ import annotations

import ctypes
from ctypes import wintypes
from functools import lru_cache, partial

import numpy as np
import pywintypes
import win32api
import win32con
from PySide6.QtCore import QObject, QPoint, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QFontMetrics, QFontMetricsF, QGuiApplication, QImage, QPainter, QPen, QPicture, QPixmap, QRawFont
from PySide6.QtWidgets import QWidget

from app.localization import localize
from app.reading import ReadingState, open_reader, paint_reader
from app.capture import Rect, exclude_window_from_capture, physical_cursor_position
from app.renderer import (
    MIN_LOGICAL_FONT_SIZE,
    MIN_MANUAL_FONT_SIZE,
    layout_overflow_horizontal,
    OverlayPatch,
    RenderedBlock,
    SourceLayout,
    SourceRow,
    _cached_horizontal,
    _ink_bounds,
    _display_text,
    _vertical_columns,
    _vertical_search_start,
    can_skip_outline,
    contrast_outline,
    group_starts,
    layout_horizontal_text,
)

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020


def _screen_for_physical_point(px: int, py: int):
    try:
        monitor = win32api.MonitorFromPoint((px, py), win32con.MONITOR_DEFAULTTONEAREST)
        bounds = win32api.GetMonitorInfo(monitor)["Monitor"]
    except (pywintypes.error, OSError):
        return None, (0, 0)
    return _match_screen(monitor, bounds, QGuiApplication.screens()), bounds[:2]


def _screen_handle(screen):
    try:
        return int(screen.nativeInterface().handle())
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError, pywintypes.error):
        return None


def _same_display(geo, dpr, bounds):
    left, top, right, bottom = bounds
    return ((geo.x(), geo.y()) == (left, top)
            and abs(geo.width() * dpr - (right - left)) <= 2
            and abs(geo.height() * dpr - (bottom - top)) <= 2)


def _match_screen(monitor, bounds, screens):
    candidates = []
    for screen in screens:
        if _screen_handle(screen) == int(monitor):
            return screen
        try:
            if _same_display(screen.geometry(), screen.devicePixelRatio(), bounds) or len(screens) == 1:
                candidates.append(screen)
        except RuntimeError:
            continue
    return candidates[0] if len(candidates) == 1 else None


def _monitor_bounds(screen, monitors, single_screen):
    handle = _screen_handle(screen)
    for monitor, _, bounds in monitors:
        if handle == int(monitor):
            return bounds
    if single_screen and len(monitors) == 1:
        return monitors[0][2]
    geo, dpr = screen.geometry(), screen.devicePixelRatio()
    candidates = {bounds for _, _, bounds in monitors if _same_display(geo, dpr, bounds)}
    return next(iter(candidates)) if len(candidates) == 1 else None


def _logical_rect_for_physical(rect: Rect, screen, origin: tuple[int, int]) -> tuple[QRect, float]:
    dpr = screen.devicePixelRatio() if screen is not None else 1.0
    logical_origin = screen.geometry().topLeft() if screen is not None else QPoint()
    return QRect(
        logical_origin.x() + round((rect.left - origin[0]) / dpr),
        logical_origin.y() + round((rect.top - origin[1]) / dpr),
        max(1, round(rect.width / dpr)),
        max(1, round(rect.height / dpr)),
    ), dpr


def _to_logical_source_layout(layout: SourceLayout | None, dpr: float) -> SourceLayout | None:
    """Convert physical capture coordinates in SourceLayout to Qt logical pixels once."""
    if layout is None or dpr <= 0 or dpr == 1.0:
        return layout
    scale = 1.0 / dpr
    rows = tuple(
        SourceRow(
            bounds=tuple(round(v * scale) for v in row.bounds),
            center_y=row.center_y * scale,
            median_ink_height=row.median_ink_height * scale,
        )
        for row in layout.rows
    )
    return SourceLayout(
        bounds=tuple(round(v * scale) for v in layout.bounds),
        glyph_size=layout.glyph_size * scale,
        left_aligned=layout.left_aligned,
        rows=rows,
        median_row_pitch=(
            None if layout.median_row_pitch is None else layout.median_row_pitch * scale
        ),
    )


def _qt_ink_box(fm: QFontMetrics, text: str, stroke: int) -> tuple[int, int, int, int]:
    """Return baseline-relative half-open ink bbox (bx1, by1, bx2, by2) including stroke."""
    if not text:
        ascent = fm.ascent()
        return (0, -ascent, 0, max(1, fm.height()) - ascent)
    tb = fm.tightBoundingRect(text)
    if tb.isEmpty():
        tb = fm.boundingRect(text)
    if tb.isEmpty():
        adv = max(1, fm.horizontalAdvance(text))
        return (-stroke, -fm.ascent() - stroke, adv + stroke, fm.descent() + stroke)
    return (
        tb.left() - stroke,
        tb.top() - stroke,
        tb.right() + 1 + stroke,
        tb.bottom() + 1 + stroke,
    )


def _qt_line_width(metrics: QFontMetrics, text: str) -> int:
    return max(metrics.horizontalAdvance(text), metrics.boundingRect(text).width())


class TranslationOverlayWindow(QWidget):
    """
    Transparent always-on-top overlay excluded from screen capture (WDA_EXCLUDEFROMCAPTURE)
    so continuous capture sees the original underlying window without flicker.
    """

    def __init__(self) -> None:
        super().__init__()
        self._pixmap: QPixmap | None = None
        self._folded_patch: OverlayPatch | None = None
        self._reading: ReadingState | None = None
        self._result_key = None
        self._folded_cache = None
        self._layout_ready = False
        self.reading_unavailable = False
        self.translate_label = lambda text: text
        self._visible_bounds = (0, 0, 0, 0)
        self._source_frame: np.ndarray | None = None
        self._text_blocks: list[RenderedBlock] = []
        self._text_font: tuple[bool, int, int] = (True, MIN_LOGICAL_FONT_SIZE, 28)
        self._allow_font_overflow = False
        self._font_path = ""
        self._font_id = -1
        self._custom_font: QFont | None = None
        self._dpr: float = 1.0
        self.screen_matched = False
        self._retry_rect: Rect | None = None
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

    def show(self) -> None:
        if not self.screen_matched and self._retry_rect is not None:
            self.update_geometry_physical(self._retry_rect)
        if self.screen_matched:
            super().show()

    def update_geometry_physical(self, rect: Rect) -> bool:
        screen, origin = _screen_for_physical_point(rect.left + rect.width // 2, rect.top + rect.height // 2)
        self.screen_matched = screen is not None
        self._retry_rect = None if self.screen_matched else rect
        if not self.screen_matched:
            self.hide()
            return False
        geometry, dpr = _logical_rect_for_physical(rect, screen, origin)
        visible = geometry.intersected(screen.geometry()) if screen is not None else geometry
        visible.translate(-geometry.x(), -geometry.y())
        bounds = (visible.x(), visible.y(), visible.x() + visible.width(), visible.y() + visible.height())
        layout_changed = self._dpr != dpr or bounds != self._visible_bounds or geometry.size() != self.size()
        self._dpr = dpr
        self._visible_bounds = bounds
        if self.geometry() != geometry:
            self.setGeometry(geometry)
        if layout_changed:
            self._refresh_patch()
            self._layout_ready = False
            if self._reading:
                self._open_reader(self._reading.index, self._reading.offset)
            self.update()
        return layout_changed

    def set_patch(self, rect: Rect, patch: OverlayPatch | None, *, source_frame: np.ndarray | None = None) -> None:
        if patch is self._result_key and patch is not None:
            self._source_frame = source_frame
            self.update_geometry_physical(rect)
            return
        self.reset_expansion()
        self._result_key = patch
        self._folded_patch = None
        self.update_geometry_physical(rect)
        self._folded_cache = None
        self._text_blocks = []
        self._source_frame = source_frame if patch is not None else None
        self._folded_patch = patch
        self._refresh_patch()
        self.update()

    def _refresh_patch(self) -> None:
        patch = self._folded_patch
        if patch is None:
            self._pixmap = None
            return
        height, width = patch.rgba.shape[:2]
        x1, y1, x2, y2 = (round(coord * self._dpr) for coord in self._visible_bounds)
        visible = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
        if visible == (0, 0, width, height):
            visible = None
        if patch.rebuild is not None and (patch.dpr != self._dpr or patch.visible_bounds != visible):
            patch = self._folded_patch = patch.rebuild(dpr=self._dpr, visible_bounds=visible)
        self._set_overlay_font(patch.reading_font_path)
        rgba = np.ascontiguousarray(patch.rgba)
        h, w, _ = rgba.shape
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        pm = QPixmap.fromImage(qimg)
        pm.setDevicePixelRatio(self._dpr)
        self._pixmap = pm

    def set_text(
        self, rect: Rect, blocks: list[RenderedBlock], *, auto: bool,
        minimum: int, maximum: int, font_path: str = "", source_frame: np.ndarray | None = None,
        allow_overflow: bool = False,
    ) -> None:
        if (blocks is self._result_key and self._text_font == (auto, minimum, max(minimum, maximum))
                and self._allow_font_overflow == allow_overflow and self._font_path == font_path):
            self._source_frame = source_frame if blocks else None
            self.update_geometry_physical(rect)
            return
        if blocks is not self._result_key:
            self.reset_expansion()
        self._result_key = blocks
        self._folded_patch = None
        self.update_geometry_physical(rect)
        self._layout_ready = False
        self._pixmap = None
        self._folded_cache = None
        self._text_blocks = blocks
        self._source_frame = source_frame if blocks else None
        self._text_font = (auto, minimum, max(minimum, maximum))
        self._allow_font_overflow = allow_overflow
        self._set_overlay_font(font_path)
        if self._reading:
            self._open_reader(self._reading.index, self._reading.offset)
        self.update()

    def _set_overlay_font(self, font_path: str) -> None:
        if font_path != self._font_path:
            if self._font_id >= 0:
                QFontDatabase.removeApplicationFont(self._font_id)
            self._font_path = font_path
            self._font_id = QFontDatabase.addApplicationFont(font_path) if font_path else -1
            families = QFontDatabase.applicationFontFamilies(self._font_id) if self._font_id >= 0 else []
            self._custom_font = QFont(families[0]) if families else None
            if self._custom_font is not None:
                self._custom_font.setStyleName(QRawFont(font_path, 12).styleName())

    def _open_reader(self, index=None, offset=0, previous=None):
        patch = self._folded_patch
        if patch is None and not self._layout_ready and self._text_blocks:
            # Alt+4 may arrive before the first paint event.
            picture = QPicture()
            with QPainter(picture) as painter:
                painter.setFont(self.font())
                self._paint_folded(painter)
        auto, minimum, _ = self._text_font
        blocks = patch.blocks if patch else self._text_blocks
        floor = patch.reading_minimum if patch else (12 if auto else max(12, minimum))
        self._reading, self.reading_unavailable = open_reader(
            blocks, self._visible_bounds, self._dpr, self._custom_font or self.font(), floor, index, offset,
            self.translate_label, previous)

    def toggle_expansion(self) -> bool:
        current = self._reading
        if current is None:
            self._open_reader()
            if not self._reading:
                return False
        elif current.page + 1 < len(current.pages):
            current.page += 1
            current.offset = current.pages[current.page].start
        elif current.position + 1 < len(current.indices):
            self._open_reader(current.indices[current.position + 1], previous=current)
        else:
            self.reset_expansion()
            return True
        self.update()
        return True

    def reset_expansion(self) -> None:
        self.reading_unavailable = False
        if self._reading:
            self._reading = None
            self.update()

    def clear_patch(self, *, reset_expansion: bool = False, forget_rect: bool = False) -> None:
        if reset_expansion or forget_rect:
            self._retry_rect = None
        self.reset_expansion()
        self._result_key = None
        self._folded_patch = None
        self._pixmap = None
        self._folded_cache = None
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
        self._paint_folded(painter)
        if self._reading:
            paint_reader(painter, self._reading, self.translate_label)

    def _paint_folded(self, painter: QPainter) -> None:
        self._layout_ready = True
        if self._pixmap is not None:
            painter.drawPixmap(0, 0, self._pixmap)
            return
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        auto, minimum, maximum = self._text_font
        base_font = QFont(self._custom_font) if self._custom_font is not None else QFont(painter.font())

        device = painter.device()
        # Snapshot mutable block inputs, excluding layout outputs and measurement caches.
        key = (self._dpr, self._visible_bounds, self.width(), self.height(),
               base_font.key(), device.logicalDpiX(), device.logicalDpiY(),
               self._text_font, self._allow_font_overflow,
               tuple((id(b), b.xyxy, b.translated_text, b.vertical, b.fg_rgb, b.bg_rgb,
                      b.source_layout, b.preserve_source, b.widen_horizontal, b.preserve_color,
                      b.custom_color, b.display_bounds, b.horizontal_alignment, b.vertical_rtl,
                      b.match_source_width, b.group_language) for b in self._text_blocks))
        if self._folded_cache is None or self._folded_cache[0] != key:
            commands = self._plan_folded(painter, base_font, auto, minimum, maximum)
            self._folded_cache = key, commands
        # Replay on the current target, preserving clipping and compositing order.
        for box, font, draw, background_box, background in self._folded_cache[1]:
            if draw is None:
                painter.fillRect(background_box, background)
                continue
            painter.setFont(font)
            painter.save()
            try:
                painter.setClipRect(box)
                if background_box is not None:
                    painter.fillRect(background_box, background)
                draw(painter)
            finally:
                painter.restore()

    def _plan_folded(self, painter, base_font, auto, minimum, maximum):
        @lru_cache(maxsize=None)
        def vertical_font(size):
            font = QFont(base_font)
            font.setPixelSize(size)
            return font

        @lru_cache(maxsize=None)
        def vertical_has_middle_dot(size):
            return QFontMetrics(vertical_font(size)).inFont("・")

        @lru_cache(maxsize=None)
        def vertical_ink_box(size, char, stroke):
            return _qt_ink_box(QFontMetrics(vertical_font(size)), char, stroke)

        commands = []

        def draw_clipped(box, font, draw, background_box=None, background=None):
            commands.append((box, font, draw, background_box, background))

        def draw_horizontal(lines, color, outline, painter):
            for placed in lines:
                if not placed.text:
                    continue
                bx1, by1, _, _ = placed.ink_box
                draw_x = placed.x - bx1
                draw_y = placed.y - by1
                if outline is not None:
                    painter.setPen(QColor(*outline))
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        painter.drawText(draw_x + dx, draw_y + dy, placed.text)
                painter.setPen(QColor(*color))
                painter.drawText(draw_x, draw_y, placed.text)

        def draw_box_text(box, flags, text, color, outline, vertical, vertical_rtl,
                          size, vertical_columns, vertical_ellipsis_only, painter):
            def draw_text(rect, text_flags, value):
                if outline is not None:
                    painter.setPen(QColor(*outline))
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        painter.drawText(rect.translated(dx, dy), text_flags, value)
                painter.setPen(QColor(*color))
                painter.drawText(rect, text_flags, value)
            if vertical:
                if vertical_columns:
                    for column, chars in enumerate(vertical_columns):
                        x = box.right() + 1 - (column + 1) * size if vertical_rtl else box.left() + column * size
                        if x < box.left() or x >= box.right() + 1:
                            break
                        for row, char in enumerate(chars):
                            y = box.top() + row * size
                            draw_text(QRect(x, y, size, size), int(Qt.AlignmentFlag.AlignCenter), char)
                elif vertical_ellipsis_only is not None:
                    ex, ey = vertical_ellipsis_only
                    if outline is not None:
                        painter.setPen(QColor(*outline))
                        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            painter.drawText(ex + dx, ey + dy, "…")
                    painter.setPen(QColor(*color))
                    painter.drawText(ex, ey, "…")
            else:
                draw_text(box, flags, text)

        @lru_cache(maxsize=None)
        def group_metrics(size):
            return QFontMetrics(vertical_font(size), painter.device())

        def group_ink(size, sample):
            bounds = _qt_ink_box(group_metrics(size), sample, 0)
            return bounds[3] - bounds[1]

        starts = group_starts(
            self._text_blocks, self._dpr, 1, group_ink,
            lambda sz, s: _qt_line_width(group_metrics(sz), s),
        ) if auto else {}
        pending, colors, reserved = {}, {}, []
        for index, block in enumerate(self._text_blocks):
            block.truncated = False
            text = block.translated_text
            block.overflow_ink = None
            if block.preserve_source or not text.strip():
                continue
            if block.full_translated_text is None:
                block.full_translated_text = block.translated_text

            # Convert physical coordinates to Qt logical pixels exactly once.
            left, top, right, bottom = (round(value / self._dpr) for value in block.xyxy)
            box = QRect(left, top, max(1, right - left), max(1, bottom - top)).intersected(self.rect())
            if box.isEmpty():
                continue
            background_box = box
            align = Qt.AlignmentFlag.AlignCenter
            flags = int(align)
            if block.display_bounds is not None:
                x1, y1, x2, y2 = (round(value / self._dpr) for value in block.display_bounds)
                box = QRect(x1, y1, max(1, x2 - x1), max(1, y2 - y1)).intersected(self.rect())
                if box.isEmpty():
                    continue
                horizontal = {"left": Qt.AlignmentFlag.AlignLeft, "right": Qt.AlignmentFlag.AlignRight}.get(
                    block.horizontal_alignment, Qt.AlignmentFlag.AlignHCenter)
                flags = int(horizontal | Qt.AlignmentFlag.AlignVCenter)

            if block.widen_horizontal:
                vx1, vy1, vx2, vy2 = self._visible_bounds
                box = box.intersected(QRect(vx1, vy1, vx2 - vx1, vy2 - vy1))
                if box.isEmpty():
                    continue
            red, green, blue = block.bg_rgb
            background = QColor(red, green, blue)
            luminance = 0.299 * red + 0.587 * green + 0.114 * blue
            color = block.custom_color if block.custom_color is not None else block.fg_rgb if block.preserve_color else (
                (20, 20, 20) if luminance >= 140 else (250, 250, 250))
            outline = contrast_outline(color) if block.custom_color is not None or block.preserve_color else None

            if not block.vertical:
                logical_source = _to_logical_source_layout(block.source_layout, self._dpr)
                short_edge = min(box.width(), box.height())
                fallback_start = max(MIN_LOGICAL_FONT_SIZE, min(26, round(short_edge * 0.7)))
                if (outline is not None and block.custom_color is None
                        and not (self._allow_font_overflow and (block.widen_horizontal or block.display_bounds is not None))
                        and background_box.contains(box)
                        and can_skip_outline(color, background=block.bg_rgb)):
                    outline = None
                stroke_px = 1 if outline is not None else 0
                fonts_cache: dict[int, QFont] = {}
                metrics_cache: dict[int, QFontMetrics] = {}

                def _font(sz: int) -> QFont:
                    f = fonts_cache.get(sz)
                    if f is None:
                        f = QFont(base_font)
                        f.setPixelSize(sz)
                        fonts_cache[sz] = f
                    return f

                def _metrics(sz: int) -> QFontMetrics:
                    fm = metrics_cache.get(sz)
                    if fm is None:
                        fm = QFontMetrics(_font(sz), painter.device())
                        metrics_cache[sz] = fm
                    return fm

                @lru_cache(maxsize=None)
                def _advance_metrics(sz):
                    return QFontMetricsF(_font(sz), painter.device())

                @lru_cache(maxsize=None)
                def measure_unit_advance(sz, unit):
                    return _advance_metrics(sz).horizontalAdvance(unit)

                box_xyxy = (box.left(), box.top(), box.left() + box.width(), box.top() + box.height())
                options = dict(
                    auto=auto,
                    min_size=minimum,
                    max_size=maximum,
                    source=logical_source,
                    group_start=starts.get(index),
                    width_reference=block.source_text if block.match_source_width else "",
                    widen_horizontal=block.widen_horizontal,
                    horizontal_alignment=block.horizontal_alignment,
                    fallback_start_size=fallback_start,
                    stroke_for_size=lambda _sz, st=stroke_px: st,
                    measure_ink_height=lambda sz, sample: (
                        (lambda b: b[3] - b[1])(_qt_ink_box(_metrics(sz), sample, 0))
                    ),
                    measure_advance=lambda sz, s: _qt_line_width(_metrics(sz), s),
                    measure_unit_advance=measure_unit_advance,
                    measure_line=lambda sz, s, st: _qt_ink_box(_metrics(sz), s, st),
                    display_text=lambda sz, s: _display_text(s, lambda: _metrics(sz).inFont("・")),
                )
                expandable = (self._allow_font_overflow
                              and not block.widen_horizontal and block.display_bounds is None)
                if expandable:
                    device = painter.device()
                    font_key = (base_font.key(), self._dpr, device.logicalDpiX(), device.logicalDpiY())
                    hlayout = _cached_horizontal(block, box_xyxy, options, font_key, layout_horizontal_text)
                else:
                    hlayout = layout_horizontal_text(text, box_xyxy, **options)
                block.truncated = hlayout.truncated
                if hlayout.truncated and expandable:
                    options.update(min_size=MIN_LOGICAL_FONT_SIZE if auto else max(MIN_MANUAL_FONT_SIZE, minimum),
                                   stroke_for_size=lambda _: 1)
                    pending[index] = options
                    colors[index] = color
                    commands.append((None, None, None, background_box, background))
                    continue
                draw_font = QFont(base_font)
                draw_font.setPixelSize(hlayout.font_size)
                draw_clipped(box, draw_font,
                              partial(draw_horizontal, hlayout.lines, color, outline), background_box, background)
                continue

            font = QFont(base_font)
            short_edge = min(box.width(), box.height())
            allow_overflow_mode = self._allow_font_overflow and not block.widen_horizontal
            vertical_columns: list[list[str]] = []
            vertical_ellipsis_only: tuple[int, int] | None = None
            if allow_overflow_mode:
                size = max(6, min(26, round(short_edge * 0.7))) if auto else maximum
            else:
                size = max(MIN_LOGICAL_FONT_SIZE, min(26, round(short_edge * 0.7))) if auto else max(MIN_MANUAL_FONT_SIZE, maximum)
            font.setPixelSize(size)
            if allow_overflow_mode:
                painter.setFont(font)
                canvas = self.rect()
                floor = max(MIN_MANUAL_FONT_SIZE, minimum) if not auto and minimum < MIN_LOGICAL_FONT_SIZE else 1
                start = _vertical_search_start(
                    text, canvas.width(), canvas.height(), floor,
                    min(size, canvas.width(), canvas.height()), square_cells=True,
                )
                for size in range(start, floor - 1, -1):
                    value = _display_text(text, lambda: vertical_has_middle_dot(size))
                    capacity = canvas.width() // size
                    height = min(canvas.height(), max(box.height(), size * 4))
                    if not capacity or height < size:
                        continue
                    vertical_columns = _vertical_columns(value, height // size, capacity, allow_split=True)
                    if len(vertical_columns) > capacity and height < canvas.height():
                        height = canvas.height()
                        vertical_columns = _vertical_columns(value, height // size, capacity, allow_split=True)
                    if len(vertical_columns) <= capacity and height >= size:
                        break
                else:
                    block.truncated = True
                    vertical_columns = (_vertical_columns(value, height // size, capacity, truncate=True)
                                        if capacity and height >= size else [])
                font = vertical_font(size)
                width = min(canvas.width(), max(box.width(), len(vertical_columns) * size))
                x = max(canvas.left(), min(box.center().x() - width // 2, canvas.right() - width + 1))
                y = max(canvas.top(), min(box.center().y() - height // 2, canvas.bottom() - height + 1))
                box = QRect(x, y, width, height)
                reserved.append((x, y, x + width, y + height))
                block.overflow_ink = tuple(round(v * self._dpr) for v in reserved[-1])
            if not allow_overflow_mode:
                floor = (
                    MIN_LOGICAL_FONT_SIZE
                    if (block.widen_horizontal or auto)
                    else max(MIN_MANUAL_FONT_SIZE, minimum)
                )
                start = _vertical_search_start(text, box.width(), box.height(), floor, size, square_cells=True)
                for size in range(start, floor - 1, -1):
                    rows = box.height() // size
                    columns = box.width() // size
                    if rows and columns:
                        value = _display_text(text, lambda: vertical_has_middle_dot(size))
                        fitted_columns = _vertical_columns(
                            value, rows, columns, allow_split=size == floor,
                            require_whole_words=size > floor,
                            floor_rows=box.height() // floor,
                        )
                        if fitted_columns is not None and len(fitted_columns) <= columns:
                            vertical_columns = fitted_columns
                            break
                else:
                    block.truncated = True
                    if rows and columns:
                        vertical_columns = _vertical_columns(value, rows, columns, truncate=True)
                    else:
                        stroke_px = 1 if outline is not None else 0
                        ebx1, eby1, ebx2, eby2 = vertical_ink_box(size, "…", stroke_px)
                        ew, eh = ebx2 - ebx1, eby2 - eby1
                        if ew <= box.width() and eh <= box.height():
                            ex = box.left() + (box.width() - ew) // 2 - ebx1
                            ey = box.top() + (box.height() - eh) // 2 - eby1
                            vertical_ellipsis_only = (ex, ey)
                font = vertical_font(size)
            if allow_overflow_mode and outline is None:
                if block.vertical:
                    used_width = len(vertical_columns) * size
                    left = box.right() + 1 - used_width if block.vertical_rtl else box.left()
                    used = QRect(left, box.top(), used_width, max(map(len, vertical_columns), default=0) * size)
                else:
                    used = painter.boundingRect(box, flags, text)
                if not background_box.contains(used):
                    outline = contrast_outline(color)
            draw = partial(
                draw_box_text, box, flags, text, color, outline, block.vertical,
                block.vertical_rtl, size, vertical_columns, vertical_ellipsis_only,
            )
            draw_clipped(box, font, draw, background_box, background)

        if pending:
            screen = self._visible_bounds
            if screen == (0, 0, 0, 0):
                screen = (0, 0, self.width(), self.height())
            plans = layout_overflow_horizontal(self._text_blocks, pending, screen,
                                               canvas=(0, 0, self.width(), self.height()),
                                               divisor=self._dpr, reserved=reserved)
            for index, (bounds, layout) in plans.items():
                block = self._text_blocks[index]
                block.truncated = layout.truncated
                color = colors[index]
                block.overflow_ink = tuple(round(v * self._dpr) for v in _ink_bounds(layout, bounds))
                x, y, r, b = bounds
                clip = QRect(x, y, r - x, b - y)
                draw_clipped(clip, vertical_font(layout.font_size), partial(
                    draw_horizontal, layout.lines, color, contrast_outline(color)))

        return commands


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


def _selection_rect(start, end) -> Rect:
    x, y = start
    u, v = end
    return Rect(min(x, u), min(y, v), abs(u - x) + 1, abs(v - y) + 1)


class RegionSelectorOverlay(QObject):
    region_selected = Signal(object)

    def __init__(self, language: str = "ko") -> None:
        super().__init__()
        self.language = language
        self._windows = []
        self._finished = False
        self.open_failed = False
        self._start = None
        self._cursor = None

    def show(self) -> None:
        if self._finished or self._windows:
            return
        app = QGuiApplication.instance()
        try:
            screens = app.screens()
            self._cursor = physical_cursor_position()
            monitors = win32api.EnumDisplayMonitors()
            if not screens:
                self._fail_open()
                return
            app.screenAdded.connect(self._finish)
            app.screenRemoved.connect(self._finish)
            matched = set()
            for screen in screens:
                bounds = _monitor_bounds(screen, monitors, len(screens) == 1)
                if bounds is None:
                    self._fail_open()
                    return
                screen.geometryChanged.connect(self._finish)
                screen.logicalDotsPerInchChanged.connect(self._finish)
                screen.physicalDotsPerInchChanged.connect(self._finish)
                if bounds not in matched:
                    matched.add(bounds)
                    self._windows.append(_RegionSelectorWindow(self, screen, bounds))
        except (OSError, pywintypes.error, RuntimeError):
            self._fail_open()
            return
        for window in self._windows:
            window.show()

    def raise_(self) -> None:
        for window in self._windows:
            window.raise_()

    def _fail_open(self) -> None:
        self.open_failed = True
        self._finish()

    def _cursor_window(self):
        return next((window for window in self._windows if window.has_cursor()), None)

    def activateWindow(self) -> None:
        if self._windows:
            (self._cursor_window() or self._windows[0]).activateWindow()

    def close(self) -> None:
        self._finish(notify=False)

    def _finish(self, *_args, result=None, notify=True) -> None:
        if self._finished:
            return
        self._finished = True
        for window in self._windows:
            window.close()
            window.deleteLater()
        self._windows.clear()
        if notify:
            self.region_selected.emit(result)

    def _track(self, *, start=False, release=False) -> None:
        if self._finished:
            return
        previous = self._cursor_window() if self._start is None else None
        try:
            self._cursor = physical_cursor_position()
        except OSError:
            self._finish()
            return
        if start:
            self._start = self._cursor
        if release and self._start is not None:
            rect = _selection_rect(self._start, self._cursor)
            self._finish(result=rect if min(rect.width, rect.height) >= 40 else None)
            return
        if self._start is None:
            current = self._cursor_window()
            if previous is not current:
                for window in (previous, current):
                    if window is not None:
                        window.update()
            return
        for window in self._windows:
            window.update()


class _RegionSelectorWindow(QWidget):
    def __init__(self, controller, screen, bounds) -> None:
        super().__init__()
        self.controller = controller
        self.bounds = bounds
        self.dpr = screen.devicePixelRatio()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        self.setGeometry(screen.geometry())

    def has_cursor(self):
        x, y = self.controller._cursor
        left, top, right, bottom = self.bounds
        return left <= x < right and top <= y < bottom

    def closeEvent(self, event) -> None:
        self.controller._finish()
        event.accept()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.controller._finish()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.controller._track(start=True)
        elif event.button() == Qt.MouseButton.RightButton:
            self.controller._finish()

    def mouseMoveEvent(self, event) -> None:
        self.controller._track()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.controller._track(release=True)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 110))
        painter.setPen(QColor(255, 255, 255))
        if self.controller._start is None:
            if self.has_cursor():
                text = localize(self.controller.language, "번역할 화면 영역을 마우스로 드래그하세요 (ESC 또는 우클릭: 취소)")
                painter.drawText(self.rect().adjusted(40, 35, -10, 0), Qt.TextFlag.TextWordWrap, text)
            return

        rect = _selection_rect(self.controller._start, self.controller._cursor)
        left, top, right, bottom = self.bounds
        if rect.right <= left or rect.bottom <= top or rect.left >= right or rect.top >= bottom:
            return
        # Clip the original outline, so monitor seams never become selection edges.
        sel = QRectF((rect.left - left) / self.dpr, (rect.top - top) / self.dpr,
                     rect.width / self.dpr, rect.height / self.dpr)
        painter.setClipRect(QRectF(0, 0, (right - left) / self.dpr, (bottom - top) / self.dpr))
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
        painter.fillRect(sel, Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setPen(QPen(QColor(80, 210, 255), 2))
        painter.drawRect(sel)
        if self.has_cursor():
            text = localize(self.controller.language, "{width} x {height} (드래그 후 놓으면 시작 / ESC 취소)").format(
                width=rect.width, height=rect.height)
            metrics = painter.fontMetrics()
            x = max(0, min(round(sel.left()) + 6, self.width() - metrics.horizontalAdvance(text)))
            y = max(20, min(round(sel.top()) - 8, self.height() - metrics.descent()))
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(x, y, text)
